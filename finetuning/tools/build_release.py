"""Build review artifacts from a committed tree; never tag, publish or merge."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args])


def runtime_identity(mapping):
    return digest(json.dumps(mapping, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(',', ':')).encode())


def build(ref, destination, release=False):
    repo = Path(git(Path(__file__).resolve().parent, 'rev-parse', '--show-toplevel').decode().strip())
    commit = git(repo, 'rev-parse', '--verify', ref + '^{commit}').decode().strip()
    destination = Path(destination).resolve()
    if destination.is_relative_to(repo.resolve()):
        raise ValueError('Choose an output directory outside the Git checkout.')
    uv = subprocess.check_output([sys.executable, '-m', 'uv', '--version'], text=True).strip()
    if uv.split()[1] != '0.9.17':
        raise ValueError('Install the reviewed build tool: python -m pip install uv==0.9.17')
    output = destination / commit[:12]
    if output.exists():
        raise FileExistsError(f'Candidate already exists: {output}; choose a new output directory.')
    # Explicit subtrees exclude benchmark questions, private inputs and unrelated local edits.
    subtrees = ['finetuning']
    if git(repo, 'ls-tree', '--name-only', commit, '--', 'handoff/finetuning/README.md').strip():
        subtrees.append('handoff/finetuning')  # Historical release layout only.
    raw = git(repo, 'archive', '--format=tar', commit, '--', *subtrees)
    with tempfile.TemporaryDirectory(prefix='qoherent-release-') as temporary:
        root = Path(temporary)
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            for member in archive:
                path = root / member.name
                if not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError('Unsafe source archive path')
                if member.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise ValueError('Source release permits only regular files/directories')
                parts = Path(member.name).parts
                if any(p in {'build', 'dist', 'cache', 'datasets', 'runs', 'checkpoints', '.git'}
                       or p.startswith('.venv') or p.endswith('.egg-info') for p in parts):
                    raise ValueError(f'Generated/private directory in committed source: {member.name}')
                if path.suffix.lower() in {'.gguf', '.safetensors', '.pt', '.pth', '.bin', '.pem', '.zip', '.whl'} \
                        or path.name.startswith('.env') or path.name == 'rclone.conf':
                    raise ValueError(f'Excluded release file: {member.name}')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.extractfile(member).read())
        source = root / 'finetuning'
        metadata = tomllib.loads((source / 'pyproject.toml').read_text(encoding='utf-8'))['project']
        version = metadata['version']
        if metadata['name'] != 'qoherent-ft':
            raise ValueError('Not the expected training subproject')
        qualified = json.loads((source / 'reports/pipeline-validation/qualification.json').read_text(encoding='utf-8'))
        wheel_out = root / 'wheels'
        subprocess.run([sys.executable, '-m', 'uv', 'build', '--wheel', str(source),
                        '--out-dir', str(wheel_out)], check=True)
        wheels = list(wheel_out.glob('*.whl'))
        if len(wheels) != 1:
            raise ValueError('Expected exactly one wheel')
        wheel = wheels[0]
        with zipfile.ZipFile(wheel) as archive:
            mapping = {n.removeprefix('finetune/'): digest(archive.read(n)) for n in archive.namelist()
                       if n.startswith('finetune/') and 'tests' not in Path(n).parts
                       and Path(n).suffix in {'.py', '.json', '.jinja', '.txt', '.lock', '.toml'}}
        fingerprint = runtime_identity(dict(sorted(mapping.items())))
        if fingerprint != qualified['runtime_code_fingerprint']:
            raise ValueError('Built wheel runtime differs from the qualification record')
        prefix = f'grc-bench-finetuning-v{version}/'
        source_tar = git(repo, 'archive', '--format=tar', '--prefix=' + prefix, commit,
                         '--', *subtrees)
        compressed = io.BytesIO()
        with gzip.GzipFile(filename='', mode='wb', fileobj=compressed, mtime=0) as stream:
            stream.write(source_tar)
        artifacts = {wheel.name: wheel.read_bytes(), prefix.rstrip('/') + '.tar.gz': compressed.getvalue()}
        manifest = {'status': 'release build' if release else 'review candidate; not a published release', 'source_commit': commit,
                    'package': metadata['name'], 'version': version, 'tag': f'finetuning-v{version}',
                    'runtime_code_fingerprint': fingerprint, 'builder_python': platform.python_version(),
                    'builder_uv': uv, 'artifacts': {name: {'bytes': len(data), 'sha256': digest(data)}
                                                   for name, data in artifacts.items()}}
        artifacts['RELEASE.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
        # Create only after successful validation; never overwrite an earlier candidate.
        output.mkdir(parents=True, exist_ok=False)
        for name, data in artifacts.items():
            (output / name).write_bytes(data)
        (output / 'SHA256SUMS').write_text(''.join(f'{digest(data)}  {name}\n'
                                                  for name, data in sorted(artifacts.items())), encoding='utf-8')
    print(json.dumps({'candidate': str(output), 'source_commit': commit,
                      'runtime_code_fingerprint': fingerprint}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', default='HEAD', help='Exact committed source ref (default HEAD)')
    parser.add_argument('--out', type=Path, required=True, help='Parent output directory outside this checkout')
    parser.add_argument('--release', action='store_true', help='Label an approved release build; does not publish')
    options = parser.parse_args()
    build(options.ref, options.out, options.release)
