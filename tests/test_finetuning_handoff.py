"""Optional training must preserve the evaluation environment and artifact contract."""
import hashlib
import json
import re
import tomllib

import yaml

from grcbench.common import colab_package
from grcbench.common.paths import LLAMA_CPP_BUILD, REPO

FT = REPO / "finetuning"


def test_training_has_a_separate_distribution_and_environment():
    evaluation = tomllib.loads((REPO / "pyproject.toml").read_text())
    training = tomllib.loads((FT / "pyproject.toml").read_text())
    assert evaluation["project"]["name"] == "grcbench"
    assert training["project"]["name"] == "qoherent-ft"
    assert not any("torch" in dep.lower() or "qoherent-ft" in dep for dep in evaluation["project"]["dependencies"])
    assert "finetune" not in (REPO / "gb").read_text()
    assert not any(name.startswith("finetuning") for name in (*colab_package.FILES, *colab_package.TREES))


def test_qualified_runtime_bytes_are_unchanged():
    package = FT / "finetune"
    mapping = {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(package.rglob("*")) if p.is_file()
               and "tests" not in p.parts and "__pycache__" not in p.parts
               and p.suffix in {".py", ".json", ".jinja", ".txt", ".lock", ".toml"}}
    digest = hashlib.sha256(json.dumps(mapping, sort_keys=True, ensure_ascii=False,
                                      allow_nan=False, separators=(",", ":")).encode()).hexdigest()
    qualification = json.loads((FT / "reports/pipeline-validation/qualification.json").read_text())
    assert digest == qualification["runtime_code_fingerprint"]


def test_final_artifact_matches_registered_precision_and_server_pin():
    declared = yaml.safe_load((REPO / "docs/preregistration/run_list.yaml").read_text())
    rows = {row["id"]: row for row in declared["configurations"]}
    assert declared["status"] == "declared"
    assert rows["nb-q8-final"]["precision"] == "Q8_0"
    assert rows["nb-q4-final"]["precision"] == "Q4_K_M"
    manifest = json.loads((FT / "models/final-nanbeige/manifest.json").read_text())
    assert manifest["inference"]["llama_cpp_build"] == LLAMA_CPP_BUILD
    template = FT / manifest["inference"]["native_template"]
    assert hashlib.sha256(template.read_bytes()).hexdigest() == manifest["inference"]["template_sha256"]
    assert manifest["training"]["recovery_training_included"] is False


def test_new_document_links_resolve_inside_repository():
    documents = [REPO / "README.md", REPO / "docs/EVALUATION.md", REPO / "docs/README.md", FT / "README.md"]
    for source in ("finetune", "docs", "reports"):
        documents.extend((FT / source).rglob("*.md"))
    for document in documents:
        for target in re.findall(r"\[[^\]]*\]\(([^)\s]+)\)", document.read_text(encoding="utf-8")):
            if "://" in target or target.startswith("#"):
                continue
            path = (document.parent / target.split("#", 1)[0]).resolve()
            assert path.exists(), (document, target)
            assert path.is_relative_to(REPO.resolve()), (document, target)
