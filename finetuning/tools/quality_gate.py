"""CPU-only DEV acceptance gate. Never generates answers, grades tasks or executes tools.

Run from finetuning/: python tools/quality_gate.py --help.
The training runtime is deliberately unchanged; exports are evaluation candidates.
"""
import argparse
from collections import Counter, defaultdict, deque
import math
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.common import checked, identity, json_lines, read, seal, sha, verified, write


DEFAULT_POLICY = dict(min_items_per_tier=10, min_attempts_per_item=2,
                      max_limit_rate=.10, max_repetition_rate=.05,
                      max_invalid_call_rate=0., max_error_rate=0.,
                      max_latency_ratio=2., min_improved_tiers=1)
PROTOCOL_KEYS = {'evaluator_commit', 'agent_commit', 'server_build', 'precision',
                 'template_sha256', 'context', 'sampling', 'thinking', 'stop',
                 'caps', 'grader', 'hardware'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, low=0, high=float('inf')):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def artifact(directory):
    """Pin and rehash a complete HF/GGUF export, not a filename or model alias."""
    directory = Path(directory).resolve()
    marker = verified(directory / 'checksums.json')
    require(bool(marker['files']), 'Empty export manifest')
    checked(directory, marker['files'])
    return sha(directory / 'checksums.json')


def validate_spec(spec):
    require(set(spec) == {'split', 'baseline_artifact_sha256', 'protocol', 'items', 'policy'}, 'Invalid spec keys')
    require(spec['split'] == 'dev', 'Only DEV can select candidates; TEST is never accepted')
    require(digest(spec['baseline_artifact_sha256']), 'Baseline needs its immutable artifact SHA-256')
    p = spec['protocol']
    require(isinstance(p, dict) and set(p) == PROTOCOL_KEYS, 'Declare every protocol field, including thinking, stop and caps')
    for key in ('evaluator_commit', 'agent_commit'):
        require(isinstance(p[key], str) and len(p[key]) == 40 and all(c in '0123456789abcdef' for c in p[key]), 'Pin full code commits')
    require(digest(p['template_sha256']), 'Pin the actual serving template SHA-256')
    require(type(p['context']) is int and p['context'] > 0, 'context must be positive')
    require(isinstance(p['sampling'], dict) and number(p['sampling'].get('temperature'), 0, 100), 'Declare actual sampling temperature')
    require(type(p['sampling'].get('seed')) is int, 'Declare the sampling seed')
    require(isinstance(p['caps'], dict) and set(p['caps']) == {'K', 'F', 'A'}, 'Declare per-tier caps')
    for caps in p['caps'].values():
        require(isinstance(caps, dict) and bool(caps) and all(number(v, .000001) for v in caps.values()), 'Caps must be positive numeric limits')
    stop = p['stop']
    require(type(p['thinking']) is bool and isinstance(stop, dict) and set(stop) == {'strings', 'token_ids', 'ignore_eos'}, 'Explicit thinking and stop settings required')
    require(isinstance(stop['strings'], list) and all(isinstance(s, str) and s for s in stop['strings']), 'Invalid stop strings')
    require(isinstance(stop['token_ids'], list) and bool(stop['token_ids']) and all(type(i) is int and i >= 0 for i in stop['token_ids']), 'Declare native stop/EOS token IDs')
    require(type(stop['ignore_eos']) is bool, 'Declare ignore_eos')
    for key in ('server_build', 'precision', 'grader', 'hardware'):
        require(isinstance(p[key], str) and bool(p[key].strip()), f'Missing {key}')
    policy = spec['policy']
    require(isinstance(policy, dict) and set(policy) == set(DEFAULT_POLICY), 'Declare the complete acceptance policy')
    for key in ('min_items_per_tier', 'min_attempts_per_item', 'min_improved_tiers'):
        require(type(policy[key]) is int and policy[key] >= 1, f'Invalid {key}')
    require(policy['min_improved_tiers'] <= 3, 'At most three tiers can improve')
    for key in ('max_limit_rate', 'max_repetition_rate', 'max_invalid_call_rate', 'max_error_rate'):
        require(number(policy[key], 0, 1), f'Invalid {key}')
    require(number(policy['max_latency_ratio'], 1), 'Invalid max_latency_ratio')
    require(isinstance(spec['items'], list) and bool(spec['items']), 'DEV items required')
    counts, seen = Counter(), set()
    for item in spec['items']:
        require(set(item) == {'tier', 'item_id', 'attempts'}, 'Invalid item keys')
        require(item['tier'] in ('K', 'F', 'A') and isinstance(item['item_id'], str) and bool(item['item_id']), 'Invalid item identity')
        key = (item['tier'], item['item_id'])
        require(key not in seen, 'Duplicate item')
        seen.add(key)
        counts[item['tier']] += 1
        require(type(item['attempts']) is int and item['attempts'] >= policy['min_attempts_per_item'], 'Insufficient attempts')
    require(all(counts[t] >= policy['min_items_per_tier'] for t in ('K', 'F', 'A')), 'Insufficient distinct DEV items in K/F/A')


def plan(export, spec_path, out):
    require(not Path(out).exists(), 'Plan already exists; never overwrite a frozen plan')
    spec = read(spec_path)
    validate_spec(spec)
    candidate = artifact(export)
    require(candidate != spec['baseline_artifact_sha256'], 'Candidate and baseline artifacts must differ')
    result = seal(dict(version=1, created_epoch=time.time(), candidate_artifact_sha256=candidate,
                       tool_sha256=sha(__file__),
                       spec=spec, spec_sha256=sha(spec_path),
                       scope='Prospective DEV screening; not independent TEST or production approval'))
    write(out, result)
    return result


def repeated_text(text):
    """Heuristic: >=3 adjacent copies of an 8..64 word block, >=80 characters.

    Inspect each response independently (including reasoning supplied by the
    evaluator). Do not concatenate responses and invent cross-turn text loops.
    """
    words = text.casefold().split()
    seen = defaultdict(lambda: deque(maxlen=64))
    for i in range(max(0, len(words) - 7)):
        key = tuple(words[i:i + 8])
        positions = seen[key]
        while positions and i - positions[0] > 64:
            positions.popleft()
        for start in positions:
            width = i - start
            if width >= 8 and i + 2 * width <= len(words):
                block = words[start:i]
                if block == words[i:i + width] == words[i + width:i + 2 * width] and len(' '.join(words[start:i + 2 * width])) >= 80:
                    return True
        positions.append(i)
    return False


def repeated_calls(turns):
    previous, streak = None, 0
    for turn in turns:
        calls = turn['tool_calls']
        if not calls:
            continue
        current = identity(calls)  # Normalized name/arguments; no ephemeral call IDs.
        streak = streak + 1 if current == previous else 1
        previous = current
        if streak >= 3:
            return True
    return False


def load_run(path, frozen, role):
    run = read(path)
    require(set(run) == {'version', 'plan_identity', 'split', 'artifact_sha256', 'protocol', 'started_epoch', 'source_files', 'cases'}, 'Invalid run keys')
    require(type(run['version']) is int and run['version'] == 1, 'Unsupported run version')
    require(run['plan_identity'] == frozen['identity'] and run['split'] == 'dev', 'Run is not for this DEV plan')
    expected = frozen['candidate_artifact_sha256'] if role == 'candidate' else frozen['spec']['baseline_artifact_sha256']
    require(run['artifact_sha256'] == expected, 'Wrong evaluated artifact')
    require(identity(run['protocol']) == identity(frozen['spec']['protocol']), 'Serving/evaluation settings do not match the frozen protocol')
    require(number(run['started_epoch'], 1) and run['started_epoch'] <= time.time(), 'Invalid run start time')
    if role == 'candidate':
        require(run['started_epoch'] >= frozen['created_epoch'], 'Candidate generation predates the acceptance plan')
    require(isinstance(run['source_files'], dict) and bool(run['source_files']), 'Raw evaluator evidence is required')
    require(all(digest(v) for v in run['source_files'].values()), 'Invalid raw source hash')
    checked(Path(path).resolve().parent, run['source_files'])
    expected_keys = {(i['tier'], i['item_id'], n) for i in frozen['spec']['items'] for n in range(1, i['attempts'] + 1)}
    require(isinstance(run['cases'], list), 'Cases must be a list')
    rows = {}
    for row in run['cases']:
        require(set(row) == {'tier', 'item_id', 'attempt', 'score', 'limit_hit', 'error', 'seconds', 'assistant_turns', 'source_files'}, 'Invalid case keys')
        require(type(row['attempt']) is int, 'Attempt must be an integer')
        key = (row['tier'], row['item_id'], row['attempt'])
        require(key in expected_keys and key not in rows, 'Unexpected or duplicate case')
        require(number(row['score'], 0, 1), 'Every planned case needs a completed score; pending judges cannot pass')
        require(row['tier'] == 'K' or row['score'] in (0, 1), 'F/A scores must be binary task outcomes')
        require(type(row['limit_hit']) is bool and type(row['error']) is bool, 'Explicit limit/error flags required')
        require(not row['error'] or row['score'] == 0, 'Errors cannot receive passing credit')
        require(not row['limit_hit'] or row['score'] == 0, 'Limit-hit attempts cannot receive passing credit')
        require(number(row['seconds'], .000001), 'Positive elapsed seconds required, including failed attempts')
        require(isinstance(row['source_files'], list) and bool(row['source_files']) and all(s in run['source_files'] for s in row['source_files']), 'Each case must reference retained raw evidence')
        require(isinstance(row['assistant_turns'], list), 'Complete assistant turns required')
        require(bool(row['assistant_turns']) or row['error'], 'Missing generation is an error, not a clean answer')
        for turn in row['assistant_turns']:
            require(set(turn) == {'text', 'tool_calls', 'tool_calls_valid'}, 'Invalid assistant turn keys')
            require(isinstance(turn['text'], str) and isinstance(turn['tool_calls'], list) and type(turn['tool_calls_valid']) is bool, 'Invalid turn fields')
            for call in turn['tool_calls']:
                require(set(call) == {'name', 'arguments'} and isinstance(call['name'], str) and bool(call['name']) and isinstance(call['arguments'], dict), 'Normalize tool calls to names and parsed argument objects')
        rows[key] = row
    require(set(rows) == expected_keys, 'Missing planned cases; failures must be retained')
    return rows


def summarize(rows):
    result = {}
    for tier in ('K', 'F', 'A'):
        cases = [r for k, r in rows.items() if k[0] == tier]
        count = len(cases)
        repeated = [repeated_calls(r['assistant_turns']) or any(repeated_text(t['text']) for t in r['assistant_turns']) for r in cases]
        result[tier] = dict(cases=count, mean_score=sum(r['score'] for r in cases) / count,
                           limit_rate=sum(r['limit_hit'] for r in cases) / count,
                           repetition_rate=sum(repeated) / count,
                           invalid_call_rate=sum(any(not t['tool_calls_valid'] for t in r['assistant_turns']) for r in cases) / count,
                           error_rate=sum(r['error'] for r in cases) / count,
                           mean_seconds=sum(r['seconds'] for r in cases) / count)
    return result


def collect(record_path, plan_path, out):
    """Normalize the existing evaluator's saved files, without running its agent.

    Deployment fields not present in evaluator files come from the operator's
    run record. Review that record against server logs; hashes are not signatures.
    """
    record_path, out = Path(record_path).resolve(), Path(out).resolve()
    root = record_path.parent
    require(out.parent == root and not out.exists(), 'Write a new normalized file beside the run record')
    frozen, record = verified(plan_path), read(record_path)
    require(set(record) == {'artifact_sha256', 'protocol', 'started_epoch', 'tier_k', 'episodes'}, 'Invalid collection record keys')
    require(isinstance(record['episodes'], list), 'episodes must list result.json paths')
    sources = {record_path.name: sha(record_path)}

    def source(name):
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file(), 'Raw evidence must be under the run-record directory')
        relative = path.relative_to(root).as_posix()
        sources[relative] = sha(path)
        return path, relative

    cases = []
    if record['tier_k'] is not None:
        k = record['tier_k']
        manifest_path, manifest_name = source(str(Path(k) / 'manifest.json'))
        answers_path, answers_name = source(str(Path(k) / 'answers.jsonl'))
        scores_path, scores_name = source(str(Path(k) / 'scores.jsonl'))
        manifest = read(manifest_path)
        require(manifest['split'] == 'dev', 'K run is not DEV')
        require(manifest['git_commit'] == record['protocol']['evaluator_commit'], 'K evaluator commit mismatch')
        require(identity(manifest['settings']['sampling']) == identity(record['protocol']['sampling']), 'K sampling mismatch')
        scores = {}
        for _, row in json_lines(scores_path):
            key = (row['item_id'], row['sample'])
            require(key not in scores, 'Duplicate K score')
            scores[key] = row
        judges = {}
        judge_name = None
        if (root / k / 'judge_scores.jsonl').exists():
            judge_path, judge_name = source(str(Path(k) / 'judge_scores.jsonl'))
            for _, row in json_lines(judge_path):
                judges[(row['item_id'], row['sample'])] = row  # Evaluator append-only retries: last decision wins.
        for _, answer in json_lines(answers_path):
            key = (answer['item_id'], answer['sample'])
            score = scores[key]
            require(score['route'] in ('rules', 'judge', 'failed'), 'K answer lacks an approved scoring route')
            refs = [record_path.name, manifest_name, answers_name, scores_name]
            if score['route'] == 'judge':
                require(key in judges, 'Pending K judge; finish grading before quality acceptance')
                score = judges[key]
                require(not score.get('request_failed') and not score.get('judge_failed'), 'Failed K judging cannot establish quality')
                refs.append(judge_name)
                credit = score.get('score')
            else:
                credit = score.get('credit')
            error = bool(answer.get('error'))
            credit = 0 if error else credit
            require(number(credit, 0, 1), 'Missing K credit; no-reference or pending grading cannot pass')
            text = '\n'.join(v for v in (answer.get('reasoning'), answer.get('text')) if v)
            turns = [dict(text=text, tool_calls=[], tool_calls_valid=True)] if text else []
            cases.append(dict(tier='K', item_id=key[0], attempt=key[1] + 1, score=credit,
                              limit_hit=bool(answer.get('truncated')) or answer.get('finish_reason') == 'length',
                              error=error, seconds=answer.get('seconds'), assistant_turns=turns, source_files=refs))
    for name in record['episodes']:
        path, result_name = source(name)
        result = read(path)
        require(result['split'] == 'dev' and result['tier'] in ('F', 'A'), 'Episode must be DEV F/A')
        message_path, messages_name = source(str(Path(name).parent / 'messages.json'))
        meter = {c['tool_call_id']: c for c in result['tool_calls']}
        turns = []
        for message in read(message_path):
            if message['kind'] != 'response':
                continue
            texts, calls, valid = [], [], True
            for part in message['parts']:
                kind = part['part_kind']
                if kind in ('text', 'thinking'):
                    require(isinstance(part['content'], str), 'Unsupported response content')
                    texts.append(part['content'])
                elif kind == 'tool-call':
                    raw = part.get('args')
                    try:
                        args = json.loads(raw) if isinstance(raw, str) else raw
                        require(isinstance(args, dict), 'Tool arguments are not an object')
                        calls.append(dict(name=part['tool_name'], arguments=args))
                    except (ValueError, TypeError):
                        valid = False
                        texts.append(str(raw))
                    m = meter.get(part['tool_call_id'])
                    valid = valid and m is not None and m.get('schema_valid') is True and m.get('known_tool') is True
                else:
                    raise ValueError('Unsupported model response part; update the collector before assessing it')
            turns.append(dict(text='\n'.join(texts), tool_calls=calls, tool_calls_valid=bool(valid)))
        status = result['status']
        require(status in ('completed', 'cap_failure', 'agent_error', 'infrastructure_error'), 'Unknown episode status')
        error = status in ('agent_error', 'infrastructure_error')
        grade = result['grade'] if result['tier'] == 'A' else (result['tier_f'] or {}).get('grade')
        require(status != 'completed' or isinstance(grade, dict) and type(grade.get('passed')) is bool, 'Completed episode needs a final grade')
        limit = status == 'cap_failure' or bool(result['caps_hit'])
        score = int(not (error or limit) and grade.get('passed') is True)
        if result.get('unknown_tool_calls'):
            require(bool(turns), 'Unknown calls without a retained response')
            turns[-1]['tool_calls_valid'] = False
        cases.append(dict(tier=result['tier'], item_id=result['task_id'], attempt=result['sample'] + 1,
                          score=score, limit_hit=limit, error=error,
                          seconds=result['timing'].get('episode_seconds'), assistant_turns=turns,
                          source_files=[record_path.name, result_name, messages_name]))
    run = dict(version=1, plan_identity=frozen['identity'], split='dev',
               artifact_sha256=record['artifact_sha256'], protocol=record['protocol'],
               started_epoch=record['started_epoch'], source_files=sources, cases=cases)
    write(out, run)
    return run


def assess(export, plan_path, baseline_path, candidate_path, out):
    out = Path(out)
    require(not out.exists(), 'Assessment already exists; use a new output directory')
    out.mkdir(parents=True)
    report = dict(version=1, status='invalid', ready_for_full_eval=False,
                  production_approved=False, assessed_epoch=time.time(), tool_sha256=sha(__file__))
    try:
        frozen = verified(plan_path)
        require(type(frozen['version']) is int and frozen['version'] == 1 and number(frozen['created_epoch'], 1, time.time()), 'Invalid plan')
        require(frozen['tool_sha256'] == sha(__file__), 'Gate implementation changed since plan creation; freeze a new prospective plan')
        validate_spec(frozen['spec'])
        require(artifact(export) == frozen['candidate_artifact_sha256'], 'Export changed since plan creation')
        baseline = summarize(load_run(baseline_path, frozen, 'baseline'))
        candidate = summarize(load_run(candidate_path, frozen, 'candidate'))
        policy = frozen['spec']['policy']
        failures, improved = [], 0
        for tier in ('K', 'F', 'A'):
            b, c = baseline[tier], candidate[tier]
            if c['mean_score'] + 1e-12 < b['mean_score']:
                failures.append(f'{tier}: task score regressed')
            if c['mean_score'] > b['mean_score'] + 1e-12:
                improved += 1
            for metric in ('limit_rate', 'repetition_rate', 'invalid_call_rate', 'error_rate'):
                if c[metric] > policy['max_' + metric] + 1e-12:
                    failures.append(f'{tier}: {metric} exceeds absolute ceiling')
                if c[metric] > b[metric] + 1e-12:
                    failures.append(f'{tier}: {metric} regressed')
            if c['mean_seconds'] > b['mean_seconds'] * policy['max_latency_ratio']:
                failures.append(f'{tier}: latency exceeds relative ceiling')
        if improved < policy['min_improved_tiers']:
            failures.append('Insufficient improved tiers; retain the base when there is no measured gain')
        report.update(status='rejected' if failures else 'dev_pass', ready_for_full_eval=not failures,
                      plan_identity=frozen['identity'], artifact_sha256=frozen['candidate_artifact_sha256'],
                      input_sha256={k: sha(v) for k, v in dict(plan=plan_path, baseline=baseline_path, candidate=candidate_path).items()},
                      baseline=baseline, candidate=candidate, failures=failures,
                      scope='DEV screening only; repetition is a heuristic; no significance or TEST claim')
    except (ValueError, KeyError, TypeError, OSError) as error:
        report['error'] = str(error)
    report = seal(report)
    write(out / 'assessment.json', report)
    # A new directory per assessment prevents an earlier approval surviving a failure.
    if report['ready_for_full_eval']:
        write(out / 'approval.json', seal(dict(plan_identity=report['plan_identity'],
              artifact_sha256=report['artifact_sha256'], assessment_identity=report['identity'],
              scope='Eligible for independent full evaluation; not production approval')))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    freeze = commands.add_parser('plan', help='Freeze DEV cases, settings and thresholds before candidate generation')
    freeze.add_argument('--spec', type=Path, required=True)
    check = commands.add_parser('check', help='Compare complete scored DEV evidence; fail closed')
    check.add_argument('--plan', type=Path, required=True)
    check.add_argument('--baseline', type=Path, required=True)
    check.add_argument('--candidate', type=Path, required=True)
    gather = commands.add_parser('collect', help='Normalize saved K answers/scores and F/A episode results/messages')
    gather.add_argument('--record', type=Path, required=True)
    gather.add_argument('--plan', type=Path, required=True)
    gather.add_argument('--out', type=Path, required=True)
    for command in (freeze, check):
        command.add_argument('--export', dest='export_dir', type=Path, required=True)
        command.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'collect':
            result = collect(args.record, args.plan, args.out)
            print(f'Collected {len(result["cases"])} attempts: {args.out}')
            return 0
        if args.command == 'plan':
            result = plan(args.export_dir, args.spec, args.out)
            print('Frozen DEV plan: ' + result['identity'])
            return 0
        result = assess(args.export_dir, args.plan, args.baseline, args.candidate, args.out)
        print(result['status'] + ': ' + str(args.out / 'assessment.json'))
        return 0 if result['ready_for_full_eval'] else 2
    except (ValueError, OSError, KeyError, TypeError) as error:
        print('quality gate: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
