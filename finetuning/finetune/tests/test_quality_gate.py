"""Real CPU CLI/evidence checks; no claims about model generation or GPU quality."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from finetune.common import files, read, seal, sha, write

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
spec = importlib.util.spec_from_file_location('quality_gate', TOOLS / 'quality_gate.py')
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.export = self.root / 'export'
        self.export.mkdir()
        (self.export / 'weights').write_bytes(b'synthetic CPU fixture')
        write(self.export / 'checksums.json', seal(dict(files=files(self.export))))
        protocol = dict(evaluator_commit='a' * 40, agent_commit='b' * 40,
                        server_build='fixture-build', precision='Q4_K_M', template_sha256='c' * 64,
                        context=16384, sampling=dict(temperature=.6, seed=42), thinking=False,
                        stop=dict(strings=[], token_ids=[166101], ignore_eos=False),
                        caps={t: dict(tokens=16384, requests=40) for t in ('K', 'F', 'A')}, grader='fixture-v1', hardware='CPU fixture')
        self.spec = dict(split='dev', baseline_artifact_sha256='d' * 64, protocol=protocol,
                         items=[dict(tier=t, item_id=f'fixture-{t}-{i}', attempts=2)
                                for t in ('K', 'F', 'A') for i in range(10)],
                         policy=gate.DEFAULT_POLICY.copy())
        write(self.root / 'spec.json', self.spec)
        self.frozen = gate.plan(self.export, self.root / 'spec.json', self.root / 'plan.json')
        (self.root / 'raw-evidence').write_text('Synthetic source fixture, not a benchmark response.')
        self.baseline = self.make_run('baseline')
        self.candidate = self.make_run('candidate')

    def tearDown(self):
        self.temp.cleanup()

    def make_run(self, role):
        rows = [dict(tier=i['tier'], item_id=i['item_id'], attempt=n, score=0 if role == 'baseline' else 1,
                     limit_hit=False, error=False, seconds=1.,
                     assistant_turns=[dict(text='A completed fixture response.', tool_calls=[], tool_calls_valid=True)],
                     source_files=['raw-evidence']) for i in self.spec['items'] for n in (1, 2)]
        return dict(version=1, plan_identity=self.frozen['identity'], split='dev',
                    artifact_sha256=self.frozen['candidate_artifact_sha256'] if role == 'candidate' else 'd' * 64,
                    protocol=copy.deepcopy(self.spec['protocol']), started_epoch=time.time(),
                    source_files={'raw-evidence': sha(self.root / 'raw-evidence')}, cases=rows)

    def check(self, candidate=None, baseline=None, name='assessment'):
        write(self.root / 'baseline.json', baseline or self.baseline)
        write(self.root / 'candidate.json', candidate or self.candidate)
        return gate.assess(self.export, self.root / 'plan.json', self.root / 'baseline.json',
                           self.root / 'candidate.json', self.root / name)

    def test_pass_tied_to_artifact_and_not_production(self):
        report = self.check()
        self.assertEqual(report['status'], 'dev_pass')
        self.assertFalse(report['production_approved'])
        approval = read(self.root / 'assessment/approval.json')
        self.assertEqual(approval['artifact_sha256'], self.frozen['candidate_artifact_sha256'])
        self.assertEqual(approval['assessment_identity'], report['identity'])

    def test_repetition_text_and_normalized_tool_loop_reject(self):
        block = 'This passage repeats the same unhelpful instruction without any progress. '
        self.candidate['cases'][0]['assistant_turns'][0]['text'] = block * 5
        self.candidate['cases'][20]['assistant_turns'] = [dict(text='', tool_calls=[dict(name='lookup', arguments=dict(query='same'))], tool_calls_valid=True)] * 3
        report = self.check()
        self.assertEqual(report['status'], 'rejected')
        self.assertTrue(any('repetition_rate' in reason for reason in report['failures']))
        self.assertFalse((self.root / 'assessment/approval.json').exists())

    def test_limit_and_lower_task_score_reject(self):
        self.baseline['cases'][0]['score'] = 1
        for row in self.candidate['cases'][:3]:
            row.update(score=0, limit_hit=True)
        self.baseline['cases'][20]['score'] = 1
        for row in self.candidate['cases'][20:40]:
            row['score'] = 0
        report = self.check()
        self.assertEqual(report['status'], 'rejected')
        self.assertIn('F: task score regressed', report['failures'])
        self.assertIn('K: limit_rate exceeds absolute ceiling', report['failures'])

    def test_invalid_calls_errors_and_latency_are_checked(self):
        self.candidate['cases'][0]['assistant_turns'][0]['tool_calls_valid'] = False
        self.candidate['cases'][20].update(error=True, score=0)
        for row in self.candidate['cases'][40:]:
            row['seconds'] = 3
        report = self.check()
        self.assertEqual(report['status'], 'rejected')
        for text in ('invalid_call_rate', 'error_rate', 'latency'):
            self.assertTrue(any(text in reason for reason in report['failures']))

    def test_missing_duplicate_pending_or_mismatched_evidence_fails_closed(self):
        changes = [lambda r: r['cases'].pop(),
                   lambda r: r['cases'].append(r['cases'][0]),
                   lambda r: r['cases'][0].update(score=None),
                   lambda r: r.update(split='test'),
                   lambda r: r.update(artifact_sha256='e' * 64),
                   lambda r: r.update(started_epoch=self.frozen['created_epoch'] - 1),
                   lambda r: r['protocol'].update(thinking=True),
                   lambda r: r['protocol'].update(precision='Q8_0'),
                   lambda r: r['cases'][0].update(seconds=float('nan')),
                   lambda r: r['cases'][0].update(assistant_turns=[]),
                   lambda r: r['cases'][0].update(limit_hit=True),
                   lambda r: r.update(source_files={'../escape': 'f' * 64})]
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                row = copy.deepcopy(self.candidate)
                change(row)
                if index == 8:
                    # JSON writer correctly refuses NaN before the gate sees it.
                    with self.assertRaises(ValueError):
                        write(self.root / 'bad.json', row)
                    continue
                report = self.check(candidate=row, name=f'bad-{index}')
                self.assertEqual(report['status'], 'invalid')
                self.assertFalse((self.root / f'bad-{index}/approval.json').exists())

    def test_changed_artifact_or_raw_evidence_blocks(self):
        (self.export / 'weights').write_bytes(b'changed')
        self.assertEqual(self.check()['status'], 'invalid')
        write(self.export / 'checksums.json', seal(dict(files={'weights': sha(self.export / 'weights')})))
        self.assertEqual(self.check(name='changed-manifest')['status'], 'invalid')

    def test_raw_source_hash_checked_and_no_stale_approval(self):
        (self.root / 'raw-evidence').write_text('changed')
        self.assertEqual(self.check()['status'], 'invalid')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.check()

    def test_test_or_small_spec_and_plan_overwrite_rejected(self):
        for key, value in [('split', 'test'), ('items', self.spec['items'][:1])]:
            s = copy.deepcopy(self.spec)
            s[key] = value
            with self.assertRaises(ValueError):
                gate.validate_spec(s)
        with self.assertRaisesRegex(ValueError, 'already exists'):
            gate.plan(self.export, self.root / 'spec.json', self.root / 'plan.json')

    def test_no_gain_keeps_base_and_detection_avoids_cross_turn_false_loop(self):
        for row in self.candidate['cases']:
            row['score'] = 0
        self.assertEqual(self.check()['status'], 'rejected')
        self.assertFalse(gate.repeated_text('normal output with one occurrence of a phrase'))
        turns = [dict(tool_calls=[dict(name='lookup', arguments=dict(q=i))]) for i in range(3)]
        self.assertFalse(gate.repeated_calls(turns))

    def test_cli_reject_exit_code_and_no_torch_import(self):
        self.candidate['cases'].pop()
        write(self.root / 'baseline.json', self.baseline)
        write(self.root / 'candidate.json', self.candidate)
        result = subprocess.run([sys.executable, str(TOOLS / 'quality_gate.py'), 'check',
                    '--export', str(self.export), '--plan', str(self.root / 'plan.json'),
                    '--baseline', str(self.root / 'baseline.json'), '--candidate', str(self.root / 'candidate.json'),
                    '--out', str(self.root / 'cli-result')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        code = f"import runpy,sys; runpy.run_path({str(TOOLS / 'quality_gate.py')!r}); assert 'torch' not in sys.modules"
        self.assertEqual(subprocess.run([sys.executable, '-c', code], capture_output=True).returncode, 0)

    def test_collect_actual_harness_file_shapes_and_judge_score_field(self):
        k = self.root / 'k'
        k.mkdir()
        write(k / 'manifest.json', dict(split='dev', git_commit='a' * 40,
              settings=dict(sampling=self.spec['protocol']['sampling'])))
        (k / 'answers.jsonl').write_text(json.dumps(dict(item_id='fixture-K-0', sample=0,
              text='A normal answer.', reasoning='A brief explanation.', truncated=False,
              finish_reason='stop', seconds=1.)) + '\n')
        (k / 'scores.jsonl').write_text(json.dumps(dict(item_id='fixture-K-0', sample=0, route='judge', credit=None)) + '\n')
        (k / 'judge_scores.jsonl').write_text(json.dumps(dict(item_id='fixture-K-0', sample=0,
              score=.5, request_failed=False, judge_failed=False)) + '\n')
        e = self.root / 'episode'
        e.mkdir()
        calls = [dict(tool_call_id=str(i), schema_valid=True, known_tool=True) for i in range(3)]
        write(e / 'result.json', dict(split='dev', tier='A', status='cap_failure', task_id='fixture-A-0', sample=0,
              tool_calls=calls, grade=None, caps_hit=[dict(cap='requests')], timing=dict(episode_seconds=20.)))
        messages = [dict(kind='response', parts=[dict(part_kind='thinking', content='Checking the catalogue.'),
                  dict(part_kind='tool-call', tool_name='lookup', args='{"q":"same"}', tool_call_id=str(i))]) for i in range(3)]
        write(e / 'messages.json', messages)
        record = dict(artifact_sha256=self.frozen['candidate_artifact_sha256'], protocol=self.spec['protocol'],
                      started_epoch=time.time(), tier_k='k', episodes=['episode/result.json'])
        write(self.root / 'record.json', record)
        run = gate.collect(self.root / 'record.json', self.root / 'plan.json', self.root / 'normalized.json')
        self.assertEqual(run['cases'][0]['score'], .5)
        self.assertIn('brief explanation', run['cases'][0]['assistant_turns'][0]['text'])
        self.assertEqual(run['cases'][1]['score'], 0)
        self.assertTrue(run['cases'][1]['limit_hit'])
        self.assertTrue(gate.repeated_calls(run['cases'][1]['assistant_turns']))
        self.assertIn('episode/messages.json', run['source_files'])
        # Collector retains a tiny/incomplete set; acceptance still rejects it.
        write(self.root / 'candidate.json', run)
        write(self.root / 'baseline.json', self.baseline)
        report = gate.assess(self.export, self.root / 'plan.json', self.root / 'baseline.json',
                            self.root / 'candidate.json', self.root / 'collected-assessment')
        self.assertEqual(report['status'], 'invalid')

        # Pending judge results cannot be replaced with a rules-only subset.
        (k / 'judge_scores.jsonl').unlink()
        with self.assertRaisesRegex(ValueError, 'Pending K judge'):
            gate.collect(self.root / 'record.json', self.root / 'plan.json', self.root / 'pending.json')

    def test_collect_test_episode_is_not_accepted(self):
        e = self.root / 'episode'
        e.mkdir()
        write(e / 'result.json', dict(split='test', tier='A'))
        write(self.root / 'record.json', dict(artifact_sha256='d' * 64, protocol=self.spec['protocol'],
              started_epoch=time.time(), tier_k=None, episodes=['episode/result.json']))
        with self.assertRaisesRegex(ValueError, 'DEV'):
            gate.collect(self.root / 'record.json', self.root / 'plan.json', self.root / 'normalized.json')

    def test_collect_f_grade_and_invalid_raw_call_are_retained(self):
        e = self.root / 'f'
        e.mkdir()
        write(e / 'result.json', dict(split='dev', tier='F', status='completed', task_id='fixture-F-0', sample=0,
              tool_calls=[dict(tool_call_id='bad', schema_valid=False, known_tool=True)],
              tier_f=dict(grade=dict(passed=True)), caps_hit=[], timing=dict(episode_seconds=5.)))
        write(e / 'messages.json', [dict(kind='response', parts=[dict(part_kind='tool-call',
              tool_name='edit', args='invalid JSON', tool_call_id='bad')])])
        write(self.root / 'record.json', dict(artifact_sha256='d' * 64, protocol=self.spec['protocol'],
              started_epoch=time.time(), tier_k=None, episodes=['f/result.json']))
        run = gate.collect(self.root / 'record.json', self.root / 'plan.json', self.root / 'normalized.json')
        self.assertEqual(run['cases'][0]['score'], 1)
        self.assertFalse(run['cases'][0]['assistant_turns'][0]['tool_calls_valid'])
        self.assertIn('invalid JSON', run['cases'][0]['assistant_turns'][0]['text'])

    def test_structural_audit_counts_end_labels_and_ignores_call_ids(self):
        spec = importlib.util.spec_from_file_location('audit', TOOLS / 'audit_training_data.py')
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        encoded = self.root / 'encoded.jsonl'
        encoded.write_text(json.dumps(dict(id='fixture', split='train', kind='trace', input_ids=[1, 2, 99],
                           labels=[-100, 2, 99], targets=[{}])) + '\n')
        records = self.root / 'records.jsonl'
        records.write_text(json.dumps(dict(id='fixture', messages=[dict(role='assistant', tool_calls=[dict(id=str(i),
                    function=dict(name='lookup', arguments='{}'))]) for i in range(3)])) + '\n')
        report = audit.audit(encoded, records, 99)
        self.assertEqual(report['prepared']['train/trace']['supervised_end_tokens'], 1)
        self.assertEqual(report['tool_sequences']['conversations_with_three_consecutive_identical_call_groups'], 1)
        encoded.write_text(json.dumps(dict(id='fixture', split='train', kind='trace', input_ids=[1], labels=[2])) + '\n')
        with self.assertRaisesRegex(ValueError, 'alignment'):
            audit.audit(encoded, records, 99)


if __name__ == '__main__':
    unittest.main()
