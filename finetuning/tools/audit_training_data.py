"""Aggregate-only audit of a trusted prepared corpus; prints no answers or traces."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.common import identity, json_lines, sha, write


def audit(encoded, records, end_token):
    counts, lengths = defaultdict(Counter), defaultdict(list)
    train_ids = set()
    for _, row in json_lines(encoded):
        group = row['split'] + '/' + row['kind']
        if row['split'] == 'train':
            if row['id'] in train_ids:
                raise ValueError('Duplicate encoded training ID')
            train_ids.add(row['id'])
        c = counts[group]
        ids, labels = row['input_ids'], row['labels']
        if len(ids) != len(labels) or any(b not in (-100, a) for a, b in zip(ids, labels)):
            raise ValueError('Invalid token/label alignment')
        c['conversations'] += 1
        c['input_tokens'] += len(ids)
        c['supervised_tokens'] += sum(v != -100 for v in labels)
        c['supervised_end_tokens'] += sum(a == end_token and b == end_token for a, b in zip(ids, labels))
        c['no_supervised_end_token'] += int(not any(a == end_token and b == end_token for a, b in zip(ids, labels)))
        lengths[group].append(len(ids))
        if 'targets' in row:
            c['target_spans'] += len(row['targets'])
    trace_counts, found = Counter(), set()
    for _, row in json_lines(records):
        if row['id'] not in train_ids:
            continue
        if row['id'] in found:
            raise ValueError('Duplicate raw training ID')
        found.add(row['id'])
        sequence = []
        for message in row['messages']:
            if message['role'] != 'assistant' or not message.get('tool_calls'):
                continue
            group = []
            for call in message['tool_calls']:
                f = call.get('function', call)
                arguments = f['arguments']
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                group.append(dict(name=f['name'], arguments=arguments))
            sequence.append(identity(group))
        if not sequence:
            continue
        trace_counts['conversations_with_tool_calls'] += 1
        trace_counts['assistant_call_messages'] += len(sequence)
        trace_counts['duplicate_call_groups_within_conversation'] += len(sequence) - len(set(sequence))
        trace_counts['conversations_with_any_duplicate_call_group'] += int(len(sequence) != len(set(sequence)))
        streak, best = 0, 0
        previous = None
        for current in sequence:
            streak = streak + 1 if current == previous else 1
            previous = current
            best = max(best, streak)
        trace_counts['max_consecutive_identical_call_groups'] = max(trace_counts['max_consecutive_identical_call_groups'], best)
        trace_counts['conversations_with_three_consecutive_identical_call_groups'] += int(best >= 3)
    if found != train_ids:
        raise ValueError('Raw records do not cover every encoded training ID')
    for group, values in lengths.items():
        counts[group]['max_input_tokens'] = max(values)
        counts[group]['median_input_tokens'] = sorted(values)[len(values) // 2]
    return dict(encoded_sha256=sha(encoded), records_sha256=sha(records), end_token=end_token,
                prepared={k: dict(v) for k, v in counts.items()}, tool_sequences=dict(trace_counts),
                matched_encoded_training_ids=len(found),
                limits=['Structural audit, not semantic correctness or a causal test.',
                        'Raw tool sequences are restricted to matching encoded training IDs; content identity still relies on the frozen release.',
                        'Repeated calls with different arguments, alternating loops and text repetition are not excluded.',
                        'Revisiting a lookup after an edit can be legitimate; duplicate counts alone do not establish bad traces.',
                        'End-token counts do not establish serving stop-token correctness or every target boundary.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoded', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--end-token', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new aggregate output; existing evidence is never overwritten')
    write(args.out, audit(args.encoded, args.records, args.end_token))
    print('Aggregate audit written to ' + str(args.out))
