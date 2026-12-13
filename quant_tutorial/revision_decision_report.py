"""Replay archived answers and score decisions, without model or market dependencies."""
from __future__ import annotations

import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'examples'
ARMS = ('retain', 'replace', 'visible', 'initial', 'final')


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def fingerprint(obj):
    return hashlib.sha256(compact(obj).encode()).hexdigest()


def selections(row):
    if row['revision'] is None:
        return dict.fromkeys(ARMS, 'original')
    best = next(p for p in row['attempts'] if p.get('expression') == row['revision'])
    higher = best['feedback']['net_active'] > row['feedback']['net_active']
    return {'retain': 'original', 'replace': 'revision', 'visible': 'revision' if higher else 'original',
            **{arm: 'revision' if a == 'accept_revision' else 'original' for arm, a in row['actions'].items()}}


def summarize(rows):
    scored = [r for r in rows if 'unscorable' not in r]
    summary = {}
    for arm in ARMS:
        values = [r['scores'][r['selected'][arm]]['net_active'] for r in scored]
        deltas = [v - r['scores']['original']['net_active'] for v, r in zip(values, scored)]
        summary[arm] = dict(n=len(scored), replacements=sum(r['selected'][arm] == 'revision' for r in scored),
                            mean_active=mean(values) if values else None,
                            mean_delta=mean(deltas) if deltas else None,
                            wins=sum(d > 1e-12 for d in deltas), losses=sum(d < -1e-12 for d in deltas),
                            ties=sum(abs(d) <= 1e-12 for d in deltas))
    return summary


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def replay_foundations():
    paired = rows(ROOT / 'reproduce/alpha101_sft/examples/blind-27b-base-e1/paired.jsonl')
    for arm in ('base', 'lora'):
        strict = sum(r[arm]['strict'] == 'correct_values' for r in paired)
        body = sum(r[arm]['body'] == 'correct_values' for r in paired)
        print(f'Formula {arm}: strict {strict}/{len(paired)}, body {body}/{len(paired)}')
    traces = rows(ROOT / 'reproduce/feedback_rl/results/eval/trajectories.jsonl')
    for arm in ('initial', 'trained'):
        scores = [t['judge']['net_active'] for t in traces if t['arm'] == arm]
        print(f'Feedback {arm}: {len(scores)} seeds, mean active {100*mean(scores):+.3f} pp')
    trace, = [t for t in traces if t['arm'] == 'trained' and t['seed'] == 101]
    f0 = json.loads(trace['turns'][0]['raw_text'])['expression']
    for t in traces:
        if t['arm'] != 'trained':
            continue
        issued = {turn['observation']['id']: json.loads(turn['raw_text'])['expression']
                  for turn in t['turns'] if 'id' in turn['observation']}
        if issued['E1'] != f0:
            raise ValueError('Part 2 trajectories do not share the same original')
        print(f"  seed {t['seed']}: {issued[t['submitted_id']]} -> {100*t['judge']['net_active']:+.3f} pp")
    return f0


def replay_development():
    folder = EXAMPLES / 'revision-accept-27b-step1'
    trained = rows(folder / 'answers.jsonl')
    after = {a['id']: json.loads(a['raw'])['action'] for a in trained}
    paired = []
    for batch, field in [('revision-judge-dev1', 'questions'), ('revision-judge-dev2', 'cases')]:
        plan = read(EXAMPLES / batch / 'plan.json')
        answers = read(EXAMPLES / batch / 'answers.json')
        for q, answer in zip(plan[field], answers, strict=True):
            if q['id'] != answer['id']:
                raise ValueError('development answer ID mismatch')
            delta = q['judge']['revision']['net_active'] - q['judge']['original']['net_active']
            label = ('accept_revision' if delta > plan['threshold'] else
                     'retain_original' if delta < -plan['threshold'] else 'insufficient_evidence')
            paired.append(dict(id=q['id'], base=json.loads(answer['raw'])['action'],
                               trained=after[q['id']], label=label, delta=delta))
    report = read(folder / 'report.json')
    if len(trained) != len(after) or paired != rows(folder / 'paired.jsonl') or paired != report['paired_rows']:
        raise ValueError('paired decisions differ from original responses or judge scores')
    for arm in ('base', 'trained'):
        correct = sum(r[arm] == r['label'] for r in paired)
        gain = mean(r['delta'] if r[arm] == 'accept_revision' else 0 for r in paired)
        archived = report[f'{arm}_dev']
        if correct / len(paired) != archived['accuracy'] or not isclose(gain, archived['mean_chosen_delta'], abs_tol=1e-12):
            raise ValueError('development metric mismatch')
        print(f'Development {arm}: {correct}/{len(paired)}, gain vs original {100*gain:+.3f} pp')


def replay_research(original):
    folder = EXAMPLES / 'self-edit-v1'
    plan = read(folder / 'plan.json')
    decisions = read(folder / 'decisions.json')
    report = read(folder / 'report.json')
    if fingerprint(decisions) != report['lock_sha256']:
        raise ValueError('decision lock mismatch')
    if original != plan['original']:
        raise ValueError('starting factor differs from Part 2')
    print('F0:', original)
    for window, decision, row in zip(plan['windows'], decisions, report['rows'], strict=True):
        if row['window'] != window or any(row[k] != v for k, v in decision.items()):
            raise ValueError('window or decision changed')
        print(f'\n{window[0]} .. {window[1]} -> {window[2]} .. {window[3]}')
        if 'unscorable' in row:
            print('  unscorable:', row['unscorable'])
            continue
        if row['original'] != original or selections(decision) != row['selected']:
            raise ValueError('selected factor mismatch')
        print(f"  F0 visible: {100*row['feedback']['net_active']:+.3f} pp")
        for candidate in row['attempts']:
            if 'error' in candidate:
                print('  rejected:', candidate['error'])
            else:
                print(f"  {100*candidate['feedback']['net_active']:+.3f} pp  {candidate['expression']}")
        scores = row['scores']
        for score in scores.values():
            if not isclose(score['strategy_net'] - score['benchmark_net'], score['net_active'], abs_tol=1e-12):
                raise ValueError('net active arithmetic mismatch')
        delta = scores[row['selected']['final']]['net_active'] - scores['original']['net_active']
        print(f"  {row['actions']['final']} -> {row['selected']['final']}; held-out gain {100*delta:+.3f} pp")
    result = summarize(report['rows'])
    if result != report['summary']:
        raise ValueError('recomputed policy summary differs from archive')
    for arm, stats in result.items():
        if stats['n']:
            print(f"{arm:8} n={stats['n']}  active={100*stats['mean_active']:+.3f} pp  "
                  f"gain={100*stats['mean_delta']:+.3f} pp  W/T/L={stats['wins']}/{stats['ties']}/{stats['losses']}")


def main():
    original = replay_foundations()
    replay_development()
    replay_research(original)


if __name__ == '__main__':
    main()
