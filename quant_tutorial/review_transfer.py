"""Additional research check. Frozen proposer's first two attempts; never train."""
import argparse
import json
from pathlib import Path

from . import review_lab as lab
from .revision_decision_report import compact, fingerprint
from .self_edit import PLAN, evidence, proposal, remote, scorer
from .factors import compile_factor
from .data import load_market

PLAN_FILE = lab.ARCHIVE / 'transfer-plan.json'
MARKET = lab.ROOT / 'work/review-transfer/market.parquet'


def run(folder, checkpoint):
    plan = lab.read(PLAN_FILE)
    market = load_market(MARKET)
    live = checkpoint is not None
    sample = None
    if live:
        cp = lab.read(checkpoint)
        if cp['status'] != 'completed' or cp['updates'] != 12:
            raise ValueError('requires completed review_run checkpoint')
        refs = {k: cp[v] for k, v in [('initial_sampler','before'), ('final_sampler','after')]}
        cfg = dict(plan=lab.digest(plan), panel=lab.read(MARKET.parent/'manifest.json')['generated']['sha256'],
                   refs=lab.digest(refs))
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder/'config.json').exists():
            lab.save(folder/'config.json', cfg)
        if lab.read(folder/'config.json') != cfg:
            raise ValueError('changed configuration')
    config = lab.read(folder/'config.json')
    if config['plan'] != lab.digest(plan) or config['panel'] != lab.read(MARKET.parent/'manifest.json')['generated']['sha256']:
        raise ValueError('plan or market mismatch')
    log = folder/'answers.jsonl'
    records = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    count = 0

    def ask(name, arm, messages, params):
        nonlocal sample, count
        request = dict(id=name, arm=arm, messages=fingerprint(messages), params=params)
        if live and count == len(records):
            if sample is None:
                sample = remote(refs)
            reply = sample(arm, messages, params)
            record = {**request, **reply}
            with log.open('a', encoding='utf-8') as f:
                f.write(compact(record) + '\n')
            records.append(record)
        row = records[count]
        count += 1
        if any(row[k] != v for k, v in request.items()):
            raise ValueError('unexpected request')
        return row['raw']

    def decision(c, arm):
        messages = lab.messages(c)
        if arm == 'explicit':
            messages[0]['content'] += plan['rubric_suffix']
        return ask(arm + '/' + c['id'], 'final' if arm == 'after' else 'initial', messages,
                   dict(seed=17, temperature=0, max_tokens=12)).strip()

    original = compile_factor(lab.ORIGINAL, alpha=True)
    cards, errors, selected, decisions = [], {}, {}, {}
    for first, last, start, end in plan['windows']:
        month = start[:7]
        visible = scorer(market, first, last)
        a = visible.score(original)
        if not a['valid']:
            errors[month] = a['errors']
            continue
        state = dict(original=lab.ORIGINAL, feedback=evidence(a), attempts=[])
        seen = {original.key}
        pool = []
        for i in range(2):
            params = PLAN['proposal_sampling'].copy()
            params['seed'] += i
            name = f'{month}/{i+1}'
            raw = ask(name, 'initial', [{'role':'system', 'content':PLAN['propose']},
                                         {'role':'user', 'content':compact(state)}], params)
            result = proposal(raw, seen, visible)
            state['attempts'].append(result)
            if 'error' in result:
                errors[name] = result['error']
                continue
            pool.append(lab.card(name, lab.ORIGINAL, result['expression'], state['feedback'], result['feedback']))
        cards.extend(pool)
        selected[month] = {}
        for arm in ('before', 'after', 'explicit', 'rule', 'visible', 'original'):
            if arm == 'original':
                actions = {c['id']: '保留' for c in pool}
            elif arm == 'visible':
                actions = {c['id']: '接受' if c['delta_bp'] > 0 else '保留' for c in pool}
            else:
                actions = {c['id']: lab.target(c) if arm == 'rule' else decision(c, arm) for c in pool}
            decisions.setdefault(arm, {}).update(actions)
            selected[month][arm] = lab.selected(pool, actions)
    explicit = {c['id']: decision(c, 'explicit') for c in lab.evaluation()+lab.audit_cards()}
    if count != len(records):
        raise ValueError('unexpected extra responses')
    lock = dict(actions=decisions, choices=selected, errors=errors, cards=cards, explicit24=explicit)
    if live and not (folder/'lock.json').exists():
        lab.save(folder/'lock.json', lock)
    if lab.read(folder/'lock.json') != lock:
        raise ValueError('decision mismatch')
    scores = {}
    for _, _, start, end in plan['windows']:
        month = start[:7]
        if month not in selected:
            continue
        judge = scorer(market, start, end)
        formulas = {'original': lab.ORIGINAL, **{c['id']:c['revision'] for c in cards if c['id'].startswith(month)}}
        scores[month] = {}
        for key, expr in formulas.items():
            s = judge.score(compile_factor(expr, alpha=True))
            if not s['valid']:
                scores[month] = {'unscorable': s['errors']}
                break
            scores[month][key] = {k:s[k] for k in ('strategy_net','benchmark_net','net_active')}
    valid = {m:d for m,d in selected.items() if 'unscorable' not in scores[m]}
    summary = lab.summarize(dict(actions=decisions, choices=valid), scores) if valid else {}
    report = dict(scores=scores, summary=summary, explicit_correct=sum(explicit[c['id']]==lab.target(c) for c in lab.evaluation()+lab.audit_cards()),
                  eval_cards=len(cards), calls=count, input_tokens=sum(r['input_tokens'] for r in records),
                  output_tokens=sum(len(r['tokens']) for r in records))
    if live and not (folder/'report.json').exists():
        lab.save(folder/'report.json', report)
    if lab.read(folder/'report.json') != report:
        raise ValueError('score mismatch')
    print(report, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.execute and (not args.output or not args.checkpoint or args.output.resolve() == lab.ARCHIVE/'transfer'):
        p.error('sampling requires --checkpoint and a separate --output')
    run(args.output or lab.ARCHIVE/'transfer', args.checkpoint if args.execute else None)
