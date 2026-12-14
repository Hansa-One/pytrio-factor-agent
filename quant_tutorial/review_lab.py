"""Part 3: separate evidence grading from held-out investment outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'examples/review-lab'
PLAN = ROOT / 'examples/self-edit-v1/plan.json'
SYSTEM = ('你是因子研究员，只检查可见期的证据，不预测未来。按职业审慎标准审查改式：'
          '既看整窗净超额，还要看分周胜负，不能只看一次大涨。证据一致才明确接受或保留，'
          '差距小或证据冲突时暂缓。只输出一个词：接受、保留、暂缓。')
ACTIONS = ('接受', '保留', '暂缓')
ORIGINAL = 'rank(volume/delay(volume,1)-1)'
FORMULAS = [ORIGINAL, 'rank(amount/delay(amount,1)-1)', 'rank(delay(close,1)/close-1)',
            'rank(close/delay(close,5)-1)', 'rank(volume/ts_mean(volume,5)-1)',
            'rank(delay(close,1)/close-1)*rank(volume/delay(volume,1)-1)',
            'rank(ts_mean(volume/delay(volume,1)-1,5))', 'rank(amount/ts_mean(amount,10)-1)']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def card(name, original, revision, a, b):
    # Both reader and trainer see identical rounded data, not unrounded tie-breaks.
    def bp(x):
        return round(x * 10000)
    weeks = [bp(y['active'] - x['active']) for x, y in zip(a['periods'], b['periods'], strict=True)]
    return {'id': name, 'original': original, 'revision': revision,
            'delta_bp': bp(b['net_active'] - a['net_active']), 'weekly_bp': weeks}


def target(c):
    weeks = c['weekly_bp']
    for sign, action in [(1, '接受'), (-1, '保留')]:
        if sign * c['delta_bp'] > 100 and sum(sign*x > 0 for x in weeks)*2 > len(weeks):
            return action
    return '暂缓'


def messages(c):
    weeks = c['weekly_bp']
    text = (f"原式：{c['original']}\n改式：{c['revision']}\n改式减原式，单位基点。"
            f"整窗差：{c['delta_bp']:+d}；分周差：{weeks}；"
            f"改式胜{sum(x > 0 for x in weeks)}周，负{sum(x < 0 for x in weeks)}周，平{weeks.count(0)}周。")
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}]


def evaluation():
    rows = read(PLAN.parent / 'decisions.json')
    plan = read(PLAN)
    result = []
    for w, row in zip(plan['windows'], rows, strict=True):
        if 'unscorable' in row:
            continue
        for i, p in enumerate(row['attempts'], 1):
            if 'feedback' in p:
                result.append(card(f'{w[2][:7]}/{i}', row['original'], p['expression'], row['feedback'], p['feedback']))
    return result


def audit_cards():
    # Complete the six ordered comparisons of three formulas in each window.
    result = []
    for w, row in zip(read(PLAN)['windows'], read(PLAN.parent / 'decisions.json'), strict=True):
        if 'unscorable' in row:
            continue
        options = [(row['original'], row['feedback'])] + [(p['expression'], p['feedback']) for p in row['attempts']]
        for i, j in ((1, 0), (2, 0), (1, 2), (2, 1)):
            x, y = options[i], options[j]
            result.append(card(f"{w[2][:7]}/{i}-{j}", x[0], y[0], x[1], y[1]))
    return result


def accuracy(cards, answers):
    result = {}
    for arm in ('before', 'after'):
        rows = [r for r in answers if r['arm'] == arm]
        if [r['id'] for r in rows] != [c['id'] for c in cards]:
            raise ValueError('incomplete evaluation')
        result[arm] = sum(r['raw'].strip() == target(c) for r, c in zip(rows, cards))
    return result


def build_training():
    from .data import load_market
    from .factors import compile_factor
    from .self_edit import scorer, evidence
    groups = {a: [] for a in ACTIONS}
    directory = ROOT / 'reproduce/feedback_rl/work'
    for year, split in [(2022, 'train'), (2023, 'eval')]:
        market = load_market(directory / split / 'market.parquet')
        for start, end in [('09-01', '10-31'), ('10-01', '11-30')]:
            sc = scorer(market, f'{year}-{start}', f'{year}-{end}')
            results = [sc.score(compile_factor(expr, alpha=True)) for expr in FORMULAS]
            for i, a in enumerate(results):
                for j, b in enumerate(results):
                    if i == j or not a['valid'] or not b['valid']:
                        continue
                    c = card(f'{year}-{start}/{i}-{j}', FORMULAS[i], FORMULAS[j], evidence(a), evidence(b))
                    groups[target(c)].append(c)
    # Deterministic balanced sample, before any model call.
    for g in groups.values():
        g.sort(key=digest)
        if len(g) < 16:
            raise ValueError('insufficient examples')
    return [groups[k][i] for i in range(16) for k in ACTIONS]


def selected(cases, decisions):
    accepted = [c for c in cases if decisions[c['id']] == '接受']
    return max(accepted, key=lambda c: c['delta_bp'])['id'] if accepted else 'original'


def lock(cards, answers):
    arms = {}
    for arm in ('before', 'after'):
        armrows = [r for r in answers if r['arm'] == arm]
        if [r['id'] for r in armrows] != [c['id'] for c in cards]:
            raise ValueError('missing, duplicate or reordered decisions')
        arms[arm] = {r['id']: r['raw'].strip() for r in armrows}
    arms['rule'] = {c['id']: target(c) for c in cards}
    arms['visible'] = {c['id']: '接受' if c['delta_bp'] > 0 else '保留' for c in cards}
    arms['original'] = dict.fromkeys(arms['rule'], '保留')
    months = [w[2][:7] for w in read(PLAN)['windows']]
    choices = {}
    for month in months:
        pool = [c for c in cards if c['id'].startswith(month + '/')]
        if pool:
            choices[month] = {arm: selected(pool, d) for arm, d in arms.items()}
    return {'actions': arms, 'choices': choices}


def score_market(cards):
    from .self_edit import evidence, market_at, scorer
    from .factors import compile_factor
    market = market_at(ROOT / 'work/self-edit-v1/market.parquet')
    scores = {}
    for start, end, j0, j1 in read(PLAN)['windows']:
        month = j0[:7]
        pool = [c for c in cards if c['id'].startswith(month + '/')]
        visible = scorer(market, start, end)
        a = visible.score(compile_factor(ORIGINAL, alpha=True))
        if not pool:
            if a['valid']:
                raise ValueError('unexpected missing proposals')
            scores[month] = {'unscorable': a['errors']}
            continue
        judge = scorer(market, j0, j1)
        formulas = {'original': ORIGINAL}
        for c in pool:
            b = visible.score(compile_factor(c['revision'], alpha=True))
            if card(c['id'], ORIGINAL, c['revision'], evidence(a), evidence(b)) != c:
                raise ValueError('feedback does not match archived prompt')
            formulas[c['id']] = c['revision']
        scores[month] = {}
        for name, expr in formulas.items():
            result = judge.score(compile_factor(expr, alpha=True))
            if not result['valid']:
                raise ValueError(f'unscorable judge: {month}/{name}')
            scores[month][name] = {k: result[k] for k in ('strategy_net', 'benchmark_net', 'net_active')}
    return scores


def summarize(decisions, scores):
    summary = {}
    for arm, actions in decisions['actions'].items():
        returns, gains = [], []
        for month, choices in decisions['choices'].items():
            s = scores[month]
            returns.append(s[choices[arm]]['net_active'])
            gains.append(returns[-1] - s['original']['net_active'])
        summary[arm] = dict(correct=sum(v == decisions['actions']['rule'][k] for k, v in actions.items()),
                            invalid=sum(v not in ACTIONS for v in actions.values()),
                            mean_active=mean(returns), mean_gain=mean(gains),
                            wins=sum(d > 0 for d in gains), losses=sum(d < 0 for d in gains))
    return summary


def replay(folder, rebuild=False):
    cards = evaluation()
    config = read(folder / 'config.json')
    training = read(folder / 'train.json')
    if rebuild and training != build_training():
        raise ValueError('training corpus changed')
    complete = cards + audit_cards()
    if config['corpus'] != digest(training) or config['questions'] != digest([messages(c) for c in complete]):
        raise ValueError('prompt or corpus mismatch')
    answers = [json.loads(line) for line in (folder/'answers.jsonl').read_text().splitlines()]
    results = accuracy(complete, answers)
    print(f"同题复测：{results['before']}/{len(complete)} → {results['after']}/{len(complete)}（按规则判分）")
    ids = {c['id'] for c in cards}
    decisions = lock(cards, [r for r in answers if r['id'] in ids])
    if decisions != read(folder/'lock.json'):
        raise ValueError('archived choices mismatch')
    scores = read(folder/'scores.json')
    if rebuild and scores != score_market(cards):
        raise ValueError('market replay differs')
    summary = summarize(decisions, scores)
    if summary != read(folder/'summary.json'):
        raise ValueError('archived summary mismatch')
    for c in cards:
        a = decisions['actions']
        print(c['id'], f"{c['delta_bp']:+d} bp", c['weekly_bp'], ' | ', a['before'][c['id']], '→', a['after'][c['id']], ' 标准:', target(c))
    for month, values in scores.items():
        if 'unscorable' in values:
            print(month, values['unscorable'])
            continue
        pick = decisions['choices'][month]['after']
        print(month, pick, '原式 %+.3f%% → 选中 %+.3f%%，相对原式 %+.3f pp' % (
            100*values['original']['strategy_net'], 100*values[pick]['strategy_net'],
            100*(values[pick]['net_active']-values['original']['net_active'])))
    for arm, s in summary.items():
        print(arm, f"规则命中 {s['correct']}/{len(cards)}" if arm in ('before','after') else '',
              f"平均净超额 {100*s['mean_active']:+.3f} pp，较原式 {100*s['mean_gain']:+.3f} pp")


def transfer_replay():
    folder = ARCHIVE / 'transfer'
    data = read(folder / 'lock.json')
    report = read(folder / 'report.json')
    calls = [json.loads(s) for s in (folder / 'answers.jsonl').read_text().splitlines()]
    replies = {r['id']: r['raw'].strip() for r in calls}
    for c in data['cards']:
        if data['actions']['rule'][c['id']] != target(c):
            raise ValueError('wrong transfer label')
        for arm in ('before', 'after', 'explicit'):
            if replies[arm+'/'+c['id']] != data['actions'][arm][c['id']]:
                raise ValueError('transfer decision differs from first reply')
    for month, picks in data['choices'].items():
        pool = [r for r in data['cards'] if r['id'].startswith(month+'/')]
        if picks != {a: selected(pool, d) for a, d in data['actions'].items()}:
            raise ValueError('transfer selection mismatch')
    full = evaluation() + audit_cards()
    n = sum(replies['explicit/'+r['id']] == target(r) for r in full)
    valid = {m:p for m,p in data['choices'].items() if 'unscorable' not in report['scores'][m]}
    metrics = summarize(dict(actions=data['actions'], choices=valid), report['scores'])
    if report['summary'] != metrics or n != report['explicit_correct']:
        raise ValueError('transfer results mismatch')
    print(f'写明规则的更新前模型：{n}/{len(full)}')
    for month, choices in valid.items():
        scores = report['scores'][month]
        print(month, '原式、训练前、训练后净收益', *(f"{100*scores[choices[k]]['strategy_net']:+.3f}%"
              for k in ('original', 'before', 'after')))
    for arm in ('before', 'after', 'explicit'):
        print(f"新提案 {arm}：{metrics[arm]['correct']}/{len(data['cards'])}，相对原式 {100*metrics[arm]['mean_gain']:+.3f} pp")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ARCHIVE)
    p.add_argument('--rebuild', action='store_true')
    p.add_argument('--transfer', action='store_true', help='also replay the separate archived control')
    args = p.parse_args()
    replay(args.run, args.rebuild)
    if args.transfer:
        transfer_replay()
