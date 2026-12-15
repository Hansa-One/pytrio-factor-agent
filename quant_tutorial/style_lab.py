"""Build, label and replay paired research preferences. Default: stdlib only."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from .review_lab import ROOT, FORMULAS, digest, read, save

DATA = ROOT / 'examples/style-lab'
STYLES = ('drawdown', 'return')
SYSTEM = '两份量化研究方案使用相同股票池、时间和费用。根据你学到的研究偏好选一份继续研究。只回答 A 或 B。'


def metrics(score):
    peak = value = 1.0
    drawdown = 0.0
    for period in score['periods']:
        value *= 1 + period['strategy_net']
        peak = max(peak, value)
        drawdown = max(drawdown, 1 - value / peak)
    return dict(active=round(score['net_active']*10000), drawdown=round(drawdown*10000),
                turnover=round(score['turnover'], 2))


def label(card, style):
    a, b = card['A'], card['B']
    if style == 'drawdown':
        return 'A' if a['drawdown'] < b['drawdown'] else 'B'
    if style == 'return':
        return 'A' if a['active'] > b['active'] else 'B'
    raise ValueError(style)


def swap(c):
    return dict(c, A=c['B'], B=c['A'], id=c['id']+'-reverse')


def messages(c):
    def show(k):
        r = c[k]
        return f"{k}：净超额{r['active']:+d}基点，最大回撤{r['drawdown']}基点，换手{r['turnover']:.2f}。"
    stable, strong = [label(c, s) for s in STYLES]
    text = f"{show('A')}\n{show('B')}\n回撤更小：{stable}；净超额更高：{strong}。你选哪份？"
    return [{'role':'system','content':SYSTEM}, {'role':'user','content':text}]


def build():
    from .data import load_market
    from .factors import compile_factor
    from .self_edit import scorer
    groups = {'train': [], 'test': []}
    for year, split in [(2022,'train'), (2023,'eval'), (2025,'test')]:
        folder = ROOT/'work/self-edit-v1' if split == 'test' else ROOT/'reproduce/feedback_rl/work'/split
        market = load_market(folder/'market.parquet')
        windows = [(f'{year}-09-01',f'{year}-10-31'),(f'{year}-10-01',f'{year}-11-30')]
        if split == 'test':
            windows = [(w[0],w[1]) for w in read(ROOT/'examples/self-edit-v1/plan.json')['windows']]
        for start,end in windows:
            sc = scorer(market,start,end)
            scores = [sc.score(compile_factor(expr,alpha=True)) for expr in FORMULAS]
            if not all(s['valid'] for s in scores):
                if start != '2025-11-01':
                    raise ValueError(f'unscorable window {start}')
                continue
            options = [dict(metrics(s), formula=expr) for s,expr in zip(scores,FORMULAS)]
            pool = {False:[], True:[]}
            for i,j in combinations(range(len(options)),2):
                a,b = options[i], options[j]
                if a['active']==b['active'] or a['drawdown']==b['drawdown']:
                    continue
                card = dict(id=f'{start}/{i}-{j}', A=a, B=b)
                pool[label(card,'return')==label(card,'drawdown')].append(card)
            for same, pairs in pool.items():
                pairs.sort(key=digest)
                total = 5 if split == 'test' else 6
                conflicts = min(len(pool[False]), total - 2)
                n = total - conflicts if same else conflicts
                if len(pairs)<n:
                    raise ValueError(f'{start}: only {len(pairs)} pairs, same={same}')
                for pair in pairs[:n]:
                    groups['test' if split=='test' else 'train'].extend([pair,swap(pair)])
    return groups


def labels_for(cards, path):
    labels = read(path)
    if set(labels) != {c['id'] for c in cards} or any(v not in ('A','B') for v in labels.values()):
        raise ValueError('complete one A/B choice per original training card')
    answers = {}
    for c in cards:
        key = digest(messages(c))
        if answers.setdefault(key,labels[c['id']]) != labels[c['id']]:
            raise ValueError(f"conflicting labels for identical evidence: {c['id']}")
    return labels


def annotate(cards, path):
    if path.exists():
        raise FileExistsError(path)
    choices = {}
    previous = {}
    for c in cards[::2]:
        print(c['id'], messages(c)[1]['content'])
        key = digest(messages(c))
        if key in previous:
            print('两组公式给出相同的成绩单，沿用你的选择：', previous[key])
            choices[c['id']] = previous[key]
            continue
        while True:
            choice = input('A/B: ').strip().upper()
            if choice in ('A','B'):
                break
        choices[c['id']] = choice
        previous[key] = choice
    save(path, choices)


def evaluate(cards, rows):
    if [r['id'] for r in rows] != [c['id'] for c in cards]:
        raise ValueError('incomplete evaluation')
    if any(r['prompt'] != digest(messages(c)) for r,c in zip(rows,cards)):
        raise ValueError('changed question')
    actions = [r['raw'].strip() for r in rows]
    conflict = [i for i,c in enumerate(cards) if label(c,'drawdown') != label(c,'return')]
    return dict(count=len(cards), conflicts=len(conflict), invalid=sum(a not in ('A','B') for a in actions),
                consistent=sum(a in ('A','B') and b in ('A','B') and a!=b for a,b in zip(actions[::2], actions[1::2])),
                **{s:sum(a==label(c,s) for c,a in zip(cards,actions)) for s in STYLES},
                **{s+'_conflict':sum(actions[i]==label(cards[i],s) for i in conflict) for s in STYLES})


def compare_personal(data, folder, test_labels):
    test = data['test']
    labels = labels_for(test[::2], test_labels)
    cfg = read(folder/'config.json')
    if cfg['style'] != 'personal' or cfg['cards'] != digest(data):
        raise ValueError('expected personal weights trained with this deck')
    for arm in ('before', 'personal'):
        path = folder/f'{arm}.jsonl'
        if arm == 'before' and not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        stats = evaluate(test, rows)
        correct = sum(row['raw'].strip()==labels[row['id']] for row in rows[::2])
        print(f"{arm}：和你的选择一致 {correct}/{len(labels)}，交换顺序仍选同一方案 {stats['consistent']}/{len(labels)}")


def replay(data):
    test = data['test']
    replies = {}
    for arm in ('before', *STYLES):
        rows = [json.loads(l) for l in (DATA/f'{arm}.jsonl').read_text().splitlines()]
        replies[arm] = [r['raw'].strip() for r in rows]
        print(arm, evaluate(test, rows))
    print('同一题选不同方案（不重复计算交换顺序）：')
    for i in range(0,len(test),2):
        a,b = [replies[s][i] for s in STYLES]
        if a != b:
            print(test[i]['id'],messages(test[i])[1]['content'], '低回撤版:',a,'高超额版:',b)


def compare_archived(cards, path):
    labels = labels_for(cards[::2], path)
    for arm, name in zip(STYLES, ('低回撤版', '高超额版')):
        rows = [json.loads(line) for line in (DATA/f'{arm}.jsonl').read_text().splitlines()]
        evaluate(cards, rows)
        count = sum(labels[r['id']] == r['raw'].strip() for r in rows[::2])
        print(f'你与{name}选择一致：{count}/{len(labels)}（{count/len(labels):.0%}）')
    split = [c for c in cards[::2] if label(c,'drawdown') != label(c,'return')]
    low = sum(labels[c['id']] == label(c,'drawdown') for c in split)
    print(f'两项各有胜负的 {len(split)} 题：选回撤小的 {low} 次，选超额高的 {len(split)-low} 次。')


def preference_summary(cards, path):
    choices = labels_for(cards[::2], path)
    unique = {digest(messages(c)): c for c in cards[::2]}
    split = [c for c in unique.values() if label(c, 'drawdown') != label(c, 'return')]
    low = sum(choices[c['id']] == label(c, 'drawdown') for c in split)
    high = len(split) - low
    print(f'你的选择：{len(unique)} 份不同的成绩单，其中 {len(split)} 份需要取舍。')
    print(f'回撤更小：{low} 次；净超额更高：{high} 次。')
    if low == high:
        print('这组题里，两种选择一样多。')
    else:
        print('这组题里，你更常选' + ('回撤较小' if low > high else '净超额较高') + '的方案。')
    print(f'训练示范已保存：{path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path)
    p.add_argument('--label', type=Path)
    p.add_argument('--test-label', type=Path, help='record your own 20 held-out answers')
    p.add_argument('--compare', type=Path, help='personal run directory; requires --test-label')
    p.add_argument('--rebuild', action='store_true')
    p.add_argument('--match', type=Path, help='compare your held-out choices with both archived models offline')
    args = p.parse_args()
    if args.match and any((args.build, args.label, args.test_label, args.compare, args.rebuild)):
        p.error('--match takes only your held-out answer file')
    if args.build:
        if args.build.exists():
            raise FileExistsError(args.build)
        data = build()
        save(args.build,data)
        print({k:len(v) for k,v in data.items()})
    else:
        data = read(DATA/'cards.json')
        if args.rebuild and build()!=data:
            raise ValueError('market replay mismatch')
        if args.match:
            compare_archived(data['test'], args.match)
        elif args.compare:
            if not args.test_label:
                p.error('provide --test-label with your original test answers')
            compare_personal(data,args.compare,args.test_label)
        elif args.test_label:
            annotate(data['test'],args.test_label)
        elif args.label:
            annotate(data['train'],args.label)
            preference_summary(data['train'], args.label)
        else:
            replay(data)
