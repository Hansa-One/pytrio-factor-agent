"""Reconstruct the first rebalance and a post-hoc single-factor control.

Run after `cd reproduce/feedback_rl && python prepare.py eval` with its default
cache. Only the candle drawing uses raw OHLC. The strategy always uses the
same adjusted panel as the archived experiment.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .data import load_market
from .factors import compile_factor
from .scoring import Scorer

ROOT = Path(__file__).resolve().parents[1]
RL = ROOT / 'reproduce/feedback_rl'
CASE = ROOT / 'examples/volume-case.json'
EVAL = RL / 'results/eval'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def candles(cache, manifest, dates, symbols):
    sources = {s['date']: s for s in manifest['sources'] if 'daily_unadjusted/' in s['path']}
    series = {s: [] for s in symbols}
    for date in dates:
        source = sources[date]
        path = cache / manifest['revision'] / source['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']:
            raise ValueError(f'raw file checksum mismatch: {date}')
        fields = ['open', 'high', 'low', 'close', 'volume']
        frame = pd.read_parquet(path, columns=['symbol', *fields]).set_index('symbol')
        for symbol in symbols:
            bar = frame.loc[symbol, fields].to_dict()
            if not (bar['high'] >= max(bar['open'], bar['close']) >= min(bar['open'], bar['close'])
                    >= bar['low'] > 0 and bar['volume'] > 0):
                raise ValueError(f'incomplete bar: {date} {symbol}')
            series[symbol].append({'date': date, **bar})
    return series


def build(cache):
    directory = RL / 'work/eval'
    config = read(EVAL / 'config.json')['task']
    manifest = read(directory / 'manifest.json')
    if manifest['generated']['sha256'] != config['market_sha256']:
        raise ValueError('Use the fixed 2023 evaluation panel from prepare.py eval')
    market = load_market(directory / 'market.parquet')
    index = market['open'].index
    judge = Scorer({k: v.loc[:'2023-11-30'] for k, v in market.items()}, '2023-10-01', '2023-11-30')
    runs = {r['seed']: r for r in map(json.loads, (EVAL / 'trajectories.jsonl').read_text().splitlines())
            if r['arm'] == 'trained'}
    scores, factors = {}, {}
    for name, seed in [('volume', 104), ('combined', 101), ('smoothed', 103)]:
        run = runs[seed]
        turn, = [t for t in run['turns'] if t['observation'].get('id') == run['submitted_id']]
        expr = json.loads(turn['raw_text'])['expression']
        factors[name] = expr
        scores[name] = judge.score(compile_factor(expr, alpha=True))
        if scores[name]['periods'] != run['judge']['periods']:
            raise ValueError(f'archived weekly returns changed: {name}')
    price, volume = factors['combined'].split('*')
    if volume != factors['volume']:
        raise ValueError('expected a multiplicative revision of the volume score')
    factors['price_only'] = price
    scores['price_only'] = judge.score(compile_factor(price, alpha=True))
    if not all(s['valid'] for s in scores.values()):
        raise ValueError('unscorable comparison')

    # Reuse the reference scorer's actual week boundaries and point-in-time pool.
    signal, entry, exit_ = judge._periods[0]
    pool = judge._pool(signal)
    history = {k: v.iloc[:signal+1].loc[:, pool] for k, v in market.items()}
    orders = {}
    for name in ('volume', 'combined', 'price_only'):
        values = compile_factor(factors[name], alpha=True).evaluate(history).iloc[-1]
        orders[name] = sorted(pool, key=lambda code: (-values[code], code))
    left, right = (orders[n][:judge.top_k] for n in ('volume', 'combined'))
    removed, = set(left) - set(right)
    added, = set(right) - set(left)
    detail = {}
    for symbol in [*left, added]:
        detail[symbol] = {
            'ranks': {k: order.index(symbol) + 1 for k, order in orders.items()},
            'change': {k: history[k][symbol].iloc[-1] / history[k][symbol].iloc[-2] - 1
                       for k in ('close', 'volume')},
            'open_to_open': market['open'][symbol].iloc[exit_] / market['open'][symbol].iloc[entry] - 1,
        }
    weekly = {n: [p['strategy_net'] for p in s['periods']] for n, s in scores.items()}
    weekly['equal'] = [p['benchmark_net'] for p in scores['volume']['periods']]
    date = index.strftime('%Y-%m-%d')
    return {'dataset': manifest['dataset'], 'revision': manifest['revision'],
            'market_sha256': config['market_sha256'], 'formulas': factors,
            'signal': date[signal], 'opens': [date[entry]] + [date[b] for _, _, b in judge._periods],
            'removed': removed, 'added': added, 'first_week': detail,
            'raw_bars': candles(cache, manifest, date[signal-9:exit_+1], (removed, added)),
            'weekly_net': weekly}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=RL / 'work/cache')
    parser.add_argument('--output', type=Path, help='write a new snapshot instead of verifying the public one')
    args = parser.parse_args()
    case = build(args.cache)
    if args.output:
        with args.output.open('x', encoding='utf-8') as out:
            json.dump(case, out, ensure_ascii=False, allow_nan=False, indent=2)
            out.write('\n')
    elif case != read(CASE):
        raise ValueError('recomputed selections, candles or weekly returns differ from archive')
    print(case['signal'], case['removed'], '->', case['added'], len(case['opens']) - 1, 'weeks')


if __name__ == '__main__':
    main()
