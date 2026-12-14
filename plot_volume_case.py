"""Draw the four article panels from the archived six-week case; no network."""
import argparse
from itertools import accumulate
from math import prod
from operator import mul

from plot_series import BEFORE, COOL, Figure, GRID, INK, MUTED, OCHRE, PALE, ROOT, TEAL, WARM, load, signed

SOURCE = ROOT / 'examples/volume-case.json'
UP, DOWN = '#bd453d', '#137c61'


def line_up(case):
    fig = Figure('01   /   2023.10.13', '两份五强名单，只有最后一个席位换了人',
                 '每周在 30 只股票里重新排名。连线追踪同一只股票，名次 1–5 入选，虚线下方落选。', SOURCE)
    for x, title in [(236, '只按放量排'), (600, '当日收盘后'), (964, '放量排名 × 回落排名')]:
        fig.center(x, 199, title, 23, MUTED)
    for sym, row in case['first_week'].items():
        color, fill = (OCHRE, WARM) if sym == case['removed'] else (
            (TEAL, PALE) if sym == case['added'] else (BEFORE, COOL))
        levels = []
        for x, key in [(64, 'volume'), (792, 'combined')]:
            rank = row['ranks'][key]
            y = 249 + (rank - 1) * 65 if rank <= 5 else 615
            levels.append(y)
            fig.rect(x, y - 25, 344, 50, fill)
            fig.center(x + 48, y + 9, f'{rank:02}', 25, color)
            fig.center(x + 203, y + 9, sym, 26, color, 700)
        fig.line(408, levels[0], 792, levels[1], color, 4 if color != BEFORE else 2)
    fig.line(64, 555, 1136, 555, MUTED, 2, '6 6')
    return fig.end('左边第 5 名掉到第 18 名；左边第 8 名挤进前五。图中只列至少入选一次的 6 只股票。')


def candles(case):
    fig = Figure('02   /   K-LINE', '第一周，被挑中的那只跌得更多',
                 '2023 年未复权日线，上涨红、下跌绿。浅色区从 10/16 开盘开始，到 10/23 开盘结算。', SOURCE)
    for side, key in enumerate(('removed', 'added')):
        sym = case[key]
        data = case['raw_bars'][sym]
        row = case['first_week'][sym]
        x = 64 + side * 556
        fig.text(x, 191, sym, size=26, weight=700)
        fig.text(x + 516, 191, ('原式入选' if not side else '改式入选') + '   ' + signed(row['open_to_open'] * 100) + '%',
                 anchor='end', size=24, weight=700, fill=OCHRE if not side else TEAL)
        fig.text(x, 231, '10/13   量 ' + signed(100 * row['change']['volume']) + '%     价 ' + signed(100 * row['change']['close']) + '%', size=21)
        lo, hi = min(d['low'] for d in data), max(d['high'] for d in data)
        vmax = max(d['volume'] for d in data)
        def price(v):
            return 499 - (v - lo) / (hi - lo) * 224
        def xpos(i):
            return x + 80 + 28 * i
        dates = [d['date'] for d in data]
        entry, exit_ = [dates.index(date) for date in case['opens'][:2]]
        fig.rect(xpos(entry), 256, xpos(exit_) - xpos(entry), 348, COOL)
        for v in [lo, (hi + lo) / 2, hi]:
            fig.line(x + 62, price(v), x + 516, price(v), GRID)
            fig.text(x + 54, price(v) + 6, f'{v:.2f}', size=17, anchor='end', fill=MUTED)
        for i, d in enumerate(data):
            cx = xpos(i)
            op, cl = price(d['open']), price(d['close'])
            color = UP if d['close'] > d['open'] else DOWN if d['close'] < d['open'] else MUTED
            fig.line(cx, price(d['high']), cx, price(d['low']), color, 2)
            fig.rect(cx - 8, min(op, cl), 16, max(abs(op - cl), 2), color,
                     f"{d['date']}  开 {d['open']}  高 {d['high']}  低 {d['low']}  收 {d['close']}")
            height = d['volume'] / vmax * 71
            fig.rect(cx - 8, 604 - height, 16, height, color, f"{d['date']}  成交量 {d['volume']:,.0f}")
            if i in (entry, exit_):
                fig.dot_mark(cx, op, INK, 5)
            if i in (0, dates.index(case['signal']), exit_):
                fig.center(cx, 641, d['date'][5:].replace('-', '/'), 19, MUTED)
        fig.center(x + 31, 581, '量', 19, MUTED)
    return fig.end('黑点是两次开盘。个股涨跌按后复权开盘价计算，未扣费。两图的价格、成交量分别缩放。')


def wealth(case):
    fig = Figure('03   /   NAV', '起点都是 100，六周后谁还剩多少？',
                 '每周开盘结算，按周净收益复合。连线只连接结算点，不代表周内路径。灰带标出最后两周。', SOURCE)
    def y(v):
        return 236 + (100 - v) * 22
    def x(i):
        return 148 + 121 * i
    fig.rect(x(4), 211, x(6) - x(4), 375, COOL)
    for tick in (85, 90, 95, 100):
        fig.line(128, y(tick), 900, y(tick), GRID if tick != 100 else MUTED)
        fig.text(110, y(tick) + 7, str(tick), anchor='end', size=21, fill=MUTED)
    for i, d in enumerate(case['opens']):
        fig.center(x(i), 628, d[5:].replace('-', '/'), 20, MUTED)
    for i, (name, color, label) in enumerate([('equal', MUTED, '30 只等权'), ('volume', BEFORE, '只看放量'), ('combined', TEAL, '放量 × 回落')]):
        series = list(accumulate((1 + r for r in case['weekly_net'][name]), mul, initial=100))
        fig.line(151 + 252*i, 180, 193 + 252*i, 180, color, 4, '7 4' if not i else '')
        fig.text(204 + 252*i, 187, label, size=21, fill=color, weight=700)
        for j, (a, b) in enumerate(zip(series, series[1:])):
            fig.line(x(j), y(a), x(j+1), y(b), color, 4, '7 4' if not i else '')
            fig.dot_mark(x(j+1), y(b), color, 6)
        fig.text(915, y(series[-1]) + 9, f'{series[-1]:.2f}', size=29, fill=color, weight=700)
        fig.text(1136, y(series[-1]) + 7, signed(series[-1]-100)+'%', size=21, fill=color, anchor='end')
    return fig.end('11/13 时改式还落后原式。六周结束，改式跑赢了基准，却没有回到 100。')


def controls(case):
    fig = Figure('04   /   CONTROL', '拿掉一半公式，看看剩下的一半能做什么',
                 '同一批股票、同一段行情、同一套成本。条形表示扣费净收益，右侧是减去同池等权后的差。', SOURCE)
    returns = {k: 100 * (prod(1 + r for r in values) - 1) for k, values in case['weekly_net'].items()}
    y0 = 250
    fig.center(520, 192, '净收益 / %', 21, MUTED)
    fig.center(1027, 192, '相对基准 / 百分点', 21, MUTED)
    fig.line(875, 207, 875, 640, INK, 2)
    for i, (k, title) in enumerate([('volume', '只看放量'), ('smoothed', '放量取五日均值'), ('price_only', '只看回落 *'), ('equal', '同池等权'), ('combined', '放量 × 回落')]):
        value = returns[k]
        px = 875 + 40 * value
        cy = y0 + i * 86
        color = {'combined': TEAL, 'equal': MUTED, 'price_only': OCHRE}.get(k, BEFORE)
        fig.text(64, cy + 8, title, size=22, weight=600)
        fig.rect(px, cy-16, 875-px, 32, color)
        fig.text(px-12, cy+8, signed(value, 3), size=22, fill=color, anchor='end')
        fig.center(1027, cy + 9, signed(value - returns['equal'], 3) if k != 'equal' else '基准', 24, color)
    return fig.end('* 只看回落是看过结果后补做的对照，不是模型提交的新答案，也不算一次新盲测。')


if __name__ == '__main__':
    data = load(SOURCE)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weeks', type=int, choices=range(1, len(data['opens'])),
                        help='Compare marked returns at a weekly checkpoint without rewriting figures')
    stop = parser.parse_args().weeks
    if stop is None:
        for render in (line_up, candles, wealth, controls):
            print(render(data).save(ROOT / 'figures' / f'volume_{render.__name__}.svg'))
    else:
        balances = {k: 100 * prod(1 + v for v in series[:stop]) for k, series in data['weekly_net'].items()}
        print(data['opens'][0], '->', data['opens'][stop])
        for key in ('volume', 'combined', 'equal'):
            print(f'{key}: {balances[key]:.2f}')
        print(f"combined - volume: {balances['combined'] - balances['volume']:+.3f} pp")
