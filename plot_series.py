"""Rebuild the series illustrations from the public bundle: python3 plot_series.py.

Use the Part 1 SVG writer and its source fingerprints. All rates in the input
archives are fractions; axes labelled pp show differences in percentage points.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from statistics import mean

from reproduce.alpha101_sft.plot_results import (
    GRID, INK, MUTED, OCHRE, ROOT as SFT, SVG, TEAL,
)

ROOT = Path(__file__).resolve().parent
RL = ROOT / 'reproduce/feedback_rl'
BLIND = SFT / 'examples/blind-27b-base-e1/paired.jsonl'
GROUP = RL / 'results/train/group.json'
PAIRS = RL / 'results/eval/trajectories.jsonl'
CROSS = RL / 'results/cross-window/report.json'
DEV = ROOT / 'examples/revision-accept-27b-step1/paired.jsonl'
RESEARCH = ROOT / 'examples/self-edit-v1/report.json'
BEFORE = '#59718d'
PALE = '#e5f3f1'
COOL = '#edf1f6'
WARM = '#fff0db'


def load(path):
    data = path.read_text(encoding='utf-8')
    return [json.loads(line) for line in data.splitlines()] if path.suffix == '.jsonl' else json.loads(data)


def signed(value, digits=2):
    return f'{value:+.{digits}f}'.replace('-', '−')


class Figure(SVG):
    def __init__(self, tag, title, subtitle, *sources):
        super().__init__(title, subtitle, tuple(os.path.relpath(p, SFT) for p in sources))
        self.text(1136, 49, tag, size=20, weight=700, anchor='end', fill=TEAL)
        self.text(64, 132, subtitle, size=23, fill=MUTED)
        self.source = '   /   '.join(str(p.relative_to(ROOT)) if len(sources) == 1 else p.name for p in sources)

    def end(self, note):
        self.line(64, 675, 1136, 675)
        self.text(64, 719, note, size=22, weight=600)
        self.text(64, 765, '来源：' + self.source, size=16, fill=MUTED)
        return self

    def center(self, x, y, label, size=23, color=INK, weight=600):
        self.text(x, y, label, size=size, anchor='middle', fill=color, weight=weight)

    def dot_mark(self, x, y, color, radius=10):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"/>')

    def arrow(self, points, color=TEAL):
        # Orthogonal connectors; put the head on the final segment.
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            self.line(x1, y1, x2, y2, color, 3)
        dx, dy = x2 - x1, y2 - y1
        length = abs(dx) + abs(dy)
        ux, uy = dx / length, dy / length
        for side in (-7, 7):
            self.line(x2, y2, x2 - ux * 12 + uy * side, y2 - uy * 12 - ux * side, color, 3)

    def node(self, x, y, width, name, detail, color=TEAL, bg=PALE):
        self.rect(x, y, width, 108, bg)
        self.rect(x, y, 5, 108, color)
        self.center(x + width / 2, y + 43, name, 25, color, 700)
        self.center(x + width / 2, y + 81, detail, 20, INK, 400)


def families():
    names = {'rank_of_surprise': '历史均值倍数排名', 'lagged_dispersion_spread': '今日与历史波动排名差',
             'centered_rank_dispersion': '两项排名差的波动', 'smooth_scaled_growth': '增长率的移动平均',
             'change_of_smoothed_rank': '平滑排名的变化', 'ratio_of_dispersions': '两期波动率之比'}
    rows = load(BLIND)
    matrix = []
    for key, label in names.items():
        group = [r for r in rows if r['family'] == key]
        if len(group) != 24:
            raise ValueError(f'Expected 24 questions for {key}')
        counts = [sum(r[arm]['body'] == 'correct_values' for r in group) for arm in ('base', 'lora')]
        matrix.append((label, *counts))
    fig = Figure('01   /   SFT', '多答对的十道题，来自哪类公式？',
                 '每行 24 题。只允许去掉一层代码围栏，再执行公式、核对数值。', BLIND)
    for x, name in [(458, '基座'), (783, '第 18 步'), (1068, '净变化')]:
        fig.center(x, 197, name, 21, MUTED)
    for i, (label, before, after) in enumerate(matrix):
        y = 248 + 70 * i
        fig.text(64, y + 7, label, size=22)
        for x, n, color in [(337, before, BEFORE), (662, after, TEAL)]:
            for j in range(24):
                fig.rect(x + j * 9, y - 13, 7, 26, color if j < n else GRID)
            fig.text(x + 234, y + 8, str(n), size=23, fill=color, weight=700)
        gain = after - before
        fig.center(1068, y + 8, signed(gain, 0) if gain else '0', 25,
                   TEAL if gain > 0 else OCHRE if gain < 0 else MUTED)
    return fig.end('每格代表一道题的数量，不对应题号。总数改善，波动排名差这一族却退了五题。')


def paired(tag, title, subtitle, path, rows, ticks, note):
    fig = Figure(tag, title, subtitle, path)
    left, right = 266, 978
    fig.rect(66, 174, 18, 18, BEFORE)
    fig.text(98, 191, '更新前 · SFT', size=22, fill=BEFORE)
    fig.dot_mark(323, 183, TEAL)
    fig.text(346, 191, '更新后 · 一步 RL', size=22, fill=TEAL)
    fig.text(1134, 191, '配对差 / pp', size=21, fill=MUTED, anchor='end')

    def scale(x):
        if not ticks[0] <= x <= ticks[-1]:
            raise ValueError(f'Point outside frozen axis: {x}')
        return left + (right - left) * (x - ticks[0]) / (ticks[-1] - ticks[0])

    for tick in ticks:
        x = scale(tick)
        fig.line(x, 233, x, 596, MUTED if tick == 0 else GRID, 2 if tick == 0 else 1)
        fig.center(x, 636, str(tick), 21, MUTED, 400)
    for i, (name, v0, v1) in enumerate(rows):
        y = 233 + (i + .5) * 363 / len(rows)
        a, b = scale(100 * v0), scale(100 * v1)
        change = 100 * (v1 - v0)
        color = TEAL if change >= 0 else OCHRE
        fig.text(64, y + 8, name, size=23, weight=600)
        # Separate close points so a near tie never hides the old score.
        offset = 12 if abs(a - b) < 24 else 0
        fig.line(a, y - offset, b, y + offset, '#aabcc5', 5)
        fig.rect(a - 10, y - offset - 10, 20, 20, BEFORE, f'{v0*100:+.3f} pp')
        fig.dot_mark(b, y + offset, TEAL, 11)
        fig.text(1134, y + 9, signed(change), size=27, weight=700, fill=color, anchor='end')
    return fig.end(note)


def seed_pairs():
    records = load(PAIRS)
    scores = {(r['seed'], r['arm']): r['judge']['net_active'] for r in records}
    seeds = sorted({r['seed'] for r in records})
    rows = [(f'seed {s}', scores[s, 'initial'], scores[s, 'trained']) for s in seeds]
    return paired('02   /   RL', '一步更新后，四个种子有三个改善',
                  '2023 年 10–11 月持出净超额（百分点）。每行是同一个种子下的两次独立研究。',
                  PAIRS, rows, [-12, -9, -6, -3, 0, 3, 6],
                  f'四对平均改善 {signed(100 * mean(b-a for _, a, b in rows))} pp。101 和 102 提交了同一个改式，不能算两次独立发现。')


def cross_windows():
    scores = load(CROSS)
    names = ['2022.03–04', '2023.07–08', '2024.12–25.01']
    rows = [(n, scores[y]['initial']['mean_active'], scores[y]['trained']['mean_active'])
            for n, y in zip(names, sorted(scores), strict=True)]
    return paired('02   /   RL', '换三个时段，提升方向并不一致',
                  '持出净超额（百分点）。每个点先对同一时段的四个种子取平均，零线代表同池等权。',
                  CROSS, rows, [-15, -10, -5, 0, 5, 10],
                  '夏季四个种子的表现都回落了。这里有三个市场窗口，不是十二个独立样本。')


def advantages():
    g = load(GROUP)
    baseline = mean(g['rewards'])
    fig = Figure('02   /   RL', '都跑输基准，为什么还有三个正优势？',
                 '左边与同池基准比较；右边把每条奖励减去同组均值。两边都用小数，长度比例相同。', GROUP)
    for x, s in [(355, '裁判奖励'), (884, '组内优势')]:
        fig.center(x, 202, s, 24)
    for zero in (521, 913):
        fig.line(zero, 239, zero, 595, INK, 2)
        fig.center(zero, 634, '0', 21, MUTED)
    scale = 4500
    mark = 521 + baseline * scale
    for i, (seed, r, adv) in enumerate(zip(g['seeds'], g['rewards'], g['advantages'], strict=True)):
        y = 282 + 90 * i
        fig.text(64, y + 7, f'seed {seed}', size=22, weight=600)
        for zero, value, color in [(521, r, BEFORE), (913, adv, TEAL if adv >= 0 else OCHRE)]:
            x = zero + value * scale
            fig.rect(min(x, zero), y - 13, abs(x - zero), 26, color)
            fig.text(max(zero, x) + 12, y + 7, signed(value, 5), size=19, fill=color, weight=600)
    fig.line(mark, 236, mark, 589, OCHRE, 2, '6 6')
    fig.center(mark, 634, '均值 ' + signed(baseline, 5), 20, OCHRE)
    return fig.end('seed 19 跑输基准最少，组内优势最大。正优势只说明比同组平均好，不代表策略盈利。')


def decisions():
    data = load(DEV)
    names = {'accept_revision': '接受', 'retain_original': '保留', 'insufficient_evidence': '证据不足'}
    fig = Figure('03   /   SFT', '六道开发题，只有一题改了答案',
                 '裁判标签取决于持出期改式增量。与标签不符的回答用橙色标出，保留与证据不足都沿用原式。', DEV)
    for x, s in [(162, '题号'), (385, '增量 / pp'), (592, '裁判标签'), (818, '更新前'), (1040, '更新后')]:
        fig.center(x, 194, s, 21, MUTED)
    for i, row in enumerate(data):
        y = 242 + 64 * i
        fig.text(64, y + 8, row['id'], size=21)
        fig.center(385, y + 8, signed(100 * row['delta'], 3), 22)
        fig.center(592, y + 8, names[row['label']], 22)
        for x, arm in [(818, 'base'), (1040, 'trained')]:
            correct = row[arm] == row['label']
            fig.rect(x - 93, y - 24, 186, 48, PALE if correct else WARM)
            fig.center(x, y + 8, names[row[arm]], 22, TEAL if correct else OCHRE)
    totals = [sum(row[k] == row['label'] for row in data) for k in ('base', 'trained')]
    fig.line(64, 598, 1136, 598)
    fig.text(64, 643, '命中题数', size=22, weight=700)
    for x, n in zip((818, 1040), totals):
        fig.center(x, 644, f'{n} / {len(data)}', 27)
    return fig.end('r2023 的改式只领先 0.083 pp，达不到接受门槛。多接受一次，分类反而少对一题。')


def windows():
    data = load(RESEARCH)
    fig = Figure('03   /   EVAL', '三次换式，一次没换，还有一窗没出题',
                 '横轴为改式相对原式的持出增量（百分点）。右侧只记模型实际换式后获得的增量。', RESEARCH)
    fig.text(64, 200, '持出月', size=21, fill=MUTED)
    fig.center(934, 200, '动作', 21, MUTED)
    fig.center(1077, 200, '实际 / pp', 21, MUTED)
    for tick in (-3, 0, 3, 6):
        x = 430 + tick * 66
        fig.line(x, 224, x, 608, MUTED if not tick else GRID, 2 if not tick else 1)
        fig.center(x, 643, str(tick), 20, MUTED)
    for i, row in enumerate(data['rows']):
        y = 262 + 76 * i
        fig.text(64, y + 8, row['window'][2][:7], size=22, weight=600)
        if 'unscorable' in row:
            fig.rect(213, y - 24, 923, 48, COOL)
            fig.center(674, y + 7, '反馈期缺少有效开盘估值，未提案，不计入平均值', 21, MUTED)
            continue
        scores = row['scores']
        delta = 100 * (scores['revision']['net_active'] - scores['original']['net_active'])
        accepted = row['selected']['final'] == 'revision'
        color = TEAL if accepted else OCHRE
        x = 430 + delta * 66
        fig.rect(min(430, x), y - 15, abs(x - 430), 30, color)
        fig.text(max(x, 430) + 10, y + 7, signed(delta, 2), size=21, fill=color, weight=600)
        fig.center(934, y + 8, '接受' if accepted else '暂不换', 22, color)
        fig.center(1077, y + 8, signed(delta, 3) if accepted else '0.000', 23)
    return fig.end('橙条表示如果换式会损失多少。2026 年 4 月模型沿用原式，因此相对原式的实际增量为零。')


def weekly():
    row, = [r for r in load(RESEARCH)['rows'] if r['window'][0] == '2026-02-01']
    variant, = [a for a in row['attempts'] if a.get('expression') == row['revision']]
    diffs = [100 * (b['active'] - a['active']) for a, b in zip(
        row['feedback']['periods'], variant['feedback']['periods'], strict=True)]
    fig = Figure('03   /   EVAL', '整窗领先，六周里却只赢了两周',
                 '2026 年 2–3 月，按周计算改式减原式的净超额（百分点）。这里只用做决定时看得到的数据。', RESEARCH)
    for tick in (-4, 0, 4, 8):
        y = 460 - 29 * tick
        fig.line(122, y, 1136, y, INK if not tick else GRID, 2 if not tick else 1)
        fig.text(100, y + 8, str(tick), size=21, anchor='end', fill=MUTED)
    for i, d in enumerate(diffs):
        x = 204 + 170 * i
        y = 460 - d * 29
        color = TEAL if d > 0 else OCHRE
        fig.rect(x - 44, min(y, 460), 88, abs(d) * 29, color)
        fig.center(x, y - 14 if d > 0 else y + 32, signed(d), 23, color)
        fig.center(x, 646, f'第 {i+1} 周', 21, MUTED)
    return fig.end('整窗成绩要先分别复合两条策略的周收益再相减。不能直接把六根柱子的高度相加。')


def attribution():
    summary = load(RESEARCH)['summary']
    fig = Figure('03   /   CONTROL', '把相对原式的增量拆成三次比较',
                 '同一批改式，四个可评分窗口等权。柱顶是各策略相对同池等权的平均净超额（百分点）。', RESEARCH)
    bars = [('retain', '一直保留原式'), ('visible', '选可见期最高分'),
            ('initial', '更新前模型选择'), ('final', '更新后模型选择')]
    fig.line(64, 571, 1136, 571)
    prev = None
    for i, (key, label) in enumerate(bars):
        x = 171 + i * 285
        value = 100 * summary[key]['mean_active']
        y = 571 - value * 88
        if prev is not None:
            diff = value - prev
            baseline = 571 - prev * 88
            fig.line(x - 221, baseline, x - 64, baseline, MUTED, 2, '5 5')
            fig.center(x - 142, baseline - 14, signed(diff, 3) if diff else '差值 0', 21, TEAL if diff else MUTED)
        fig.rect(x - 64, y, 128, 571 - y, [BEFORE, '#78919e', TEAL, TEAL][i])
        fig.center(x, y - 17, signed(value, 3), 28)
        fig.center(x, 618, label, 22)
        prev = value
    return fig.end('最后两根柱子一样高。固定候选后，最后一步微调没有改变这四次选择。')


def overview():
    fig = Figure('00   /   PIPELINE', '一份 27B 权重，接力训练三次',
                 '上排是训练过程，下排是各阶段的验收。横向传递完整训练状态，向下导出推理权重。',
                 SFT / 'examples/alpha-sft-27b-e1-run/config.json', GROUP,
                 ROOT / 'examples/revision-accept-27b-step1/report.json')
    stages = [
        ('01   写公式', '监督微调  ·  18 步', '中文意图 → 公式 JSON', '144 道组合题', '比较公式数值与缺失位置'),
        ('02   改假设', '策略更新  ·  1 步', '同题四条轨迹 → 组内优势', '同题配对评测', '检查动作与提交后的成绩'),
        ('03   做取舍', '监督微调  ·  1 步', '原式与改式 → 三种动作', '固定候选 + 自主提案', '检查选择和相对原式增量'),
    ]
    for i, (name, training, target, task, score) in enumerate(stages):
        x = 64 + 383 * i
        fig.text(x, 218, name, size=27, weight=700)
        fig.node(x, 251, 306, training, target)
        if i < 2:
            fig.center(x + 344, 286, 'state', 18, TEAL)
            fig.arrow([(x + 306, 307), (x + 378, 307)])
        fig.arrow([(x + 153, 359), (x + 153, 497)], BEFORE)
        fig.text(x + 169, 435, 'sampler', size=20, fill=BEFORE)
        fig.node(x, 502, 306, task, score, BEFORE, COOL)
    return fig.end('继续训练用 state；让模型回答问题用 sampler。第二、三篇恢复权重时都重新初始化优化器。')


def sft_flow():
    fig = Figure('01   /   TRAIN', '监督从哪里开始？把输入与目标错开一位',
                 '提示和答案一起进入模型。损失由预测目标决定，只有答案 JSON 与结束符参与。',
                 SFT / 'examples/alpha-sft-27b-e1-run/config.json')
    fig.node(64, 193, 284, '语言规则 + 研究意图', '编码为 prompt', BEFORE, COOL)
    fig.node(458, 193, 284, '示范公式 + EOS', '编码为 target')
    fig.node(852, 193, 284, '拼接并错开一位', 'auto_shift = False')
    for x in (348, 742):
        fig.arrow([(x, 247), (x + 104, 247)])
    fig.arrow([(994, 301), (994, 356)])
    fig.text(64, 399, '输入位置', size=23, weight=600)
    fig.text(64, 463, '预测目标', size=23, weight=600)
    fig.text(64, 527, '损失权重', size=23, weight=600)
    labels = [('提示 1', '提示 2'), ('…', '…'), ('提示倒数第二位', '提示最后一位'),
              ('提示最后一位', '答案 1'), ('答案 1', '答案 2'), ('…', '…'), ('答案最后一位', 'EOS')]
    for i, (src, tgt) in enumerate(labels):
        x = 192 + 135 * i
        train = i >= 3
        fig.rect(x, 361, 132, 180, PALE if train else COOL)
        fig.center(x + 66, 397, src, 18, INK, 400)
        fig.center(x + 66, 461, tgt, 18, INK, 400)
        fig.center(x + 66, 526, '1' if train else '0', 26, TEAL if train else BEFORE)
    fig.line(595, 353, 595, 558, OCHRE, 3)
    fig.arrow([(595, 559), (595, 593)], OCHRE)
    fig.center(595, 627, '从 len(prompt) − 1 开始监督：这里预测第一个答案 token', 24, OCHRE)
    return fig.end('位置示意，不代表真实序列长度。16 条样本合成一批，反向传播后执行一次 Adam 更新。')


def rl_flow():
    fig = Figure('02   /   TRAIN', '可见期负责反馈，裁判期负责奖励',
                 '同一道题从初始策略独立采四条轨迹。先看其中一条如何交卷，再看四条如何一起更新。', GROUP)
    fig.node(64, 227, 298, '初始 27B 策略', '输出一条 JSON 动作')
    fig.node(451, 227, 298, '本地回测工具', '只看 2022 年 9 月', BEFORE, COOL)
    fig.arrow([(362, 281), (446, 281)])
    fig.center(405, 259, '评估', 18, TEAL)
    fig.arrow([(600, 227), (600, 181), (213, 181), (213, 222)], BEFORE)
    fig.center(406, 211, '候选 ID + 可见反馈', 19, BEFORE)
    fig.center(503, 378, '至多三次尝试，允许提前提交', 21, MUTED)
    fig.node(838, 227, 298, '独立裁判', '只评已提交的 ID', OCHRE, WARM)
    fig.arrow([(213, 335), (213, 422), (987, 422), (987, 340)], OCHRE)
    fig.center(600, 454, '提交后锁定公式，才打开 10–11 月', 20, OCHRE)
    fig.node(838, 514, 298, '汇集四个奖励', '每条轨迹一个分数', OCHRE, WARM)
    fig.arrow([(1136, 281), (1160, 281), (1160, 568), (1141, 568)], OCHRE)
    fig.node(451, 514, 298, '组内优势', '奖励 − 同组均值')
    fig.node(64, 514, 298, 'PyTRIO 更新一次', '只训练模型生成的动作')
    for x in (838, 451):
        fig.arrow([(x, 568), (x - 84, 568)])
    return fig.end('裁判分数不回传给提案中的模型。若四条奖励完全相同，则优势为零，本批跳过更新。')


def decision_flow():
    fig = Figure('03   /   TRAIN', '持出期用来标注，不放进模型提示',
                 '两条公式共享股票池、成本和时间边界。模型输入与标签分开构造，避免把答案写进提示。',
                 ROOT / 'corpora/revision-accept-v1/manifest.json')
    fig.text(64, 211, '模型可见', size=24, fill=BEFORE, weight=700)
    fig.node(64, 236, 289, 'F0 与 F1', '可见期回测', BEFORE, COOL)
    fig.node(437, 236, 312, '构造提示', '公式、周表现、换手与覆盖率', BEFORE, COOL)
    fig.arrow([(353, 290), (432, 290)], BEFORE)
    fig.text(64, 421, '只用于历史标注', size=24, fill=OCHRE, weight=700)
    fig.node(64, 446, 289, '锁定 F0 与 F1', '持出期分别评分', OCHRE, WARM)
    fig.node(437, 446, 312, '构造答案', '按 ±1 pp 门槛分为三类', OCHRE, WARM)
    fig.arrow([(353, 500), (432, 500)], OCHRE)
    fig.node(846, 341, 290, '一次监督更新', '只监督动作 JSON 与 EOS')
    fig.arrow([(749, 290), (990, 290), (990, 336)], BEFORE)
    fig.arrow([(749, 500), (990, 500), (990, 454)], OCHRE)
    fig.center(600, 619, '推理时只走上面一条路径：模型先决定是否换式，锁定之后再开持出期。', 23)
    return fig.end('“证据不足”和“保留原式”是两种训练标签，执行时都继续使用 F0。')


def main():
    figures = {
        SFT: {'family_scores': families, 'sft_flow': sft_flow},
        RL: {'training_flow': rl_flow, 'advantages': advantages,
             'seed_pairs': seed_pairs, 'cross_windows': cross_windows},
        ROOT: {'pipeline': overview, 'decision_flow': decision_flow,
               'dev_actions': decisions, 'window_gains': windows,
               'weekly_differences': weekly, 'attribution': attribution},
    }
    for folder, group in figures.items():
        for name, render in group.items():
            path = render().save(folder / 'figures' / f'{name}.svg')
            print(path.relative_to(ROOT))


if __name__ == '__main__':
    main()
