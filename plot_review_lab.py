"""Rebuild the review lab charts from the local raw replies and weekly ledger."""
from math import log10
from plot_series import BEFORE, GRID, INK, MUTED, OCHRE, ROOT, TEAL, Figure, load, signed
from quant_tutorial.review_lab import ARCHIVE, accuracy, evaluation, audit_cards, target


def grading():
    answers = ARCHIVE/'answers.jsonl'
    check = ARCHIVE/'transfer/report.json'
    report = load(check)
    cards = evaluation() + audit_cards()
    direct = accuracy(cards, load(answers))
    fig = Figure('03   /   REVIEW', '同一句短指令，再考一次',
                 '每格代表答对一题。第三行把完整判据写入提示，用的是更新前的模型。', answers, check)
    for i, (title, n) in enumerate([('原有提案 · 含交换顺序', len(cards)), ('新提案 · 去掉一次重复', report['eval_cards'])]):
        y = 189 + 246*i
        fig.text(64, y, title, size=24, weight=700)
        for j, (arm, name, color) in enumerate([('before','更新前',BEFORE), ('after','12 步后',TEAL), ('explicit','写明规则',MUTED)]):
            count = report['summary'][arm]['correct'] if i else (report['explicit_correct'] if j==2 else direct[arm])
            cy = y + 50 + j*55
            fig.text(67, cy + 8, name, size=23, fill=color, weight=600)
            for ix in range(n):
                fig.rect(248 + 744*ix/n, cy - 14, 744/n-5, 28, color if ix < count else GRID)
            fig.text(1130, cy + 8, f'{count} / {n}', size=25, fill=color, anchor='end', weight=700)
    return fig.end('两组各含四个可用历史窗口。这里考的是是否按约定作答，不是涨跌方向预测。')


def curve():
    source = ARCHIVE/'steps.jsonl'
    rows = load(source)
    fig = Figure('03   /   TRAIN', '十二次更新，三轮练习',
                 '每批十二对公式。纵轴是动作和结束符的平均交叉熵，相邻刻度相差十倍。', source)
    def y(loss):
        return 202 - 83 * log10(loss)
    for i in range(6):
        level = 10**(-i)
        fig.line(193, y(level), 1120, y(level), GRID)
        fig.text(166, y(level)+7, f'{level:.{i}f}', size=19, fill=MUTED, anchor='end')
    for i in (4,8):
        fig.line(186 + 83*i, 179, 186 + 83*i, 625, MUTED, 2, '5 5')
    prev = None
    for i, row in enumerate(rows):
        cy = y(row['train/loss_mean'])
        x = 227 + 83*i
        if prev:
            fig.line(*prev, x, cy, TEAL, 4)
        fig.dot_mark(x, cy, TEAL, 7)
        fig.center(x, 652, str(row['step']), 20, INK)
        prev = x, cy
    return fig.end('虚线分隔不同轮次。训练损失变小，说明更贴近示范答案；是否会做新题要看配对评估。')


def payoff():
    files = [ARCHIVE/'lock.json', ARCHIVE/'scores.json', ARCHIVE/'transfer/lock.json', ARCHIVE/'transfer/report.json']
    fig = Figure('03   /   REPLAY', '换一条公式，跟一直保留原式相比',
                 '每根柱子是更新后选中版本减原式的当月净收益，单位为百分点。两组实验分开计算。', *files)
    axis = 794
    fig.line(axis, 169, axis, 646, MUTED, 2)
    for i, (title, decisions, scores) in enumerate([('原有提案', load(files[0]), load(files[1])),
                                                  ('新提案', load(files[2]), load(files[3])['scores'])]):
        fig.text(64, 213 + 261*i, title, size=22, weight=700)
        for j, (month, values) in enumerate(scores.items()):
            cy = 206 + 51*j + 261*i
            fig.text(197, cy+7, month, size=21, fill=MUTED)
            if 'unscorable' in values:
                fig.text(405, cy+7, '缺少开盘估值，不计分', size=20, fill=MUTED)
                continue
            pick = decisions['choices'][month]['after']
            delta = 100*(values[pick]['net_active']-values['original']['net_active'])
            px = axis + 31*delta
            color = TEAL if delta >= 0 else OCHRE
            if delta:
                fig.rect(min(axis,px),cy-13,abs(px-axis),26,color)
            fig.text(px+12 if delta>=0 else px-12,cy+7,signed(delta,3) if delta else '0  沿用原式',
                     size=21, fill=color, anchor='start' if delta>=0 else 'end', weight=600)
    return fig.end('新提案四次有三次胜过原式，但九月的落后抵消了其余三次改善。胜率和平均增量要一起看。')


if __name__ == '__main__':
    for draw in (grading, curve, payoff):
        print(draw().save(ROOT / 'figures' / f'review_{draw.__name__}.svg'))
