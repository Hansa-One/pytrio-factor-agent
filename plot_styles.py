"""Draw preference comparisons from the archived responses, offline."""
from plot_series import BEFORE, TEAL, MUTED, GRID, Figure, load
from quant_tutorial.style_lab import DATA, ROOT, evaluate


def main():
    sources = [DATA / f'{s}.jsonl' for s in ('before', 'drawdown', 'return')]
    test = load(DATA/'cards.json')['test']
    fig = Figure('03   /   PERSONAL', '同一张成绩单，两个模型怎么选？',
                 '只看两项指标各有胜负的 12 对方案。每对交换左右位置再问一次，共 24 次。', *sources)
    for x, name, color in [(392,'选择较小回撤',TEAL), (875,'选择较高净超额',BEFORE)]:
        fig.center(x,225,name,25,color)
    for i, (title,path) in enumerate(zip(('训练前','低回撤版','高超额版'),sources)):
        stats = evaluate(test,load(path))
        if stats['invalid'] or stats['conflicts'] != 24:
            raise ValueError('Expected 24 valid conflict decisions')
        y = 310 + i*128
        fig.text(65,y+8,title,size=25,weight=700)
        for j in range(24):
            color = TEAL if j < stats['drawdown_conflict'] else BEFORE
            fig.rect(225 + 37*j,y-23,33,46,color)
        fig.text(225,y+58,str(stats['drawdown_conflict'])+' 次',size=23,fill=TEAL)
        fig.text(1110,y+58,str(stats['return_conflict'])+' 次',size=23,fill=BEFORE,anchor='end')
    fig.line(225,390,1110,390,GRID)
    fig.line(225,518,1110,518,GRID)
    fig.end('每格是一次选择，按类型汇总。这里比较的是选股研究偏好，不是未来的盈利次数。')
    fig.save(ROOT/'figures/preferences.svg')


if __name__ == '__main__':
    main()
