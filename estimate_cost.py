"""Estimate the three paid training commands and optional evaluations."""
import argparse
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SFT = ROOT / 'reproduce/alpha101_sft/examples'
RL = ROOT / 'reproduce/feedback_rl/results'
DEV = ROOT / 'examples/style-lab'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def usage():
    epoch = SFT / 'alpha-sft-27b-e1-run'
    dev = lines(epoch / 'dev_answers.jsonl')
    yield '第一篇 SFT + 16 次开发采样', (
        sum(r['metrics']['train/input_tokens'] for r in lines(epoch / 'steps.jsonl')),
        sum(r['input_tokens'] for r in dev), sum(len(r['tokens']) for r in dev))
    # Prefill counts every request. Training uses each joined, shifted sequence once.
    metrics = read(RL / 'train/report.json')['metrics']
    yield '第二篇 RL + 四条训练轨迹', (
        int(metrics['forward/token_count']), metrics['train/input_tokens'], metrics['train/output_tokens'])
    yield '第三篇 一份偏好模型 + 前后各 40 答', branch('drawdown', baseline=True)


def branch(name, baseline=False):
    cfg = read(DEV / f'{name}-config.json')
    answers = lines(DEV / f'{name}.jsonl')
    if baseline:
        answers.extend(lines(DEV / 'before.jsonl'))
    if len(answers) != cfg['calls'] or sum(r['input_tokens'] for r in answers) != cfg['prefill']:
        raise ValueError('incomplete preference responses')
    return cfg['train_tokens'], cfg['prefill'], sum(len(r['tokens']) for r in answers)


def extra():
    blind = [r for arm in ('base', 'lora') for r in lines(SFT / f'blind-27b-base-e1/{arm}.jsonl')]
    yield '可选 第一篇 144 题双模型盲测', (0, sum(len(r['prompt_ids']) for r in blind), sum(len(r['tokens']) for r in blind))
    paired = lines(RL / 'eval/trajectories.jsonl')
    yield '可选 第二篇 四种子配对评测', (0, sum(r['input_tokens'] for r in paired), sum(r['output_tokens'] for r in paired))
    yield '可选 第三篇 第二份偏好模型 + 40 答', branch('return')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, rate in [('train', '18.53'), ('prefill', '3.15'), ('sample', '25.29')]:
        parser.add_argument('--' + name, type=Decimal, default=rate, help='CNY per million tokens')
    args = parser.parse_args()
    rates = (args.train, args.prefill, args.sample)
    if any(not rate.is_finite() or rate < 0 for rate in rates):
        parser.error('prices must be finite and nonnegative')
    print('估算，非账单。列顺序：训练 / 采样输入 / 采样输出 / 元')
    totals = [0, 0, 0]
    for group, label in [(usage(), '总集篇主线'), (extra(), '主线加三组可选评测')]:
        for name, counts in group:
            costs = [rate * n / 1_000_000 for rate, n in zip(rates, counts)]
            totals = [a + b for a, b in zip(totals, counts)]
            print(name, *counts, f'{sum(costs):.4f}')
        amount = sum(rate * n for rate, n in zip(rates, totals)) / 1_000_000
        print(label, *totals, f'≈ {amount:.2f} 元')


if __name__ == '__main__':
    main()
