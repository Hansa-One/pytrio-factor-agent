"""Preview a new pair locally. Only --execute requests paid inference."""
import argparse
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .style_lab import messages, read


def number(text):
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError('请输入数字，不带百分号') from None
    if not value.is_finite() or abs(value) > 1e9 or value != round(value, 2):
        raise argparse.ArgumentTypeError('请输入有限数字，最多两位小数')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('a', 'b'):
        parser.add_argument('--'+key, nargs=3, type=number, required=True,
                            metavar=('净超额百分点', '最大回撤百分比', '累计换手'))
    parser.add_argument('--checkpoint', type=Path, default=Path('work/my-style/checkpoint.json'))
    parser.add_argument('--compare', action='store_true', help='also query the pre-training sampler')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    card = {}
    for key, (active, drawdown, turnover) in [('A', args.a), ('B', args.b)]:
        if not 0 <= drawdown <= 100 or turnover < 0:
            parser.error('回撤应在 0 到 100 之间，换手不能为负')
        card[key] = dict(active=int(active*100), drawdown=int(drawdown*100), turnover=float(turnover))
    if any(card['A'][k] == card['B'][k] for k in ('active', 'drawdown')):
        parser.error('与训练题一致，请用净超额和回撤都不打平的两份方案')
    query = messages(card)
    print(query[1]['content'])
    if not args.execute:
        print('仅预览，未调用模型。')
        return
    cp = read(args.checkpoint)
    arms = [('训练前', 'before'), ('个人版', 'after')] if args.compare else [('个人版', 'after')]
    if cp['status'] != 'completed' or not all(cp.get(k) for _, k in arms):
        parser.error('缺少已完成的模型存档。对比需要训练时启用 --baseline。')
    from .style_run import AutoTokenizer, MODEL, TOKENIZER_PATH, prompt_ids, trio
    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)
    prompt = trio.ModelInput.from_ints(prompt_ids(tok, query))
    params = trio.SamplingParams(seed=17, temperature=0, max_tokens=6, stop=[tok.eos_token_id])
    service = trio.ServiceClient()
    for name, key in arms:
        client = service.create_sampling_client(base_model=MODEL, model_path=cp[key])
        seq = client.sample(prompt, num_samples=1, sampling_params=params).result().sequences[0]
        tokens = list(seq.tokens)
        if tokens[-1:] == [tok.eos_token_id]:
            tokens.pop()
        answer = tok.decode(tokens, skip_special_tokens=False).strip()
        print(name, answer if answer in card else f'无效回答：{answer!r}')


if __name__ == '__main__':
    main()
