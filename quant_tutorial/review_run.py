"""Train the evidence policy on historical cards; offline plan by default."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytrio as trio
from transformers import AutoTokenizer

from . import review_lab as lab
from .revision_train import MODEL, TOKENIZER_PATH, CHECKPOINT_PATH, prompt_ids

sys.path.insert(0, str(lab.ROOT / 'reproduce/feedback_rl'))
from train import append, online_logger, safe_metrics


def datum(tok, c):
    prefix = prompt_ids(tok, lab.messages(c))
    answer = tok.encode(lab.target(c), add_special_tokens=False) + [tok.eos_token_id]
    ids = prefix + answer[:-1]
    targets = np.zeros(len(ids), dtype=np.int32)
    mask = np.zeros(len(ids), dtype=np.float32)
    targets[-len(answer):] = answer
    mask[-len(answer):] = 1
    return trio.Datum(model_input=trio.ModelInput.from_ints(ids),
                      loss_fn_inputs={'target_tokens': targets, 'weights': mask}), len(ids), len(answer)


def prepare(tok, checkpoint):
    state = lab.read(checkpoint)
    if state['status'] != 'completed' or state['confirmed_optimizer_updates'] != 1 or state['optimizer_result_uncertain']:
        raise ValueError('expected a completed Part 2 run')
    corpus = lab.build_training()
    cards = lab.evaluation() + lab.audit_cards()
    queries = [lab.messages(c) for c in cards]
    prompts = [prompt_ids(tok, q) for q in queries]
    train = [datum(tok, c) for c in corpus]
    batches = []
    rng = random.Random(17)
    for epoch in range(3):
        indices = list(range(len(corpus)))
        rng.shuffle(indices)
        batches.extend([indices[i:i+12] for i in range(0, len(indices), 12)])
    total = 3 * sum(n for _, n, _ in train)
    prefill = 2 * sum(map(len, prompts))
    ceiling = (total*18.53 + prefill*3.15 + 2*len(cards)*12*25.29) / 1e6
    if len(batches) != 12 or len(cards) != 24 or ceiling > 10:
        raise ValueError('plan exceeds approved scope')
    config = dict(model=MODEL, source_state_reference_sha256=lab.digest(state['final_state']),
                  corpus=lab.digest(corpus), questions=lab.digest(queries), system=lab.SYSTEM,
                  train_cards=len(train), epochs=3, batch=12, steps=len(batches), lr=5e-5,
                  input_tokens=total, supervised_tokens=3*sum(n for _, _, n in train),
                  sampling_input=prefill, calls=2*len(cards), seed=17, temperature=0, max_tokens=12,
                  max_estimated_cny=ceiling, primary='strict action accuracy over 24 ordered pairs, including reversals',
                  secondary='eight original challenges; take the highest visible accepted proposal or retain F0',
                  policy='strictly over 100 bp and strict majority of weekly differences in same direction, else defer',
                  scope='previously inspected development windows; no claims of out-of-sample generalization')
    return config, corpus, cards, prompts, [[train[i][0] for i in batch] for batch in batches], state['final_state']


def evaluate(out, service, cp, config, tok, cards, prompts):
    path = out / 'answers.jsonl'
    answers = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    for arm in ('before', 'after'):
        sampler = service.create_sampling_client(base_model=MODEL, model_path=cp[arm])
        for i, (c, ids) in enumerate(zip(cards, prompts, strict=True)):
            offset = i + (0 if arm == 'before' else len(cards))
            identity = dict(arm=arm, id=c['id'], prompt_sha256=lab.digest(ids))
            if offset < len(answers):
                if any(answers[offset][k] != v for k, v in identity.items()):
                    raise ValueError('archived request differs')
                continue
            params = trio.SamplingParams(seed=config['seed'], temperature=config['temperature'],
                                         max_tokens=config['max_tokens'], stop=[tok.eos_token_id])
            result = sampler.sample(trio.ModelInput.from_ints(ids), num_samples=1, sampling_params=params).result()
            seq = result.sequences[0]
            tokens = list(seq.tokens)
            raw = tok.decode(tokens[:-1] if tokens[-1:] == [tok.eos_token_id] else tokens, skip_special_tokens=False)
            row = dict(**identity, input_tokens=len(ids), raw=raw, tokens=tokens, logprobs=list(seq.logprobs))
            append(path, row)
            answers.append(row)
            print(arm, c['id'], repr(raw), flush=True)
    accuracy = lab.accuracy(cards, answers)
    primary = lab.evaluation()
    ids = {c['id'] for c in primary}
    decisions = lab.lock(primary, [r for r in answers if r['id'] in ids])
    lab.save(out/'lock.json', decisions)
    scores = lab.score_market(primary)
    lab.save(out/'scores.json', scores)
    summary = lab.summarize(decisions, scores)
    lab.save(out/'summary.json', summary)
    lab.replay(out)
    return {**{f'{arm}/correct24': n for arm,n in accuracy.items()},
            **{f'{arm}/{k}': v for arm, stats in summary.items() for k,v in stats.items()},
            'eval/output_tokens': sum(len(r['tokens']) for r in answers)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=CHECKPOINT_PATH)
    p.add_argument('--output', type=Path, default=lab.ROOT / 'work/my-review')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--resume-eval', action='store_true')
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)
    cfg, train, cards, prompts, batches, state = prepare(tok, args.checkpoint)
    print(json.dumps(cfg, ensure_ascii=False), flush=True)
    if not (args.execute or args.resume_eval):
        return
    out = args.output.resolve()
    record = out/'checkpoint.json'
    if args.resume_eval:
        cp = lab.read(record)
        if lab.read(out/'config.json') != cfg or cp['status'] != 'evaluating':
            raise ValueError('resume only a matching interrupted evaluation, never an optimizer call')
    else:
        out.mkdir(parents=True, exist_ok=False)
        lab.save(out/'config.json', cfg)
        lab.save(out/'train.json', train)
        cp = {'status': 'starting', 'updates': 0}
        lab.save(record, cp)
    service = trio.ServiceClient()
    logdir = out if args.execute else out/'evaluation'
    logdir.mkdir(exist_ok=True)
    sw = online_logger(logdir, cfg)
    try:
        if args.execute:
            trainer = service.create_training_client_from_state(state)
            name = 'review-' + sw.id
            cp['before'] = trainer.save_weights_for_sampler(name=name+'-before').result().path
            for step,batch in enumerate(batches, 1):
                fw = trainer.forward_backward(batch, loss_fn='cross_entropy', auto_shift=False).result()
                cp['status'] = 'optimizer_pending'
                lab.save(record, cp)
                op = trainer.optim_step(trio.AdamParams(learning_rate=cfg['lr'], grad_clip_norm=1.0)).result()
                cp.update(status='updated', updates=step)
                lab.save(record, cp)
                metrics = {**safe_metrics(fw, 'train'), **safe_metrics(op, 'optimizer'), 'step': step}
                append(out/'steps.jsonl', metrics)
                sw.log(metrics, step=step)
                print(metrics, flush=True)
            cp['state'] = trainer.save_state(name=name+'-state').result().path
            cp['after'] = trainer.save_weights_for_sampler(name=name+'-after').result().path
            cp['status'] = 'evaluating'
            lab.save(record, cp)
        metrics = evaluate(out, service, cp, cfg, tok, cards, prompts)
        sw.log(metrics, step=cfg['steps']+1)
        cp['status'] = 'completed'
        lab.save(record, cp)
    except BaseException as exc:
        sw.finish(state='crashed', error=type(exc).__name__)
        raise
    sw.finish()


if __name__ == '__main__':
    main()
