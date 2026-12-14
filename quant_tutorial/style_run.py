"""One independent LoRA branch per invocation. No service calls without --execute."""
import argparse
from pathlib import Path
import random

import numpy as np
import pytrio as trio
from transformers import AutoTokenizer

from . import style_lab as lab
from .review_run import append, online_logger, safe_metrics, MODEL, TOKENIZER_PATH, CHECKPOINT_PATH, prompt_ids


def prepare(tok, data, args):
    train = data['train']
    user = lab.labels_for(train[::2],args.labels) if args.labels else None
    examples = []
    tokens = 0
    for i,c in enumerate(train):
        if user:
            pick = user[train[i-i%2]['id']]
            if i%2:
                pick = 'A' if pick=='B' else 'B'
        else:
            pick = lab.label(c,args.style)
        prefix = prompt_ids(tok,lab.messages(c))
        target = tok.encode(pick,add_special_tokens=False)+[tok.eos_token_id]
        ids = prefix+target[:-1]
        weights = np.zeros(len(ids),dtype=np.float32)
        answers = np.zeros(len(ids),dtype=np.int32)
        weights[-len(target):] = 1
        answers[-len(target):] = target
        examples.append(trio.Datum(model_input=trio.ModelInput.from_ints(ids),loss_fn_inputs={'target_tokens':answers,'weights':weights}))
        tokens += len(ids)
    rng = random.Random(17)
    batches = []
    for _ in range(3):
        order = list(examples)
        rng.shuffle(order)
        batches.extend(order[i:i+12] for i in range(0,len(order),12))
    inputs = [prompt_ids(tok,lab.messages(c)) for c in data['test']]
    times = 2 if args.baseline else 1
    prefill = sum(map(len,inputs))*times
    cost = (tokens*3*18.53+prefill*3.15+times*len(inputs)*6*25.29)/1e6
    if len(batches)!=12 or len(inputs)!=40 or cost>5:
        raise ValueError('outside planned run')
    state = lab.read(args.checkpoint)
    if state['status']!='completed' or state['confirmed_optimizer_updates']!=1 or state['optimizer_result_uncertain']:
        raise ValueError('expected a completed Part 2 checkpoint')
    cfg = dict(model=MODEL, source=lab.digest(state['final_state']), cards=lab.digest(data),
               style='personal' if user else args.style, labels=lab.digest(user) if user else None,
               system=lab.SYSTEM, steps=12, lr=5e-5, seed=17, batch=12, epochs=3,
               train_tokens=tokens*3, prefill=prefill, calls=times*len(inputs), estimated_cny=cost)
    return cfg,batches,inputs,state['final_state']


def test(service, ref, out, name, inputs, cards, tok):
    client=service.create_sampling_client(base_model=MODEL,model_path=ref)
    rows=[]
    for c,ids in zip(cards,inputs,strict=True):
        params=trio.SamplingParams(seed=17,temperature=0,max_tokens=6,stop=[tok.eos_token_id])
        seq=client.sample(trio.ModelInput.from_ints(ids),num_samples=1,sampling_params=params).result().sequences[0]
        tokens=list(seq.tokens)
        raw=tok.decode(tokens[:-1] if tokens[-1:]==[tok.eos_token_id] else tokens,skip_special_tokens=False)
        row=dict(id=c['id'],prompt=lab.digest(lab.messages(c)),tokens=tokens,raw=raw,input_tokens=len(ids))
        append(out/f'{name}.jsonl',row)
        rows.append(row)
    return lab.evaluate(cards,rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--style', choices=lab.STYLES)
    choice.add_argument('--labels',type=Path)
    p.add_argument('--checkpoint',type=Path,default=CHECKPOINT_PATH)
    p.add_argument('--baseline',action='store_true')
    p.add_argument('--output',type=Path)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    data=lab.read(lab.DATA/'cards.json')
    tok=AutoTokenizer.from_pretrained(TOKENIZER_PATH,local_files_only=True)
    cfg,batches,inputs,state=prepare(tok,data,args)
    print(cfg,flush=True)
    if not args.execute:
        return
    if not args.output:
        p.error('--execute requires a new --output')
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    lab.save(out/'config.json',cfg)
    sw=online_logger(out,cfg)
    cp=dict(status='starting',updates=0)
    record=out/'checkpoint.json'
    try:
        service=trio.ServiceClient()
        trainer=service.create_training_client_from_state(state)
        name='style-'+sw.id
        if args.baseline:
            cp['before']=trainer.save_weights_for_sampler(name=name+'-before').result().path
        for step,batch in enumerate(batches,1):
            fw=trainer.forward_backward(batch,loss_fn='cross_entropy',auto_shift=False).result()
            cp['status']='optimizer_pending'
            lab.save(record,cp)
            op=trainer.optim_step(trio.AdamParams(learning_rate=cfg['lr'],grad_clip_norm=1.0)).result()
            cp.update(status='updated',updates=step)
            lab.save(record,cp)
            row={**safe_metrics(fw,'train'),**safe_metrics(op,'optimizer'),'step':step}
            append(out/'steps.jsonl',row)
            sw.log(row,step=step)
        cp['state']=trainer.save_state(name=name+'-state').result().path
        cp['after']=trainer.save_weights_for_sampler(name=name+'-after').result().path
        cp['status']='evaluating'
        lab.save(record,cp)
        metrics={}
        for arm in (['before'] if args.baseline else [])+['after']:
            result=test(service,cp[arm],out,'before' if arm=='before' else cfg['style'],inputs,data['test'],tok)
            metrics.update({f'{arm}/{k}':v for k,v in result.items()})
        sw.log(metrics,step=13)
        lab.save(out/'report.json',metrics)
        cp['status']='completed'
        lab.save(record,cp)
        print(metrics,flush=True)
    except BaseException as exc:
        sw.finish(state='crashed',error=type(exc).__name__)
        raise
    sw.finish()


if __name__=='__main__':
    main()
