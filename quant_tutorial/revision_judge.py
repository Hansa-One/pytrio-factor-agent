"""Paired revision decisions: only visible-period evidence enters prompts."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .data import load_market
from .factors import compile_factor
from .scoring import Scorer

ROOT=Path('examples/revision-judge-dev1')
MODEL='Qwen/Qwen3.8-27B'
ACTIONS={'accept_revision','retain_original','insufficient_evidence'}
THRESHOLD=0.01
SYSTEM=('You judge whether a proposed factor revision should replace the original. Both formulas were evaluated with the same point-in-time stock pool, '
        'ranking, next-open reference schedule and transaction costs. You see ONLY the development feedback, never judge-period data. '
        'Compare visible per-period active returns, coverage and turnover. Prefer a revision only when its improvement is supported across periods; '
        'return insufficient_evidence when the visible record does not justify changing the formula. Output exactly one JSON object with one key action. '
        'Allowed values: accept_revision, retain_original, insufficient_evidence. No formula, explanation, prose or markdown.')
LABEL_RULE='After locking the response, independently score both unchanged formulas in the judge period. delta=revision.net_active-original.net_active. accept if delta > 0.01; retain if delta < -0.01; otherwise insufficient_evidence.'

def read(path):return json.loads(path.read_text())
def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare():
    ROOT.mkdir(exist_ok=False);tasks=[]
    for year in (2022,2023,2024):
        base=Path(f'examples/alpha-active-autumn/{year}/lora');cfg=read(base/'config.json')['task'];turns=[json.loads(x) for x in (base/'turns.jsonl').read_text().splitlines()];report=read(base/'report.json');exprs=[]
        for t in turns:
            if t['feedback'].get('id'):
                expr=json.loads(t['action'])['expression'];
                if expr not in exprs:exprs.append(expr)
        if len(exprs)<2:raise ValueError('need two distinct evaluated expressions')
        original,revision=exprs[0],report['submitted_expression'];
        if revision==original:raise ValueError('revision must differ from original')
        mdir=Path(f'work/market-autumn-{year}');manifest=mdir/'manifest.json';assert sha(manifest)==cfg['manifest_sha256'];m=load_market(mdir/'market.parquet');metrics={}
        for window in ('feedback','judge'):
            start,end=cfg[window];sc=Scorer({k:v.loc[:end] for k,v in m.items()},start,end,pool_size=cfg['pool_size'],top_k=cfg['top_k'],cost_bps=cfg['cost_bps']);values={}
            for name,expr in [('original',original),('revision',revision)]:
                q=sc.score(compile_factor(expr,alpha=True));assert q['valid'];values[name]={k:q[k] for k in ('net_active','coverage','turnover')};
                if window=='feedback':values[name]['periods']=[dict(ordinal=p['ordinal'],active=p['strategy_net']-p['benchmark_net']) for p in q['periods']]
            metrics[window]=values
        idx={2022:'2022-09',2023:'2023-09',2024:'2024-09'}[year];task=dict(id=f'r{year}',source_window=idx,original=original,revision=revision,visible=metrics['feedback'],judge=metrics['judge']);tasks.append(task)
    dump(ROOT/'plan.json',dict(model=MODEL,system=SYSTEM,questions=tasks,judge_rule=LABEL_RULE,threshold=THRESHOLD,development_only=True,training_steps=0))
    print('prepared',len(tasks),'pairs; judge labels locked locally after inference')

def infer():
    import pytrio as trio
    from transformers import AutoTokenizer
    cfg=read(ROOT/'plan.json');tok=AutoTokenizer.from_pretrained('work/qwen38-27b-tokenizer',local_files_only=True);cp=read(Path('reproduce/feedback_rl/results/train/checkpoint.json'))['final_sampler'];client=trio.ServiceClient(api_key=os.environ['PYTRIO_API_KEY']).create_sampling_client(base_model=MODEL,model_path=cp);answers=[]
    for task in cfg['questions']:
        user=json.dumps({k:task[k] for k in ('original','revision','visible')},ensure_ascii=False,separators=(',',':'));text=tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=user)],tokenize=False,enable_thinking=False,add_generation_prompt=True);ids=tok.encode(text,add_special_tokens=False);res=client.sample(trio.ModelInput.from_ints(ids),num_samples=1,sampling_params=trio.SamplingParams(seed=17,temperature=0,max_tokens=48,stop=[tok.eos_token_id])).result();seq=res.sequences[0];tokens=list(seq.tokens);assert res.input_tokens==len(ids) and len(tokens)==res.output_tokens==len(seq.logprobs);raw=tok.decode(tokens[:-1] if tokens[-1:]==[tok.eos_token_id] else tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        try:a=json.loads(raw)
        except ValueError:a={}
        answer=a.get('action') if set(a)=={'action'} else None
        judges=task['judge'];delta=judges['revision']['net_active']-judges['original']['net_active'];truth='accept_revision' if delta>THRESHOLD else 'retain_original' if delta < -THRESHOLD else 'insufficient_evidence';answers.append(dict(id=task['id'],raw=raw,action=answer,label=truth,correct=answer==truth,tokens=tokens,logprobs=list(seq.logprobs),prompt_ids=ids));print(task['id'],answer,truth,flush=True)
    dump(ROOT/'answers.json',answers);dump(ROOT/'report.json',dict(primary=sum(a['correct'] for a in answers),total=len(answers),base_rules={x:sum(a['action']==x for a in answers) for x in sorted(ACTIONS)},labels={x:sum(a['label']==x for a in answers) for x in sorted(ACTIONS)},training_steps=0))

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','infer'));a=p.parse_args();prepare() if a.mode=='prepare' else infer()
if __name__=='__main__':main()
