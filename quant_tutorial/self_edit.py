"""Two feedback-driven revisions, one decision, then a separate held-out scorer."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

from .data import load_market
from .environment import _unique_object
from .factors import FactorError, compile_factor
from .revision_decision_report import compact, fingerprint, selections, summarize
from .revision_judge import ACTIONS, SYSTEM, dump, read, sha
from .revision_train import TOKENIZER_PATH, prompt_ids
from .scoring import Scorer

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'examples/self-edit-v1'
PLAN = read(ARCHIVE / 'plan.json')


def market_at(path):
    manifest = read(path.with_name('manifest.json'))
    sources = [[item['path'], item['sha256']] for item in manifest['sources']]
    digest = hashlib.sha256((compact(sources) + '\n').encode()).hexdigest()
    if digest != PLAN['source_list_sha256'] or manifest['revision'] != PLAN['revision']:
        raise ValueError('ModelScope source list differs from the frozen plan')
    return load_market(path)


def scorer(market, start, end):
    return Scorer({k: frame.loc[:end] for k, frame in market.items()}, start, end, **PLAN['settings'])


def evidence(result):
    return {**{k: result[k] for k in ('net_active', 'coverage', 'turnover')},
            'periods': [{'ordinal': p['ordinal'], 'active': p['strategy_net'] - p['benchmark_net']}
                        for p in result['periods']]}


def parse(raw):
    try:
        obj = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return {}
    return obj if isinstance(obj, dict) else {}


def proposal(raw, seen, visible):
    obj = parse(raw)
    expr = obj.get('expression')
    if set(obj) != {'action', 'expression'} or obj['action'] != 'evaluate' or not isinstance(expr, str):
        return {'error': 'invalid_action'}
    try:
        factor = compile_factor(expr, alpha=True)
    except FactorError:
        return {'error': 'invalid_factor'}
    if any(isinstance(node, ast.Call) and len(node.args) == 2 and node.args[1].value > 20
           for node in ast.walk(ast.parse(expr.strip(), mode='eval'))):
        return {'error': 'window_exceeds_20'}
    if factor.key in seen:
        return {'error': 'duplicate'}
    seen.add(factor.key)
    result = visible.score(factor)
    if not result['valid']:
        return {'error': result['errors']}
    return {'expression': expr, 'feedback': evidence(result)}


def choose(visible, ask):
    """Only this function interacts with the model. It receives no judge or dates."""
    original = PLAN['original']
    f0 = compile_factor(original, alpha=True)
    result = visible.score(f0)
    if not result['valid']:
        return {'unscorable': result['errors']}
    state = {'original': original, 'feedback': evidence(result), 'attempts': []}
    seen = {f0.key}
    for i in range(PLAN['attempts']):
        params = PLAN['proposal_sampling'].copy()
        params['seed'] += i
        raw = ask('final', PLAN['propose'], state, params)
        state['attempts'].append(proposal(raw, seen, visible))
    valid = [p for p in state['attempts'] if 'feedback' in p]
    if not valid:
        return {**state, 'revision': None, 'actions': {'initial': 'no_candidate', 'final': 'no_candidate'}}
    best = max(valid, key=lambda p: p['feedback']['net_active'])
    pair = {'original': original, 'revision': best['expression'],
            'visible': {'original': state['feedback'], 'revision': best['feedback']}}
    actions = {}
    for arm in ('initial', 'final'):
        obj = parse(ask(arm, SYSTEM, pair, PLAN['decision_sampling']))
        action = obj.get('action')
        actions[arm] = action if set(obj) == {'action'} and isinstance(action, str) and action in ACTIONS else 'invalid'
    return {**state, 'revision': best['expression'], 'actions': actions}


def judge(market, locked):
    rows = []
    for window, decision in zip(PLAN['windows'], locked, strict=True):
        row = {'window': window, **decision}
        rows.append(row)
        if 'unscorable' in decision:
            continue
        held = scorer(market, *window[2:])
        row['selected'] = selections(decision)
        scores = row['scores'] = {}
        for name in ('original', 'revision'):
            if not decision[name]:
                continue
            result = held.score(compile_factor(decision[name], alpha=True))
            if not result['valid']:
                row['unscorable'] = result['errors']
                break
            scores[name] = {**evidence(result), 'strategy_net': result['strategy_net'],
                            'benchmark_net': result['benchmark_net'], 'diagnostics': result['diagnostics']}
    return {'lock_sha256': fingerprint(locked), 'summary': summarize(rows), 'rows': rows}


def remote(checkpoint):
    import pytrio as trio
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)
    service = trio.ServiceClient()
    clients = {arm: service.create_sampling_client(base_model=PLAN['model'], model_path=checkpoint[arm + '_sampler'])
               for arm in ('initial', 'final')}

    def sample(arm, messages, params):
        ids = prompt_ids(tok, messages)
        response = clients[arm].sample(trio.ModelInput.from_ints(ids), num_samples=1,
                                       sampling_params=trio.SamplingParams(**params, stop=[tok.eos_token_id])).result()
        seq = response.sequences[0]
        tokens = list(seq.tokens)
        if response.input_tokens != len(ids) or response.output_tokens != len(tokens):
            raise ValueError('remote token counts disagree with local encoding')
        body = tokens[:-1] if tokens[-1:] == [tok.eos_token_id] else tokens
        return {'raw': tok.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                'tokens': tokens, 'logprobs': list(seq.logprobs), 'input_tokens': len(ids),
                'prompt_ids_sha256': fingerprint(ids)}
    return sample


def run(market, folder, checkpoint=None):
    """Cache every first response. A resumed run must match every prior request."""
    live = checkpoint is not None
    if live:
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / 'report.json').exists():
            raise FileExistsError('completed run: replay without --execute')
        if checkpoint['status'] != 'completed' or checkpoint['confirmed_optimizer_updates'] != 1:
            raise ValueError('expected a completed one-step checkpoint')
        refs = {k: fingerprint(checkpoint[k + '_sampler']) for k in ('initial', 'final')}
        config = {'plan_sha256': sha(ARCHIVE / 'plan.json'), 'sampler_reference_hashes': refs,
                  'decision_system': SYSTEM, 'training_steps': 0}
        if not (folder / 'config.json').exists():
            dump(folder / 'config.json', config)
        if config != read(folder / 'config.json'):
            raise ValueError('resume configuration mismatch')
    config = read(folder / 'config.json')
    if config['plan_sha256'] != sha(ARCHIVE / 'plan.json') or config['decision_system'] != SYSTEM:
        raise ValueError('plan or decision prompt changed')
    sample = None
    decisions = []
    calls = 0
    for index, (start, end, _, _) in enumerate(PLAN['windows'], 1):
        def ask(arm, system, payload, params):
            nonlocal sample, calls
            calls += 1
            messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': compact(payload)}]
            request = {'window': index, 'arm': arm, 'params': params, 'messages_sha256': fingerprint(messages)}
            path = folder / f'call-{calls:02}.json'
            if live and not path.exists():
                if sample is None:
                    sample = remote(checkpoint)
                dump(path, {**request, **sample(arm, messages, params)})
            record = read(path)
            if any(record[k] != v for k, v in request.items()):
                raise ValueError(f'archived request mismatch: {path}')
            return record['raw']

        decision = choose(scorer(market, start, end), ask)
        decisions.append(decision)
        print(start, decision.get('revision'), decision.get('actions', decision.get('unscorable')), flush=True)
    lock = folder / 'decisions.json'
    if live and not lock.exists():
        dump(lock, decisions)
    if read(lock) != decisions:
        raise ValueError('replayed choices differ from frozen choices')
    report = judge(market, decisions)
    if live:
        dump(folder / 'report.json', report)
    if report != read(folder / 'report.json'):
        raise ValueError('held-out scores differ from archive')
    print(json.dumps(report['summary'], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market', type=Path, default=ROOT / 'work/self-edit-v1/market.parquet')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--execute', action='store_true', help='paid sampling only, never training')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    if args.execute and (not args.output or not args.checkpoint or args.output.resolve() == ARCHIVE):
        parser.error('sampling requires --checkpoint and a separate --output')
    run(market_at(args.market), args.output or ARCHIVE, read(args.checkpoint) if args.execute else None)


if __name__ == '__main__':
    main()
