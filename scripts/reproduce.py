"""Replay cached token selection or score an authorized local response export."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from agilepruner_laplacian.bootstrap import summarize
from agilepruner_laplacian.complexity import attention_entropy, coefficient, effective_rank, laplacian_variance
from agilepruner_laplacian.selector import prefix, select


def read_config(path):
    return json.loads(path.read_bytes())


def cache_inputs(args):
    with np.load(args.cache, allow_pickle=False) as cache:
        order = cache['order']
        d = cache['distance']
        n = len(order)
        if order.ndim != 1 or order.dtype.kind not in 'iu' or sorted(order.tolist()) != list(range(n)):
            raise ValueError('order must be a permutation of the zero-based native Attention ranks')
        if d.dtype != np.float16 or d.shape != (n,n) or not np.isfinite(d).all():
            raise ValueError('distance must be the finite native FP16 cosine-distance matrix')
        if args.method == 'fixed':
            raw = 1.0
        elif args.raw_complexity is not None:
            raw = args.raw_complexity
        elif args.method == 'erank':
            raw = effective_rank(cache['projector_features'])
        elif args.method == 'entropy':
            raw = attention_entropy(cache['attention'])
        else:
            raw = laplacian_variance(cache['rgb'])
        cfg = read_config(args.config)
        c = coefficient(args.method,raw,cfg['calibration'],args.normalization)
        return order.tolist(), d, c, cfg


def write_result(path, value):
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def run_select(args):
    order, distance, c, cfg = cache_inputs(args)
    setting = cfg[args.setting]
    result = select(order,distance,c,args.budget,setting['alpha'],setting['tau_max'])
    write_result(args.output,dict(method=args.method,normalization=args.normalization,coefficient=c,
                                  setting=args.setting,budget=args.budget,selection=result))


def run_grid(args):
    order, distance, c, cfg = cache_inputs(args)
    larger = max(cfg['budgets'])
    with (ROOT/'results/development-65-joint-grid.csv').open(encoding='utf-8-sig',newline='') as f:
        candidates = list(csv.DictReader(f))
    if len(candidates) != 65 or len({p['method'] for p in candidates}) != 65:
        raise ValueError('Expected the archived list of 65 unique parameter settings')
    selections = {}
    for item in candidates:
        alpha, cap = float(item['alpha']), float(item['tau_max'])
        largest = select(order,distance,c,larger,alpha,cap)
        selections[item['method']] = {str(k):prefix(largest,k,cap) for k in cfg['budgets']}
    write_result(args.output,dict(method='laplacian',normalization='mean',coefficient=c,selections=selections))


def run_score(args):
    with args.responses.open(encoding='utf-8-sig') as f:
        records = [json.loads(line) for line in f if line.strip()]
    contrasts = [tuple(pair.split(':',1)) for pair in args.contrast]
    if any(len(pair)!=2 for pair in contrasts):
        raise ValueError('Contrasts must use LEFT:RIGHT arm labels')
    write_result(args.output,summarize(records,contrasts,args.textvqa_evaluator,args.draws,args.seed))


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    subs = root.add_subparsers(dest='command', required=True)
    select_parser = subs.add_parser('select', help='Replay one archived setting on one local patch cache')
    grid = subs.add_parser('grid-selection', help='Replay the archived 65 candidates on one Laplacian cache')
    for sub in (select_parser, grid):
        sub.add_argument('--cache',type=Path,required=True)
        sub.add_argument('--config',type=Path,default=ROOT/'configs/study.json')
        sub.add_argument('--raw-complexity',type=float,help='Previously verified exact raw complexity, when available')
        sub.add_argument('--output',type=Path,required=True,help='New output path')
    select_parser.add_argument('--method',choices=['erank','entropy','laplacian','fixed'],required=True)
    select_parser.add_argument('--normalization',choices=['mean','old'],default='mean')
    select_parser.add_argument('--setting',choices=['default','high'],default='default')
    select_parser.add_argument('--budget',type=int,choices=[64,128],required=True)
    select_parser.set_defaults(func=run_select)
    grid.set_defaults(func=run_grid,method='laplacian',normalization='mean')
    score = subs.add_parser('score',help='Score a complete local response export and perform paired bootstrap')
    score.add_argument('--responses',type=Path,required=True)
    score.add_argument('--textvqa-evaluator',type=Path,required=True)
    score.add_argument('--contrast',action='append',default=[],help='Arm labels in LEFT:RIGHT form')
    score.add_argument('--draws',type=int,default=10000)
    score.add_argument('--seed',type=int,default=42)
    score.add_argument('--output',type=Path,required=True,help='New output path')
    score.set_defaults(func=run_score)
    return root


if __name__=='__main__':
    args=parser().parse_args()
    args.func(args)
