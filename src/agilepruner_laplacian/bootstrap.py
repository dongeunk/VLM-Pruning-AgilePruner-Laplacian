"""Archived image-paired cluster bootstrap on a complete local score export."""
from collections import defaultdict

import numpy as np

from .scoring import BENCHMARKS, benchmark_metric, scoring_vector


def summarize(records, contrasts, textvqa_evaluator=None, draws=10_000, seed=42):
    if draws < 1:
        raise ValueError('Bootstrap draws must be positive')
    cluster = defaultdict(lambda: defaultdict(dict))
    arm_set = set()
    seen = set()
    for r in records:
        benchmark, cluster_id, question, arm = (r[k] for k in ('benchmark','image_cluster_id','question_id','arm'))
        identity = (benchmark, question, arm)
        if identity in seen:
            raise ValueError('Duplicate arm/question response')
        seen.add(identity)
        arms = cluster[benchmark][cluster_id].setdefault(question, {})
        arms[arm] = scoring_vector(r, textvqa_evaluator)
        arm_set.add(arm)
    if set(cluster) != set(BENCHMARKS) or 'Full' not in arm_set:
        raise ValueError('A complete export requires all three benchmarks and a Full arm')
    arms = ['Full', *sorted(arm_set-{'Full'})]
    if any(left not in arm_set or right not in arm_set for left,right in contrasts):
        raise ValueError('Every contrast arm must exist in the export')
    rng = np.random.default_rng(seed)
    observed, sampled = [], []
    for b in BENCHMARKS:
        images = []
        for identifier in sorted(cluster[b]):
            questions = cluster[b][identifier]
            if any(set(arm_values) != arm_set for arm_values in questions.values()):
                raise ValueError(f'Incomplete paired inputs for {b}')
            images.append(np.sum([[row[arm] for arm in arms] for row in questions.values()], axis=0))
        cube = np.asarray(images, dtype=float)
        observed.append(benchmark_metric(cube.sum(axis=0), b))
        w = rng.multinomial(len(cube), np.full(len(cube), 1/len(cube)), size=draws)
        sampled.append(benchmark_metric((w@cube.reshape(len(cube),-1)).reshape(draws,len(arms),4), b))
    points = np.stack(observed,axis=1)
    if any(points[0] <= 0):
        raise ValueError('Relative performance requires a positive Full score for every benchmark')
    draws_by_benchmark = np.stack(sampled,axis=2)
    full = draws_by_benchmark[:,:1,:]
    ratios = np.divide(100*draws_by_benchmark,full,out=np.full_like(draws_by_benchmark,np.nan),where=full>0)
    boot = ratios.mean(axis=2)
    relative = (100*points/points[:1,:]).mean(axis=1)
    result = [{'arm':arm,**dict(zip(BENCHMARKS,points[i].tolist())), 'mean_relative':float(relative[i])}
              for i,arm in enumerate(arms)]
    family_size = max(1,len(contrasts))
    estimates = []
    for left,right in contrasts:
        i,j = arms.index(left),arms.index(right)
        delta = boot[:,i]-boot[:,j]
        valid = delta[np.isfinite(delta)]
        if not len(valid):
            raise ValueError('No finite bootstrap draws for the relative contrast')
        alpha = .025/family_size
        estimates.append(dict(left=left,right=right,delta=float(relative[i]-relative[j]),
                              nominal_ci=np.quantile(valid,[.025,.975]).tolist(),
                              bonferroni_ci=np.quantile(valid,[alpha,1-alpha]).tolist(),
                              draws=int(len(valid)),family_size=family_size))
    return dict(performance=result,mean_relative_contrasts=estimates,seed=seed,requested_draws=draws)
