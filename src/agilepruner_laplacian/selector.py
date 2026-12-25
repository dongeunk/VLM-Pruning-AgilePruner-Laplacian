# Copyright 2023 Haotian Liu (upstream LLaVA source)
# SPDX-License-Identifier: Apache-2.0
# Local NumPy adaptation of AgilePruner selection, with configurable alpha and
# cap, saved CUDA ranking, FP16 thresholds and prefix/path diagnostics.
# Source and change notices: THIRD_PARTY_NOTICES.md.
"""AgilePruner selector on cached CUDA ranks and FP16 cosine distances."""
import math
import numpy as np


def select(order, distance, c, k, alpha=.01, cap=.25):
    scale = c * alpha
    n = len(order)
    if not 1 <= k <= n or not math.isfinite(scale) or scale < 0 or cap <= 0:
        raise ValueError("Invalid selector configuration")
    alive = np.ones(n, dtype=bool)
    greedy, ranks, raw, thresholds, removed = [], [], [], [], []
    for rank, token in enumerate(order, 1):
        if not alive[token]:
            continue
        t = rank * scale
        tau = min(t, cap)
        greedy.append(token)
        ranks.append(rank)
        raw.append(t)
        thresholds.append(tau)
        alive[token] = False
        # CUDA compares its FP16 tensor with a scalar cast to the tensor dtype.
        drop = alive & (distance[token] < distance.dtype.type(tau))
        removed.append(int(drop.sum()))
        alive[drop] = False
        if len(greedy) == k:
            break
    pre = len(greedy)
    if pre < k:
        selected = set(greedy)
        greedy.extend([i for i in order if i not in selected][:k-pre])
    first = math.ceil(cap/scale) if scale else None
    if first:
        while first*scale < cap:
            first += 1
        while (first-1)*scale >= cap:
            first -= 1
    return dict(ids=sorted(greedy),greedy=greedy,ranks=ranks,raw_tau=raw,tau=thresholds,removed=removed,
                pre_backfill=pre,backfill=k-pre,saturation=thresholds.count(cap)/pre,
                first_cap_rank=first,exhausted_scanned_rank=n if pre<k else None,
                exhausted_rank=ranks[-1] if pre<k else None)


def prefix(z, k, cap):
    pre = min(k,z["pre_backfill"])
    return dict(z,ids=sorted(z["greedy"][:k]),greedy=z["greedy"][:k],
                **{f:z[f][:pre] for f in ("ranks","raw_tau","tau","removed")},
                pre_backfill=pre,backfill=k-pre,saturation=z["tau"][:pre].count(cap)/pre,
                exhausted_scanned_rank=z["exhausted_scanned_rank"] if pre<k else None,
                exhausted_rank=z["exhausted_rank"] if pre<k else None)


def unit():
    order = [0,1,2,3]
    d = np.full((4,4),.7,dtype=np.float16)
    d[0,1] = d[1,0] = .1
    np.fill_diagonal(d,0)
    original = d.copy()
    assert select(order,d,1,2,.10,.50)["greedy"] == [0,1]
    assert select(order,d,1,2,.15,.50)["greedy"] == [0,2]
    assert select(order,d,1,2,.15,.10)["greedy"] == [0,1]
    x = select(order,d,1,4,.15,.50)
    assert x["greedy"] == [0,2,3,1] and x["ranks"] == [1,3,4] and x["backfill"] == 1
    assert prefix(x,2,.50)==select(order,d,1,2,.15,.50) and np.array_equal(d,original)
    g = np.full((576,576),.24,dtype=np.float16)
    for k in (1,64,128,576):
        z = select(list(range(576)),g,1,k,.04,.50)
        assert len(set(z["ids"]))==k and min(z["ids"])>=0 and max(z["ids"])<576
        assert max(z["tau"]) <= .5
    return dict(budgets=[1,64,128,576],strict_less=True,alpha=True,cap=True,rank=True,
                backfill=True,prefix=True,input_unchanged=True)
