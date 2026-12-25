"""Portable CPU forms of the study's three complexity calculations."""
import math

import numpy as np


def effective_rank(features):
    """FP32 centered Gram decomposition. CUDA round-off can differ."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError('Expected finite post-projector features with shape [patch, channel]')
    centered = x - x.mean(axis=0, keepdims=True)
    singular = np.sqrt(np.maximum(np.linalg.eigvalsh(centered @ centered.T), 1e-12))
    p = singular / (singular.sum() + 1e-12)
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def attention_entropy(scores):
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all() or x.min() < 0 or x.sum() <= 0:
        raise ValueError('Expected nonnegative CLS-to-patch Attention with positive mass')
    p = x[x > 0] / x.sum()
    return float(-np.dot(p, np.log(p)))


def laplacian_variance(rgb):
    import cv2

    x = np.asarray(rgb)
    if x.shape != (336, 336, 3) or x.dtype != np.uint8:
        raise ValueError('Expected the exact 336×336 RGB uint8 model crop')
    gray = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=1, scale=1, delta=0, borderType=cv2.BORDER_REFLECT_101)
    return float(lap.var(ddof=0))


def coefficient(method, raw, calibration, normalization='mean'):
    if method == 'fixed':
        return 1.0
    if method not in ('erank','entropy','laplacian') or normalization not in ('mean','old'):
        raise ValueError('Unsupported complexity method or normalization')
    e, h, l = [float(calibration[name]) for name in ('mu_E','mu_H','mu_L')]
    if not all(math.isfinite(v) and v > 0 for v in (e,h,l)) or not math.isfinite(raw) or raw < 0:
        raise ValueError('Complexity statistics must be finite with a positive calibration denominator')
    denom = {'erank':e, 'entropy':h, 'laplacian':l}[method]
    c = raw / denom
    if normalization == 'old':
        c = raw / 90 if method == 'erank' else c * (e / 90)
    return c
