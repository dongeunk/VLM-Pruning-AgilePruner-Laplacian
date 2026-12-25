"""Archived POPE, GQA and TextVQA scoring paths for local response exports."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import runpy
import string

import numpy as np

TEXTVQA_SCORER_SHA256 = 'e10a99e15c4658f8d0d83a05cc536c835922e701171fce0016718bec021b8c0a'
PUNCTUATION = str.maketrans('', '', string.punctuation)
BENCHMARKS = ('POPE', 'GQA', 'TextVQA')


def pope_prediction(raw):
    first = raw.split('.', 1)[0].replace(',', '').split(' ')
    return 'no' if set(first) & {'No', 'not', 'no'} else 'yes'


def gqa_normalize(text):
    return text.lower().translate(PUNCTUATION)


@lru_cache
def text_normalizer(path):
    if path is None:
        raise ValueError('Provide the pinned local MMF TextVQA evaluator with --textvqa-evaluator')
    p = Path(path)
    if sha256(p.read_bytes()).hexdigest() != TEXTVQA_SCORER_SHA256:
        raise ValueError('The local MMF evaluator does not match the archived SHA-256')
    return runpy.run_path(str(p))['EvalAIAnswerProcessor']()


def textvqa_score(prediction, answers, normalize):
    if len(answers) != 10 or any(not isinstance(x, str) for x in answers):
        raise ValueError('TextVQA requires ten human answers')
    normalized = normalize(prediction.strip())
    references = [normalize(x) for x in answers]
    n = references.count(normalized)
    return sum(min(1.0, (n-int(x==normalized))/3) for x in references) / 10


def scoring_vector(record, textvqa_evaluator=None):
    metric, raw, answers = (record[key] for key in ('benchmark','raw_response','answers'))
    if not isinstance(answers, list) or not answers or not all(isinstance(s,str) for s in answers):
        raise ValueError('Expected nonempty reference answers')
    if metric == 'POPE':
        if answers[0] not in ('yes','no'):
            raise ValueError('POPE reference must be yes or no')
        gold, pred = answers[0] == 'yes', pope_prediction(raw) == 'yes'
        return [gold and pred, not gold and pred, gold and not pred, 1]
    if metric == 'GQA':
        if record.get('balanced') is not True:
            raise ValueError('Expected a balanced GQA question')
        return [gqa_normalize(raw.strip()) == gqa_normalize(answers[0]), 0, 0, 1]
    if metric == 'TextVQA':
        return [textvqa_score(raw, answers, text_normalizer(textvqa_evaluator)), 0, 0, 1]
    raise ValueError(f'Unsupported benchmark: {metric}')


def benchmark_metric(values, benchmark):
    if benchmark == 'POPE':
        numerator = 2 * values[...,0]
        denominator = numerator + values[...,1] + values[...,2]
    else:
        numerator, denominator = values[...,0], values[...,3]
    return 100 * np.divide(numerator, denominator, where=denominator>0,
                           out=np.full_like(numerator, 0.0 if benchmark=='POPE' else np.nan, dtype=float))
