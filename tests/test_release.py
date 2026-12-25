"""Small synthetic fixtures and byte-level checks of the released archive."""
from hashlib import sha256
import csv
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from agilepruner_laplacian.bootstrap import summarize
from agilepruner_laplacian.complexity import attention_entropy, coefficient, effective_rank, laplacian_variance
from agilepruner_laplacian.scoring import pope_prediction, scoring_vector, textvqa_score
from agilepruner_laplacian.selector import select, unit


class ReleaseTests(unittest.TestCase):
    def test_archived_csv_and_figure_hashes(self):
        manifest=json.loads((ROOT/'results/ARCHIVED_SHA256.json').read_bytes())
        for name,expected in manifest.items():
            self.assertEqual(sha256((ROOT/name).read_bytes()).hexdigest(),expected,name)

    def test_original_selector_unit(self):
        self.assertTrue(unit()['backfill'])

    def test_native_fp16_order_and_backfill(self):
        order=[3,1,2,0]
        d=np.full((4,4),.1,dtype=np.float16)
        result=select(order,d,1,3,.2,.5)
        self.assertEqual(result['ids'],[1,2,3])
        self.assertEqual(result['greedy'],[3,1,2])
        self.assertEqual(result['backfill'],2)

    def test_complexity_and_calibration(self):
        m={'mu_E':175,'mu_H':4.8,'mu_L':1720}
        self.assertAlmostEqual(coefficient('erank',175,m),1)
        self.assertAlmostEqual(coefficient('laplacian',1720,m,'old'),175/90)
        self.assertAlmostEqual(coefficient('fixed',0,m),1)
        self.assertAlmostEqual(attention_entropy(np.ones(4)),math.log(4))
        self.assertAlmostEqual(effective_rank(np.repeat([[-2,0],[2,0]],2,axis=0)),1,places=4)
        self.assertEqual(laplacian_variance(np.zeros((336,336,3),dtype=np.uint8)),0)

    def test_three_scoring_rules(self):
        self.assertEqual(pope_prediction('No, it is not there.'),'no')
        self.assertEqual(pope_prediction('Yes. Not necessarily.'),'yes')
        self.assertEqual(scoring_vector(dict(benchmark='GQA',raw_response=' Red. ',answers=['red'],balanced=True))[0],1)
        self.assertAlmostEqual(textvqa_score('red',['red']*3+['blue']*7,lambda x:x),.9)

    def test_paired_summary_preserves_identical_arms(self):
        records=[]
        for benchmark in ['POPE','GQA','TextVQA']:
            answer='yes' if benchmark=='POPE' else 'red'
            for arm in ('Full','baseline','comparison'):
                for i in range(3):
                    records.append(dict(arm=arm,benchmark=benchmark,image_cluster_id=f'{benchmark}-{i//2}',
                                        question_id=f'{benchmark}-{i}',raw_response=answer,balanced=True,
                                        answers=[answer]*(10 if benchmark=='TextVQA' else 1)))
        with patch('agilepruner_laplacian.scoring.text_normalizer',return_value=lambda x:x):
            result=summarize(records,[('comparison','baseline')],draws=25)
        self.assertEqual(result['performance'][0]['mean_relative'],100)
        self.assertEqual(result['mean_relative_contrasts'][0]['bonferroni_ci'],[0,0])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            summarize([records[0]] + records,[('comparison','baseline')],draws=25,
                      textvqa_evaluator=None)

    def test_reported_mean_scores_come_from_full_precision_csv(self):
        with (ROOT/'results/main-and-development-performance.csv').open(encoding='utf-8-sig',newline='') as f:
            data={(r['method'],r['k']):float(r['mean_relative']) for r in csv.DictReader(f) if r['cohort']=='main'}
        for method,k,known in [('ERank-Mean','64',94.73),('ERank-Mean','128',96.14),('AttEntropy-Mean','128',96.32),
                                ('Laplacian-Mean','64',93.08),('Laplacian-Tuned-Joint','128',97.43)]:
            self.assertEqual(round(data[method,k],2),known)


if __name__=='__main__':
    unittest.main()
