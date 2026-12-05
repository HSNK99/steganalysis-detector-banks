"""Technical smoke tests using made-up arrays, NOT experimental results."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_frozen_responses import frozen_scores, rank_and_sets

class SmokeTest(unittest.TestCase):
    def test_uniform_multiclass_logistic(self):
        m = {"kind":"logistic", "scaler_scale":[1.0]*5,
             "scaler_mean":[0.0]*5,"coef":[[0.0]*5 for _ in range(5)],
             "intercept":[0.0]*5}
        s = frozen_scores(m, np.zeros((3,5)))
        self.assertEqual(s.shape, (3,5))
        np.testing.assert_allclose(s, np.full((3,5),0.2), atol=1e-15)
    def test_rule_inside_intervals(self):
        m = {"kind":"rule","cover_scale":[1.0]*5,
             "cover_mean":[0.0]*5,
             "bounds":[[[-1.]*5, [1.]*5] for _ in range(5)]}
        s = frozen_scores(m,np.zeros((2,5)))
        np.testing.assert_allclose(s,np.ones((2,5)),atol=1e-15)
    def test_candidate_set_and_ties(self):
        import pandas as pd
        frame = pd.DataFrame({"true_class":["WOW","COVER"]})
        scores = np.full((2,5),0.2)
        r = rank_and_sets(frame,scores,0.1)
        self.assertTrue((r["candidate_size"]==5).all())
        self.assertEqual(r["true_rank"][0],1)
        self.assertEqual(r["top_tie_count"][0],5)
        self.assertAlmostEqual(r["uniform_tie_credit"][0],0.2)

if __name__ == '__main__':
    unittest.main()
