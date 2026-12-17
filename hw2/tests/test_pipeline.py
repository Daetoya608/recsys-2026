"""Быстрые проверки протокола на игрушечных данных, без архива."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from models.data import split_events
from models.evaluation import complete, order_ids, seen_mask, user_scores
from models.lists import top_neighbors
from models.ranking import group_quality, pair_examples, pool


class Protocol(unittest.TestCase):
    def test_split_preserves_test_and_user(self):
        raw = dict(users=[30, 10], items=np.arange(14), offsets=[0, 7, 14],
                   y=np.array([0, 1]*7), test=np.tile([False]*5+[True]*2, 2))
        frame, _ = split_events(raw)
        again, _ = split_events(raw)
        self.assertTrue(frame.equals(again))
        np.testing.assert_array_equal(frame.part == 3, raw['test'])
        for _, part in frame.groupby('u'):
            self.assertEqual(part.part.value_counts().sort_index().tolist(), [3, 1, 1, 2])

    def test_test_labels_cannot_change_history(self):
        raw = dict(users=[1], items=np.arange(12), offsets=[0, 12],
                   y=np.zeros(12), test=np.arange(12) >= 10)
        before, _ = split_events(raw)
        raw['y'][10:] = 1
        after, _ = split_events(raw)
        self.assertTrue(before[before.part < 3].equals(after[after.part < 3]))

    def test_missing_target_remains_in_ideal_and_recall(self):
        hits = np.array([1] + [0]*9)
        ndcg, recall = user_scores(hits, 2)
        self.assertAlmostEqual(ndcg, 1/(1 + 1/np.log2(3)))
        self.assertEqual(recall, .5)
        self.assertEqual(user_scores(np.zeros(10), 3), (0., 0.))

    def test_no_self_deterministic_ties(self):
        ids = top_neighbors(np.ones((2, 5)), 0, 2)
        np.testing.assert_array_equal(np.sort(ids, axis=1), [[1, 2], [0, 2]])
        np.testing.assert_array_equal(order_ids(np.array([5, 3, 1]), np.ones(3), 2), [1, 3])

    def test_no_repeats_in_fallback(self):
        actual = complete(np.array([3, 0]), np.arange(12))
        self.assertEqual(len(set(actual)), 10)
        self.assertEqual(list(actual[:4]), [3, 0, 1, 2])

    def test_zeros_are_seen_and_missing_is_not_negative(self):
        cat = SimpleNamespace(meta=range(5), pos=np.ones(5),
                              likes=csr_matrix([[1, 0, 0, 0, 0]]),
                              observed=[csr_matrix([[2, 1, 0, 0, 0]]),
                                        csr_matrix([[0, 0, 1, 2, 0]])])
        lists = SimpleNamespace(ids=np.array([[2, 3, 4]]), keep=np.ones((1, 3), bool))
        u, pairs, y = pair_examples(cat, lists, [0], 1)
        self.assertEqual(list(pairs), [0, 1])
        self.assertEqual(list(y), [0, 1])
        np.testing.assert_array_equal(seen_mask(cat, 0, 2), [1, 1, 1, 1, 0])

    def test_pool_combines_anchors_and_blocks_seen(self):
        cat = SimpleNamespace(likes=csr_matrix([[1, 1, 0, 0]]))
        lists = SimpleNamespace(ids=np.array([[2, 3], [2, 0]]),
                                keep=np.ones((2, 2), bool), rel=np.array([[.2, .1], [.4, .5]]))
        ids, agg = pool(cat, lists, lists.rel, 0, np.array([1, 1, 0, 0], dtype=bool))
        self.assertEqual(list(ids), [2, 3])
        np.testing.assert_allclose(agg[:, 0], [.6, .1])
        np.testing.assert_allclose(agg[:, 2], [2, 1])

    def test_group_ndcg_uses_same_observed_pairs(self):
        lists = SimpleNamespace(ids=np.array([[2, 3], [2, 4]]), rel=np.array([[.9, .1], [.2, .8]]))
        score = group_quality(np.array([0, 0, 0, 0]), np.arange(4), np.array([0, 1, 1, 1]),
                              lists, 1. - lists.rel)
        self.assertAlmostEqual(score.iloc[1, 2], 1/np.log2(3))
        self.assertEqual(score.iloc[1, 3], 1.)
        self.assertEqual(score.iloc[0, 0], 2)


if __name__ == '__main__':
    unittest.main()
