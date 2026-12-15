import unittest
from reelrank import ItemKNN, metrics, split, benchmark


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.model = ItemKNN([{1, 2}, {1, 2}, {3}, {3}, {3}])

    def test_unseen_seed_falls_back(self):
        self.assertEqual(self.model.rank([99]), [3, 1, 2])

    def test_history_is_filtered(self):
        self.assertEqual(self.model.rank([1]), [2, 3])
        self.assertEqual(self.model.rank([1], False), [3, 2])

    def test_split_excludes_returning_users(self):
        train, future = split([(1, 1, 1), (2, 1, 3), (2, 2, 7)], .5)
        self.assertEqual(train, {1: {1}})
        self.assertEqual(future, {2: [(2, 7)]})

    def test_simultaneous_events_are_not_targets(self):
        self.assertFalse(list(benchmark([(1, 1, 1), (2, 2, 3), (2, 2, 4)])))

    def test_discount_and_unreachable_items(self):
        recall, ndcg = metrics([1, 2], {2, 5})
        self.assertEqual(recall, .5)
        self.assertAlmostEqual(ndcg, .3868528)
