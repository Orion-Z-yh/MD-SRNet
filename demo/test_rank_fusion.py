import unittest

from rank_fusion import WEIGHTS, fuse_block, percentile_ranks, synthetic_block


class StageSixDemoTests(unittest.TestCase):
    def test_ascending_average_ranks(self):
        self.assertEqual(percentile_ranks([0.8, 0.2, 0.2, 0.9]),
                         [3 / 4, 1.5 / 4, 1.5 / 4, 1])

    def test_agreeing_branches(self):
        ids = list(range(8))
        decisions = fuse_block(ids, {name: [i / 10 for i in ids] for name in WEIGHTS})
        for i, (score, label) in enumerate(decisions):
            self.assertAlmostEqual(score, (i + 1) / 8)
            self.assertEqual(label, int(i >= 4))

    def test_fused_tie_uses_trial_id(self):
        ids = [8, 3, 7, 2, 4, 6, 5, 1]
        decisions = fuse_block(ids, {name: [0.5] * 8 for name in WEIGHTS})
        for trial, (score, label) in zip(ids, decisions):
            self.assertAlmostEqual(score, 4.5 / 8)
            self.assertEqual(label, int(trial <= 4))

    def test_reference_example(self):
        ids, columns = synthetic_block()
        result = fuse_block(ids, columns)
        self.assertEqual({i for i, (_, label) in zip(ids, result) if label}, {2, 5, 6, 8})
        # Trial 5 ties trial 8 in FBST-DE and takes their average rank (4.5 / 8).
        expected = (0.35 * 4.5 + 0.20 * 3 + 0.15 * 8 + 0.05 * 8 + 0.25 * 8) / 8
        self.assertAlmostEqual(result[4][0], expected)

    def test_invalid_blocks(self):
        ids, columns = synthetic_block()
        with self.assertRaises(ValueError):
            fuse_block([1] * 8, columns)
        with self.assertRaises(ValueError):
            fuse_block(ids, {})
        for bad_value in (float("nan"), -0.1):
            with self.subTest(bad_value=bad_value), self.assertRaises(ValueError):
                fuse_block(ids, {**columns, "d2_v2": [bad_value] * 8})


if __name__ == "__main__":
    unittest.main()
