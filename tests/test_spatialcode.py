import unittest
from fractions import Fraction as F

from spatialcode import core as c


class AmbiguityTest(unittest.TestCase):
    def test_eleven_column_states(self):
        self.assertEqual(len(c.STATES), 11)

    def test_projection_ambiguity(self):
        self.assertEqual(c.ambiguity_by_projection(), {0: 1, 1: 5, 2: 5})

    def test_depth_map_still_blind_to_occluded(self):
        amb = c.ambiguity_by_projection_and_depth()
        self.assertEqual(amb[(1, 0)], 3)
        self.assertEqual(amb[(2, 0)], 3)
        self.assertEqual(amb[(1, 1)], 1)
        self.assertEqual(amb[(2, 2)], 1)

    def test_scene_ambiguity_power(self):
        self.assertEqual([c.scene_ambiguity(k) for k in range(7)],
                         [1, 5, 25, 125, 625, 3125, 15625])

    def test_depth_hints_expected_remaining(self):
        self.assertEqual(c.expected_remaining_ambiguity(0), 15625)
        self.assertEqual(c.expected_remaining_ambiguity(3), 1331)
        self.assertEqual(c.expected_remaining_ambiguity(6), F(1771561, 15625))

    def test_shift_invariance(self):
        self.assertEqual(c.shifted_scene_count(), 4)


class EstimatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.absrel = c.evaluate_all(readout="absrel")
        cls.mode = c.evaluate_all(readout="mode")

    def test_semantic_prior_cuts_hamming(self):
        self.assertEqual(self.absrel["semantic_rgb"]["hamming"], F(25, 114))
        self.assertEqual(self.absrel["uniform_rgb"]["hamming"], F(1, 3))
        self.assertLess(self.absrel["semantic_rgb"]["hamming"],
                        self.absrel["uniform_rgb"]["hamming"])

    def test_absrel_readout_collapses_to_nearest(self):
        # Both priors read depth 0 for both labels: AbsRel-optimal readout
        # is biased near because overestimating depth is penalised more.
        for prior in (c.semantic_prior(), c.uniform_prior()):
            for lab in (1, 2):
                self.assertEqual(
                    c.depth_readout(lambda t, l=lab: F(c.proj(t) == l), prior), 0)

    def test_semantic_equals_uniform_on_absrel_delta(self):
        self.assertEqual(self.absrel["semantic_rgb"]["absrel"], F(3, 17))
        self.assertEqual(self.absrel["semantic_rgb"]["absrel"],
                         self.absrel["uniform_rgb"]["absrel"])
        self.assertEqual(self.absrel["semantic_rgb"]["delta"],
                         self.absrel["uniform_rgb"]["delta"])

    def test_mode_readout_trades_absrel_for_delta(self):
        self.assertEqual(self.mode["semantic_rgb"]["delta"], F(25, 34))
        self.assertGreater(self.mode["semantic_rgb"]["delta"],
                           self.absrel["semantic_rgb"]["delta"])
        self.assertGreater(self.mode["semantic_rgb"]["absrel"],
                           self.absrel["semantic_rgb"]["absrel"])

    def test_sensor_alone_worst_despite_direct_depth(self):
        self.assertEqual(self.absrel["sensor_only"]["absrel"], F(41, 85))
        self.assertEqual(self.absrel["sensor_only"]["delta"], F(3, 5))
        self.assertGreater(self.absrel["sensor_only"]["hamming"],
                           self.absrel["uniform_rgb"]["hamming"])

    def test_depth_assisted_best(self):
        self.assertEqual(self.absrel["semantic_depth"]["hamming"], F(4, 19))
        self.assertEqual(self.absrel["semantic_depth"]["absrel"], F(41, 255))
        self.assertLess(self.absrel["semantic_depth"]["absrel"],
                        self.absrel["semantic_rgb"]["absrel"])
        self.assertEqual(self.mode["semantic_depth"]["delta"], F(133, 170))

    def test_hidden_object_only_semantic_prior_sees(self):
        self.assertEqual(self.absrel["semantic_rgb"]["hidden"], F(5, 6))
        self.assertEqual(self.absrel["uniform_rgb"]["hidden"], 0)
        self.assertEqual(self.absrel["sensor_only"]["hidden"], 0)
        self.assertEqual(self.absrel["semantic_depth"]["hidden"],
                         self.absrel["semantic_rgb"]["hidden"])

    def test_grasp_semantic_beats_sensor_depth_no_gain(self):
        self.assertEqual(self.absrel["semantic_rgb"]["grasp"], F(20, 23))
        self.assertEqual(self.absrel["sensor_only"]["grasp"], F(3, 5))
        self.assertEqual(self.absrel["semantic_depth"]["grasp"],
                         self.absrel["semantic_rgb"]["grasp"])

    def test_pure_noise_sensor_is_ignored_exactly(self):
        res = c.evaluate_all(accuracy=F(1, 3))
        self.assertEqual(res["semantic_depth"], res["semantic_rgb"])

    def test_weak_sensor_hurts_delta_helps_absrel(self):
        res = c.evaluate_all(accuracy=F(1, 2))
        self.assertLess(res["semantic_depth"]["delta"], res["semantic_rgb"]["delta"])
        self.assertLess(res["semantic_depth"]["absrel"], res["semantic_rgb"]["absrel"])

    def test_sensor_absrel_threshold(self):
        # sensor AbsRel = (1-acc) * 41/34; beats semantic RGB (3/17)
        # only when acc > 35/41.
        for acc in (F(7, 10), F(4, 5)):
            res = c.evaluate_all(accuracy=acc)
            self.assertGreater(res["sensor_only"]["absrel"],
                               res["semantic_rgb"]["absrel"])
        res = c.evaluate_all(accuracy=F(9, 10))
        self.assertLess(res["sensor_only"]["absrel"], res["semantic_rgb"]["absrel"])

    def test_prior_mismatch_harms_hamming_not_absrel(self):
        reversed_prior = c.semantic_prior(affinity={1: [1, 2, 5], 2: [5, 2, 1]})
        res = c.evaluate_all(true_prior=reversed_prior)
        self.assertEqual(res["semantic_rgb"]["hamming"], F(61, 114))
        self.assertGreater(res["semantic_rgb"]["hamming"],
                           res["uniform_rgb"]["hamming"])
        self.assertEqual(res["semantic_rgb"]["absrel"],
                         res["uniform_rgb"]["absrel"])


class ProgramTest(unittest.TestCase):
    def test_tabletop_min_program(self):
        scene = c.tabletop_scene()
        self.assertEqual(len(scene), 11)
        self.assertEqual(c.min_program_length(scene), 3)
        self.assertEqual(c.greedy_program_length(scene), 3)

    def test_empty_and_single(self):
        self.assertEqual(c.min_program_length({}), 0)
        self.assertEqual(c.min_program_length({(1, 1, 1): 2}), 1)

    def test_pareto_k_boxes(self):
        scene = c.tabletop_scene()
        self.assertEqual([c.best_k_box_program(scene, k) for k in range(4)],
                         [(11, 6), (5, 3), (1, 1), (0, 0)])

    def test_census_distribution(self):
        dist, by_occ, gap, compression = c.program_length_census()
        self.assertEqual(sorted(dist.items()),
                         [(0, 1), (1, 54), (2, 537), (3, 1536), (4, 1434),
                          (5, 480), (6, 54)])
        self.assertEqual(sum(dist.values()), 4096)
        self.assertEqual(compression, F(137, 175))

    def test_greedy_optimal_on_census(self):
        _, _, gap, _ = c.program_length_census()
        self.assertEqual(gap, {0: 4096})

    def test_greedy_optimal_all_column_states_4col(self):
        self.assertEqual(c.greedy_gap_census(4), {0: 14641})

    def test_same_projection_program_lengths(self):
        lengths = c.same_projection_program_lengths(3)
        self.assertEqual(sorted(lengths.items()), [(2, 17), (3, 61), (4, 40), (5, 7)])
        self.assertEqual(sum(lengths.values()), 125)


if __name__ == "__main__":
    unittest.main()
