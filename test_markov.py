import unittest

import numpy as np

from markov import distribution_after, iterate_distribution, transition_matrix


class MarkovTests(unittest.TestCase):
    def test_path_and_cycle(self):
        nodes = list(range(1, 17))
        path = [(i, i + 1) for i in range(1, 16)]
        for edges in (path, path + [(16, 1)]):
            P = transition_matrix(nodes, edges)
            np.testing.assert_allclose(P.sum(axis=1), 1)
            self.assertTrue(np.all(P >= 0))
        np.testing.assert_allclose(transition_matrix(nodes, path)[0, 1], 1)

    def test_labels_isolation_and_self_loops(self):
        P = transition_matrix(["a", "b", "isolated"], [("a", "a"), ("a", "b"), ("b", "a")])
        np.testing.assert_allclose(P, [[.5, .5, 0], [1, 0, 0], [0, 0, 1]])

    def test_grid_stationary(self):
        nodes = list(range(1, 17))
        edges = [(i, i) for i in nodes]
        edges += [(i, i+1) for i in nodes if i % 4]
        edges += [(i, i+4) for i in range(1, 13)]
        P = transition_matrix(nodes, edges)
        A = (P > 0).astype(float)
        expected = A.sum(axis=1) / A.sum()
        p0 = np.eye(16)[0]
        p, steps, converged = iterate_distribution(P, p0)
        self.assertTrue(converged)
        np.testing.assert_allclose(p, expected, atol=1e-9)
        np.testing.assert_allclose(p @ P, p, atol=1e-10)
        self.assertAlmostEqual(float(p.sum()), 1)
        self.assertLess(steps, 10000)

    def test_periodic_chain_stops(self):
        P = transition_matrix([1, 2], [(1, 2)])
        p, steps, converged = iterate_distribution(P, [1, 0], max_steps=5)
        self.assertFalse(converged)
        self.assertEqual(steps, 5)
        np.testing.assert_allclose(p, [0, 1])

    def test_stationary_initial_state(self):
        P = transition_matrix([1, 2], [(1, 2)])
        p, steps, converged = iterate_distribution(P, [.5, .5])
        self.assertTrue(converged)
        self.assertEqual(steps, 0)
        np.testing.assert_allclose(p, [.5, .5])

    def test_matrix_powers(self):
        P = transition_matrix([1, 2], [(1, 2)])
        np.testing.assert_allclose(distribution_after(P, [1, 0], 0), [1, 0])
        np.testing.assert_allclose(distribution_after(P, [1, 0], 3), [0, 1])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            transition_matrix([1, 1], [])
        with self.assertRaises(ValueError):
            transition_matrix([1], [(1, 2)])
        with self.assertRaises(ValueError):
            distribution_after([[.2]], [1], 1)
        with self.assertRaises(ValueError):
            distribution_after([[1]], [.5], 1)
        with self.assertRaises(ValueError):
            iterate_distribution([[1]], [1], max_steps=-1)


if __name__ == "__main__":
    unittest.main()
