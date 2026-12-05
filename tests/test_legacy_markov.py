import networkx as nx
import numpy as np
from examples.legacy_markov import original_graph, graph_transition, convergence_report
from xvarna_markov.core import stationary

def test_original_graph():
    g = original_graph()
    nodes, p = graph_transition(g)
    assert (len(nodes), g.number_of_edges()) == (16, 40)
    expected = np.array([3,4,4,3,4,5,5,4,4,5,5,4,3,4,4,3], dtype=float)
    np.testing.assert_allclose(stationary(p), expected / expected.sum())
    result = convergence_report(p, p[0])
    assert result.converged
    np.testing.assert_allclose(result.distribution, stationary(p), atol=1e-8)

def test_general_graphs():
    for g in (nx.path_graph(5), nx.cycle_graph(4), nx.empty_graph(2)):
        nodes, p = graph_transition(g)
        assert np.all(p >= 0)
        np.testing.assert_allclose(p.sum(axis=1), 1)
    g = nx.Graph()
    g.add_nodes_from(["a", "b", "isolated"])
    g.add_edge("a", "a")
    g.add_edge("a", "b")
    nodes, p = graph_transition(g)
    assert nodes == ["a", "b", "isolated"]
    np.testing.assert_allclose(p, [[.5,.5,0],[1,0,0],[0,0,1]])

def test_periodic():
    _, p = graph_transition(nx.path_graph(2))
    result = convergence_report(p, [1,0], max_steps=20)
    assert not result.converged and result.iterations == 20
    np.testing.assert_allclose(stationary(p), [.5,.5])
