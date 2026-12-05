"""Portable graph examples for the original Markov notebook."""
import numpy as np
from xvarna_markov.core import from_weights, iterate, stationary
import networkx as nx

ORIGINAL_EDGES = [[1,1],[1,2],[1,5],[2,2],[2,6],[2,3],[5,5],[5,6],[5,9],[6,6],[6,7],[6,10],[3,3],[3,7],[3,4],[7,7],[7,8],[7,11],[4,4],[4,8],[8,8],[8,12],[9,9],[9,10],[9,13],[10,10],[10,11],[10,14],[11,11],[11,12],[11,15],[12,12],[12,16],[13,13],[13,14],[14,14],[14,15],[15,15],[15,16],[16,16]]
def original_graph():
    g = nx.Graph()
    g.add_nodes_from(range(1, 17))
    g.add_edges_from(ORIGINAL_EDGES)
    return g

def graph_transition(graph, *, dangling="self"):
    """Use graph insertion order as a stable node-index mapping; count each loop once."""
    nodes = list(graph.nodes)
    a = nx.to_numpy_array(graph, nodelist=nodes, dtype=float, weight="weight")
    return nodes, from_weights(a, dangling=dangling)

def convergence_report(p, initial, *, tolerance=1e-10, max_steps=10000):
    result = iterate(p, initial, tolerance=tolerance, max_steps=max_steps)
    return result
