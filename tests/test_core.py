import numpy as np
import pytest
from xvarna_markov import *
from xvarna_markov.analysis import absorbing, estimate, pagerank, simulate

P = [[.8,.2],[.3,.7]]

def test_mass_and_power():
    assert np.allclose(evolve(P,[1,0],2),[.7,.3])
    assert np.allclose(power(P,0),np.eye(2))
    assert np.allclose(trajectory(P,[1,0],100).sum(1),1)
    assert np.allclose(batch_step(P, np.eye(2)),P)

def test_stationary_and_periodicity():
    assert np.allclose(stationary(P),[.6,.4])
    result = iterate(P,[1,0])
    assert result.converged and np.allclose(result.distribution,[.6,.4])
    periodic = [[0,1],[1,0]]
    assert np.allclose(stationary(periodic),[.5,.5])
    assert not iterate(periodic,[1,0],max_steps=20).converged
    with pytest.raises(ValueError):
        stationary(np.eye(2))

@pytest.mark.parametrize("p", [[[1.1,-.1],[0,1]], [[.2,.2],[0,1]], [[float("nan")]], [[1,0]]])
def test_invalid(p):
    with pytest.raises(ValueError):
        validate(p)

def test_estimation_and_absorption():
    p,c = estimate([[0,1,1,0]],2)
    assert np.allclose(c,[[0,1],[1,1]])
    assert np.allclose(p,[[0,1],[.5,.5]])
    t, times, probs = absorbing([[.5,.5],[0,1]],[1])
    assert t == [0] and np.allclose(times,[2]) and np.allclose(probs,[[1]])
    with pytest.raises(ValueError):
        absorbing(np.eye(2),[1])

def test_weights_and_rank():
    assert np.allclose(from_weights([[0,0],[1,1]]),[[1,0],[.5,.5]])
    result = pagerank([[0,1],[1,0]])
    assert result.converged and np.allclose(result.distribution,[.5,.5])
    assert np.array_equal(simulate(P,[1,0],10),simulate(P,[1,0],10))
    with pytest.raises(ValueError):
        evolve(P,[1,0],-1)

def test_native_parity():
    if "rust" not in available_backends():
        pytest.skip("native extension not installed")
    rng = np.random.default_rng(42)
    p = from_weights(rng.random((16,16)))
    b = rng.dirichlet(np.ones(16),size=64)
    assert np.allclose(evolve(p,b[0],80,backend="rust"),evolve(p,b[0],80))
    assert np.allclose(batch_step(p,b,backend="rust"),batch_step(p,b))
