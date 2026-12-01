import numpy as np
import pytest
from xvarna_markov import evolve
def test_sparse():
    scipy = pytest.importorskip("scipy.sparse")
    from xvarna_markov.sparse import evolve_csr
    p = [[.8,.2],[.3,.7]]
    assert np.allclose(evolve_csr(scipy.csr_matrix(p),[1,0],20),evolve(p,[1,0],20))
def test_autograd():
    torch = pytest.importorskip("torch")
    from xvarna_markov.torch_ops import transition_from_logits, propagate, graph_diffusion
    logits = torch.tensor([[2.,0.],[0.,1.]],requires_grad=True)
    p = transition_from_logits(logits)
    x = propagate(torch.tensor([1.,0.]),p,3)
    assert torch.allclose(x.sum(),torch.tensor(1.))
    x[1].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert graph_diffusion(torch.ones(2,3),p,4).shape == (2,3)
