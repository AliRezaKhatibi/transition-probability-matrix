import torch
from xvarna_markov import from_weights
from xvarna_markov.torch_ops import graph_diffusion

adj = [[1,1,0],[1,1,1],[0,1,1]]
p = torch.tensor(from_weights(adj),dtype=torch.float32)
features = torch.tensor([[1.,0.],[0.,0.],[0.,1.]],requires_grad=True)
h = graph_diffusion(features,p,10,restart=.2)
h.square().sum().backward()
print("Diffused features:", h.detach())
print("Gradient:", features.grad)
