"""Train an unconditional two-state transition model on synthetic sequences."""
import torch
from xvarna_markov.torch_ops import transition_from_logits, propagate

torch.manual_seed(42)
truth = torch.tensor([[.85,.15],[.25,.75]])
source = torch.randint(0,2,(4000,))
target = torch.multinomial(truth[source],1).squeeze(1)
logits = torch.nn.Parameter(torch.zeros(2,2))
optimizer = torch.optim.Adam([logits],lr=.08)
for _ in range(150):
    optimizer.zero_grad()
    loss = torch.nn.functional.cross_entropy(logits[source],target)
    loss.backward()
    optimizer.step()
p = transition_from_logits(logits)
print("Learned transition:",p.detach())
print("Five-step distribution:",propagate(torch.tensor([1.,0.]),p,5).detach())
print("Training loss:",float(loss.detach()))
