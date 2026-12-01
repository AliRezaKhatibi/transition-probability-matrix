"""Forward categorical diffusion illustration, not a trained D3PM."""
import numpy as np
from xvarna_markov import validate

n = 4
x = np.eye(n)[0]
for beta in np.linspace(.05,.35,12):
    q = validate((1-beta)*np.eye(n)+beta*np.ones((n,n))/n)
    x = x @ q
    print(f"beta={beta:.3f}: {x.round(5)}")
assert np.isclose(x.sum(),1)
