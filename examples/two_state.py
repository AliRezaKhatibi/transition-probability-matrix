from xvarna_markov import stationary, trajectory
from xvarna_markov.analysis import simulate

p = [[0.8,0.2],[0.3,0.7]]
print("Stationary distribution:", stationary(p))
print("Probability evolution:", trajectory(p,[1,0],10))
print("Sample path:", simulate(p,[1,0],10,seed=42))
