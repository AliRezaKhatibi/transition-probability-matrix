"""XVARNA Markov engine."""
from .core import validate, from_weights, power, stationary, iterate, trajectory, IterationResult
from .engine import evolve, batch_step, available_backends

__version__ = "0.1.0"
__all__ = ["validate", "from_weights", "power", "stationary", "iterate",
           "trajectory", "IterationResult", "evolve", "batch_step", "available_backends"]
