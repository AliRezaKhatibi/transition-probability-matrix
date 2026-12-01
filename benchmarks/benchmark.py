"""End-to-end benchmark, including validation and conversion overhead."""
import argparse
import json
import platform
import statistics
import time
import numpy as np
from xvarna_markov import from_weights, evolve, batch_step, available_backends

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", nargs="+", type=int, default=[32,128,512])
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.states+[args.batch,args.repeats,args.steps]) <= 0:
        parser.error("all sizes and repeats must be positive")
    rng = np.random.default_rng(42)
    rows = []
    for n in args.states:
        p = from_weights(rng.random((n,n)))
        b = rng.dirichlet(np.ones(n),size=args.batch)
        for label, fn in [
            ("evolve",lambda backend:evolve(p,b[0],args.steps,backend=backend)),
            ("batch",lambda backend:batch_step(p,b,backend=backend))]:
            reference = fn("numpy")
            for backend in available_backends():
                assert np.allclose(fn(backend),reference,atol=1e-10,rtol=1e-10)
                timings=[]
                for _ in range(args.repeats):
                    start=time.perf_counter()
                    fn(backend)
                    timings.append(time.perf_counter()-start)
                rows.append(dict(states=n,operation=label,backend=backend,
                    median_seconds=statistics.median(timings),samples_seconds=timings))
    print(json.dumps(dict(platform=platform.platform(),processor=platform.processor(),
        numpy=np.__version__,python=platform.python_version(),config=vars(args),results=rows),indent=2))
if __name__ == "__main__":
    main()
