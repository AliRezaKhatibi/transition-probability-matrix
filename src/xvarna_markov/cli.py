import argparse
import json
from .core import stationary
from .engine import evolve, available_backends

def main():
    parser = argparse.ArgumentParser(description="XVARNA Markov computation")
    parser.add_argument("matrix", help="JSON file containing a square transition matrix")
    parser.add_argument("--initial", help="JSON array, e.g. '[1,0]'")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--backend", choices=["auto", "numpy", "rust"], default="auto")
    parser.add_argument("--stationary", action="store_true")
    args = parser.parse_args()
    with open(args.matrix, encoding="utf-8") as handle:
        matrix = json.load(handle)
    if args.stationary:
        result = stationary(matrix)
    else:
        if args.initial is None:
            parser.error("--initial is required unless --stationary is selected")
        result = evolve(matrix, json.loads(args.initial), args.steps, backend=args.backend)
    print(json.dumps({"distribution": result.tolist(), "available_backends": available_backends()}))

if __name__ == "__main__":
    main()
