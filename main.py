import argparse

import torch.multiprocessing as mp
from environment.env import Environment


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the SchEdge simulator.")
    parser.add_argument(
        "--iterations", type=int, default=None,
        help="stop after N environment iterations (default: "
             "environment_config['max_iterations'], i.e. run until Ctrl+C)")
    args = parser.parse_args(argv)
    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations must be a positive integer")
    return args


if __name__ == '__main__':
    args = parse_args()
    mp.set_start_method("spawn")

    env = Environment()
    print("Running environment...")
    env.run(max_iterations=args.iterations)
