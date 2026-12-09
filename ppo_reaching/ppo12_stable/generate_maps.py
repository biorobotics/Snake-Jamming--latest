"""Reuse the existing endpoint-checked rectangular-map generator with PPO1.2 settings."""
import argparse
import json
from pathlib import Path
from bootstrap import DEFAULT_CONFIG, read_config
from map_generator import generate_maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    scenes = generate_maps(read_config(args.config), args.count, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(seed=args.seed, scenes=scenes), indent=2) + "\n")
    print(f"Saved {len(scenes)} endpoint-checked maps to {args.out}")


if __name__ == "__main__":
    main()
