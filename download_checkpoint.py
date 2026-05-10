from __future__ import annotations

import argparse
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    r = requests.get(args.url, timeout=120)
    r.raise_for_status()
    args.output.write_bytes(r.content)

    print(f"Saved checkpoint to {args.output}")


if __name__ == "__main__":
    main()
