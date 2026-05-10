from __future__ import annotations

import argparse
from pathlib import Path

import requests


URLS = {
    "tinyshakespeare": [
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    ],
    "alice": [
        "https://www.gutenberg.org/cache/epub/11/pg11.txt",
    ],
    "pride_and_prejudice": [
        "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    ],
    "tinystories": [
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt",
    ],
}


def download_text(url: str, timeout: int = 120) -> str:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=list(URLS.keys()))
    parser.add_argument("--output_dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    target_dir = args.output_dir / args.dataset
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / "input.txt"

    texts = []
    for url in URLS[args.dataset]:
        try:
            txt = download_text(url)
            if txt.strip():
                texts.append(txt.strip())
                print(f"[ok] {url}")
        except Exception as e:
            print(f"[skip] {url} -> {e}")

    if not texts:
        raise RuntimeError("No data downloaded.")

    merged = "\n\n".join(texts) + "\n"
    output_path.write_text(merged, encoding="utf-8")
    print(f"Saved to {output_path}")
    print(f"Chars: {len(merged):,}")


if __name__ == "__main__":
    main()
