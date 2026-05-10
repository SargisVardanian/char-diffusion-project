from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import torch


SPECIAL_TOKENS = ["<pad>", "<mask>", "<bos>", "<eos>", "<unk>"]


def clean_text(text: str, lowercase: bool = True) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    if lowercase:
        text = text.lower()

    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\t": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    text = re.sub(r"[^\x0a\x20-\x7e]", " ", text)
    text = re.sub(r"[ ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def iter_chunks(path: Path, chunk_size: int = 2_000_000):
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            yield chunk


@dataclass
class CharTokenizer:
    token_to_id: Dict[str, int]
    id_to_token: List[str]
    lowercase: bool = True

    @classmethod
    def build_from_file(
        cls,
        path: Path,
        lowercase: bool = True,
        chunk_size: int = 2_000_000,
    ) -> tuple["CharTokenizer", int, int]:
        charset = set()
        total_raw_chars = 0
        total_tokens = 0

        for chunk in iter_chunks(path, chunk_size=chunk_size):
            total_raw_chars += len(chunk)
            cleaned = clean_text(chunk, lowercase=lowercase)
            charset.update(cleaned)
            total_tokens += len(cleaned)

        vocab = list(SPECIAL_TOKENS) + sorted(charset)
        token_to_id = {tok: i for i, tok in enumerate(vocab)}
        tokenizer = cls(token_to_id=token_to_id, id_to_token=vocab, lowercase=lowercase)
        return tokenizer, total_raw_chars, total_tokens

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def mask_id(self) -> int:
        return self.token_to_id["<mask>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode_chunk(self, text: str) -> torch.Tensor:
        cleaned = clean_text(text, lowercase=self.lowercase)
        ids = [self.token_to_id.get(ch, self.unk_id) for ch in cleaned]
        return torch.tensor(ids, dtype=torch.int32)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        cleaned = clean_text(text, lowercase=self.lowercase)
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.token_to_id.get(ch, self.unk_id) for ch in cleaned)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        out = []
        for idx in ids:
            tok = self.id_to_token[int(idx)]
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            out.append(tok)
        return "".join(out)

    def save(self, path: Path) -> None:
        payload = {
            "tokenizer_type": "char",
            "representation": "external_char_tokens",
            "id_to_token": self.id_to_token,
            "lowercase": self.lowercase,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        id_to_token = payload["id_to_token"]
        token_to_id = {tok: i for i, tok in enumerate(id_to_token)}
        return cls(
            token_to_id=token_to_id,
            id_to_token=id_to_token,
            lowercase=bool(payload.get("lowercase", True)),
        )


class ShardWriter:
    def __init__(self, out_dir: Path, prefix: str, shard_size: int):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_size = shard_size
        self.buffer: list[torch.Tensor] = []
        self.buffer_tokens = 0
        self.shard_index = 0
        self.total_tokens = 0

        self.out_dir.mkdir(parents=True, exist_ok=True)

    def add_tensor(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return

        start = 0
        while start < x.numel():
            free = self.shard_size - self.buffer_tokens
            take = min(free, x.numel() - start)

            piece = x[start:start + take].contiguous()
            self.buffer.append(piece)
            self.buffer_tokens += int(piece.numel())
            self.total_tokens += int(piece.numel())
            start += take

            if self.buffer_tokens >= self.shard_size:
                self.flush()

    def flush(self) -> None:
        if self.buffer_tokens == 0:
            return

        shard = torch.cat(self.buffer, dim=0)
        path = self.out_dir / f"{self.prefix}_{self.shard_index:05d}.pt"
        torch.save(shard, path)

        print(f"saved {path.name}: {len(shard):,} tokens")

        self.shard_index += 1
        self.buffer = []
        self.buffer_tokens = 0

    def finalize(self) -> None:
        self.flush()


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--train_frac", type=float, default=0.99)
    parser.add_argument("--lowercase", action="store_true")
    parser.add_argument("--chunk_size", type=int, default=2_000_000)
    parser.add_argument("--train_shard_size", type=int, default=20_000_000)
    parser.add_argument("--val_shard_size", type=int, default=10_000_000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Building tokenizer and counting tokens...")
    tokenizer, total_raw_chars, total_tokens = CharTokenizer.build_from_file(
        path=args.input,
        lowercase=args.lowercase,
        chunk_size=args.chunk_size,
    )
    tokenizer.save(args.output_dir / "tokenizer.json")
    print(f"Vocab size: {tokenizer.vocab_size}")
    print(f"Total tokens after cleaning: {total_tokens:,}")

    train_cutoff = int(total_tokens * args.train_frac)
    print(f"Train cutoff token index: {train_cutoff:,}")

    train_writer = ShardWriter(
        out_dir=args.output_dir / "train_shards",
        prefix="train_shard",
        shard_size=args.train_shard_size,
    )
    val_writer = ShardWriter(
        out_dir=args.output_dir / "val_shards",
        prefix="val_shard",
        shard_size=args.val_shard_size,
    )

    print("[2/4] Encoding and streaming into shards...")
    seen_tokens = 0

    for i, raw_chunk in enumerate(iter_chunks(args.input, chunk_size=args.chunk_size), start=1):
        enc = tokenizer.encode_chunk(raw_chunk)
        n = int(enc.numel())

        if n == 0:
            continue

        chunk_train_end = max(0, min(n, train_cutoff - seen_tokens))

        if chunk_train_end > 0:
            train_writer.add_tensor(enc[:chunk_train_end])

        if chunk_train_end < n:
            val_writer.add_tensor(enc[chunk_train_end:])

        seen_tokens += n
        print(f"  chunk {i}: tokens={n:,}, cumulative={seen_tokens:,}")

    print("[3/4] Finalizing shard files...")
    train_writer.finalize()
    val_writer.finalize()

    # Для совместимости и быстрой валидации ещё соберём один val_ids.pt,
    # но train целиком НЕ собираем.
    print("[4/4] Building val_ids.pt from val shards...")
    val_shard_paths = sorted((args.output_dir / "val_shards").glob("val_shard_*.pt"))
    val_tensors = [torch.load(p) for p in val_shard_paths]
    val_ids = torch.cat(val_tensors, dim=0) if val_tensors else torch.empty(0, dtype=torch.int32)
    torch.save(val_ids, args.output_dir / "val_ids.pt")

    meta = {
        "tokenizer_type": "char",
        "representation": "external_char_tokens",
        "num_raw_characters": total_raw_chars,
        "num_tokens": total_tokens,
        "num_train_tokens": train_writer.total_tokens,
        "num_val_tokens": val_writer.total_tokens,
        "vocab_size": tokenizer.vocab_size,
        "pad_id": tokenizer.pad_id,
        "mask_id": tokenizer.mask_id,
        "bos_id": tokenizer.bos_id,
        "eos_id": tokenizer.eos_id,
        "unk_id": tokenizer.unk_id,
        "lowercase": args.lowercase,
        "chunk_size": args.chunk_size,
        "train_shard_size": args.train_shard_size,
        "val_shard_size": args.val_shard_size,
        "num_train_shards": train_writer.shard_index,
        "num_val_shards": val_writer.shard_index,
        "space_id": tokenizer.token_to_id.get(" ", -1),
        "newline_id": tokenizer.token_to_id.get("\n", -1),
        "boundary_ids": [
            tokenizer.token_to_id[ch]
            for ch in [" ", "\n", ".", ",", "!", "?", ";", ":", "-", "(", ")", "[", "]", "{", "}", "\"", "'"]
            if ch in tokenizer.token_to_id
        ],
    }
    save_json(args.output_dir / "meta.json", meta)

    print(f"\nSaved to {args.output_dir}")
    print(f"Train tokens: {train_writer.total_tokens:,}")
    print(f"Val tokens:   {val_writer.total_tokens:,}")
    print(f"Train shards: {train_writer.shard_index}")
    print(f"Val shards:   {val_writer.shard_index}")


if __name__ == "__main__":
    main()
