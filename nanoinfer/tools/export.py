#!/usr/bin/env python3
"""HF Qwen3 safetensors -> nanoinfer NIM1 weights + NIT1 tokenizer.

Layout only, no precision change: bf16 on disk in, bf16 on disk out.
Inference is memory-bandwidth bound, so reading half the bytes of fp32 is
itself a speedup.

Usage:
  uv run --group export python nanoinfer/tools/export.py \
      --hf ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<rev> \
      --out nanoinfer/test/data
"""
import argparse, json, struct, sys, unicodedata
from pathlib import Path

import torch
from safetensors import safe_open

HEADER_BYTES = 256
TOK_HEADER_BYTES = 64


def _bf16_bytes(t):
    """Return an HF tensor as its raw bf16 bits, a uint16 array (no precision
    change)."""
    assert t.dtype == torch.bfloat16, t.dtype
    return t.contiguous().view(dtype=torch.uint16).numpy()


def export_weights(hf_dir: Path, out: Path) -> None:
    cfg = json.loads((hf_dir / "config.json").read_text())
    gen = json.loads((hf_dir / "generation_config.json").read_text())
    eos = gen["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    # eos ids must fit in the 256-byte header (model_loader.cc rejects > 50).
    assert len(eos) <= 50, eos

    n_layers = cfg["num_hidden_layers"]
    tied = bool(cfg["tie_word_embeddings"])

    with safe_open(hf_dir / "model.safetensors", framework="pt") as f:
        def g(name):
            return f.get_tensor(name)

        # Verify tied embeddings (measured: identical SHA1). The assert keeps a
        # different checkpoint from silently degrading into two distinct weights.
        if tied:
            a = g("model.embed_tokens.weight")
            b = g("lm_head.weight")
            assert a.shape == b.shape and (a == b).all(), \
                "tie_word_embeddings=true but lm_head != embed_tokens"

        head = bytearray(HEADER_BYTES)
        head[0:4] = b"NIM1"
        vals = [1, n_layers, cfg["hidden_size"], cfg["num_attention_heads"],
                cfg["num_key_value_heads"], cfg["head_dim"],
                cfg["intermediate_size"], cfg["vocab_size"],
                cfg["max_position_embeddings"]]
        struct.pack_into("<9I", head, 4, *vals)
        struct.pack_into("<2f", head, 40, cfg["rms_norm_eps"], cfg["rope_theta"])
        struct.pack_into("<I", head, 48, 1 if tied else 0)
        struct.pack_into("<I", head, 52, len(eos))
        struct.pack_into(f"<{len(eos)}I", head, 56, *eos)

        path = out / "qwen3-0.6b.bin"
        with open(path, "wb") as w:
            w.write(head)
            w.write(_bf16_bytes(g("model.embed_tokens.weight")).tobytes())
            for i in range(n_layers):
                p = f"model.layers.{i}."
                for name in ["input_layernorm.weight",
                             "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                             "self_attn.v_proj.weight", "self_attn.q_norm.weight",
                             "self_attn.k_norm.weight", "self_attn.o_proj.weight",
                             "post_attention_layernorm.weight",
                             "mlp.gate_proj.weight", "mlp.up_proj.weight",
                             "mlp.down_proj.weight"]:
                    w.write(_bf16_bytes(g(p + name)).tobytes())
            w.write(_bf16_bytes(g("model.norm.weight")).tobytes())
            if not tied:
                w.write(_bf16_bytes(g("lm_head.weight")).tobytes())
    print(f"wrote {path} ({path.stat().st_size / 1e9:.2f} GB)")


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's 256-printable-character map: raw byte -> the single unicode
    character used to encode it. Every token string in HF's byte-level BPE
    vocab is built from this map, not from raw bytes, so export must invert
    it."""
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _unicode_category_ranges(is_member) -> list[tuple[int, int]]:
    """Compress the code points satisfying is_member(cp) into closed ranges:
    scan 0..0x10FFFF and merge consecutive hits into [lo, hi]. The result is
    sorted by lo and non-overlapping, which the C++ binary search (in_ranges
    in tokenizer.cc) relies on."""
    ranges: list[tuple[int, int]] = []
    lo = None
    for cp in range(0x110000):
        if is_member(cp):
            if lo is None:
                lo = cp
        elif lo is not None:
            ranges.append((lo, cp - 1))
            lo = None
    if lo is not None:
        ranges.append((lo, 0x10FFFF))
    return ranges


def export_tokenizer(hf_dir: Path, out: Path) -> None:
    """Read tokenizer.json and rewrite it as NIT1: restore the byte-level
    vocab to raw bytes, turn merge string pairs into id triples, put every
    added_token into the special table regardless of its `special` flag
    (<think> / <tool_call> must match as atomic tokens too, which is how HF's
    encode treats added_tokens), and scan unicodedata for the letter/number
    range tables."""
    tok = json.loads((hf_dir / "tokenizer.json").read_text())
    model = tok["model"]
    vocab: dict[str, int] = model["vocab"]  # encoded string -> id
    merges = model["merges"]                # [[a, b], ...] or "a b" strings
    added = tok.get("added_tokens", [])

    vocab_size = json.loads((hf_dir / "config.json").read_text())["vocab_size"]

    byte_encoder = _bytes_to_unicode()                       # raw byte -> encoded char
    byte_decoder = {c: b for b, c in byte_encoder.items()}   # encoded char -> raw byte

    def decode_piece(piece: str) -> bytes:
        return bytes(byte_decoder[c] for c in piece)

    # id -> raw bytes. vocab_size (151936) exceeds the number of real tokens
    # (151643 base + 26 added = 151669); the tail is padded with empty strings.
    tokens: list[bytes] = [b""] * vocab_size
    for piece, tid in vocab.items():
        assert tid < vocab_size, (piece, tid)
        tokens[tid] = decode_piece(piece)

    specials: list[tuple[int, bytes]] = []
    for t in added:
        raw = t["content"].encode("utf-8")
        assert t["id"] < vocab_size, t
        tokens[t["id"]] = raw
        specials.append((t["id"], raw))

    # byte_to_id[256]: each raw byte is itself a token; look up the id of its
    # encoded character.
    byte_to_id = [vocab[byte_encoder[b]] for b in range(256)]

    # merges: string pair -> id triple; file index is the rank (lower wins,
    # matching tokenizer.cc's read order).
    merge_triples: list[tuple[int, int, int]] = []
    for m in merges:
        a, b = m.split(" ") if isinstance(m, str) else m
        merge_triples.append((vocab[a], vocab[b], vocab[a + b]))

    letters = _unicode_category_ranges(
        lambda cp: unicodedata.category(chr(cp))[0] == "L")
    numbers = _unicode_category_ranges(
        lambda cp: unicodedata.category(chr(cp))[0] == "N")

    path = out / "qwen3-tokenizer.bin"
    with open(path, "wb") as w:
        head = bytearray(TOK_HEADER_BYTES)
        head[0:4] = b"NIT1"
        struct.pack_into("<I", head, 4, 1)  # version
        struct.pack_into("<5I", head, 8, len(tokens), len(merge_triples),
                          len(specials), len(letters), len(numbers))
        w.write(head)
        for tid in byte_to_id:
            w.write(struct.pack("<I", tid))
        for t in tokens:
            w.write(struct.pack("<I", len(t)))
            w.write(t)
        for left, right, merged in merge_triples:
            w.write(struct.pack("<3I", left, right, merged))
        for tid, raw in specials:
            w.write(struct.pack("<I", tid))
            w.write(struct.pack("<I", len(raw)))
            w.write(raw)
        for lo, hi in letters:
            w.write(struct.pack("<2I", lo, hi))
        for lo, hi in numbers:
            w.write(struct.pack("<2I", lo, hi))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf", required=True, type=Path, help="HF checkpoint directory")
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    export_weights(args.hf, args.out)
    export_tokenizer(args.hf, args.out)


if __name__ == "__main__":
    sys.exit(main())
