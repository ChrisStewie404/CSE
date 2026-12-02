#!/usr/bin/env python3
"""Correctness oracle: load a nanoinfer .bin into Qwen3ForCausalLM from Hugging
Face's `transformers` library (abbreviated HF below) and run greedy decoding.

The input is our .bin rather than safetensors, so tiny and the real model
take the same code path and the .bin format itself is verified end to end.

Usage:
  uv run --group export python nanoinfer/tools/oracle.py --bin tiny.bin --prompt-ids 3,17,99,4 --n 32

  # Verify end to end that the .bin format loses nothing: run the same prompt
  # through HF from our .bin and from the original safetensors, assert
  # token-for-token equality.
  uv run --group export python nanoinfer/tools/oracle.py --bin qwen3-0.6b.bin \
      --prompt-ids 3872,374,264 --n 16 --compare-hf $HF_DIR
"""
import argparse, struct, sys
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


def read_bin(path: Path):
    """Read NIM1; return (cfg, {tensor name: torch tensor}, eos). Layout in
    model.h."""
    raw = path.read_bytes()
    assert raw[:4] == b"NIM1", "not a NIM1 file"
    (ver, n_layers, dim, n_heads, n_kv, head_dim, hidden, vocab,
     max_seq) = struct.unpack_from("<9I", raw, 4)
    eps, theta = struct.unpack_from("<2f", raw, 40)
    flags, n_eos = struct.unpack_from("<2I", raw, 48)
    eos = list(struct.unpack_from(f"<{n_eos}I", raw, 56))
    tied = bool(flags & 1)

    buf = np.frombuffer(raw, dtype=np.uint16, offset=256)
    off = 0

    def take(*shape):
        nonlocal off
        n = int(np.prod(shape))
        flat = buf[off:off + n]
        off += n
        # bf16 bits -> f32: shift left 16 and reinterpret
        f32 = (flat.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(f32.reshape(shape).copy())

    sd = {"model.embed_tokens.weight": take(vocab, dim)}
    for i in range(n_layers):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = take(dim)
        sd[p + "self_attn.q_proj.weight"] = take(n_heads * head_dim, dim)
        sd[p + "self_attn.k_proj.weight"] = take(n_kv * head_dim, dim)
        sd[p + "self_attn.v_proj.weight"] = take(n_kv * head_dim, dim)
        sd[p + "self_attn.q_norm.weight"] = take(head_dim)
        sd[p + "self_attn.k_norm.weight"] = take(head_dim)
        sd[p + "self_attn.o_proj.weight"] = take(dim, n_heads * head_dim)
        sd[p + "post_attention_layernorm.weight"] = take(dim)
        sd[p + "mlp.gate_proj.weight"] = take(hidden, dim)
        sd[p + "mlp.up_proj.weight"] = take(hidden, dim)
        sd[p + "mlp.down_proj.weight"] = take(dim, hidden)
    sd["model.norm.weight"] = take(dim)
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"] if tied else take(vocab, dim)
    assert off == len(buf), f"trailing bytes: used {off} of {len(buf)}"

    cfg = Qwen3Config(
        vocab_size=vocab, hidden_size=dim, intermediate_size=hidden,
        num_hidden_layers=n_layers, num_attention_heads=n_heads,
        num_key_value_heads=n_kv, head_dim=head_dim, rms_norm_eps=eps,
        rope_theta=theta, tie_word_embeddings=tied,
        max_position_embeddings=max_seq,
    )
    return cfg, sd, eos


def build_model(cfg: Qwen3Config, sd: dict) -> Qwen3ForCausalLM:
    """Build an empty Qwen3ForCausalLM and load the .bin weights into it."""
    model = Qwen3ForCausalLM(cfg)
    model.load_state_dict(sd)
    model.eval()
    return model


def run_greedy(model, prompt_ids: list[int], n: int, eos: list[int]) -> list[int]:
    """Greedy-generate up to n tokens, stopping at eos. The list excludes eos:
    per engine.h, EOS is only a stop signal and never enters the output."""
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        out = model.generate(
            input_ids, max_new_tokens=n, do_sample=False,
            eos_token_id=eos, pad_token_id=eos[0],
            use_cache=True,
        )
    gen = out[0, len(prompt_ids):].tolist()
    if gen and gen[-1] in eos:
        gen = gen[:-1]
    return gen


def run_topk_dump(model, prompt_ids: list[int], n: int, eos: list[int], top_k: int) -> None:
    """Greedy-generate position by position, printing `pos token logit
    top-k...` (space-separated id:logit) per step to stdout. This is the text
    format nanoinfer_dump output is compared against."""
    ids = list(prompt_ids)
    for pos in range(n):
        input_ids = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids).logits[0, -1]
        top = torch.topk(logits, top_k)
        tok = int(top.indices[0])
        row = [str(pos), str(tok), f"{float(top.values[0]):.4f}"]
        for i in range(top_k):
            row.append(f"{int(top.indices[i])}:{float(top.values[i]):.4f}")
        print(" ".join(row))
        if tok in eos:
            break
        ids.append(tok)


def compare_hf(model, prompt_ids: list[int], n: int, eos: list[int], hf_dir: Path) -> bool:
    """Run the same prompt greedily through (1) the model loaded from our
    .bin and (2) HF loading the original safetensors, comparing token by
    token. Both use float32: this verifies the .bin format, not the bf16
    numeric path."""
    from transformers import AutoModelForCausalLM
    hf_model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.float32)
    hf_model.eval()

    ours = run_greedy(model, prompt_ids, n, eos)
    theirs = run_greedy(hf_model, prompt_ids, n, eos)
    print(f"ours (.bin)      : {ours}")
    print(f"theirs (safetensors): {theirs}")
    return ours == theirs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, type=Path, help="nanoinfer .bin weights")
    ap.add_argument("--prompt-ids", required=True,
                     help="comma-separated prompt token ids, e.g. 3872,374,264")
    ap.add_argument("--n", type=int, default=32, help="max generated tokens")
    ap.add_argument("--top-k", type=int, default=0,
                     help=">0 prints top-k candidates per position instead (for comparing with nanoinfer_dump)")
    ap.add_argument("--compare-hf", type=Path, default=None,
                     help="also run the prompt from the original safetensors in this "
                          "directory and assert token-for-token equality with the .bin")
    args = ap.parse_args()
    prompt_ids = [int(x) for x in args.prompt_ids.split(",")]

    cfg, sd, eos = read_bin(args.bin)
    model = build_model(cfg, sd)

    if args.compare_hf:
        ok = compare_hf(model, prompt_ids, args.n, eos, args.compare_hf)
        print("compare-hf OK: token streams identical" if ok else "compare-hf MISMATCH")
        return 0 if ok else 1

    if args.top_k > 0:
        run_topk_dump(model, prompt_ids, args.n, eos, args.top_k)
    else:
        for tok in run_greedy(model, prompt_ids, args.n, eos):
            print(tok)
    return 0


if __name__ == "__main__":
    sys.exit(main())
