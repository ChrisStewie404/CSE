#!/usr/bin/env python3
"""Pick tiny seeds and prompts offline that judge cleanly and actually
discriminate.

Once student adds threads / SIMD / blocking, float addition order changes
and logits shift by ~1e-6. Where top1 and top2 are nearly tied that is
enough to pick a different token, after which the whole stream diverges even
though nothing is wrong. Removing near-tie positions up front lets the
criterion be plain token-for-token equality.

All three filters are required:

1. Every step's top1/top2 gap >= --min-gap: blocks float noise.
2. Distinct tokens in the stream >= --min-distinct: blocks constant streams
   ("same token x32"), which barely discriminate; an implementation with RoPE
   misconfigured can land on the same fixed point.
3. The stream is not a repeat of the prompt's last token: blocks a fake
   engine that echoes the prompt's last token. Filter 2 alone does not catch
   it, since a stream that echoes for a few steps and then changes token has
   distinct >= 2.

Usage:
  uv run python nanoinfer/tools/pick_seed.py --write-tiny-bin build/nanoinfer/write_tiny_bin \
      --seeds 20260832-20260731 --prompt-ids 7 --prompt-ids 3,17,99,4 --n 32
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_engine_oracle import greedy_generation_with_min_logit_gap_reported  # noqa: E402
from oracle import build_model, read_bin  # noqa: E402


def parse_seeds(spec: str) -> list[int]:
    """Expand "a-b" into the closed range [a, b] and "a,b,c" into a list; the
    two forms may be mixed."""
    seeds: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return seeds


def write_tiny_bin(exe: Path, seed: int, out: Path) -> None:
    """Call the C++ write_tiny_bin to export this seed's tiny weights as a
    NIM1 .bin.

    make_tiny_weights is not reimplemented in Python: that would be a second
    definition of the tiny weights, and once the two drift the chosen seeds
    belong to a model that does not exist.
    """
    subprocess.run([str(exe), str(seed), str(out)], check=True)


def evaluate(model, prompt: list[int], n: int, eos: list[int]) -> dict:
    """Run greedy once and return the prompt's three discrimination metrics.

    gap is the minimum top1-top2 gap over all steps; distinct is the number
    of distinct tokens in the stream; echo is whether the stream repeats the
    prompt's last token.
    """
    gen, gap = greedy_generation_with_min_logit_gap_reported(model, prompt, n, eos)
    return {
        "gen": gen,
        "gap": gap,
        "distinct": len(set(gen)),
        "echo": bool(gen) and all(t == prompt[-1] for t in gen),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-tiny-bin", required=True, type=Path,
                    help="path to the built write_tiny_bin executable")
    ap.add_argument("--seeds", required=True,
                    help='seeds to search, e.g. "20260832-20260731" or "1,2,3"')
    ap.add_argument("--prompt-ids", action="append", required=True,
                    help="comma-separated prompt token ids; repeatable, one prompt each")
    ap.add_argument("--n", type=int, default=32, help="max generated tokens per prompt")
    ap.add_argument("--min-gap", type=float, default=0.01,
                    help="minimum top1-top2 logit gap per step, same as make_engine_oracle.py")
    ap.add_argument("--min-distinct", type=int, default=3,
                    help="minimum distinct tokens in the stream, blocks constant streams")
    args = ap.parse_args()

    prompts = [[int(x) for x in s.split(",")] for s in args.prompt_ids]

    print(f"# pick_seed.py: pass = gap >= {args.min_gap} and "
          f"distinct >= {args.min_distinct} and not echoing the last prompt token")
    print("# Each row: <seed> TAB <prompt ids> TAB <min gap> TAB <distinct> TAB <first 8 generated>")
    winners = 0
    with tempfile.TemporaryDirectory() as tmp:
        binpath = Path(tmp) / "tiny.bin"
        for seed in parse_seeds(args.seeds):
            write_tiny_bin(args.write_tiny_bin, seed, binpath)
            cfg, sd, eos = read_bin(binpath)
            model = build_model(cfg, sd)
            for prompt in prompts:
                m = evaluate(model, prompt, args.n, eos)
                if m["gap"] < args.min_gap or m["distinct"] < args.min_distinct or m["echo"]:
                    print(f"# rejected seed={seed} prompt={','.join(map(str, prompt))} "
                          f"gap={m['gap']:.4f} distinct={m['distinct']} echo={int(m['echo'])}",
                          file=sys.stderr)
                    continue
                winners += 1
                print(f"{seed}\t{','.join(map(str, prompt))}\t{m['gap']:.4f}\t"
                      f"{m['distinct']}\t{' '.join(map(str, m['gen'][:8]))}")
    print(f"# {winners} passed", file=sys.stderr)
    return 0 if winners else 1


if __name__ == "__main__":
    sys.exit(main())
