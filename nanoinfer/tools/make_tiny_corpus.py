#!/usr/bin/env python3
"""Prints the corpus the tiny tokenizer's merges are learned from, to stdout.

The corpus itself is not stored: every byte of it is assembled here out of
files already in the repository, so `make_tiny_tokenizer` can be re-run at any
time and the recipe stays reviewable as code rather than as a 30 KB blob.

It mirrors what the bench replays. bench/traces/agent8.json is an agent reading
nanoinfer's own sources and commenting in Chinese, so the corpus is that
trace's Chinese followed by this repository's English prose and C++, in roughly
the proportions the trace has (~19% non-ASCII here against the trace's 23%,
about half C++).

Usage, from the repository root:

    uv run python nanoinfer/tools/make_tiny_corpus.py \\
        | ./build/nanoinfer/make_tiny_tokenizer - nanoinfer/data/tiny-tokenizer.bin

Changing this file renumbers every tiny token id, which invalidates the
test/data oracles. Regenerate deliberately.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# (path, KB to take from the front). Truncation is by character, not token;
# the exact cut does not matter, the proportions do.
SOURCES = [
    ("README.md", 2),
    ("include/nanoinfer/engine.h", 3),
    ("src/tokenizer.cc", 6),
    ("reference/engine.cc", 6),
    ("src/model_loader.cc", 4),
]
TRACE_KB = 6


def trace_chinese() -> str:
    """The Chinese half of the recorded trace: its user and assistant turns
    whole, plus the CJK-bearing lines of the sources it quoted with the `cat
    -n` line numbers stripped back off."""
    trace = json.loads((ROOT / "bench/traces/agent8.json").read_text())
    out = []
    for msg in trace["messages"]:
        if msg["role"] in ("user", "assistant"):
            out.append(msg["content"])
            continue
        for line in msg["content"].split("\n"):
            line = re.sub(r"^\s*\d+\t", "", line)
            if any(ord(ch) > 0x2E80 for ch in line):
                out.append(line)
    return "\n".join(out)


def main() -> None:
    parts = [trace_chinese()[: TRACE_KB * 1024]]
    for path, kb in SOURCES:
        parts.append((ROOT / path).read_text()[: kb * 1024])
    corpus = "\n".join(parts)
    raw = corpus.encode()
    sys.stderr.write("corpus %d bytes, %.1f%% non-ASCII\n"
                     % (len(raw), 100 * sum(c >= 128 for c in raw) / len(raw)))
    sys.stdout.write(corpus)


if __name__ == "__main__":
    main()
