#!/usr/bin/env python3
"""Generate chat template oracle vectors with HF's apply_chat_template.

The oracle comes from transformers rather than a second copy of the template:
a hand-written oracle shares blind spots with the implementation under test.
The output is committed, so ctest needs no Python.

Output format: one block per case, starting with `=== case <name>`, then the
rendered text verbatim, ending with `=== end` (the text contains newlines, so
a one-line format will not do).
"""
import argparse, json, sys
from pathlib import Path

from transformers import AutoTokenizer

CASES = {
    # Key case: assistant with tool_calls, followed by a tool result.
    "assistant_tool_calls": {
        "messages": [
            {"role": "user", "content": "read a.py"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {
                    "name": "read_file", "arguments": {"path": "a.py"}}}]},
            {"role": "tool", "content": "contents"},
        ],
        "tools": [{"type": "function", "function": {
            "name": "read_file", "description": "read a file",
            "parameters": {"type": "object",
                           "properties": {"path": {"type": "string"}}}}}],
    },
    "assistant_two_tool_calls": {
        "messages": [
            {"role": "user", "content": "do both"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "a", "arguments": {}}},
                {"type": "function", "function": {"name": "b", "arguments": {"k": 1}}}]},
        ],
        "tools": None,
    },
    "assistant_text_then_tool_call": {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "let me look.", "tool_calls": [
                {"type": "function", "function": {"name": "a", "arguments": {}}}]},
        ],
        "tools": None,
    },
    # Full round trip: user -> assistant(tool_calls) -> tool -> assistant(text)
    # -> user (second turn). Covers the round-trip shape, an assistant+tool_calls
    # message that is neither last nor after the last user, and 2+ user turns.
    "full_round_trip": {
        "messages": [
            {"role": "user", "content": "read a.py"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {
                    "name": "read_file", "arguments": {"path": "a.py"}}}]},
            {"role": "tool", "content": "contents of a.py"},
            {"role": "assistant", "content": "a.py just prints hello."},
            {"role": "user", "content": "now read b.py"},
        ],
        "tools": [{"type": "function", "function": {
            "name": "read_file", "description": "read a file",
            "parameters": {"type": "object",
                           "properties": {"path": {"type": "string"}}}}}],
    },
    # user -> assistant(tool_calls) -> tool -> user -> assistant(tool_calls,
    # last). Forces last_query_index to pick the later user index, while the
    # last message is assistant+tool_calls.
    "two_user_turns_tool_call": {
        "messages": [
            {"role": "user", "content": "read a.py"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {
                    "name": "read_file", "arguments": {"path": "a.py"}}}]},
            {"role": "tool", "content": "contents of a.py"},
            {"role": "user", "content": "now read b.py"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {
                    "name": "read_file", "arguments": {"path": "b.py"}}}]},
        ],
        "tools": [{"type": "function", "function": {
            "name": "read_file", "description": "read a file",
            "parameters": {"type": "object",
                           "properties": {"path": {"type": "string"}}}}}],
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True, help="Qwen3 checkpoint directory")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.hf)
    chunks = []
    for name, case in CASES.items():
        text = tok.apply_chat_template(
            case["messages"], tools=case["tools"],
            tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        chunks.append(f"=== case {name}\n{text}\n=== end\n")
    Path(args.out).write_text("".join(chunks), encoding="utf-8")
    print(f"wrote {len(CASES)} cases to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
