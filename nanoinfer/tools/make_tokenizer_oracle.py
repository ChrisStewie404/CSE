#!/usr/bin/env python3
"""Produce tokenizer oracle vectors for a set of covering texts with HF's
tokenizer, for the C++ tests to compare against.

They are committed because ctest must not depend on a Python runtime: HF's
tokenization is computed once and stored as text; the C++ side reads the
file, so the test environment needs no transformers.

Usage:
  uv run --group export python nanoinfer/tools/make_tokenizer_oracle.py \
      --hf ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<rev> \
      --out nanoinfer/test/data/tokenizer_oracle.txt
"""
import argparse, sys
from pathlib import Path

from transformers import AutoTokenizer

# Covering texts: ASCII words, leading/multiple spaces, multi-line, digit runs,
# CJK, emoji, ChatML / reasoning special tokens, code, accented letters, other
# scripts.
TEXTS = [
    "Hello, world!",
    " leading space word",
    "line one\nline two\n",
    "1234567890",
    "你好，世界",
    "😀🎉👍",
    "<|im_start|>user\nHello<|im_end|>",
    "def foo(x):\n    return x + 1\n",
    "a    b",
    "a\tb",
    "Hello... World!!! (test) [brackets] {braces}",
    "3.14159, -42, 1e10",
    "I'm can't won't they've it's",
    "line1\r\nline2\r\n",
    "",
    " ",
    "word1  word2   word3",
    "Hello世界123",
    "café naïve résumé",
    "Привет мир",
    "مرحبا بالعالم",
    "<|endoftext|>",
    "https://example.com/path?q=1&x=2",
    "👨‍👩‍👧‍👦",
    "\"quoted string\" 'single quotes'",
    "<think>reasoning</think>answer",
    "<tool_call>{\"name\": \"f\"}</tool_call>",
]


def escape(text: str) -> str:
    """Escape text into one line of the oracle file. Order matters: escape
    backslashes first, or the backslashes inserted later get escaped again.
    Mirrors the unescape in test_provided_tokenizer.cc (\\n \\t \\r, rest
    verbatim)."""
    return (text.replace("\\", "\\\\")
                .replace("\n", "\\n")
                .replace("\t", "\\t")
                .replace("\r", "\\r"))


def check_chat_template(hf_dir: Path) -> int:
    """Cross-check render_chatml's hand-ported template: render the four
    inputs from test_provided_chat_template.cc with HF's apply_chat_template
    and compare byte for byte with the expected strings in the test.

    Whitespace inside the tools JSON is not compared: render_chatml copies
    the caller's tools_json into the <tools> block verbatim, while HF's Jinja
    `tojson` reformats it with json.dumps's default separators. That is the
    caller's serialization choice, not template structure, so only what the
    template controls is compared: separators, tags, and segment order.
    """
    tok = AutoTokenizer.from_pretrained(hf_dir)
    ok = True

    msgs1 = [{"role": "system", "content": "You are helpful."},
             {"role": "user", "content": "hi"}]
    out1 = tok.apply_chat_template(msgs1, tokenize=False,
                                    add_generation_prompt=True,
                                    enable_thinking=False)
    expect1 = ("<|im_start|>system\nYou are helpful.<|im_end|>\n"
               "<|im_start|>user\nhi<|im_end|>\n"
               "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    if out1 != expect1:
        print(f"MISMATCH plain conversation:\n  hf:       {out1!r}\n  expected: {expect1!r}")
        ok = False

    msgs2 = [{"role": "user", "content": "hi"}]
    out2 = tok.apply_chat_template(msgs2, tokenize=False,
                                    add_generation_prompt=False)
    expect2 = "<|im_start|>user\nhi<|im_end|>\n"
    if out2 != expect2:
        print(f"MISMATCH without generation prompt:\n  hf:       {out2!r}\n  expected: {expect2!r}")
        ok = False

    msgs3 = [{"role": "user", "content": "read foo.py"}]
    tools3 = [{"type": "function", "function": {"name": "read_file"}}]
    out3 = tok.apply_chat_template(msgs3, tools=tools3, tokenize=False,
                                    add_generation_prompt=True,
                                    enable_thinking=False)
    for needle in ("<|im_start|>system\n# Tools", "<tools>\n{", "</tools>", "<tool_call>"):
        if needle not in out3:
            print(f"MISMATCH tools block: missing {needle!r} in\n  {out3!r}")
            ok = False
    tail = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if not out3.endswith(tail):
        print(f"MISMATCH tools block: does not end with {tail!r}\n  got: {out3!r}")
        ok = False

    # system message + tools together: the system content must land in the
    # synthesized system segment before "# Tools". This is the common server
    # path (agent clients always send a system prompt with tools).
    msgs4 = [{"role": "system", "content": "You are helpful."},
             {"role": "user", "content": "read foo.py"}]
    tools4 = [{"type": "function", "function": {"name": "read_file"}}]
    out4 = tok.apply_chat_template(msgs4, tools=tools4, tokenize=False,
                                    add_generation_prompt=True,
                                    enable_thinking=False)
    sys_idx = out4.find("You are helpful.")
    tools_idx = out4.find("# Tools")
    if sys_idx == -1 or tools_idx == -1 or sys_idx >= tools_idx:
        print(f"MISMATCH system+tools ordering: system@{sys_idx} tools@{tools_idx}\n  got: {out4!r}")
        ok = False
    for needle in ("<|im_start|>system\nYou are helpful.\n\n# Tools", "<tools>\n{", "</tools>", "<tool_call>"):
        if needle not in out4:
            print(f"MISMATCH system+tools block: missing {needle!r} in\n  {out4!r}")
            ok = False
    if not out4.endswith(tail):
        print(f"MISMATCH system+tools block: does not end with {tail!r}\n  got: {out4!r}")
        ok = False

    if ok:
        print("chat template matches")
        return 0
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf", required=True, type=Path, help="HF checkpoint directory")
    ap.add_argument("--out", type=Path, help="output file path")
    ap.add_argument("--check-chat-template", action="store_true",
                     help="instead of writing vectors, cross-check render_chatml's template against HF")
    args = ap.parse_args()

    if args.check_chat_template:
        return check_chat_template(args.hf)
    if args.out is None:
        ap.error("--out is required unless --check-chat-template is given")

    tok = AutoTokenizer.from_pretrained(args.hf)
    lines = []
    for text in TEXTS:
        ids = tok.encode(text, add_special_tokens=False)
        lines.append(f"{' '.join(str(i) for i in ids)}\t{escape(text)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "# Oracle vectors: generated by make_tokenizer_oracle.py with HF's AutoTokenizer; committed.\n"
        "# Each line: <space-separated ids> TAB <text, with \\n \\t \\r \\\\ escaped>\n" +
        "\n".join(lines) + "\n")
    print(f"wrote {args.out} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
