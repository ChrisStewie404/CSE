#!/usr/bin/env python3
"""Terminal chat client: talk to your own nanoinfer engine, ollama-style.

Single file, standard library only; copy it along with nanoinfer. It does one
thing: turn an OpenAI-compatible /chat/completions endpoint into a readable
terminal session:

    uv run python nanoinfer/tools/chat.py                                # interactive REPL, multi-turn
    uv run python nanoinfer/tools/chat.py explain virtual memory in one sentence   # one-shot, answer to stdout
    echo explain mmap | uv run python nanoinfer/tools/chat.py            # same, prompt from stdin

In one-shot mode stdout holds only the answer, so it can be piped; the stats
line goes to stderr.

It does not execute tool calls (that is `uv run python -m nanocoder.main`'s job);
it only displays the tool_calls the model emits so you can check the
server's <tool_call> parsing.

The server reads only the model / stream / messages / tools request fields
(nanoinfer/server/openai_api.cc:45), so no other knobs are offered here.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_BASE_URL = "http://127.0.0.1:8123/v1"
DEFAULT_MODEL = "qwen3-0.6b"


# ---------------------------------------------------------------- transport

def stream_chat(base_url, api_key, model, messages, timeout):
    """POST one streaming chat request and yield event pairs in arrival order.

    Event shapes:
      ("text", str)        a text delta, one per server chunk
      ("tool_call", dict)  one tool call with string keys name / arguments
      ("usage", dict)      the closing usage frame (prompt_tokens / completion_tokens)
      ("error", str)       an error the server reported in-stream; the stream ends after it

    nanoinferd sends each tool_call as one whole frame (openai_api.cc:240), so
    there is no OpenAI-style merging of argument fragments by index. Malformed
    frames are skipped so one bad JSON frame does not break the turn.

    Raises ChatError on connection failure or non-2xx HTTP; the caller shows
    it to the user.
    """
    payload = {"model": model, "messages": messages, "stream": True}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        method="POST",
    )
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace").strip()
        raise ChatError(f"server returned HTTP {e.code}" + (f": {body}" if body else ""))
    except urllib.error.URLError as e:
        raise ChatError(f"cannot reach {base_url} ({e.reason}); is the server running on that port?"
                        f"\n  ./build/nanoinfer/nanoinferd_student --model ... --port 8123"
                        f"\n  or point --base-url elsewhere")

    with resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue  # blank lines and keepalive comments
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                return
            try:
                frame = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(frame.get("error"), dict):
                yield ("error", frame["error"].get("message", "unknown error"))
                return
            if frame.get("usage"):
                yield ("usage", frame["usage"])
            for choice in frame.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    yield ("text", delta["content"])
                for call in delta.get("tool_calls") or []:
                    fn = call.get("function") or {}
                    yield ("tool_call", {"name": fn.get("name", ""),
                                         "arguments": fn.get("arguments", "")})


class ChatError(Exception):
    """Connection or protocol failure; the message is shown to the user as is."""


# ---------------------------------------------------------------- rendering

@dataclass
class TurnStats:
    """Timing and token counts of one turn; token counts are 0 without a
    usage frame.

    `interrupted` means the turn was cut by Ctrl-C before the usage frame, so
    token counts are 0 and only ttft is trustworthy."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: float = None
    wall_s: float = 0.0
    interrupted: bool = False

    def line(self):
        """One-line summary. Decode rate counts from the first token on,
        excluding prefill, for the same reason the server log reports ttft and
        decode separately: they are different bottlenecks."""
        parts = [f"prompt {self.prompt_tokens} tok"]
        if self.ttft_s is not None:
            parts.append(f"ttft {self.ttft_s:.2f}s")
        parts.append(f"gen {self.completion_tokens} tok")
        decode_s = self.wall_s - (self.ttft_s or 0.0)
        if self.completion_tokens > 1 and decode_s > 0:
            parts.append(f"{(self.completion_tokens - 1) / decode_s:.1f} tok/s")
        return " · ".join(parts)


def render_turn(events, out, dim=False):
    """Consume stream_chat() events, writing to `out` as they arrive; return
    (assistant message, stats).

    A tool_call is shown on its own line as `[tool_call name(args)]`, not
    executed. With `dim`, these non-model annotations get ANSI dim colour so
    they do not blend into the answer. The returned assistant message can be
    appended to messages for the next turn.

    Ctrl-C during generation is caught here: stop reading, return the partial
    text as this turn's answer and set stats.interrupted, so the context stays
    coherent after an interruption.
    """
    text = ""
    tool_calls = []
    stats = TurnStats()
    start = time.monotonic()

    try:
        for kind, payload in events:
            if kind == "text":
                if stats.ttft_s is None:
                    stats.ttft_s = time.monotonic() - start
                text += payload
                out.write(payload)
                out.flush()
            elif kind == "tool_call":
                tool_calls.append(payload)
                out.write(_paint(f"\n[tool_call {payload['name']}({payload['arguments']})]\n", dim))
                out.flush()
            elif kind == "usage":
                stats.prompt_tokens = payload.get("prompt_tokens", 0)
                stats.completion_tokens = payload.get("completion_tokens", 0)
            elif kind == "error":
                out.write(_paint(f"\n[server error: {payload}]\n", dim))
                out.flush()
    except KeyboardInterrupt:
        stats.interrupted = True
        events.close()  # close the generator, which also drops the open connection

    stats.wall_s = time.monotonic() - start
    message = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = [
            {"id": f"call_{i}", "type": "function", "function": c}
            for i, c in enumerate(tool_calls)
        ]
    return message, stats


def _paint(s, dim):
    return f"\033[2m{s}\033[0m" if dim else s


# ---------------------------------------------------------------- the two modes

HELP = """/bye          quit (same as Ctrl-D)
/clear        clear the context and start over
/stats        toggle the per-turn ttft / tok/s stats line
/help         this help"""


def repl(base_url, api_key, model, timeout, show_stats):
    """Interactive multi-turn session. Returns the exit code.

    Commands starting with `/` are handled locally, not sent to the model.
    Ctrl-C during generation only interrupts that turn and keeps the partial
    answer in the context; Ctrl-C / Ctrl-D at an empty prompt quits.
    """
    try:
        import readline  # noqa: F401  arrow-key history and line editing; importing is enough
    except ImportError:
        pass

    dim = sys.stdout.isatty()
    print(_paint(f"{model} @ {base_url} - /help for commands, /bye to quit", dim))
    messages = []

    while True:
        try:
            line = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not line:
            continue
        if line.startswith("/"):
            command = line.split()[0]
            if command in ("/bye", "/exit", "/quit"):
                return 0
            if command == "/clear":
                messages = []
                print(_paint("(context cleared)", dim))
            elif command == "/stats":
                show_stats = not show_stats
                print(_paint(f"(stats line {'on' if show_stats else 'off'})", dim))
            elif command in ("/help", "/?"):
                print(HELP)
            else:
                print(_paint(f"unknown command {command}; see /help", dim))
            continue

        messages.append({"role": "user", "content": line})
        try:
            events = stream_chat(base_url, api_key, model, messages, timeout)
            message, stats = render_turn(events, sys.stdout, dim)
        except ChatError as e:
            print(_paint(f"[{e}]", dim), file=sys.stderr)
            messages.pop()  # this turn was never sent; keep it out of the context
            continue

        print(_paint("\n[interrupted]", dim) if stats.interrupted else "")
        if show_stats and not stats.interrupted:
            print(_paint("  " + stats.line(), dim))
        messages.append(message)


def one_shot(prompt, base_url, api_key, model, timeout, show_stats):
    """Run one turn and exit: answer streams to stdout, stats line to stderr.
    Returns the exit code."""
    messages = [{"role": "user", "content": prompt}]
    try:
        events = stream_chat(base_url, api_key, model, messages, timeout)
        _, stats = render_turn(events, sys.stdout, dim=sys.stdout.isatty())
    except ChatError as e:
        print(f"chat.py: {e}", file=sys.stderr)
        return 1

    print(flush=True)  # flush the answer first so the stats line cannot land mid-answer when stdout is piped
    if stats.interrupted:
        return 130
    if show_stats:
        print(stats.line(), file=sys.stderr)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="chat.py", description="Terminal chat client for nanoinfer.")
    parser.add_argument("prompt", nargs="*",
                        help="one-shot mode when given; REPL when absent and stdin is a terminal.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL,
                        help=f"OpenAI-compatible endpoint (default {DEFAULT_BASE_URL})")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"model name, not checked by the server (default {DEFAULT_MODEL})")
    parser.add_argument("--api-key", default="none", help="Bearer token, not checked by the server")
    parser.add_argument("--timeout", type=float, default=120.0, help="per-turn timeout in seconds")
    parser.add_argument("--stats", action=argparse.BooleanOptionalAction, default=None,
                        help="per-turn ttft / tok/s stats line (on by default in REPL, off in one-shot)")
    args = parser.parse_args(argv)

    prompt = " ".join(args.prompt)
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()

    if prompt:
        return one_shot(prompt, args.base_url, args.api_key, args.model,
                        args.timeout, show_stats=bool(args.stats))
    return repl(args.base_url, args.api_key, args.model, args.timeout,
                show_stats=args.stats is not False)


if __name__ == "__main__":
    sys.exit(main())
