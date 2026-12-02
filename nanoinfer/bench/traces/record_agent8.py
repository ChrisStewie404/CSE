#!/usr/bin/env python3
"""Record a real nanoCoder session as the trace replayed by bench's agent
scenario.

It wraps the backend instead of parsing session_log's events.jsonl: that file
only holds incremental TextDelta / ToolCall / ToolResult events, and
rebuilding the exact messages the model saw from them means guessing the tool
message layout; a wrong guess silently skews the trace. bench replays exactly
those messages, so record them at the source.

Every LLM call in one agent run is one turn: a real coding agent calls the
model several times per task, and each prompt is the previous one plus the
assistant turn and tool results. That is the accumulating-history shape the
agent scenario benches.

Usage (plan_mode is nanoCoder's read-only mode; it blocks all file and shell
changes):
  uv run python nanoinfer/bench/traces/record_agent8.py --task "..." --out nanoinfer/bench/traces/agent8.json
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from nanocoder.bus import Bus  # noqa: E402
from nanocoder.config import load_config  # noqa: E402
from nanocoder.main import make_agent, run_cli  # noqa: E402


class RecordingBackend:
    """Wrap the real backend and store a copy of the messages it sees on every
    call.

    Agent._stream goes through backend.stream(), a generator that yields
    ("delta", text) chunks and returns the final assistant message via
    StopIteration.value. Forward it with `yield from`, which passes the return
    value through; `for ... in ...: yield` would drop it and the agent would
    get None and crash on the next step.

    __getattr__ passes the remaining attributes (last_metrics, model, ...)
    through to inner; Agent._after_backend_call reads backend.last_metrics.
    """

    def __init__(self, inner):
        self.inner = inner
        self.turns: list[list[dict]] = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _record(self, messages: list) -> None:
        """Store a deep copy; the agent later appends to the same list in place."""
        self.turns.append(json.loads(json.dumps(messages)))

    def stream(self, messages: list, tools: list):
        self._record(messages)
        return (yield from self.inner.stream(messages, tools))

    def step(self, messages: list, tools: list) -> dict:
        self._record(messages)
        return self.inner.step(messages, tools)


def to_trace(turns: list[list[dict]], want: int, source: str) -> dict:
    """Compress the per-turn full messages into flat messages plus turn
    boundary indices.

    Precondition: each turn's messages strictly extend the previous turn's
    (the agent only appends). It is checked per turn and fails loudly,
    because bench's prefix-reuse accounting depends on it.
    """
    turns = turns[:want]
    if len(turns) < want:
        raise SystemExit(
            f"recorded only {len(turns)} turns, need {want}. Rerecord with a task that takes more steps.")
    flat = turns[-1]
    turn_ends = []
    for i, t in enumerate(turns):
        if flat[:len(t)] != t:
            raise SystemExit(f"turn {i} is not a prefix of the last turn; trace shape violated")
        turn_ends.append(len(t))
    if turn_ends != sorted(set(turn_ends)):
        raise SystemExit(f"turn boundaries not strictly increasing: {turn_ends}")
    return {"source": source, "turn_ends": turn_ends, "messages": flat}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="task to give nanoCoder")
    ap.add_argument("--out", required=True, type=Path, help="output path")
    ap.add_argument("--turns", type=int, default=8, help="number of turns to keep")
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--config", default=None,
                    help="nanoCoder config file. Default uses load_config's discovery "
                         "(~/.config/nanocoder/config.json and ./nanocoder.config.json); "
                         "the latter is gitignored and usually absent in a worktree, so "
                         "when recording from a worktree point this at the main repo's copy.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if not cfg.get("model") or not cfg.get("base_url"):
        raise SystemExit(
            f"config lacks model or base_url (read from {args.config or 'default discovery path'}). "
            "Pass --config with a JSON holding model/base_url/api_key.")
    bus = Bus()
    agent = make_agent(str(REPO), bus, model=cfg.get("model"),
                       base_url=cfg.get("base_url"), api_key=cfg.get("api_key"),
                       max_steps=args.max_steps, plan_mode=True)
    rec = RecordingBackend(agent.backend)
    agent.backend = rec

    # plan_mode already blocks writes; approve everything so recording is unattended.
    asyncio.run(run_cli(agent, bus, args.task, approve=lambda tool, a: True))

    source = f"nanoCoder plan_mode, model={cfg.get('model')}, task={args.task!r}"
    trace = to_trace(rec.turns, args.turns, source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(trace, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    n_chars = sum(len(m.get("content") or "") for m in trace["messages"])
    print(f"wrote {args.out}: {len(trace['messages'])} messages, "
          f"turn boundaries {trace['turn_ends']}, about {n_chars} chars of content", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
