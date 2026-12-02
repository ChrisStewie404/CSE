# nanoinfer

A CPU inference engine for Qwen3 0.6B in C++, used for lab4. The assignment is
described in **[`docs/lab4-tasks.md`](../docs/lab4/lab4-tasks.md)**.

The lab starts with an engine that is **correct but single-threaded**. Your job is
to make it fast with parallelism.

From the **repository root**, with the OpenMP runtime installed (see below):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4
./build/nanoinfer/nanoinferd_ref --model tiny:20260832 --port 8123 &   # tiny: = random weights, nothing to download
python3 nanoinfer/tools/chat.py hello                            # one turn over the OpenAI API; gibberish, the weights are random
kill %1
```

Real weights, and the two clients that talk to the server: "Running on real
weights" below. The scoreboard you are graded on: `lab4-tasks.md` §1.

## Layout

| Path | What lives there |
| --- | --- |
| `include/nanoinfer/` | `engine.h` — the frozen contract every engine implements. `kernels.h` — the provided kernels (rms_norm / matvec / RoPE / softmax / SiLU); `src/kernels.cc` implements them, already vectorized (AVX2 / NEON matvec). Plus `model.h`, `tokenizer.h`, `chat_template.h`, `result.h`, `profile.h` (the timers behind `--profile`) |
| `src/` | Provided runtime: kernels, weight loading (mmap), tokenizer, chat template, tiny-model generator |
| `reference/engine.cc` | The baseline engine |
| `student/engine.cc` | **Your code.** Starts as a copy of `reference/engine.cc`; the only translation unit compiled into your engine. Headers you add next to it are yours too |
| `server/` | `nanoinferd` — an OpenAI-compatible HTTP server wrapped around any engine |
| `test/` | gtest suites: `test_provided_*.cc` (yours to pass), plus `scenario_runner.cc`, which replays a scenario so two engines can be diffed token by token |
| `data/` | `tiny-tokenizer.bin` — the vocabulary the `tiny:` model uses, trained once |
| `tools/` | `export.py` (Hugging Face weights → `.bin`), `chat.py` (terminal client), `nanoinfer_dump` / `nanoinfer_diff` (locate the first diverging token), `make_tiny_corpus.py` \| `make_tiny_tokenizer` (regenerate `data/tiny-tokenizer.bin`), `make_*_oracle.py` (regenerate the `test/data/*_oracle.txt` answers from Hugging Face `transformers`) |
| `bench/` | `main.cc` (the three scored scenarios) and `report.py` (the scoreboard). |

## Build and test

nanoinfer requires OpenMP to parallelize the engine, so a missing runtime fails
configure with `Could NOT find OpenMP`:

```bash
brew install libomp        # macOS. No -D flags needed afterwards; the build script asks brew
sudo apt install libgomp1  # Debian / Ubuntu. Ships with GCC, usually already present
```

Then, from the **repository root**:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # always Release — Debug is 5x slower
cmake --build build -j4
ctest --test-dir build/nanoinfer -L student --output-on-failure   # the tests you must keep passing (lab4-tasks.md §1.2)
```

## The binaries

Each tool is built twice, once per engine: `_ref` links `reference/`, `_student`
links `student/`. Same source, different engine behind it — and the two engines
ship with identical code, so before you change anything they behave identically too.

| Binary | What it is for |
| --- | --- |
| `bench_ref` / `bench_student` | Time the three scored scenarios; `bench/report.py` runs both and prints the ratio |
| `scenario_runner_ref` / `scenario_runner_student` | Emit the token stream for one scenario; `ctest` diffs the two byte for byte |
| `nanoinfer_dump_ref` / `nanoinfer_dump_student` | Dump `pos token` per position; feed both to `nanoinfer_diff` to find where you diverged |
| `nanoinferd_ref` / `nanoinferd_student` | Serve your engine over an OpenAI-compatible API — see below |

## Running on real weights

### 1. Get real weights

The repository does not contain weights (1.19 GB, gitignored) — you need to download them and export them to the engine's `.bin` format (via `export.py`).
This step needs the Python packages `torch` / `transformers` / `safetensors` /
`numpy` / `huggingface_hub`, which the root `pyproject.toml` keeps in the
`export` dependency group; `uv run --group export` installs them into `.venv`
on first use (the last one provides the `hf` command used below).

```bash
uv run --group export hf download Qwen/Qwen3-0.6B                  # ~1.5 GB, into ~/.cache/huggingface
# uv run --with socksio --group export hf download Qwen/Qwen3-0.6B   # same, when hf goes through ALL_PROXY=socks5://
S=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/)

uv run --group export python nanoinfer/tools/export.py --hf $S --out nanoinfer/test/data
# wrote nanoinfer/test/data/qwen3-0.6b.bin (1.19 GB)
# wrote nanoinfer/test/data/qwen3-tokenizer.bin (3.4 MB)
```

`export.py` only rearranges the layout; it does not change precision (bf16 on
disk in, bf16 on disk out).

### 2. Start the server

```bash
cmake --build build -j4 --target nanoinferd_ref
./build/nanoinfer/nanoinferd_ref \
    --model nanoinfer/test/data/qwen3-0.6b.bin \
    --tokenizer nanoinfer/test/data/qwen3-tokenizer.bin \
    --host 127.0.0.1 --port 8123 --threads 4 --max-tokens 512
# listening 127.0.0.1:8123
```

Start with `_ref`: it is the engine that always works. Once you have changed
`student/engine.cc`, swap `_ref` for `_student` — every flag stays the same.

| Flag | Meaning | Default |
| --- | --- | --- |
| `--model` | A `path.bin`, or `tiny:SEED` to generate random weights on the spot | required |
| `--tokenizer` | Required for `.bin` models. Ignored for `tiny:`, which always loads `data/tiny-tokenizer.bin` (path baked in at build time) | — |
| `--host` / `--port` | `--port 0` lets the kernel choose; the actual port is printed to stdout | `127.0.0.1` / `8080` |
| `--threads` | Engine thread count; set it to your physical core count. Ignored by `_ref`, which is single-threaded | `1` |
| `--max-tokens` | Cap on generated tokens per request | `512` |

### 3. Chat/Play with it

Two clients, pick one.

**`nanoinfer/tools/chat.py`**

```bash
python3 nanoinfer/tools/chat.py                        # interactive REPL, multi-turn, /help for commands
python3 nanoinfer/tools/chat.py explain virtual memory in one sentence   # single turn, answer to stdout, pipeable
```

**The nanoCoder TUI** — the full interface:

```bash
mkdir -p /tmp/nc-ws
uv run python -m nanocoder.tui \
    --base-url http://127.0.0.1:8123/v1 \
    --model qwen3-0.6b --api-key none \
    --workspace /tmp/nc-ws
```

The server does not check `--api-key`; any non-empty value will do. Replies
stream (the server sends SSE, the TUI renders it as it arrives). To avoid typing
the flags every time, put them in `./nanocoder.config.json`:

```json
{"model": "qwen3-0.6b", "base_url": "http://127.0.0.1:8123/v1", "api_key": "none"}
```

Plain `curl` works too. The call below is non-streaming, so `jq` can pull the
reply straight out; add `"stream": true` and you get raw SSE frames instead:

```bash
curl -s http://127.0.0.1:8123/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"Explain virtual memory in one sentence."}]}' \
  | jq -r '.choices[0].message.content'
```
