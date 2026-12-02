# Lab 4 · nanoinfer — Make a CPU inference engine fast with parallelism

## Goal

[`nanoinfer/student/engine.cc`](../../nanoinfer/student/engine.cc) is a CPU inference engine
that runs Qwen3 correctly in a single thread.

Your job: parallelize the forward pass of a single request. The generated
tokens and return statuses must remain unchanged (see §1.2). We recommend OpenMP.

---

## 1. Introduction

### 1.1 Build

Run all commands from the repository root.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # Debug is 5x slower
cmake --build build -j4
```

How to install the OpenMP runtime and what each `_ref` / `_student` binary does:
[`README.md`](../../nanoinfer/README.md).

### 1.2 Tests you must pass

```bash
ctest --test-dir build/nanoinfer --output-on-failure -L student
ctest --test-dir build/nanoinfer -L student -N    # list them
```

These tests must keep passing:

- `ProvidedEngineStudent`
  ([`test/test_provided_engine.cc`](../../nanoinfer/test/test_provided_engine.cc)): your
  engine against the token stream of Hugging Face's official Qwen3
  implementation (the `transformers` library). The answers are precomputed in
  [`test/data/engine_oracle.txt`](../../nanoinfer/test/data/engine_oracle.txt); no Python
  needed.
- `Scenario*` (four of them): your engine against the reference on common
  serving scenarios; the outputs must be identical.
  [`test/scenario_runner.cc`](../../nanoinfer/test/scenario_runner.cc) runs one scenario
  (`SingleTurn`, `LongSequence`, `MultiTurn`, `InterleavedSessions`) on the
  tiny model and prints one line per `generate` call: the status and the
  tokens.  It builds the engine with `n_threads = 4`.

  ```bash
  ./build/nanoinfer/scenario_runner_student --scenario MultiTurn
  ```

If your output differs from the reference, `nanoinfer_dump_ref` / `nanoinfer_dump_student` print
`pos token` per position and `nanoinfer_diff` reports the first position where
the two disagree ([`README.md`](../../nanoinfer/README.md#the-binaries)).

### 1.3 The benchmark you are graded on

```bash
python3 nanoinfer/bench/report.py \
    --ref build/nanoinfer/bench_ref \
    --student build/nanoinfer/bench_student \
    --model tiny:20260832 \
    --threads 4
```

`tiny` is a small model so the benchmark finishes quickly.
[`report.py`](../../nanoinfer/bench/report.py) prints the scoreboard:

```
agent     total_s    reference=...   student=...   ratio=1.00
prefill   ttft_ms    reference=...   student=...   ratio=1.00
decode    tok_s      reference=...   student=...   ratio=1.00
env       cores=...   rss_minus_weights_mb=...
# best ratio=1.00 (full marks at 2.00 @ --threads 4, lab4-tasks.md §1)
```

`ratio` measures speedup: reference time / student time for `agent` and
`prefill`, and student tokens/s / reference tokens/s for `decode`.

Before you change anything, every ratio is about 1. **You earn full marks if
all required tests pass and at least one of the three benchmark scenarios
achieves a speedup of 2.00× or more with `--threads 4`.** Grading always uses
`--threads 4`. `env` prints the machine setup.

---

## 2. Rules

- Change only files under [`nanoinfer/student/`](../../nanoinfer/student/). Only `engine.cc`
  is compiled; it may include headers you add in that directory. Keep the
  public interfaces unchanged, including
  [`include/nanoinfer/engine.h`](../../nanoinfer/include/nanoinfer/engine.h).
- No third-party libraries except the C++ standard library and OpenMP.
- CPU only.
- All tests must pass.

---

## 3. Parallelizing the forward pass

Start with the two TODOs in `engine.cc`:

- **TODO 1 — `matvec`:** split the output rows across threads.
- **TODO 2 — attention:** split the attention heads across threads.

The benchmark passes `--threads` to your engine as `EngineConfig::n_threads`.
Use this value to set the thread count explicitly in each OpenMP parallel region.

> Hint: turn on the profiling switch and `bench` reports how long each
> operator takes:

```bash
cmake -S . -B build-profile -DCMAKE_BUILD_TYPE=Release -DNANOINFER_PROFILE=ON
cmake --build build-profile -j4
./build-profile/nanoinfer/bench_ref --scenario decode --model tiny:20260832 --threads 4 --profile
./build-profile/nanoinfer/bench_ref --scenario agent  --model tiny:20260832 --threads 4 --profile
```

`bench_student` takes `--profile` just the same, and that is the one to look at
after you start changing things.

```bash
./build-profile/nanoinfer/bench_student --scenario decode --model tiny:20260832 --threads 4 --profile
```

Profile before and after each optimization. The bottleneck may change, so use
the latest profile to decide what to optimize next.

---

## 4. (Aside) Tips for going further

Once past 2.0, these can push it further. The scenario in parentheses is where
each may help.

- Cross-request KV-cache reuse (`agent`).
- Vectorized attention (`decode`, `prefill`).
- Batched prefill, GEMV to GEMM (`prefill`, `agent`).
- Tiled kernels (`prefill`).
