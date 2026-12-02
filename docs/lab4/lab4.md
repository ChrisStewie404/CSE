# Lab 4: Make nanoinfer fast with parallelism

In Lab 4, you will parallelize a CPU inference engine for Qwen3. The initial
code is correct but single-threaded. See the [Lab 4 tasks](lab4-tasks.md) for
the implementation requirements, build commands and tests.

Students edit files under `nanoinfer/student/`. Only `engine.cc` is compiled;
it may include headers you add in that directory.

## Get Lab 4 once

Commit your completed Lab 3 work, then merge the Lab 4 release into the same
working branch:

```sh
git add nanoraft/src/raft.cc
git commit -m "Complete Lab3"
git fetch https://ipads.sjtu.edu.cn:1312/lab/cse-2026-fall.git lab4
git merge FETCH_HEAD
```

If your Lab 3 work is already committed, skip the first two commands. Keep
your previous implementations when resolving merge conflicts. If the Lab 4
files are already present, skip the fetch and merge.

## Development container

You can reuse your Lab 3 container. From the host terminal, start it with:

```sh
docker start -ai cse-2026-lab3
```

If it is already running, open another shell with:

```sh
docker exec -it cse-2026-lab3 bash
```

Use your existing container name if it differs from `cse-2026-lab3`.

To create a separate Lab 4 container, run these commands on the host from
the course repository root:

```sh
docker pull chilsome/cse-2026-lab1:20260918
docker tag chilsome/cse-2026-lab1:20260918 cse-2026-lab4
```

**macOS / WSL Ubuntu (Bash or Zsh):**

```sh
docker run --name cse-2026-lab4 -it \
  -v "$PWD:/work" \
  -w /work \
  cse-2026-lab4 bash
```

**Windows PowerShell:**

```powershell
docker run --name cse-2026-lab4 -it -v "${PWD}:/work" -w /work cse-2026-lab4 bash
```

Lab 4 uses the same image as previous labs and does not require FUSE.
The repository is mounted at `/work`. Run the task guide's build and test
commands inside the container from that directory, using `build/` for the
build output.

## Handin

Follow the [task guide](lab4-tasks.md) for correctness tests, performance
evaluation and grading. After completing the lab, run the following command
from the repository root, replacing `YOUR_STUDENT_ID` with your student ID:

```sh
sh scripts/lab4/handin.sh YOUR_STUDENT_ID
```

The script creates `handin-lab4-YOUR_STUDENT_ID.tgz`. It contains
`nanoinfer/student/engine.cc` and any headers you added under
`nanoinfer/student/`. Keep build outputs outside this source directory.

Check the archive before submitting:

```sh
tar -tzf handin-lab4-YOUR_STUDENT_ID.tgz
```

Submit the archive as instructed by the course. If a file with the same name
already exists, rename it before running `handin.sh` again.