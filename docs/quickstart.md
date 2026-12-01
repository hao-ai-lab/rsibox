# Quick Start

Get an `rsipod` live sandbox running, hot-reload a function between steps, run live execution checks, and roll back cleanly. Requires Python 3.11+.

## Install

```bash
git clone https://github.com/hao-ai-lab/rsipod.git && cd rsipod
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
```

*(Without installing the package, prefix commands with `PYTHONPATH=core/livelab python3 -m rsipod`.)*

---

## Option A: No GPU (30 seconds)

Run preflight diagnostics and the CPU sandbox verification suite, then drive a multi-rank `sglang` toy box end to end:

```bash
# 1. Verify core runtime and discovered engine adapters (no GPUs required)
rsipod doctor
rsipod conformance toy

# 2. Start a live sglang toy box and point client commands at its box file
rsipod up --launcher local --lab sglang --state /tmp/box1
export RSIPOD=/tmp/box1/box.json
rsipod wait

# 3. Fetch the live module, make a 1-line edit, and hot-reload it in place
rsipod source adapter.fixture.toysgl.srt.layers.sampler > /tmp/sampler.py
sed -i.bak 's/return best/return (best + 1) % len(row)/' /tmp/sampler.py
rsipod install --file adapter.fixture.toysgl.srt.layers.sampler=/tmp/sampler.py

# 4. Run the workload (verifies output + per-rank witness counts), then roll back and stop
rsipod check
rsipod uninstall
rsipod down --state /tmp/box1
```

---

## Option B: Real GPU (vLLM example)

With `vllm` installed in the active Python environment and a GPU assigned (`CUDA_VISIBLE_DEVICES=0`):

```bash
# 1. Launch a warm vLLM server inside a local box daemon
rsipod up --launcher local --lab vllm --real --state /tmp/box-gpu \
  --env RSIPOD_VLLM_MODEL=Qwen/Qwen3-8B
export RSIPOD=/tmp/box-gpu/box.json
rsipod wait

# 2. Pull the live sampler module, apply a 1-line edit, and install it
rsipod source vllm.v1.worker.gpu.sample.sampler > /tmp/vllm_sampler.py
# ... edit one function in /tmp/vllm_sampler.py (e.g., tweak logit/sampling logic) ...
rsipod install --file vllm.v1.worker.gpu.sample.sampler=/tmp/vllm_sampler.py

# 3. Verify output and witness proof on the warm GPU engine, then undo and tear down
rsipod check
rsipod uninstall
rsipod down --state /tmp/box-gpu
```

Run `rsipod conformance <engine> --real -- --help` to inspect engine-specific flags (for example `--tp`, `--gpus`, or model env vars). For Docker, gVisor, or Slurm launchers, see [`core/livelab/rsipod/README.md`](../core/livelab/rsipod/README.md).

---

## What Just Happened?

1. **`rsipod up` + `rsipod wait`:** Started the sandbox daemon and warmed up the engine once, writing connection details and an auth token to `$RSIPOD` (`box.json`).
2. **`rsipod source` + `rsipod install`:** Pulled the currently live Python module text and staged your replacement. In a brief step gap, every worker rank verified the base matched and swapped the modified code object atomically (`R0 swap`), or refused fail-closed if the edit touched a restart boundary.
3. **`rsipod check`:** Ran the fixed workload and returned `"proven": true` along with per-rank `"witness"` call counts proving the edited function actually executed on every rank.
4. **`rsipod uninstall` + `rsipod down`:** Replayed the inverse mutation journal in reverse order—restoring the exact original code objects without restarting—and shut down the daemon.

## Next Steps

- **[`docs/concepts.md`](concepts.md)** — Hot-reload layers, live execution checks (`witness`), journaled rollback, and restart boundaries.
- **[`docs/engines.md`](engines.md)** — Supported ML engines, measured speedups, and repository layout.
- **[`core/agents/livelab_overview.md`](../core/agents/livelab_overview.md)** — Coding-agent skill reference (installable as `~/.claude/skills/rsipod/SKILL.md`; see [`README.md`](../README.md#agent-native-starting)).
