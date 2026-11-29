# Upstream Engine Plugin Contract

RSIBox works without custom launch wrappers when an inference or training engine exposes six small runtime seams through standard Python entry points. Installing `rsibox` registers the entry points automatically while keeping every hook dormant until `RSIBOX_DEV_MODE=1` is set.

## Zero-Wrapper Usage

```sh
RSIBOX_DEV_MODE=1 VLLM_PLUGINS=rsibox vllm serve <model>
RSIBOX_DEV_MODE=1 SGLANG_PLUGINS=rsibox python3 -m sglang.launch_server --model-path <model>
```

When `RSIBOX_DEV_MODE` is unset or anything other than `"1"`, every entry point (`register`, `register_general`, and `RsiboxEndpointPlugin`) returns immediately without registering routes, patching graph capture, or importing `torch`.

## The Six Upstream Seams

Every plugin maps onto the same six seams in [`core/livelab/rsibox/plugins/contract.py`](../core/livelab/rsibox/plugins/contract.py):

| Seam | Purpose | Hook Surface |
|---|---|---|
| `config_hot_swap` | Update mutable scheduler/runtime scalars in place | `rsibox_config` / `POST /rsibox/v1/config` |
| `weight_transport` | Attach or reshard resident GPU weights (CUDA IPC / Dynamo GMS) | `register_weight_transport` |
| `code_hot_swap` | Stage, validate, and commit Python/Triton edits in a step gap | `rsibox_txn` + `LocalParticipant` + `witness` |
| `graph_swizzle_or_recapture` | Keep CUDA graph handles (`keep_graph=True`), swizzle Tier-A nodes, or run selective `R1` recapture | `tier_a_swap` / `RecaptureCoordinator` |
| `state_guard_and_reset` | Verify `ProcessStateGuard` / `WeightIntegrityGuard` and flush KV, RNG, and caches | `rsibox_reset` / `POST /rsibox/v1/reset` |
| `quiesce_resume_hooks` | Drain in-flight batches for CRIU + `cuda-checkpoint` or Shadow failover | `warmup` / `quiesce` / `resume` (`QuiesceHooks`) |

When `sglang.srt.plugins.live_runtime` or `vllm.plugins.live_runtime` is present, RSIBox registers all six seams natively. On stock upstream `main`, SGLang falls back to `sglang.srt.plugins.hook_registry` and vLLM falls back to `vllm.general_plugins` + `vllm.endpoint_plugins`. Callers porting single-file reloads can use `hot_reload_forward(engine, path, sha256=...)` and `restore_forward(engine)` for SHA-256 verification, execution proofs (`witness`), and `ProcessStateGuard` checks.

## Latency Escalation Ladder

Edits run at the lowest tier that safely updates what the hardware executes (see [`docs/mechanisms.md`](mechanisms.md)):
1. **Runtime config swap (`~4 ms`):** Mutate scheduler/config scalars via `config_hot_swap`.
2. **Python code swap (`~60–90 ms`):** Swap function `__code__` across all ranks in a step gap with `witness` proof and LIFO journal undo.
3. **Tier-A graph swizzle (`~100 ms`):** Recompile modified `@triton.jit` kernels and update `cuGraphExecKernelNodeSetParams` in place.
4. **Selective CUDA graph recapture (`~0.5–1.2 s`):** Re-capture affected batch sizes (`R1`) inside the step gap with automatic rollback.
5. **Dynamo Shadow failover (`~0.1–1.8 s`):** Promote a parked NVIDIA Dynamo GMS standby worker on rank crash or process-boundary edits.

## Security Posture & Other Engines

- **Opt-in & auth:** Disabled unless `RSIBOX_DEV_MODE=1` (and `VLLM_PLUGINS=rsibox` on vLLM). Every `/rsibox/v1/{status,info,install,check,reset,uninstall,source,receipts,config}` route enforces constant-time bearer auth via `rsibox.server.verify_bearer_token`, `<state_dir>/box.json` is written atomically with `0o600` permissions via `rsibox.server.write_box_file`, and `RsiboxEndpointPlugin.init_state` checks `engine_client is None` safely for render-only servers.
- **TRT-LLM, Dynamo, Megatron, and veRL:** Follow the exact same six-seam contract over [`core/livelab/rsibox/lab.py`](../core/livelab/rsibox/lab.py) (`BaseLab` + `RecaptureCoordinator`) and [`core/livelab/rsibox/warm/`](../core/livelab/rsibox/warm/) (`WeightStore` + `QuiesceHooks`).
