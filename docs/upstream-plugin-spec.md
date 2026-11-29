# Upstream Engine Plugin Contract

RSIBox keeps 2PC transaction staging, bytecode/kernel patching, execution proofs (`witness`), and LIFO rollback inside [`core/livelab/kernel/`](../core/livelab/kernel/README.md) rather than rewriting engine schedulers or model runners. Upstream engines only need thin opt-in runtime seams so `rsibox` can register handlers in process without custom launch wrappers.

## Activation Gates & Zero-Wrapper Usage

Two separate gates keep production servers untouched:

1. **Plugin allowlisting (`VLLM_PLUGINS=rsibox` / `SGLANG_PLUGINS=rsibox`):** Tells vLLM or SGLang which installed entry points to load.
2. **Dormant runtime gate (`RSIBOX_DEV_MODE=1`):** Every RSIBox entry point (`register`, `register_general`, `RsiboxEndpointPlugin`) stays inert and returns immediately without mounting routes, registering RPCs, or importing `torch` unless `RSIBOX_DEV_MODE=1` is set.

```sh
# vLLM (with upstream live-runtime seams enabled)
RSIBOX_DEV_MODE=1 VLLM_PLUGINS=rsibox VLLM_ENABLE_LIVE_RUNTIME=1 vllm serve <model>

# SGLang (with upstream live-runtime seams enabled)
RSIBOX_DEV_MODE=1 SGLANG_PLUGINS=rsibox python3 -m sglang.launch_server --model-path <model> --enable-live-runtime
```

## Engine Seams vs. RSIBox Handlers

The engine exposes six minimal seams (defined in [`core/livelab/rsibox/plugins/contract.py`](../core/livelab/rsibox/plugins/contract.py)); RSIBox supplies the transaction, guard, and rollback handlers:

| Seam | Engine Provides | RSIBox Connects |
|---|---|---|
| `config_hot_swap` | `Scheduler.set_internal_state` / `SetInternalStateReq` (SGLang) and `EngineClient.apply_live_config` / `EngineCore.apply_live_config` (vLLM) | Step-boundary config updates without restarting workers |
| `weight_transport` | `sglang.srt.plugins.live_runtime.register_weight_transport` (SGLang) and `vllm.distributed.weight_transfer.factory.WeightTransferEngineFactory.register_engine` (vLLM) | Zero-copy tensor transfer and weight SHA-256 verification |
| `code_hot_swap` | `register_rpc` (SGLang) and `register_worker_rpc` (vLLM) | SGLang `rsibox_txn` backed by `LocalParticipant` + `witness` + LIFO journal; vLLM worker-side `rsibox_txn` coordination stub until the full vLLM adapter hooks attach |
| `graph_swizzle_or_recapture` | `register_step_gap_hook` + `keep_graph=True` (`VLLM_ENABLE_LIVE_RUNTIME=1`) | Tier-A kernel-node swizzle or `RecaptureCoordinator` selective `R1` |
| `state_guard_and_reset` | `Scheduler.reset_runtime_state` + `ModelRunner.recapture_decode_cuda_graph` (SGLang) and `EngineCore.reset_runtime_state` + `CudaGraphManager` selective recapture (vLLM) | Clear KV/radix/encoder caches, reseed RNG, recapture selected buckets (`ProcessStateGuard` + `WeightIntegrityGuard`) |
| `quiesce_resume_hooks` | `register_quiesce_hook` & `register_resume_hook` | `QuiesceHooks` drain/resume callbacks for CRIU + `cuda-checkpoint` |

## Latency Escalation Ladder

Edits execute at the cheapest boundary that safely updates hardware execution (measured on NVIDIA B200 in [`docs/mechanisms.md`](mechanisms.md) and [`docs/kernels-and-graphs.md`](kernels-and-graphs.md)):

1. **Runtime config swap (`~4–5 ms`):** Live scheduler scalar updates (`3.70–5.15 ms` across vLLM models in [`docs/mechanisms.md`](mechanisms.md)).
2. **Python code swap (`~58–92 ms`):** Step-gap bytecode swap across ranks with `witness` proof and LIFO undo (`57.9–92.0 ms` across vLLM, SGLang, and TRT-LLM).
3. **Tier-A graph swizzle (`~100–135 ms`):** Surgical `cuGraphExecKernelNodeSetParams` node update for `@triton.jit` edits (`0.102–0.135 s` warm on vLLM B200 in [`docs/kernels-and-graphs.md`](kernels-and-graphs.md)).
4. **Selective CUDA graph recapture (`~0.5–3.7 s`):** In-gap `R1` recapture of affected batch sizes (`0.50–3.69 s` on vLLM; `0.85–1.23 s` on SGLang).
5. **Dynamo Shadow failover (`~0.1–1.9 s`):** Promote a parked NVIDIA Dynamo GMS standby worker on crash or process-boundary edits (`0.101–0.374 s` SGLang promote / `0.312–1.861 s` vLLM).

## Endpoints, RPCs, Discovery & Adapters

- **Discovery (`box.json`):** When `RSIBOX_STATE_DIR` is set, `<state_dir>/box.json` is written atomically with `0o600` permissions via `rsibox.server.write_box_file`; `register_general()` preserves an active `http://` endpoint entry written by `RsiboxEndpointPlugin`.
- **vLLM HTTP endpoints:** `RsiboxEndpointPlugin` mounts `/rsibox/v1/{status,info,install,check,reset,uninstall,source,receipts,config}` with constant-time bearer auth checked before body parsing and `await`ed `apply_live_config_async`; `async def init_state(engine_client, state, args)` handles `engine_client is None` safely for render servers, which return `409` on mutation routes.
- **SGLang RPCs & fallback:** Registers JSON-returning `rsibox_{txn,config,reset,status}` via `sglang.srt.plugins.live_runtime.register_rpc`, falls back to a dotted `HookRegistry.register("sglang.srt.managers.scheduler.Scheduler.handle_rpc_request", ..., HookType.AROUND)` hook on stock SGLang, and provides `hot_reload_forward` / `restore_forward` with SHA-256 verification and `witness` proofs.
- **Internal adapters:** TRT-LLM, Dynamo, Megatron-LM, and veRL follow the same six-seam split over [`core/livelab/rsibox/lab.py`](../core/livelab/rsibox/lab.py) and [`core/livelab/rsibox/warm/`](../core/livelab/rsibox/warm/).
