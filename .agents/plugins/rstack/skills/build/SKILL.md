---
name: build
description: Implement a single-boundary RSIPod change under <= 600 non-test LOC with kernel protocol spec updates, ResourceWarning cleanliness, and doctor checks.
---

# Controlled Implementation

1. Keep edits inside one boundary (`<= 600` non-test LOC, zero cross-engine imports); check continuously with `python3 .agents/plugins/rstack/scripts/preflight.py --base origin/main`.
2. Update `core/livelab/kernel/formal/*.tla` and `test_formal_protocol.py` whenever coordinator or transaction state machines change.
3. Close sockets, HTTP responses, files, and subprocesses cleanly so tests pass under `python3 -W error::ResourceWarning`.
4. Verify zero eager GPU imports via `PYTHONPATH=core/livelab python3 -m rsipod doctor`.
