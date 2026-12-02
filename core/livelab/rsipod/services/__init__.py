"""Composable shared infrastructure services (`rsipod.services`, stdlib only).

Provides engine-agnostic control-plane services composed beneath `core/livelab/kernel/`:
- `zygote` (`S2`): Shared Zygote & Pre-Fork Daemon Service (`ZygoteProfile`,
  `SpawnedChild`, `ZygoteState`, `ZygoteService`, `profile_for_engine`, `list_profiles`)
  unifying pre-fork `forksafe` guards and `AF_UNIX` + `SCM_RIGHTS` worker spawning.
- `cache` (`S3`): Shared Compile & Graph Cache Service (`CacheArtifactKind`, `EnvFingerprint`,
  `CacheEntry`, `CompileCacheService`) providing fail-closed cross-process artifact reuse.
"""
from __future__ import annotations

from . import cache, zygote
from .cache import (
    CacheArtifactKind,
    CacheClosedError,
    CacheCorruptError,
    CacheEntry,
    CompileCacheError,
    CompileCacheService,
    EnvFingerprint,
    FingerprintMismatchError,
)
from .zygote import (
    ForkPoisonedError,
    SpawnedChild,
    SpawnError,
    ZygoteClosedError,
    ZygoteError,
    ZygoteProfile,
    ZygoteService,
    ZygoteState,
    list_profiles,
    profile_for_engine,
)

__all__ = [
    "CacheArtifactKind",
    "CacheClosedError",
    "CacheCorruptError",
    "CacheEntry",
    "CompileCacheError",
    "CompileCacheService",
    "EnvFingerprint",
    "FingerprintMismatchError",
    "ForkPoisonedError",
    "SpawnError",
    "SpawnedChild",
    "ZygoteClosedError",
    "ZygoteError",
    "ZygoteProfile",
    "ZygoteService",
    "ZygoteState",
    "cache",
    "list_profiles",
    "profile_for_engine",
    "zygote",
]
