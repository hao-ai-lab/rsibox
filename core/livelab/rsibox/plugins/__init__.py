"""Native upstream engine plugins for RSIBox (stdlib-only import; inert unless ``RSIBOX_DEV_MODE=1``)."""
from . import contract, sglang_plugin, vllm_plugin
from .contract import ENV_DEV_MODE, ENV_STATE_DIR, ENV_TOKEN, ENV_URL, SEAM_NAMES, LiveRuntimeContract, apply_live_config, apply_live_config_async, emit_box_file, is_dev_mode, resolve_token, verify_bearer_auth
from .sglang_plugin import hot_reload_forward, prove_forward, register as register_sglang, restore_forward
from .vllm_plugin import RsiboxEndpointPlugin, register_general as register_vllm_general

__all__ = [
    "ENV_DEV_MODE", "ENV_STATE_DIR", "ENV_TOKEN", "ENV_URL", "LiveRuntimeContract", "RsiboxEndpointPlugin",
    "SEAM_NAMES", "apply_live_config", "apply_live_config_async", "contract", "emit_box_file", "hot_reload_forward", "is_dev_mode", "prove_forward",
    "register_sglang", "register_vllm_general", "resolve_token", "restore_forward", "sglang_plugin", "verify_bearer_auth", "vllm_plugin",
]
