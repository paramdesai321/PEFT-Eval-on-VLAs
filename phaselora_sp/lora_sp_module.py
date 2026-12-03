import importlib.util
import sys
import types
from pathlib import Path

from torch import nn


# Resolve LoRA-SP repository relative to this file
lora_sp_root = (Path(__file__).resolve().parent.parent / "LoRA-SP").resolve()

lora_msp_path = lora_sp_root / "common" / "policies" / "lora_msp.py"

# Validate paths
if not lora_sp_root.is_dir():
    raise FileNotFoundError(f"LoRA-SP repository not found: {lora_sp_root}")

if not lora_msp_path.is_file():
    raise FileNotFoundError(f"LoRA-MSP implementation not found: {lora_msp_path}")

# Add LoRA-SP repository to Python module search path
if str(lora_sp_root) not in sys.path:
    sys.path.insert(0, str(lora_sp_root))

# Register common package
if "common" not in sys.modules:
    common_pkg = types.ModuleType("common")
    common_pkg.__path__ = [str(lora_sp_root / "common")]
    sys.modules["common"] = common_pkg

# Register common.policies package
if "common.policies" not in sys.modules:
    policies_pkg = types.ModuleType("common.policies")
    policies_pkg.__path__ = [str(lora_sp_root / "common" / "policies")]
    sys.modules["common.policies"] = policies_pkg

# Dynamically import LoRA-MSP
spec = importlib.util.spec_from_file_location(
    "common.policies.lora_msp",
    lora_msp_path,
)

if spec is None or spec.loader is None:
    raise ImportError(f"Unable to create import specification: {lora_msp_path}")

lora_msp_mod = importlib.util.module_from_spec(spec)

sys.modules["common.policies.lora_msp"] = lora_msp_mod

spec.loader.exec_module(lora_msp_mod)

LoraMSPConfig = lora_msp_mod.LoraMSPConfig
LoraMSPLinear = lora_msp_mod.LoraMSPLinear

TARGET_PREFIXES = ()
TARGET_KEYWORDS = (
    ".q_proj",
    ".k_proj",
    ".v_proj",
    ".o_proj",
    ".gate_proj",
    ".up_proj",
    ".down_proj",
    ".out_proj",
)

TRAINABLE_HEAD_PREFIXES = (
    "model.state_proj",
    "model.action_in_proj",
    "model.action_out_proj",
    "model.action_time_mlp_in",
    "model.action_time_mlp_out",
)


def apply_lora_sp(
    model: nn.Module,
    target_prefixes: tuple[str, ...],
    target_keywords: tuple[str, ...],
    msp_cfg: LoraMSPConfig,
):
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            in_scope = not target_prefixes or name.startswith(target_prefixes)
            matches_layer = any(name.endswith(kw) for kw in target_keywords)
            if in_scope and matches_layer:
                parent_name, attr_name = (
                    name.rsplit(".", 1) if "." in name else ("", name)
                )
                print(parent_name, attr_name)
                parent = model.get_submodule(parent_name) if parent_name else model
                wrapped = LoraMSPLinear(module, msp_cfg)
                wrapped.update_router_weight_ema_flag = False
                setattr(parent, attr_name, wrapped)
