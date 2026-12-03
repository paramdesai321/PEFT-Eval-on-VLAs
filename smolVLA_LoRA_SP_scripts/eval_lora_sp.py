import json
from pathlib import Path
import torch
import importlib.util

import sys
import types

import torch.nn as nn


from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_eval import eval_policy_all

def _load_lora_msp_module():
    if "common.policies.lora_msp" in sys.modules:
        return sys.modules["common.policies.lora_msp"]

    lora_sp_root = Path("/home/jet/UCDavis/ECS_271/LoRA-SP")
    if str(lora_sp_root) not in sys.path:
        sys.path.insert(0, str(lora_sp_root))

    if "common" not in sys.modules:
        common_pkg = types.ModuleType("common")
        common_pkg.__path__ = [str(lora_sp_root / "common")]
        sys.modules["common"] = common_pkg

    if "common.policies" not in sys.modules:
        policies_pkg = types.ModuleType("common.policies")
        policies_pkg.__path__ = [str(lora_sp_root / "common" / "policies")]
        sys.modules["common.policies"] = policies_pkg

    lora_msp_path = lora_sp_root / "common" / "policies" / "lora_msp.py"
    spec = importlib.util.spec_from_file_location("common.policies.lora_msp", lora_msp_path)
    lora_msp_mod = importlib.util.module_from_spec(spec)
    sys.modules["common.policies.lora_msp"] = lora_msp_mod
    spec.loader.exec_module(lora_msp_mod)
    return lora_msp_mod


_lora_msp_mod = _load_lora_msp_module()
LoraMSPConfig = _lora_msp_mod.LoraMSPConfig
LoraMSPLinear = _lora_msp_mod.LoraMSPLinear


def apply_lora_sp(
    model: nn.Module,
    target_prefixes: tuple[str, ...],
    target_keywords: tuple[str, ...],
    msp_cfg: LoraMSPConfig,
) -> int:
    for param in model.parameters():
        param.requires_grad = False

    wrapped_count = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            in_scope = (not target_prefixes or name.startswith(target_prefixes))
            matches_layer = any(name.endswith(kw) for kw in target_keywords)
            if in_scope and matches_layer:
                parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
                parent = model.get_submodule(parent_name) if parent_name else model
                wrapped = LoraMSPLinear(module, msp_cfg)
                wrapped.update_router_weight_ema_flag = False
                setattr(parent, attr_name, wrapped)
                wrapped_count += 1

    return wrapped_count

def load_trained_lora_sp_policy(
    base_model_id: str,
    meta_dir: Path,
    checkpoint_pt: Path,
    target_prefixes: tuple[str, ...],
    target_keywords: tuple[str, ...],
    msp_cfg,
    device: torch.device,
) -> SmolVLAPolicy:
    cfg = SmolVLAConfig.from_pretrained(meta_dir)
    cfg.device = str(device)

    policy = SmolVLAPolicy.from_pretrained(base_model_id, config=cfg)
    apply_lora_sp(policy, target_prefixes, target_keywords, msp_cfg)

    ckpt = torch.load(checkpoint_pt, map_location="cpu")
    trainable_state = ckpt["trainable_state_dict"] if "trainable_state_dict" in ckpt else ckpt

    missing, unexpected = policy.load_state_dict(trainable_state, strict=False)
    print(
        f"[eval] Loaded {len(trainable_state)} tensors from {checkpoint_pt.name} "
        f"(missing={len(missing)}, unexpected={len(unexpected)})"
    )
    if missing:
        print("[eval] Sample missing keys:", missing[:10])
    for key in missing:
        if ".A" in key:
            print("A missing in: ", key)
        if ".B" in key:
                    print("B missing in: ", key)
        if ".router.weight" in key:
                    print("router.weight missing in: ", key)
    missing_adapter = [
        key for key in missing
        if key.endswith((".A", ".B", ".router.weight"))
    ]
    print(f"[eval] Missing adapter keys: {len(missing_adapter)}")
    for key in missing_adapter:
        print("  missing adapter:", key)

    policy.to(device)
    policy.eval()
    return policy

def inspect_sample_batch(tag: str, sample: dict) -> None:
    print(f"[{tag}] keys:", list(sample.keys()))
    for k, v in sample.items():
        if torch.is_tensor(v):
            v_f = v.detach().float()
            print(
                f"  {k}: shape={tuple(v.shape)}, dtype={v.dtype}, "
                f"min={v_f.min().item():.4f}, max={v_f.max().item():.4f}"
            )
        else:
            print(f"  {k}: type={type(v).__name__}, value={str(v)[:120]}")

def _extract_first_env_and_obs(envs):
    task_name = "libero_spatial"
    if isinstance(envs, dict):
        suite_name, first_suite = next(iter(envs.items()))
        task_name = str(suite_name)
        if isinstance(first_suite, dict):
            _, vec_env = next(iter(first_suite.items()))
        else:
            vec_env = first_suite
    else:
        vec_env = envs

    reset_out = vec_env.reset()
    obs, info = reset_out if isinstance(reset_out, tuple) and len(reset_out) == 2 else (reset_out, {})
    return vec_env, obs, info, task_name


def _get_libero_task_prompt(vec_env, fallback_task: str) -> str:
    for attr in ("get_task_instruction", "task_description", "language_instruction"):
        if hasattr(vec_env, attr):
            val = getattr(vec_env, attr)
            val = val() if callable(val) else val
            if isinstance(val, (list, tuple)) and len(val) > 0:
                return str(val[0])
            if val:
                return str(val)
    if hasattr(vec_env, "envs") and len(vec_env.envs) > 0:
        sub = vec_env.envs[0]
        for attr in ("task_description", "language_instruction", "problem"):
            if hasattr(sub, attr):
                val = getattr(sub, attr)
                val = val() if callable(val) else val
                if val:
                    return str(val)
    return fallback_task.replace("_", " ")


def debug_single_action_step(
    policy,
    envs,
    env_preprocess,
    preprocessor,
    postprocessor,
    device: torch.device,
) -> None:
    vec_env, obs, info, suite_name = _extract_first_env_and_obs(envs)
    task_prompt = _get_libero_task_prompt(vec_env, suite_name)

    flat_input = dict(obs) if isinstance(obs, dict) else {"observation": obs}
    flat_input.setdefault("task", [task_prompt])

    if env_preprocess is not None:
        try:
            env_out = env_preprocess(flat_input)
            if isinstance(env_out, dict):
                if "observation" in env_out and isinstance(env_out["observation"], dict):
                    merged = dict(env_out["observation"])
                    if "complementary_data" in env_out and isinstance(env_out["complementary_data"], dict):
                        merged.update(env_out["complementary_data"])
                    merged.setdefault("task", [task_prompt])
                    flat_input = merged
                else:
                    env_out.setdefault("task", [task_prompt])
                    flat_input = env_out
        except Exception as exc:
            print(f"[debug action] env_preprocess skipped ({type(exc).__name__}: {exc})")

    proc_obs = preprocessor(flat_input)
    if isinstance(proc_obs, dict):
        proc_obs.setdefault("task", [task_prompt])
    inspect_sample_batch("eval_preprocessed_obs", proc_obs)

    with torch.no_grad():
        raw_action = policy.select_action(proc_obs)
        if postprocessor is not None:
            try:
                post_out = postprocessor(raw_action)
            except (TypeError, KeyError, AttributeError):
                post_out = postprocessor({"action": raw_action})
            final_action = post_out["action"] if isinstance(post_out, dict) and "action" in post_out else post_out
        else:
            final_action = raw_action

    print("[debug action] task_prompt:", task_prompt)
    print("[debug action] raw_action:", raw_action.detach().cpu().numpy())
    print("[debug action] final_action (postprocessed):", final_action.detach().cpu().numpy())

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model_id = "lerobot/smolvla_base"
    meta_dir = Path("outputs/smolvla_lora_sp_eval")
    checkpoint_pt = Path("outputs/smolvla_lora_sp/checkpoint_step_1000.pt")

    videos_dir = Path("outputs/eval_lora_sp_videos")
    videos_dir.mkdir(parents=True, exist_ok=True)
    
    target_prefixes = ()
    target_keywords = (
        ".q_proj",
        ".k_proj",
        ".v_proj",
        ".o_proj",
        ".gate_proj",
        ".up_proj",
        ".down_proj",
        ".out_proj",
    )
    msp_cfg = LoraMSPConfig(
        r=16,
        alpha=32,
        num_experts=16,
        target_threshold=0.9,
        target_threshold_init=0.9,
        use_spec_loss=True,
    )

    policy = load_trained_lora_sp_policy(
        base_model_id=base_model_id,
        meta_dir=meta_dir,
        checkpoint_pt=checkpoint_pt,
        target_prefixes=target_prefixes,
        target_keywords=target_keywords,
        msp_cfg=msp_cfg,
        device=device,
    )

    rename_map = {
        "observation.images.image": "observation.images.camera1",
        "observation.images.image2": "observation.images.camera2",
    }

   
    from lerobot.envs.configs import LiberoEnvConfig

    env_cfg = LiberoEnvConfig(
        task="libero_spatial",
        init_states=True,
        control_mode="relative",
    )
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=str(meta_dir),
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    env_preprocess, env_postprocess = make_env_pre_post_processors(
        env_cfg=env_cfg,
        policy_cfg=policy.config,
    )

    with torch.no_grad():
        # debug_single_action_step(
        #     policy=policy,
        #     envs=envs,
        #     env_preprocess=env_preprocess,
        #     preprocessor=preprocessor,
        #     postprocessor=postprocessor,
        #     device=device,
        # )

        eval_info = eval_policy_all(
            envs=envs,
            policy=policy,
            env_preprocessor=env_preprocess,
            env_postprocessor=env_postprocess,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            n_episodes=1,
            max_episodes_rendered=10,
            videos_dir=videos_dir,
            start_seed=1000,
        )

    out_path = Path("outputs/eval_lora_sp_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            eval_info,
            f,
            indent=2,
            default=lambda o: o.item() if hasattr(o, "item") else o.tolist(),
        )
    print("Overall metrics:", json.dumps(eval_info.get("overall", {}), indent=2, default=float))

if __name__ == "__main__":
    main()