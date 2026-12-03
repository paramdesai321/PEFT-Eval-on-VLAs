import os
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

import importlib.util
import sys
import types

import time
from tqdm import tqdm

import copy

from contextlib import nullcontext

lora_sp_root = Path("/home/jet/UCDavis/ECS_271/LoRA-SP")
if str(lora_sp_root) not in sys.path:
    sys.path.insert(0, str(lora_sp_root))

# Ensure 'common' and 'common.policies' exist as package entries without running
# common/policies/__init__.py (which eagerly imports pi0 and configs/policies.py).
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

LoraMSPConfig = lora_msp_mod.LoraMSPConfig
LoraMSPLinear = lora_msp_mod.LoraMSPLinear

RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}

def setup_distributed():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        return device, local_rank, True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device, 0, False


def apply_lora_sp(model: torch.nn.Module, target_prefixes: tuple[str, ...], target_keywords: tuple[str, ...], msp_cfg: LoraMSPConfig):
    # Freeze all base weights first
    for param in model.parameters():
        param.requires_grad = False

    # Walk named modules and replace matching nn.Linear layers in selected submodules
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear):
            in_scope = (not target_prefixes or name.startswith(target_prefixes))
            matches_layer = any(name.endswith(kw) for kw in target_keywords)
            if in_scope and matches_layer:
                # print(f"[LoRA-SP] wrapped {name} ({module.in_features} -> {module.out_features})")
                parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
                parent = model.get_submodule(parent_name) if parent_name else model
                wrapped = LoraMSPLinear(module, msp_cfg)  # verify exact constructor args in lora_msp.py
                # module.update_router_weight_ema_flag = False
                wrapped.update_router_weight_ema_flag = False
                setattr(parent, attr_name, wrapped)




def save_checkpoint(
    ckpt_dir: Path,
    step: int,
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    is_ddp: bool,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_policy = policy.module if is_ddp else policy
    trainable_names = {
        name for name, param in raw_policy.named_parameters() if param.requires_grad
    }
    trainable_state = {
        key: tensor.detach().cpu()
        for key, tensor in raw_policy.state_dict().items()
        if key in trainable_names
    }
    torch.save(
        {
            "step": step,
            "trainable_state_dict": trainable_state,
            "optimizer_state_dict": optimizer.state_dict(),
        },
        ckpt_dir / f"checkpoint_step_{step}.pt",
    )

def _inject_stats_into_steps(processor, dataset_stats: dict | None) -> None:
    if processor is None or not dataset_stats:
        return
    steps = getattr(processor, "steps", None)
    if not steps:
        return
    for step in steps:
        for attr in ("stats", "tensor_stats", "_stats"):
            if hasattr(step, attr) and isinstance(getattr(step, attr), dict):
                target_dict = getattr(step, attr)
                for k, v in dataset_stats.items():
                    target_dict[k] = v


def prepare_eval_metadata(
    raw_policy: torch.nn.Module,
    eval_meta_dir: Path,
    model_id: str = "lerobot/smolvla_base",
    dataset_stats: dict | None = None,
    dataset_features: dict | None = None,
) -> None:
    eval_meta_dir = Path(eval_meta_dir)
    eval_meta_dir.mkdir(parents=True, exist_ok=True)

    state_shape = (8,)
    action_shape = (7,)
    if dataset_features:
        if "observation.state" in dataset_features and "shape" in dataset_features["observation.state"]:
            state_shape = tuple(dataset_features["observation.state"]["shape"])
        if "action" in dataset_features and "shape" in dataset_features["action"]:
            action_shape = tuple(dataset_features["action"]["shape"])

    cfg = copy.deepcopy(raw_policy.config)
    if hasattr(cfg, "push_to_hub"):
        cfg.push_to_hub = False
    if getattr(cfg, "input_features", None) is not None:
        cfg.input_features.pop("observation.images.camera3", None)
        if "observation.state" in cfg.input_features:
            cfg.input_features["observation.state"].shape = state_shape
    if getattr(cfg, "output_features", None) is not None:
        if "action" in cfg.output_features:
            cfg.output_features["action"].shape = action_shape

    cfg.save_pretrained(eval_meta_dir)

    pre_overrides: dict = {}
    post_overrides: dict = {}
    if dataset_stats is not None:
        pre_overrides["normalizer_processor"] = {"stats": dataset_stats}
        post_overrides["unnormalizer_processor"] = {"stats": dataset_stats}

    try:
        preprocessor, postprocessor = make_pre_post_processors(
            cfg,
            model_id,
            dataset_stats=dataset_stats,
            preprocessor_overrides=pre_overrides or None,
            postprocessor_overrides=post_overrides or None,
        )
    except TypeError:
        try:
            preprocessor, postprocessor = make_pre_post_processors(
                cfg,
                model_id,
                preprocessor_overrides=pre_overrides or None,
            )
        except TypeError:
            preprocessor, postprocessor = make_pre_post_processors(cfg, model_id)

    _inject_stats_into_steps(preprocessor, dataset_stats)
    _inject_stats_into_steps(postprocessor, dataset_stats)

    if preprocessor is not None and hasattr(preprocessor, "save_pretrained"):
        preprocessor.save_pretrained(eval_meta_dir)
    if postprocessor is not None and hasattr(postprocessor, "save_pretrained"):
        postprocessor.save_pretrained(eval_meta_dir)

def build_action_delta_timestamps(policy_cfg, fps: float) -> dict[str, list[float]]:
    action_delta_indices = getattr(policy_cfg, "action_delta_indices", None)
    if action_delta_indices is not None:
        print("use policy_cfg's action delta indicies")
        return {"action": [idx / fps for idx in action_delta_indices]}

    chunk_size = getattr(policy_cfg, "chunk_size", None)
    if chunk_size is None:
        print("chunk size is None")
        chunk_size = getattr(policy_cfg, "n_action_steps", 50)
    return {"action": [step_idx / fps for step_idx in range(chunk_size)]}


def _restore_missing_vision_biases(raw_policy: torch.nn.Module, model_id: str) -> int:
    """Restore vision_model .bias tensors from the reference base policy when present."""
    try:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    except ImportError:
        print("Cannot find lerobot.policies.smolvla.modeling_smolvla")
        return 0

    base_policy = SmolVLAPolicy.from_pretrained(model_id)
    base_sd = base_policy.state_dict()

    restored = 0
    for key, base_tensor in base_sd.items():
        if "vision_model" not in key or not key.endswith(".bias"):
            continue

        module_path, attr_name = key.rsplit(".", 1)
        try:
            target_mod = raw_policy.get_submodule(module_path)
        except AttributeError:
            continue

        current_bias = getattr(target_mod, attr_name, None)
        if isinstance(current_bias, torch.Tensor):
            with torch.no_grad():
                current_bias.copy_(
                    base_tensor.to(device=current_bias.device, dtype=current_bias.dtype)
                )
            restored += 1

    del base_policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return restored


def _extract_adapter_scale(msp_mod: torch.nn.Module) -> float:
    scale = getattr(msp_mod, "scaling", None)
    if scale is not None:
        return float(scale)

    cfg = getattr(msp_mod, "cfg", None)
    if cfg is not None:
        rank_val = getattr(cfg, "r", None)
        alpha_val = getattr(cfg, "alpha", getattr(cfg, "lora_alpha", None))
        if rank_val and alpha_val:
            return float(alpha_val) / float(rank_val)

    return 1.0


def _compute_merged_linear_weight_and_bias(
    msp_mod: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Merge LoraMSPLinear adapter weights into self.base as a static nn.Linear approximation."""
    base_layer = getattr(msp_mod, "base", None)
    if base_layer is not None and hasattr(base_layer, "weight"):
        base_weight = base_layer.weight.detach().to(torch.float32)
        fallback_dtype = base_layer.weight.dtype
        base_bias = (
            base_layer.bias.detach().to(torch.float32)
            if getattr(base_layer, "bias", None) is not None
            else None
        )
    elif hasattr(msp_mod, "weight"):
        base_weight = msp_mod.weight.detach().to(torch.float32)
        fallback_dtype = msp_mod.weight.dtype
        base_bias = (
            msp_mod.bias.detach().to(torch.float32)
            if getattr(msp_mod, "bias", None) is not None
            else None
        )
    else:
        raise AttributeError("Could not locate base linear weight on module.")

    out_features, in_features = base_weight.shape
    print("out_features: ", out_features)
    print("in_features: ", in_features)

    cfg = getattr(msp_mod, "cfg", None)
    scale = getattr(cfg, "scale", None)
    if scale is None:
        scale = getattr(msp_mod, "scaling", 1.0)
    scale = float(scale)
    print("scale: ", scale)

    A = getattr(msp_mod, "A", None)
    B = getattr(msp_mod, "B", None)

    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        A_f = A.detach().to(torch.float32)
        B_f = B.detach().to(torch.float32)

        # Standard 2D layout: B is (out_features, E*r), A is (E*r, in_features)
        if A_f.ndim == 2 and B_f.ndim == 2 and A_f.shape[1] == in_features and B_f.shape[0] == out_features:
            delta_w = (B_f @ A_f) * scale
            merged_weight = (base_weight + delta_w).to(fallback_dtype)
            merged_bias = base_bias.to(fallback_dtype) if base_bias is not None else None
            print("merged weights and biases")
            return merged_weight, merged_bias

    return (
        base_weight.to(fallback_dtype),
        base_bias.to(fallback_dtype) if base_bias is not None else None,
    )


def export_merged_policy(
    raw_policy: torch.nn.Module,
    out_dir: Path,
    model_id: str = "lerobot/smolvla_base",
    dataset_stats: dict | None = None,
    dataset_features: dict | None = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, module in list(raw_policy.named_modules()):
        if isinstance(module, LoraMSPLinear):
            merged_w, merged_b = _compute_merged_linear_weight_and_bias(module)
            out_f, in_f = merged_w.shape
            plain_linear = torch.nn.Linear(
                in_features=in_f,
                out_features=out_f,
                bias=(merged_b is not None),
                device=merged_w.device,
                dtype=merged_w.dtype,
            )
            print("plain linear merged WEIGHTS")
            with torch.no_grad():
                plain_linear.weight.copy_(merged_w)
                if merged_b is not None and plain_linear.bias is not None:
                    print("plain linear merged BIASES")
                    plain_linear.bias.copy_(merged_b)

            parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = raw_policy.get_submodule(parent_name) if parent_name else raw_policy
            setattr(parent, attr_name, plain_linear)

    restored_biases = _restore_missing_vision_biases(raw_policy, model_id)
    print(f"[export_merged_policy] Restored {restored_biases} missing vision_model bias tensors.")

    state_shape = (8,)
    action_shape = (7,)
    if dataset_features:
        if "observation.state" in dataset_features and "shape" in dataset_features["observation.state"]:
            state_shape = tuple(dataset_features["observation.state"]["shape"])
            print("state_shape: ", state_shape)
        if "action" in dataset_features and "shape" in dataset_features["action"]:
            action_shape = tuple(dataset_features["action"]["shape"])
            print("action_shape: ", action_shape)

    export_config = copy.deepcopy(raw_policy.config) if hasattr(raw_policy, "config") else None
    if export_config is not None:
        if hasattr(export_config, "push_to_hub"):
            export_config.push_to_hub = False
        if getattr(export_config, "input_features", None) is not None:
            export_config.input_features.pop("observation.images.camera3", None)
            if "observation.state" in export_config.input_features:
                export_config.input_features["observation.state"].shape = state_shape
        if getattr(export_config, "output_features", None) is not None:
            if "action" in export_config.output_features:
                export_config.output_features["action"].shape = action_shape
        print("export_config: ", export_config)
        raw_policy.config = export_config

    raw_policy.save_pretrained(out_dir)

    processor_kwargs = {}
    if dataset_stats is not None:
        processor_kwargs["dataset_stats"] = dataset_stats

    try:
        preprocessor, postprocessor = make_pre_post_processors(
            raw_policy.config,
            model_id,
            **processor_kwargs,
        )
    except TypeError:
        print("TypeError, no processor kwargs")
        preprocessor, postprocessor = make_pre_post_processors(
            raw_policy.config,
            model_id,
        )

    if preprocessor is not None and hasattr(preprocessor, "save_pretrained"):
        print("PREprocessor save pretrained")
        preprocessor.save_pretrained(out_dir)
    if postprocessor is not None and hasattr(postprocessor, "save_pretrained"):
        print("POSTprocessor save pretrained")
        postprocessor.save_pretrained(out_dir)

def main():
    model_id = "lerobot/smolvla_base"
    dataset_id = "lerobot/libero"

    batch_size = 8
    grad_accum_steps = 4  # 16 * 2 = 32 effective batch size
    max_steps = 1000      # optimizer steps; increase to e.g. 10000-20000 for longer runs
    save_every = 500
    ckpt_dir = Path("./outputs/smolvla_lora_sp")

    device, local_rank, is_ddp = setup_distributed()
    policy = SmolVLAPolicy.from_pretrained(model_id)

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
        r=32,
        alpha=64,                   # keeps alpha / r = 2.0 (256 / 128)
        num_experts=32,             # matches r ("vector bank size = r")
        target_threshold=0.9,
        target_threshold_init=0.9,  # energy threshold η
        use_spec_loss=True,         # spectral concentration loss
    )

    apply_lora_sp(policy, target_prefixes, target_keywords, msp_cfg)
    policy.to(device)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    print("num of trainable_params: ", len(trainable_params))
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)

    if is_ddp:
        policy = DDP(policy, device_ids=[local_rank], find_unused_parameters=False)

    policy_cfg = (policy.module if is_ddp else policy).config

    meta_dataset = LeRobotDataset(dataset_id)
    delta_timestamps = build_action_delta_timestamps(policy_cfg, meta_dataset.meta.fps)
    dataset = LeRobotDataset(dataset_id, delta_timestamps=delta_timestamps)

    preprocess, _ = make_pre_post_processors(
        policy_cfg,
        model_id,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "normalizer_processor": {"stats": dataset.meta.stats},
        },
    )

    sampler = DistributedSampler(dataset, shuffle=True) if is_ddp else None
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
    )

    policy.train()
    optimizer.zero_grad()

    step = 0
    micro_step = 0
    accum_task_loss = 0.0
    accum_total_loss = 0.0
    accum_spec_loss = 0.0
    accum_bal_loss = 0.0
    accum_z_loss = 0.0
    window_start = time.perf_counter()

    pbar = tqdm(
        total=max_steps,
        initial=step,
        desc="SmolVLA LoRA-SP",
        unit="step",
        disable=(local_rank != 0),
        dynamic_ncols=True,
    )
    step_times: list[float] = []
    epoch = 0

    while step < max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1

        for batch in dataloader:
            if step >= max_steps:
                break

            if micro_step == 0:
                window_start = time.perf_counter()

            batch = preprocess(batch)

            for src_key, dst_key in RENAME_MAP.items():
                if src_key in batch and dst_key not in batch:
                    batch[dst_key] = batch[src_key]

            if step == 0 and micro_step == 0:
                print("[train batch] keys:", list(batch.keys()))
                for k, v in batch.items():
                    if torch.is_tensor(v):
                        print(f"  {k}: shape={tuple(v.shape)}, dtype={v.dtype}, device={v.device}")
                    else:
                        print(f"  {k}: type={type(v).__name__}, value={str(v)[:120]}")

            is_accum_boundary = ((micro_step + 1) % grad_accum_steps == 0)
            sync_ctx = policy.no_sync() if (is_ddp and not is_accum_boundary) else nullcontext()

            with sync_ctx:
                outputs = policy(batch)
                loss = outputs[0] if isinstance(outputs, tuple) else outputs

                raw_policy = policy.module if is_ddp else policy
                msp_modules = [m for m in raw_policy.modules() if isinstance(m, LoraMSPLinear)]

                spec_losses = [m.compute_spec_loss() for m in msp_modules]
                bal_losses = [loss_t for m in msp_modules if (loss_t := m.compute_balance_loss()) is not None]
                z_losses = [loss_t for m in msp_modules if (loss_t := m.compute_z_loss()) is not None]

                spec_loss = torch.stack(spec_losses).mean() if spec_losses else torch.tensor(0.0, device=device)
                bal_loss = torch.stack(bal_losses).mean() if bal_losses else torch.tensor(0.0, device=device)
                z_loss = torch.stack(z_losses).mean() if z_losses else torch.tensor(0.0, device=device)

                total_loss = loss + 1e-2 * spec_loss + 1e-3 * bal_loss + 1e-2 * z_loss
                graph_anchor = sum((p.sum() * 0.0) for p in trainable_params)
                total_loss = total_loss + graph_anchor

                scaled_loss = total_loss / grad_accum_steps
                scaled_loss.backward()

            accum_task_loss += loss.item() / grad_accum_steps
            accum_total_loss += total_loss.item() / grad_accum_steps
            accum_spec_loss += spec_loss.item() / grad_accum_steps
            accum_bal_loss += bal_loss.item() / grad_accum_steps
            accum_z_loss += z_loss.item() / grad_accum_steps
            micro_step += 1

            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                dt = time.perf_counter() - window_start
                step_times.append(dt)

                if local_rank == 0:
                    avg_dt = sum(step_times[-50:]) / len(step_times[-50:])
                    eta_sec = avg_dt * (max_steps - (step + 1))
                    pbar.set_postfix(
                        loss=f"{accum_total_loss:.4f}",
                        s_step=f"{dt:.2f}s",
                        eta=f"{eta_sec / 60:.1f}m",
                    )
                    pbar.update(1)

                log_every = 50
                if step % log_every == 0 and local_rank == 0:
                    tqdm.write(
                        f"step={step} total_loss={accum_total_loss:.4f} "
                        f"task_loss={accum_task_loss:.4f} spec={accum_spec_loss:.4f} "
                        f"bal={accum_bal_loss:.4f} z={accum_z_loss:.4f} "
                        f"dt={dt:.2f}s"
                    )

                step += 1
                accum_task_loss = 0.0
                accum_total_loss = 0.0
                accum_spec_loss = 0.0
                accum_bal_loss = 0.0
                accum_z_loss = 0.0

                if step > 0 and step % save_every == 0 and local_rank == 0:
                    save_checkpoint(ckpt_dir, step, policy, optimizer, is_ddp)

    pbar.close()

    if local_rank == 0 and step_times:
        mean_dt = sum(step_times) / len(step_times)
        print(
            f"Completed {len(step_times)} optimizer steps ({micro_step} micro-batches) "
            f"| avg={mean_dt:.3f}s/step | est. 1000 steps={(mean_dt * 1000) / 60:.1f} min"
        )

    raw_policy = policy.module if is_ddp else policy
    if local_rank == 0:
        print(preprocess)
        for step_obj in preprocess.steps:
            if "normalizer" in type(step_obj).__name__.lower():
                print("action mean:", dataset.meta.stats["action"]["mean"])
                print("normalizer stats keys:", list(getattr(step_obj, "stats", {}).keys()))
        save_checkpoint(ckpt_dir, step, policy, optimizer, is_ddp)
        eval_meta_dir = Path("./outputs/smolvla_lora_sp_eval")
        prepare_eval_metadata(
            raw_policy=raw_policy,
            eval_meta_dir=eval_meta_dir,
            model_id=model_id,
            dataset_stats=getattr(getattr(dataset, "meta", None), "stats", None),
            dataset_features=getattr(getattr(dataset, "meta", None), "features", None),
        )
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()