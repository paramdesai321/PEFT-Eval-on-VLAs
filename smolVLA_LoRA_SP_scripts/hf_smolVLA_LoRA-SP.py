import copy
import importlib.util
import json
import math
import os
import sys
import time
import types
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import datetime

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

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

MODEL_ID = "HuggingFaceVLA/smolvla_libero"
DATASET_ID = "lerobot/libero"
SPLIT_SEED = 43
LEARNING_RATE = 1e-4
# WARMUP_STEPS = 500
# LOG_EVERY_STEPS = 50
# ACTION_METRIC_EVERY = 250
# VAL_EVERY_STEPS = 1000

WARMUP_STEPS = 10
LOG_EVERY_STEPS = 10
ACTION_METRIC_EVERY = 25
VAL_EVERY_STEPS = 50

# Development caps: set to e.g. 10 / 50 for fast sanity checks, or None for full test split.
MAX_TEST_EPISODES: int | None = 10
MAX_TEST_BATCHES: int | None = 50

# Quick-test caps for validation (set to None for full validation split)
MAX_VAL_EPISODES: int | None = 10
MAX_VAL_BATCHES: int | None = 50


@dataclass
class EvaluationStatistics:
    avg_loss: float = 0.0
    total_steps: int = 0
    action_metric_count: int = 0
    action_mse_losses: list[float] = field(default_factory=list)
    action_mae_losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    learning_rates: list[float] = field(default_factory=list)
    flow_matching_losses: list[float] = field(default_factory=list)
    scaled_losses: list[float] = field(default_factory=list)
    avg_val_losses: list[float] = field(default_factory=list)
    task_losses: list[float] = field(default_factory=list)
    spec_losses: list[float] = field(default_factory=list)
    bal_losses: list[float] = field(default_factory=list)
    z_losses: list[float] = field(default_factory=list)
    peak_vram_gb: float = 0.0


def setup_distributed():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(minutes=60),
        )
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        return device, local_rank, True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device, 0, False


def apply_lora_sp(
    model: torch.nn.Module,
    target_prefixes: tuple[str, ...],
    target_keywords: tuple[str, ...],
    msp_cfg: LoraMSPConfig,
):
    for param in model.parameters():
        param.requires_grad = False

    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear):
            in_scope = not target_prefixes or name.startswith(target_prefixes)
            matches_layer = any(name.endswith(kw) for kw in target_keywords)
            if in_scope and matches_layer:
                parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
                parent = model.get_submodule(parent_name) if parent_name else model
                wrapped = LoraMSPLinear(module, msp_cfg)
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
    model_id: str = MODEL_ID,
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
        return {"action": [idx / fps for idx in action_delta_indices]}

    chunk_size = getattr(policy_cfg, "chunk_size", None)
    if chunk_size is None:
        chunk_size = getattr(policy_cfg, "n_action_steps", 50)
    return {"action": [step_idx / fps for step_idx in range(chunk_size)]}


def _normalize_batch(raw_batch: dict, preprocessor, device: torch.device) -> dict:
    batch = preprocessor(raw_batch)
    for src_key, dst_key in RENAME_MAP.items():
        if src_key in batch and dst_key not in batch:
            batch[dst_key] = batch[src_key]
    for k, v in batch.items():
        if torch.is_tensor(v) and v.device != device:
            batch[k] = v.to(device)
    return batch


def compute_action_metrics(raw_policy: torch.nn.Module, batch: dict) -> tuple[float, float]:
    was_training = raw_policy.training
    try:
        raw_policy.eval()
        raw_policy.reset()
        with torch.inference_mode():
            predicted_actions = raw_policy.predict_action_chunk(batch)
            target_actions = batch["action"]

            T = min(predicted_actions.shape[1], target_actions.shape[1])
            A = min(predicted_actions.shape[2], target_actions.shape[2])

            predicted_actions = predicted_actions[:, :T, :A].float()
            target_actions = target_actions[:, :T, :A].float()

            squared_error = (predicted_actions - target_actions).square()
            absolute_error = (predicted_actions - target_actions).abs()

            action_is_pad = batch.get("action_is_pad")
            if action_is_pad is not None:
                mask = (~action_is_pad[:, :T]).unsqueeze(-1).expand_as(squared_error)
                denominator = mask.sum().clamp_min(1)
                mse = (squared_error * mask).sum() / denominator
                mae = (absolute_error * mask).sum() / denominator
            else:
                mse = squared_error.mean()
                mae = absolute_error.mean()

        return mse.item(), mae.item()
    finally:
        raw_policy.train(was_training)


def validate_smolvla(
    raw_policy: torch.nn.Module,
    val_dataloader: DataLoader,
    val_preprocessor,
    device: torch.device,
    max_batches: int | None = MAX_VAL_BATCHES,
) -> float:
    was_training = raw_policy.training
    raw_policy.eval()
    total_loss = 0.0
    total_samples = 0
    total_batches = (
        min(len(val_dataloader), max_batches)
        if max_batches is not None
        else len(val_dataloader)
    )

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    val_pbar = tqdm(
        total=total_batches,
        desc="Validating",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
    )

    with torch.inference_mode():
        for batch_idx, raw_batch in enumerate(val_dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch = _normalize_batch(raw_batch, val_preprocessor, device)
            with amp_ctx:
                outputs = raw_policy(batch)
                loss = outputs[0] if isinstance(outputs, tuple) else outputs
            bsz = batch["action"].shape[0]
            loss_val = loss.detach().float().item()
            total_loss += loss_val * bsz
            total_samples += bsz
            val_pbar.set_postfix(val_loss=f"{total_loss / max(1, total_samples):.4f}")
            val_pbar.update(1)

    val_pbar.close()
    raw_policy.train(was_training)
    return total_loss / max(1, total_samples)


def test_smolvla(
    raw_policy: torch.nn.Module,
    episodes: list[int],
    policy_cfg,
    fps: float,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    max_episodes: int | None = MAX_TEST_EPISODES,
    max_batches: int | None = MAX_TEST_BATCHES,
) -> EvaluationStatistics:
    selected_episodes = episodes[:max_episodes] if max_episodes is not None else episodes
    test_meta = LeRobotDataset(DATASET_ID, episodes=selected_episodes)
    delta_timestamps = build_action_delta_timestamps(policy_cfg, fps)
    test_dataset = LeRobotDataset(
        DATASET_ID,
        episodes=selected_episodes,
        delta_timestamps=delta_timestamps,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    test_preprocessor, _ = make_pre_post_processors(
        policy_cfg,
        MODEL_ID,
        dataset_stats=test_meta.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    total_batches = (
        min(len(test_dataloader), max_batches)
        if max_batches is not None
        else len(test_dataloader)
    )
    print(
        f"Running test eval on {len(selected_episodes)}/{len(episodes)} episodes "
        f"({total_batches}/{len(test_dataloader)} batches)...",
        flush=True,
    )

    test_stats = EvaluationStatistics()
    total_loss = 0.0
    total_mse = 0.0
    total_mae = 0.0
    total_samples = 0

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    raw_policy.eval()
    raw_policy.reset()

    test_pbar = tqdm(
        total=total_batches,
        desc="Test Eval",
        unit="batch",
        dynamic_ncols=True,
    )

    with torch.inference_mode():
        for batch_index, raw_batch in enumerate(test_dataloader):
            if max_batches is not None and batch_index >= max_batches:
                break

            batch = _normalize_batch(raw_batch, test_preprocessor, device)
            with amp_ctx:
                outputs = raw_policy(batch)
                loss = outputs[0] if isinstance(outputs, tuple) else outputs

            loss_val = loss.detach().float().item()
            bsz = batch["action"].shape[0]
            total_loss += loss_val * bsz
            total_samples += bsz
            test_stats.flow_matching_losses.append(loss_val)

            action_mse, action_mae = compute_action_metrics(raw_policy, batch)
            total_mse += action_mse * bsz
            total_mae += action_mae * bsz
            test_stats.action_mse_losses.append(action_mse)
            test_stats.action_mae_losses.append(action_mae)
            test_stats.action_metric_count += 1

            test_pbar.set_postfix(
                loss=f"{total_loss / max(1, total_samples):.4f}",
                mae=f"{total_mae / max(1, total_samples):.4f}",
            )
            test_pbar.update(1)

            if (batch_index + 1) % 10 == 0 or (batch_index + 1) == total_batches:
                tqdm.write(
                    f"Test Batch {batch_index + 1}/{total_batches} | "
                    f"Loss: {loss_val:.6f} | MSE: {action_mse:.6f} | MAE: {action_mae:.6f}"
                )

    test_pbar.close()

    # Clear cached/fragmented memory left by predict_action_chunk before training starts
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    test_stats.avg_loss = total_loss / max(1, total_samples)
    if device.type == "cuda":
        test_stats.peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    print(
        f"Test Summary | Avg Loss: {test_stats.avg_loss:.6f} | "
        f"Avg MSE: {total_mse / max(1, total_samples):.6f} | "
        f"Avg MAE: {total_mae / max(1, total_samples):.6f}",
        flush=True,
    )
    return test_stats


def dump_stats(train_stats: EvaluationStatistics, test_stats: EvaluationStatistics | None) -> None:
    with open("./lora_train_evaluation_statistics.json", "w") as f:
        json.dump(vars(train_stats), f, indent=4)
    if test_stats is not None:
        with open("./lora_test_evaluation_statistics.json", "w") as f:
            json.dump(vars(test_stats), f, indent=4)


def main():
    model_id = MODEL_ID
    dataset_id = DATASET_ID

    # batch_size = 8
    # grad_accum_steps = 4  # 8 * 4 = 32 per rank (64 across 2 DDP GPUs)
    batch_size = 4
    grad_accum_steps = 8  # 4 * 8 = 32 per rank (64 across 2 DDP GPUs)
    # max_steps = 1000
    # save_every = 500
    max_steps = 50
    save_every = 50
    ckpt_dir = Path("./outputs/smolvla_lora_sp")

    device, local_rank, is_ddp = setup_distributed()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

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
        alpha=64,
        num_experts=32,
        target_threshold=0.9,
        target_threshold_init=0.9,
        use_spec_loss=True,
    )

    apply_lora_sp(policy, target_prefixes, target_keywords, msp_cfg)
    policy.to(device)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    print("num of trainable_params: ", len(trainable_params), flush=True)
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=1e-4)

    def lr_lambda(s: int) -> float:
        if s < WARMUP_STEPS:
            return float(s + 1) / float(max(1, WARMUP_STEPS))
        progress = float(s - WARMUP_STEPS) / float(max(1, max_steps - WARMUP_STEPS))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if is_ddp:
        policy = DDP(policy, device_ids=[local_rank], find_unused_parameters=False)

    raw_policy = policy.module if is_ddp else policy
    policy_cfg = raw_policy.config

    # Deterministic 80 / 10 / 10 episode split
    meta_dataset = LeRobotDataset(dataset_id)
    fps = meta_dataset.meta.fps
    all_episodes = np.arange(meta_dataset.meta.total_episodes)
    shuffled_episodes = np.random.default_rng(SPLIT_SEED).permutation(all_episodes)
    n_eps = len(shuffled_episodes)
    train_end = int(0.80 * n_eps)
    val_end = int(0.90 * n_eps)
    train_episodes = shuffled_episodes[:train_end].tolist()
    val_episodes = shuffled_episodes[train_end:val_end].tolist()
    test_episodes = shuffled_episodes[val_end:].tolist()

    if local_rank == 0:
        print(
            f"Episode split (seed={SPLIT_SEED}) total={n_eps}: "
            f"train={len(train_episodes)}, val={len(val_episodes)}, test={len(test_episodes)}",
            flush=True,
        )

    delta_timestamps = build_action_delta_timestamps(policy_cfg, fps)
    train_dataset = LeRobotDataset(
        dataset_id,
        episodes=train_episodes,
        delta_timestamps=delta_timestamps,
    )
    train_preprocess, _ = make_pre_post_processors(
        policy_cfg,
        model_id,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "normalizer_processor": {"stats": train_dataset.meta.stats},
        },
    )

    sampler = DistributedSampler(train_dataset, shuffle=True) if is_ddp else None
    dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    selected_val_episodes = (
        val_episodes[:MAX_VAL_EPISODES] if MAX_VAL_EPISODES is not None else val_episodes
    )
    
    val_dataset = LeRobotDataset(
        dataset_id,
        episodes=selected_val_episodes,
        delta_timestamps=delta_timestamps,
    )
    val_preprocessor, _ = make_pre_post_processors(
        policy_cfg,
        model_id,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "normalizer_processor": {"stats": val_dataset.meta.stats},
        },
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    test_stats: EvaluationStatistics | None = None
    if local_rank == 0:
        test_stats = test_smolvla(
            raw_policy=raw_policy,
            episodes=test_episodes,
            policy_cfg=policy_cfg,
            fps=fps,
            batch_size=batch_size,
            num_workers=2,
            device=device,
            max_episodes=MAX_TEST_EPISODES,
            max_batches=MAX_TEST_BATCHES,
        )
    if is_ddp:
        dist.barrier()

    train_stats = EvaluationStatistics(total_steps=max_steps)
    policy.train()
    optimizer.zero_grad()

    step = 0
    micro_step = 0
    accum_task_loss = 0.0
    accum_total_loss = 0.0
    accum_spec_loss = 0.0
    accum_bal_loss = 0.0
    accum_z_loss = 0.0
    window_task_loss = 0.0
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

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    while step < max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1

        for raw_batch in dataloader:
            if step >= max_steps:
                break

            if micro_step == 0:
                window_start = time.perf_counter()

            batch = _normalize_batch(raw_batch, train_preprocess, device)

            if step == 0 and micro_step == 0 and local_rank == 0:
                print("[train batch] keys:", list(batch.keys()), flush=True)

            is_accum_boundary = ((micro_step + 1) % grad_accum_steps == 0)
            sync_ctx = policy.no_sync() if (is_ddp and not is_accum_boundary) else nullcontext()

            with amp_ctx:
                with sync_ctx:
                    outputs = policy(batch)
                    loss = outputs[0] if isinstance(outputs, tuple) else outputs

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

            task_val = loss.detach().float().item()
            total_val = total_loss.detach().float().item()
            spec_val = spec_loss.detach().float().item()
            bal_val = bal_loss.detach().float().item()
            z_val = z_loss.detach().float().item()
            scaled_val = scaled_loss.detach().float().item()

            accum_task_loss += task_val / grad_accum_steps
            accum_total_loss += total_val / grad_accum_steps
            accum_spec_loss += spec_val / grad_accum_steps
            accum_bal_loss += bal_val / grad_accum_steps
            accum_z_loss += z_val / grad_accum_steps
            window_task_loss += task_val

            if local_rank == 0:
                train_stats.flow_matching_losses.append(task_val)
                train_stats.scaled_losses.append(scaled_val)

            micro_step += 1

            if is_accum_boundary:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                dt = time.perf_counter() - window_start
                step_times.append(dt)
                current_lr = scheduler.get_last_lr()[0]

                if local_rank == 0:
                    train_stats.grad_norms.append(grad_norm)
                    train_stats.learning_rates.append(current_lr)
                    train_stats.task_losses.append(accum_task_loss)
                    train_stats.spec_losses.append(accum_spec_loss)
                    train_stats.bal_losses.append(accum_bal_loss)
                    train_stats.z_losses.append(accum_z_loss)

                step += 1

                if local_rank == 0:
                    avg_dt = sum(step_times[-50:]) / len(step_times[-50:])
                    eta_sec = avg_dt * (max_steps - step)
                    pbar.set_postfix(
                        loss=f"{accum_total_loss:.4f}",
                        s_step=f"{dt:.2f}s",
                        eta=f"{eta_sec / 60:.1f}m",
                    )
                    pbar.update(1)

                if step % LOG_EVERY_STEPS == 0 and local_rank == 0:
                    peak_vram_gb = (
                        torch.cuda.max_memory_allocated(device) / (1024**3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    avg_loss = window_task_loss / (LOG_EVERY_STEPS * grad_accum_steps)
                    train_stats.avg_loss = avg_loss
                    train_stats.peak_vram_gb = peak_vram_gb
                    tqdm.write(
                        f"Step {step}/{max_steps} | "
                        f"Flow-Matching Loss: {avg_loss:.4f} | "
                        f"Running Loss: {window_task_loss:.4f} | "
                        f"total={accum_total_loss:.4f} spec={accum_spec_loss:.4f} "
                        f"bal={accum_bal_loss:.4f} z={accum_z_loss:.4f} | "
                        f"LR: {current_lr:.2e} | Grad Norm: {grad_norm:.4f} | "
                        f"Peak VRAM: {peak_vram_gb:.2f} GB"
                    )
                    window_task_loss = 0.0

                if step % ACTION_METRIC_EVERY == 0:
                    if local_rank == 0:
                        action_mse, action_mae = compute_action_metrics(raw_policy, batch)
                        train_stats.action_mse_losses.append(action_mse)
                        train_stats.action_mae_losses.append(action_mae)
                        train_stats.action_metric_count += 1
                        tqdm.write(
                            f"Action MSE: {action_mse:.6f} | Action MAE: {action_mae:.6f}"
                        )
                    if is_ddp:
                        dist.barrier()

                if step % VAL_EVERY_STEPS == 0:
                    if local_rank == 0:
                        val_avg_loss = validate_smolvla(
                            raw_policy, val_dataloader, val_preprocessor, device
                        )
                        train_stats.avg_val_losses.append(val_avg_loss)
                        tqdm.write(f"Validation Loss @ step {step}: {val_avg_loss:.6f}")
                    if is_ddp:
                        dist.barrier()

                accum_task_loss = 0.0
                accum_total_loss = 0.0
                accum_spec_loss = 0.0
                accum_bal_loss = 0.0
                accum_z_loss = 0.0

                if step > 0 and step % save_every == 0 and local_rank == 0:
                    save_checkpoint(ckpt_dir, step, policy, optimizer, is_ddp)
                    dump_stats(train_stats, test_stats)

    pbar.close()
    train_stats.total_steps = step

    if local_rank == 0 and step_times:
        mean_dt = sum(step_times) / len(step_times)
        print(
            f"Completed {len(step_times)} optimizer steps ({micro_step} micro-batches) "
            f"| avg={mean_dt:.3f}s/step | est. 1000 steps={(mean_dt * 1000) / 60:.1f} min",
            flush=True,
        )

    if local_rank == 0:
        save_checkpoint(ckpt_dir, step, policy, optimizer, is_ddp)
        dump_stats(train_stats, test_stats)
        eval_meta_dir = Path("./outputs/smolvla_lora_sp_eval")
        prepare_eval_metadata(
            raw_policy=raw_policy,
            eval_meta_dir=eval_meta_dir,
            model_id=model_id,
            dataset_stats=getattr(getattr(train_dataset, "meta", None), "stats", None),
            dataset_features=getattr(getattr(train_dataset, "meta", None), "features", None),
        )

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()