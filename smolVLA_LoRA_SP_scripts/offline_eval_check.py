import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors

from eval_lora_sp import (
    LoraMSPConfig,
    LoraMSPLinear,
    load_trained_lora_sp_policy,
)


def _run_postprocessor(postprocessor, pred_tensor: torch.Tensor) -> torch.Tensor:
    if postprocessor is None:
        return pred_tensor
    try:
        out = postprocessor(pred_tensor)
    except Exception:
        out = postprocessor({"action": pred_tensor})
    if isinstance(out, dict) and "action" in out:
        out = out["action"]
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model_id = "lerobot/smolvla_base"
    meta_dir = Path("outputs/smolvla_lora_sp_eval")
    checkpoint_pt = Path("outputs/smolvla_lora_sp/checkpoint_step_5000.pt")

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

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=str(meta_dir),
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )

    ds_meta = LeRobotDatasetMetadata("lerobot/libero")
    chunk_size = getattr(policy.config, "chunk_size", 50)
    delta_timestamps = {"action": [i / ds_meta.fps for i in range(chunk_size)]}

    dataset = LeRobotDataset("lerobot/libero", delta_timestamps=delta_timestamps)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    batch = next(iter(loader))

    gt = batch["action"].clone().float()  # (16, chunk_size, 7)

    # Ensure task / complementary_data is present if preprocessor's tokenizer step reads it
    proc_input = dict(batch)
    proc = preprocessor(proc_input)
    if isinstance(proc, dict) and "observation" in proc and isinstance(proc["observation"], dict):
        model_inputs = proc["observation"]
        for k in ("observation.language.tokens", "observation.language.attention_mask", "task"):
            if k in proc and k not in model_inputs:
                model_inputs[k] = proc[k]
    else:
        model_inputs = proc

    torch.manual_seed(0)
    with torch.no_grad():
        pred = policy.predict_action_chunk(model_inputs)
        pred = _run_postprocessor(postprocessor, pred)
        if torch.is_tensor(pred):
            pred = pred.detach().cpu().float()

    pred = pred[..., : gt.shape[-1]]
    if pred.shape != gt.shape:
        min_len = min(pred.shape[1], gt.shape[1])
        pred = pred[:, :min_len, :]
        gt_cmp = gt[:, :min_len, :]
    else:
        gt_cmp = gt

    model_l1 = F.l1_loss(pred, gt_cmp).item()
    mean_baseline = gt_cmp.mean(dim=(0, 1), keepdim=True).expand_as(gt_cmp)
    mean_l1 = F.l1_loss(mean_baseline, gt_cmp).item()

    print(f"model L1:              {model_l1:.6f}")
    print(f"mean-action baseline:  {mean_l1:.6f}")

    # Check 1: Are LoRA-SP B matrices non-zero?
    checked_adapter = False
    for name, mod in policy.named_modules():
        if isinstance(mod, LoraMSPLinear):
            b_mean = mod.B.detach().abs().mean().item()
            a_mean = mod.A.detach().abs().mean().item()
            print(f"adapter sample [{name}]: |A| mean={a_mean:.6f}, |B| mean={b_mean:.6f}")
            checked_adapter = True
            break
    if not checked_adapter:
        print("WARNING: No LoraMSPLinear module found on policy.")

    # Check 2: Inspect preprocessor & postprocessor steps / stats
    print("\n--- Preprocessor ---")
    print(preprocessor)
    print("\n--- Postprocessor ---")
    print(postprocessor)

    stats_file = meta_dir / "stats.json"
    if stats_file.exists():
        stats_data = json.loads(stats_file.read_text())
        print("\nSaved stats keys:", list(stats_data.keys()))
        if "action" in stats_data:
            print("Saved action stats:", stats_data["action"])
    else:
        print(f"\nNo {stats_file} found in {meta_dir} (files: {[p.name for p in meta_dir.iterdir()] if meta_dir.exists() else []})")


if __name__ == "__main__":
    main()