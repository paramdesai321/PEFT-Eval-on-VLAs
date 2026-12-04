"""Evaluate an NF4 QLoRA SmolVLA checkpoint in LIBERO/MuJoCo."""
import tempfile
import argparse
import json
import os
import platform
import random
from pathlib import Path
from lerobot.envs.configs import LiberoEnvConfig
if platform.system() != 'Darwin':
    os.environ.setdefault('MUJOCO_GL', 'egl')

BASE_MODEL = 'HuggingFaceVLA/smolvla_libero'
REQUIRED = ('config.json', 'policy_preprocessor.json', 'policy_postprocessor.json',
            'policy_preprocessor_step_5_normalizer_processor.safetensors',
            'policy_postprocessor_step_1_unnormalizer_processor.safetensors',
            'lora_adapter/adapter_config.json', 'trainable_heads.pt',
            'tokenizer/tokenizer_config.json')


def validate_checkpoint(path):
    missing = [name for name in REQUIRED if not (path / name).is_file()]
    if not any((path / 'lora_adapter' / name).is_file() for name in
               ('adapter_model.safetensors', 'adapter_model.bin')):
        missing.append('lora_adapter/adapter_model.safetensors or .bin')
    if missing:
        raise FileNotFoundError(f'Incomplete checkpoint {path}: {missing}')
    return path


def resolve_checkpoint(path):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    if (path / 'config.json').exists() or path.name.startswith('step_'):
        return validate_checkpoint(path)
    steps = sorted((p for p in path.iterdir() if p.is_dir() and
                    p.name.startswith('step_') and p.name[5:].isdigit()),
                   key=lambda p: int(p.name[5:]))
    if not steps:
        raise FileNotFoundError(f'No step_* checkpoints in {path}')
    return validate_checkpoint(steps[-1])


TRAINABLE_HEAD_PREFIXES = (
    'model.state_proj', 'model.action_in_proj', 'model.action_out_proj',
    'model.action_time_mlp_in', 'model.action_time_mlp_out',
)


def replace_linear_with_4bit(
    module, skip_prefixes, prefix=""
):
    import bitsandbytes as bnb
    from torch import nn
    count = 0
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name

        if any(full_name.startswith(p) for p in skip_prefixes):
            continue

        if isinstance(child, nn.Linear):
            in_features = child.in_features
            out_features = child.out_features
            has_bias = child.bias is not None
            quant_storage = child.weight.dtype

            newly_quantized_layer = bnb.nn.Linear4bit(
                input_features=in_features,
                output_features=out_features,
                bias=has_bias,
                compute_dtype=child.weight.dtype,
                quant_type="nf4",
                quant_storage=quant_storage,
            )

            newly_quantized_layer.weight = bnb.nn.Params4bit(
                child.weight.detach().clone(),
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
                quant_storage=quant_storage,
            )

            if has_bias:
                newly_quantized_layer.bias = nn.Parameter(
                    child.bias.detach().clone(),
                    requires_grad=child.bias.requires_grad,
                )

            setattr(module, name, newly_quantized_layer)
            count += 1
        else:
            count += replace_linear_with_4bit(child, skip_prefixes, full_name)
    return count


def restore_heads(policy, checkpoint, torch):
    state = torch.load(checkpoint / 'trainable_heads.pt', map_location='cpu', weights_only=True)
    expected = {f'{prefix}.{suffix}' for prefix in TRAINABLE_HEAD_PREFIXES
                for suffix in ('weight', 'bias')}
    if not isinstance(state, dict) or set(state) != expected:
        raise ValueError('trainable_heads.pt must contain exactly the ten expected tensors')
    params = dict(policy.named_parameters())
    for key in sorted(expected):
        value = state[key]
        if (key not in params or not torch.is_tensor(value) or
                value.shape != params[key].shape or value.dtype != torch.bfloat16):
            raise ValueError(f'Incompatible BF16 head tensor: {key}')
        if not torch.isfinite(value).all():
            raise ValueError(f'Non-finite head tensor: {key}')
    # Cast before copying: load_state_dict alone would silently cast to FP32.
    with torch.no_grad():
        for key in sorted(expected):
            params[key].data = params[key].data.to(torch.bfloat16)
            params[key].copy_(state[key])
    print(f'Restored {len(expected)} BF16 head tensors')


def goal_snapshot(raw_env):
    """Read BDDL goal predicates from the live LIBERO task domain."""
    domain = raw_env.env
    goals = domain.parsed_problem['goal_state']
    if not goals:
        raise RuntimeError('LIBERO task has no goal predicates; SSR undefined')
    predicates = [dict(predicate=list(goal), satisfied=bool(domain._eval_predicate(goal)))
                  for goal in goals]
    return {'predicates': predicates,
            'soft_success': sum(p['satisfied'] for p in predicates) / len(predicates)}


def install_ssr_tracker(vec):
    """Track final action state before LeRobot 0.4.4 performs internal reset."""
    if vec.num_envs != 1 or getattr(vec, "use_async_envs", False):
        raise RuntimeError(
            "SSR tracker requires a synchronous single-environment rollout"
        )

    # Support both old and new LeRobot versions
    inner_envs = getattr(vec, "envs", None)

    if inner_envs is None:
        inner_envs = getattr(vec, "_envs", None)

    if inner_envs is None or len(inner_envs) != 1:
        raise RuntimeError("Cannot access underlying LIBERO environment")

    env = inner_envs[0]    

    original_step = env.step
    episodes = []
    steps = 0
    horizon = int(env._max_episode_steps)

    def tracked_step(action):
        nonlocal steps
        raw = env._env
        raw_step = raw.step
        snapshots = []

        def capture_step(*args, **kwargs):
            result = raw_step(*args, **kwargs)
            # The first raw step is the policy action. Later calls can be
            # reset warm-up actions and must not overwrite its state.
            if not snapshots:
                snapshots.append(goal_snapshot(raw))
            return result

        raw.step = capture_step
        try:
            result = original_step(action)
        finally:
            raw.step = raw_step
        if len(snapshots) != 1:
            raise RuntimeError('Could not capture LIBERO action state for SSR')
        _, _, terminated, truncated, info = result
        steps += 1
        if terminated or truncated or steps >= horizon:
            record = snapshots[0]
            record['episode_ix'] = len(episodes)
            record['steps'] = steps
            record['success'] = bool(info.get('is_success', False))
            if record['success'] != (record['soft_success'] == 1.0):
                raise RuntimeError('LIBERO success disagrees with goal predicates')
            episodes.append(record)
            steps = 0
        return result

    env.step = tracked_step
    return episodes


def add_ssr_metrics(info, records, expected_episodes):
    """Preserve native metrics and append episode-weighted SSR percentages."""
    all_scores = []
    group_scores = {}
    seen = set()
    for task in info['per_task']:
        key = (task['task_group'], task['task_id'])
        if key in seen:
            raise RuntimeError(f'Duplicate task metrics: {key}')
        seen.add(key)
        episodes = records[key]
        metrics = task['metrics']
        successes = [bool(x) for x in metrics['successes']]
        if len(episodes) != expected_episodes or len(successes) != expected_episodes:
            raise RuntimeError(f'SSR episode count mismatch for {key}: {len(episodes)}')
        if [ep['success'] for ep in episodes] != successes:
            raise RuntimeError(f'SSR and native SR disagree for {key}')
        scores = [ep['soft_success'] for ep in episodes]
        metrics['pc_soft_success'] = 100 * sum(scores) / len(scores)
        metrics['soft_success_episodes'] = episodes
        group_scores.setdefault(key[0], []).extend(scores)
        all_scores.extend(scores)
    if seen != set(records) or not all_scores:
        raise RuntimeError('Missing SSR task results')
    for group, scores in group_scores.items():
        aggregate = info['per_group'][group]
        if len(scores) != aggregate['n_episodes']:
            raise RuntimeError(f'SSR group count mismatch: {group}')
        aggregate['pc_soft_success'] = 100 * sum(scores) / len(scores)
    overall = info['overall']
    if len(all_scores) != overall['n_episodes']:
        raise RuntimeError('SSR overall episode count mismatch')
    overall['pc_soft_success'] = 100 * sum(all_scores) / len(all_scores)
    if overall['pc_soft_success'] + 1e-9 < overall['pc_success']:
        raise RuntimeError('SSR cannot be less than SR')
    info['ssr_definition'] = 'Mean fraction of BDDL goal predicates satisfied after the final policy action, multiplied by 100.'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--model-id', default=BASE_MODEL)
    p.add_argument('--device', default='auto', choices=['auto', 'cuda'])
    p.add_argument('--task', default='libero_spatial')
    p.add_argument('--task-ids', default='all')
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--start-seed', type=int, default=42)
    p.add_argument('--max-videos', type=int, default=2)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--control-mode', choices=['relative', 'absolute'], default='relative')
    args = p.parse_args()
    if args.episodes < 1 or args.max_videos < 0 or args.start_seed < 0:
        p.error('episodes must be positive; max-videos and start-seed must be nonnegative')
    try:
        ids = None if args.task_ids == 'all' else [int(x) for x in args.task_ids.split(',')]
        if ids is not None and (not ids or len(set(ids)) != len(ids) or any(x < 0 or x > 9 for x in ids)):
            raise ValueError
    except ValueError:
        p.error('task-ids must be all or unique comma-separated IDs 0 through 9')
    checkpoint = resolve_checkpoint(args.checkpoint)
    import numpy as np
    import torch
    import bitsandbytes as bnb
    from peft import PeftModel
    from lerobot.configs.policies import PreTrainedConfig
    #from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.scripts.lerobot_eval import eval_policy_all

    device = 'cuda'
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('QLoRA evaluation requires CUDA with BF16 support')
    random.seed(args.start_seed)
    np.random.seed(args.start_seed)
    torch.manual_seed(args.start_seed)
    print(f'Checkpoint: {checkpoint}; device: {device}')
    with (checkpoint / "config.json").open() as f:
        config_data = json.load(f)

    # Compatibility with LeRobot 0.4.4
    for key in ("dtype", "pretrained_revision", "optimizer_fused"):
        if key in config_data and config_data[key] is None:
            config_data.pop(key)

    with tempfile.TemporaryDirectory() as tmp_dir:
        with open(Path(tmp_dir) / "config.json", "w") as f:
            json.dump(config_data, f)

        cfg = PreTrainedConfig.from_pretrained(tmp_dir)
    if not isinstance(cfg, SmolVLAConfig):
        raise TypeError(f"Expected SmolVLAConfig, got {type(cfg)}")

    # Training loaded the original base policy before replacing linear layers.
    # Build on CPU so bitsandbytes packs NF4 weights only on the CUDA transfer.
    cfg.device = 'cpu'
    adapter = checkpoint / 'lora_adapter'
    with (adapter / 'adapter_config.json').open() as f:
        adapter_cfg = json.load(f)
    if adapter_cfg.get('peft_type') != 'LORA':
        raise ValueError('Expected a standard PEFT LoRA adapter')
    print(f"Adapter rank: {adapter_cfg['r']}; alpha: {adapter_cfg['lora_alpha']}")
    policy = SmolVLAPolicy.from_pretrained(args.model_id, config=cfg, strict=True)
    policy.cpu()
    count = replace_linear_with_4bit(policy, TRAINABLE_HEAD_PREFIXES)
    if not count:
        raise RuntimeError('No backbone linear layers quantized')
    policy.requires_grad_(False)
    policy.model.vlm_with_expert = PeftModel.from_pretrained(
        policy.model.vlm_with_expert, str(adapter), is_trainable=False)
    restore_heads(policy, checkpoint, torch)
    policy.to(device).eval()
    policy.requires_grad_(False)
    cfg.device = device
    quant_layers = [m for m in policy.modules() if isinstance(m, bnb.nn.Linear4bit)]
    if len(quant_layers) != count or any(m.weight.quant_state is None for m in quant_layers):
        raise RuntimeError('NF4 quantization incomplete after CUDA transfer')
    print(f'NF4 quantized linear layers: {count}')
    # Load saved pipeline including local tokenizer artifact and normalization.
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={
            "device_processor": {
                "device": device
            },
            "tokenizer_processor": {
                "tokenizer_name": str(checkpoint / "tokenizer")
            },
        },
    )
    env_cfg = LiberoEnvConfig(
        task=args.task,
        task_ids=ids,
        init_states=True,
        control_mode=args.control_mode,
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy.config)
    out = args.output_dir or Path('eval_logs') / checkpoint.parent.name / checkpoint.name / args.task
    out.mkdir(parents=True, exist_ok=True)
    videos = out / 'videos'
    videos.mkdir(exist_ok=True)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    for suite, tasks in envs.items():
        for task_id, vec in tasks.items():
            print("Suite:", suite)
            print("Task:", task_id)
            print("Vector type:", type(vec))
            print("Number of envs:", getattr(vec, "num_envs", None))
            print("Has envs:", hasattr(vec, "envs"))
            print("Attributes:", vars(vec).keys())
            print("Unwrapped type:", type(vec.unwrapped))
            print("Unwrapped attributes:", vars(vec.unwrapped).keys())
        try:
            records = {(suite, task_id): install_ssr_tracker(vec)
                       for suite, tasks in envs.items() for task_id, vec in tasks.items()}
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                info = eval_policy_all(envs=envs, policy=policy, env_preprocessor=env_pre,
                                       env_postprocessor=env_post, preprocessor=pre, postprocessor=post,
                                       n_episodes=args.episodes, max_episodes_rendered=args.max_videos,
                                       videos_dir=videos, start_seed=args.start_seed)
            add_ssr_metrics(info, records, args.episodes)
        finally:
            for tasks in envs.values():
                for env in tasks.values():
                    env.close()
    def encode(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f'Cannot serialize {type(obj)}')
    info['evaluation_config'] = {**vars(args), 'checkpoint': str(checkpoint), 'device': device, 'quantization': 'nf4_double',
                                 'quantized_linear_count': count, 'rank': adapter_cfg['r']}
    with (out / 'eval_info.json').open('w') as f:
        json.dump(info, f, indent=2, default=encode)
    print(json.dumps(info['overall'], indent=2, default=encode))
    print(f"Overall SR: {info['overall']['pc_success']:.2f}%")
    print(f"Overall SSR: {info['overall']['pc_soft_success']:.2f}%")
    print(f'Results: {out / "eval_info.json"}')


if __name__ == '__main__':
    main()
