"""
Unified entry point for training and deployment.

- Compatible with the existing `utils/entry.py` (SFT) and `sft.sh`.
- The deployment entry (`mode=deploy`) starts the service directly with the
  vLLM backend.

Examples:
  Training:
    python -m train_utils.entry --mode sft --preset y01

  Deploying the base model:
    python -m train_utils.entry --mode deploy --preset y01

  Deploying the base model + LoRA:
    python -m train_utils.entry --mode deploy --preset y01 --adapter-path /path/to/checkpoint-XX
"""

import argparse
import json
import os
import subprocess
from typing import Any, Dict, List

from .presets import MODEL_PRESETS, SFT_PRESETS, SftPreset

try:
    # ms-swift >= 4.x
    from swift.arguments import RLHFArguments, SftArguments as TrainArguments  # type: ignore
    from swift.pipelines.train.rlhf import rlhf_main  # type: ignore
    from swift.pipelines.train.sft import sft_main  # type: ignore
except ImportError:
    # ms-swift 3.x
    from swift.llm import RLHFArguments, TrainArguments, rlhf_main, sft_main  # type: ignore

# Let `swift` / `modelscope` reuse the shared cache directly.
os.environ.setdefault("MODELSCOPE_CACHE", "../shared_data/modelscope")


def _gpu_count_from_cuda_visible() -> int:
    """Match `entry.sh`: count the non-empty comma-separated IDs in `CUDA_VISIBLE_DEVICES`."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return 8
    ids = [x.strip() for x in raw.split(",") if x.strip()]
    return len(ids) if ids else 8


def build_train_arguments(
    preset: SftPreset,
    *,
    dataset_path: str | None = None,
    output_dir: str | None = None,
    adapters: list[str] | None = None,
    resume_from_checkpoint: str | None = None,
    resume_only_model: bool = False,
    external_plugins: list[str] | None = None,
    loss_scale: str | None = None,
) -> TrainArguments:
    """Build `TrainArguments` from the preset and environment variables."""

    def getenv_int(name: str, default: int) -> int:
        return int(os.environ.get(name, str(default)))

    def getenv_float(name: str, default: float) -> float:
        return float(os.environ.get(name, str(default)))

    max_steps_env = os.environ.get("MAX_STEPS")

    model_preset = MODEL_PRESETS[preset.model_key]

    args_dict = dict(
        model=model_preset.model_id,
        check_model=False,
        train_type="lora",
        dataset=[dataset_path or os.environ.get("DATASET_PATH", "./sft_data.jsonl")],
        split_dataset_ratio=float(
            os.environ.get("SPLIT_DATASET_RATIO", str(preset.split_dataset_ratio))
        ),
        output_dir=output_dir or os.environ.get("OUTPUT_DIR", preset.output_dir),
        learning_rate=getenv_float("LEARNING_RATE", preset.learning_rate),
        per_device_train_batch_size=getenv_int(
            "PER_DEVICE_TRAIN_BATCH_SIZE", preset.per_device_train_batch_size
        ),
        per_device_eval_batch_size=getenv_int(
            "PER_DEVICE_EVAL_BATCH_SIZE", preset.per_device_eval_batch_size
        ),
        gradient_accumulation_steps=getenv_int(
            "GRADIENT_ACCUMULATION_STEPS", preset.gradient_accumulation_steps
        ),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        num_train_epochs=getenv_float("NUM_TRAIN_EPOCHS", preset.num_train_epochs),
        lora_rank=getenv_int("LORA_RANK", preset.lora_rank),
        save_strategy="steps",
        save_steps=getenv_int("SAVE_STEPS", preset.save_steps),
        eval_strategy="steps",
        eval_steps=getenv_int("EVAL_STEPS", preset.eval_steps),
        logging_steps=getenv_int("LOGGING_STEPS", preset.logging_steps),
        max_length=getenv_int("MAX_LENGTH", preset.max_length),
        dataloader_num_workers=getenv_int(
            "DATALOADER_NUM_WORKERS", preset.dataloader_num_workers
        ),
        bf16=preset.bf16,
        fp16=preset.fp16,
        report_to=["none"],
        adapters=adapters or [],
        external_plugins=external_plugins or [],
    )

    if max_steps_env:
        args_dict["max_steps"] = int(max_steps_env)
    if loss_scale:
        args_dict["loss_scale"] = loss_scale
    if resume_from_checkpoint:
        args_dict["resume_from_checkpoint"] = resume_from_checkpoint
        args_dict["resume_only_model"] = resume_only_model

    return TrainArguments(**args_dict)


def build_rlhf_arguments(
    preset: SftPreset,
    *,
    dataset_path: str,
    output_dir: str | None = None,
    adapters: list[str] | None = None,
    external_plugins: list[str] | None = None,
    reward_funcs: list[str] | None = None,
    reward_weights: list[float] | None = None,
    rlhf_type: str = "grpo",
    beta: float | None = None,
    use_vllm: bool = False,
    vllm_mode: str = "colocate",
    vllm_server_host: str | None = None,
    vllm_server_port: int | None = None,
    max_completion_length: int = 512,
    num_generations: int = 8,
    temperature: float = 0.9,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float | None = None,
    multi_turn_scheduler: str | None = None,
    max_turns: int | None = None,
) -> RLHFArguments:
    """Build `RLHFArguments` for GRPO-style training on top of existing presets."""

    def getenv_int(name: str, default: int) -> int:
        return int(os.environ.get(name, str(default)))

    def getenv_float(name: str, default: float) -> float:
        return float(os.environ.get(name, str(default)))

    model_preset = MODEL_PRESETS[preset.model_key]
    args_dict = dict(
        model=model_preset.model_id,
        check_model=False,
        train_type="lora",
        dataset=[dataset_path],
        split_dataset_ratio=float(
            os.environ.get("SPLIT_DATASET_RATIO", str(preset.split_dataset_ratio))
        ),
        output_dir=output_dir or os.environ.get("OUTPUT_DIR", preset.output_dir),
        learning_rate=getenv_float("LEARNING_RATE", preset.learning_rate),
        per_device_train_batch_size=getenv_int(
            "PER_DEVICE_TRAIN_BATCH_SIZE", preset.per_device_train_batch_size
        ),
        per_device_eval_batch_size=getenv_int(
            "PER_DEVICE_EVAL_BATCH_SIZE", preset.per_device_eval_batch_size
        ),
        gradient_accumulation_steps=getenv_int(
            "GRADIENT_ACCUMULATION_STEPS", preset.gradient_accumulation_steps
        ),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        num_train_epochs=getenv_float("NUM_TRAIN_EPOCHS", preset.num_train_epochs),
        lora_rank=getenv_int("LORA_RANK", preset.lora_rank),
        save_strategy="steps",
        save_steps=getenv_int("SAVE_STEPS", preset.save_steps),
        eval_strategy="steps",
        eval_steps=getenv_int("EVAL_STEPS", preset.eval_steps),
        logging_steps=getenv_int("LOGGING_STEPS", preset.logging_steps),
        max_length=getenv_int("MAX_LENGTH", preset.max_length),
        max_completion_length=int(os.environ.get("MAX_COMPLETION_LENGTH", str(max_completion_length))),
        dataloader_num_workers=getenv_int(
            "DATALOADER_NUM_WORKERS", preset.dataloader_num_workers
        ),
        dataset_num_proc=int(os.environ.get("DATASET_NUM_PROC", "1")),
        bf16=preset.bf16,
        fp16=preset.fp16,
        report_to=["none"],
        adapters=adapters or [],
        external_plugins=external_plugins or [],
        rlhf_type=rlhf_type,
        reward_funcs=reward_funcs or [],
        num_generations=int(os.environ.get("NUM_GENERATIONS", str(num_generations))),
        temperature=float(os.environ.get("TEMPERATURE", str(temperature))),
        use_vllm=bool(use_vllm),
        vllm_mode=vllm_mode,
    )
    if reward_weights:
        args_dict["reward_weights"] = reward_weights
    if beta is not None:
        args_dict["beta"] = beta
    if vllm_server_host:
        args_dict["vllm_server_host"] = vllm_server_host
    if vllm_server_port is not None:
        args_dict["vllm_server_port"] = vllm_server_port
    if top_p is not None:
        args_dict["top_p"] = top_p
    if top_k is not None:
        args_dict["top_k"] = top_k
    if repetition_penalty is not None:
        args_dict["repetition_penalty"] = repetition_penalty
    if multi_turn_scheduler:
        args_dict["multi_turn_scheduler"] = multi_turn_scheduler
    if max_turns is not None:
        args_dict["max_turns"] = max_turns
    return RLHFArguments(**args_dict)


def run_sft(
    preset_name: str,
    *,
    dataset_path: str | None = None,
    output_dir: str | None = None,
    adapters: list[str] | None = None,
    resume_from_checkpoint: str | None = None,
    resume_only_model: bool = False,
    external_plugins: list[str] | None = None,
    loss_scale: str | None = None,
) -> None:
    """Start SFT training for the given preset."""
    if preset_name not in SFT_PRESETS:
        raise ValueError(f"Unknown SFT preset: {preset_name}")
    preset = SFT_PRESETS[preset_name]
    train_args = build_train_arguments(
        preset,
        dataset_path=dataset_path,
        output_dir=output_dir,
        adapters=adapters,
        resume_from_checkpoint=resume_from_checkpoint,
        resume_only_model=resume_only_model,
        external_plugins=external_plugins,
        loss_scale=loss_scale,
    )
    sft_main(train_args)


def run_grpo(
    preset_name: str,
    *,
    dataset_path: str,
    output_dir: str | None = None,
    adapters: list[str] | None = None,
    external_plugins: list[str] | None = None,
    reward_funcs: list[str] | None = None,
    reward_weights: list[float] | None = None,
    beta: float | None = None,
    use_vllm: bool = False,
    vllm_mode: str = "colocate",
    vllm_server_host: str | None = None,
    vllm_server_port: int | None = None,
    max_completion_length: int = 512,
    num_generations: int = 8,
    temperature: float = 0.9,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float | None = None,
    multi_turn_scheduler: str | None = None,
    max_turns: int | None = None,
) -> None:
    """Start GRPO / RLHF training from prompt-only datasets."""
    if preset_name not in SFT_PRESETS:
        raise ValueError(f"Unknown SFT preset: {preset_name}")
    preset = SFT_PRESETS[preset_name]
    rlhf_args = build_rlhf_arguments(
        preset,
        dataset_path=dataset_path,
        output_dir=output_dir,
        adapters=adapters,
        external_plugins=external_plugins,
        reward_funcs=reward_funcs,
        reward_weights=reward_weights,
        beta=beta,
        use_vllm=use_vllm,
        vllm_mode=vllm_mode,
        vllm_server_host=vllm_server_host,
        vllm_server_port=vllm_server_port,
        max_completion_length=max_completion_length,
        num_generations=num_generations,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        multi_turn_scheduler=multi_turn_scheduler,
        max_turns=max_turns,
    )
    rlhf_main(rlhf_args)


def get_deploy_config(preset_name: str) -> Dict[str, Any]:
    """Generate the shared deployment configuration for a preset (excluding checkpoint path)."""
    if preset_name not in SFT_PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}")

    sft_preset = SFT_PRESETS[preset_name]
    model_preset = MODEL_PRESETS[sft_preset.model_key]

    cfg: Dict[str, Any] = {
        "preset": preset_name,
        "model_key": sft_preset.model_key,
        "model_id": model_preset.model_id,
        "max_length": model_preset.max_length,
        "deploy_dtype": model_preset.deploy_dtype,
        "lora_rank": sft_preset.lora_rank,
        # Key training-time information that the deployment stage can reuse for consistency.
        "sft": {
            "output_dir": sft_preset.output_dir,
            "bf16": sft_preset.bf16,
            "fp16": sft_preset.fp16,
            "per_device_train_batch_size": sft_preset.per_device_train_batch_size,
            "gradient_accumulation_steps": sft_preset.gradient_accumulation_steps,
            "lora_rank": sft_preset.lora_rank,
        },
    }
    return cfg


def main(argv: Any = None) -> None:
    parser = argparse.ArgumentParser(description="Unified entry for SFT / deploy.")
    parser.add_argument(
        "--mode",
        choices=["sft", "grpo", "deploy"],
        default="sft",
        help="Run mode: `sft`=training, `grpo`=RLHF/GRPO training, `deploy`=deployment helper (prints arguments). Default: `sft`.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        required=True,
        choices=sorted(SFT_PRESETS.keys()),
        help="Preset name, for example `y01` or `y02`",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default="",
        help="LoRA checkpoint path; leave empty to deploy the base model only.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("DEPLOY_PORT", "8000")),
        help="Deployment service port; defaults to 8000 and can be overridden by `DEPLOY_PORT`.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("DEPLOY_HOST", "127.0.0.1"),
        help="Deployment host; defaults to `127.0.0.1` and can be overridden by `DEPLOY_HOST`.",
    )
    parser.add_argument(
        "--served-model-name",
        type=str,
        default="",
        help="Public model name; if omitted, it is generated automatically from the preset.",
    )
    parser.add_argument("--dataset-path", type=str, default="", help="Optional training dataset path")
    parser.add_argument("--output-dir", type=str, default="", help="Optional override for the training output directory")
    parser.add_argument(
        "--adapters",
        nargs="*",
        default=None,
        help="Optional LoRA checkpoint to load during training",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default="",
        help="Optional checkpoint for resuming training",
    )
    parser.add_argument(
        "--resume-only-model",
        action="store_true",
        default=False,
        help="Use with `--resume-from-checkpoint` to restore model weights only",
    )
    parser.add_argument(
        "--external-plugin",
        action="append",
        default=[],
        help="Optional MS-Swift external plugin path; may be provided multiple times",
    )
    parser.add_argument(
        "--loss-scale",
        type=str,
        default="",
        help="Optional `loss_scale` name used during training",
    )
    parser.add_argument(
        "--reward-func",
        action="append",
        default=[],
        help="GRPO reward function name; may be provided multiple times (equivalent to `reward_funcs`)",
    )
    parser.add_argument(
        "--reward-weight",
        action="append",
        type=float,
        default=[],
        help="GRPO weight for each reward function; may be provided multiple times",
    )
    parser.add_argument("--beta", type=float, default=None, help="GRPO KL coefficient")
    parser.add_argument("--use-vllm", action="store_true", default=False, help="Whether GRPO uses vLLM sampling")
    parser.add_argument(
        "--vllm-mode",
        choices=["server", "colocate"],
        default="colocate",
        help="GRPO vLLM mode",
    )
    parser.add_argument("--vllm-server-host", type=str, default="", help="External vLLM host for GRPO")
    parser.add_argument("--vllm-server-port", type=int, default=0, help="External vLLM port for GRPO")
    parser.add_argument("--max-completion-length", type=int, default=512, help="Maximum completion length for GRPO")
    parser.add_argument("--num-generations", type=int, default=8, help="Number of samples per prompt for GRPO")
    parser.add_argument("--temperature", type=float, default=0.9, help="GRPO sampling temperature")
    parser.add_argument("--top-p", type=float, default=None, help="GRPO top_p")
    parser.add_argument("--top-k", type=int, default=None, help="GRPO top_k")
    parser.add_argument("--repetition-penalty", type=float, default=None, help="GRPO repetition_penalty")
    parser.add_argument("--multi-turn-scheduler", type=str, default="", help="Multi-turn scheduler name for GRPO")
    parser.add_argument("--max-turns", type=int, default=0, help="Maximum number of turns for GRPO")
    args = parser.parse_args(argv)

    if args.mode == "sft":
        run_sft(
            args.preset,
            dataset_path=args.dataset_path or None,
            output_dir=args.output_dir or None,
            adapters=args.adapters,
            resume_from_checkpoint=args.resume_from_checkpoint or None,
            resume_only_model=args.resume_only_model,
            external_plugins=args.external_plugin or None,
            loss_scale=args.loss_scale or None,
        )
    elif args.mode == "grpo":
        if not args.dataset_path:
            raise ValueError("`--mode grpo` requires `--dataset-path`")
        run_grpo(
            args.preset,
            dataset_path=args.dataset_path,
            output_dir=args.output_dir or None,
            adapters=args.adapters,
            external_plugins=args.external_plugin or None,
            reward_funcs=args.reward_func or None,
            reward_weights=args.reward_weight or None,
            beta=args.beta,
            use_vllm=args.use_vllm,
            vllm_mode=args.vllm_mode,
            vllm_server_host=args.vllm_server_host or None,
            vllm_server_port=args.vllm_server_port or None,
            max_completion_length=args.max_completion_length,
            num_generations=args.num_generations,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            multi_turn_scheduler=args.multi_turn_scheduler or None,
            max_turns=args.max_turns or None,
        )
    else:
        cfg = get_deploy_config(args.preset)
        model_id = cfg["model_id"]
        deploy_dtype = cfg["deploy_dtype"]
        adapter_path = args.adapter_path.strip()

        # `dtype` currently only distinguishes fp16 / bf16; vLLM generally uses fp16.
        if deploy_dtype not in ("fp16", "bf16"):
            deploy_dtype = "fp16"

        served_name = args.served_model_name.strip() or f'{cfg["model_key"]}-sft-{args.preset}'
        port_str = str(args.port)

        swift_bin = os.environ.get("SWIFT_BIN", "swift")

        # When the training LoRA rank exceeds vLLM's default limit, raise the
        # limit explicitly to avoid adapter loading failures.
        default_vllm_max_lora_rank = str(max(16, int(cfg["lora_rank"])))
        vllm_enforce_eager = os.environ.get("VLLM_ENFORCE_EAGER", "false").lower()
        if vllm_enforce_eager not in ("true", "false"):
            vllm_enforce_eager = "false"

        max_new_tokens = os.environ.get(
            "VLLM_MAX_NEW_TOKENS",
            os.environ.get("DEPLOY_MAX_NEW_TOKENS", "2048"),
        )
        vllm_tp = os.environ.get(
            "VLLM_TP_SIZE", str(_gpu_count_from_cuda_visible())
        )

        cmd: List[str] = [
            swift_bin,
            "deploy",
            "--model",
            model_id,
            "--load_args",
            "false",
            "--infer_backend",
            "vllm",
            "--port",
            port_str,
            "--host",
            args.host,
            "--max_new_tokens",
            max_new_tokens,
            "--vllm_tensor_parallel_size",
            vllm_tp,
            "--vllm_max_lora_rank",
            os.environ.get("VLLM_MAX_LORA_RANK", default_vllm_max_lora_rank),
            "--vllm_max_model_len",
            os.environ.get("VLLM_MAX_MODEL_LEN", str(cfg["max_length"])),
            "--vllm_max_num_seqs",
            os.environ.get("VLLM_MAX_NUM_SEQS", "64"),
            "--vllm_enforce_eager",
            vllm_enforce_eager,
            "--vllm_gpu_memory_utilization",
            os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.85"),
            "--served_model_name",
            served_name,
        ]

        if adapter_path:
            cmd.extend(["--adapters", adapter_path])

        print("=== Deployment shared parameters ===")
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        print("\n=== Deployment command to be executed ===")
        print(" ".join(cmd))

        # Start the vLLM deployment directly.
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

