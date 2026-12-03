from dataclasses import dataclass
from typing import Dict


@dataclass
class ModelPreset:
    """Model-level presets: shared model parameters for training and deployment."""

    name: str
    model_id: str
    max_length: int
    deploy_dtype: str  # e.g. "fp16" / "bf16"


@dataclass
class SftPreset:
    """SFT training preset: adds training-related parameters on top of the model preset."""

    name: str
    model_key: str  # Key in `MODEL_PRESETS`, for example "llama" / "qwen"
    output_dir: str
    max_length: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    num_train_epochs: float
    learning_rate: float
    lora_rank: int
    bf16: bool
    fp16: bool
    split_dataset_ratio: float = 0.01
    save_steps: int = 50
    eval_steps: int = 50
    logging_steps: int = 5
    dataloader_num_workers: int = 16


# ------------------ Model-level presets (shared by training and deployment) ------------------

MODEL_PRESETS: Dict[str, ModelPreset] = {
    "llama": ModelPreset(
        name="llama",
        model_id="LLM-Research/Meta-Llama-3.1-8B-Instruct",
        max_length=4096,
        deploy_dtype="fp16",
    ),
    "qwen": ModelPreset(
        name="qwen",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        max_length=4096,
        deploy_dtype="fp16",
    ),
}


# ------------------ SFT training presets ------------------

SFT_PRESETS: Dict[str, SftPreset] = {
    # Local Llama, 8 GPUs, bf16
    "y01": SftPreset(
        name="y01",
        model_key="llama",
        output_dir="./output_llama31_8b",
        max_length=MODEL_PRESETS["llama"].max_length,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=1.0,
        learning_rate=1e-4,
        lora_rank=16,
        bf16=True,
        fp16=False,
    ),
    # Local Qwen, 8 GPUs, bf16
    "y02": SftPreset(
        name="y02",
        model_key="qwen",
        output_dir="./output_qwen25_7b",
        max_length=MODEL_PRESETS["qwen"].max_length,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=1.0,
        learning_rate=1e-5,
        lora_rank=16,
        bf16=True,
        fp16=False,
    ),
    "ry01": SftPreset(
        name="ry01",
        model_key="llama",
        output_dir="./output_llama31_8b",
        max_length=MODEL_PRESETS["llama"].max_length,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=1.0,
        learning_rate=1e-5,
        lora_rank=16,
        bf16=True,
        fp16=False,
    ),
    # Local Qwen, 8 GPUs, bf16
    "ry02": SftPreset(
        name="ry02",
        model_key="qwen",
        output_dir="./output_qwen25_7b",
        max_length=MODEL_PRESETS["qwen"].max_length,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=1.0,
        learning_rate=1e-5,
        lora_rank=16,
        bf16=True,
        fp16=False,
    ),
}

