from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class ModelConfig:
    name_or_path: str
    torch_dtype: Optional[str] = None
    attn_implementation: Optional[str] = None
    trust_remote_code: bool = False


@dataclass
class MultiprefConfig:
    train_ratio: float = 0.95
    include_normal: bool = True
    include_expert: bool = True
    preference_key: str = "overall_pref"


@dataclass
class DataConfig:
    source: str
    dataset_name: str
    train_split: str = "train"
    test_split: str = "test"
    preprocessing_num_workers: int = 4
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    multipref: MultiprefConfig = field(default_factory=MultiprefConfig)


@dataclass
class TrainConfig:
    output_dir: str
    run_name: str
    seed: int = 42
    learning_rate: float = 5e-7
    beta: float = 0.01
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 1000
    max_length: int = 1024
    max_prompt_length: int = 512
    bf16: bool = True
    gradient_checkpointing: bool = True
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    do_eval: bool = True
    push_to_hub: bool = False
    optim: str = "adamw_torch"
    loss_type: str = "sigmoid"
    overwrite_output_dir: bool = True


@dataclass
class RPOConfig:
    num_annotators: str | int = "auto"
    eta_init: float = 0.9
    eta_update_rate: float = 0.1
    use_batched_m_step: bool = True
    eta_update_every_n_steps: int = 10


@dataclass
class ExperimentConfig:
    experiment_name: str
    model: ModelConfig
    data: DataConfig
    train: TrainConfig
    rpo: Optional[RPOConfig] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge_dict(out[key], value)
        else:
            out[key] = value
    return out


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if raw is None:
        raise ValueError(f"Empty config file: {path}")

    base = {
        "experiment_name": Path(path).stem,
        "model": {},
        "data": {},
        "train": {},
        "rpo": None,
    }
    cfg = _merge_dict(base, raw)

    model = ModelConfig(**cfg["model"])

    multipref_raw = cfg["data"].get("multipref", {})
    data = DataConfig(
        **{k: v for k, v in cfg["data"].items() if k != "multipref"},
        multipref=MultiprefConfig(**multipref_raw),
    )

    train = TrainConfig(**cfg["train"])

    rpo = None
    if cfg.get("rpo") is not None:
        rpo = RPOConfig(**cfg["rpo"])

    return ExperimentConfig(
        experiment_name=cfg["experiment_name"],
        model=model,
        data=data,
        train=train,
        rpo=rpo,
    )


def save_resolved_config(config: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False)
