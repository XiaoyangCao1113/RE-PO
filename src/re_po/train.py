from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .config import ExperimentConfig, load_experiment_config, save_resolved_config
from .data import DatasetBundle, load_pairwise_datasets
from .extensions import MethodContext, get_method_factory, list_registered_methods


def _safe_git_state() -> str:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--short"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return f"commit={commit}\nstatus:\n{status}\n"
    except Exception:
        return "git_state_unavailable\n"


def _as_torch_dtype(name: str | None) -> Any:
    if name in (None, "auto"):
        return None
    return getattr(torch, name)


def _build_model_kwargs(cfg: ExperimentConfig) -> Dict[str, Any]:
    # Avoid loading full fp32 weights when training is configured for bf16.
    # This materially reduces memory footprint for both policy and reference models.
    torch_dtype = _as_torch_dtype(cfg.model.torch_dtype)
    if torch_dtype is None and cfg.train.bf16:
        torch_dtype = torch.bfloat16

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": cfg.model.trust_remote_code,
        "torch_dtype": torch_dtype,
        "use_cache": False if cfg.train.gradient_checkpointing else True,
    }
    if cfg.model.attn_implementation == "flash_attention_2":
        if importlib.util.find_spec("flash_attn") is None:
            print(
                "flash_attn is not installed; falling back from flash_attention_2 to default attention.",
                flush=True,
            )
        else:
            model_kwargs["attn_implementation"] = "flash_attention_2"
    elif cfg.model.attn_implementation is not None:
        model_kwargs["attn_implementation"] = cfg.model.attn_implementation

    return model_kwargs


def _load_model_with_attn_fallback(model_name: str, model_kwargs: Dict[str, Any]) -> Any:
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    except ImportError as e:
        msg = str(e).lower()
        if "flashattention2" in msg or "flash_attn" in msg:
            fallback_kwargs = dict(model_kwargs)
            fallback_kwargs.pop("attn_implementation", None)
            print(
                "Model load failed with flash attention; retrying with default attention implementation.",
                flush=True,
            )
            return AutoModelForCausalLM.from_pretrained(model_name, **fallback_kwargs)
        raise


def _build_dpo_args(cfg: ExperimentConfig) -> Any:
    from trl import DPOConfig

    evaluation_strategy = "steps" if cfg.train.do_eval else "no"
    return DPOConfig(
        output_dir=cfg.train.output_dir,
        run_name=cfg.train.run_name,
        learning_rate=cfg.train.learning_rate,
        num_train_epochs=cfg.train.num_train_epochs,
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.train.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        logging_steps=cfg.train.logging_steps,
        eval_steps=cfg.train.eval_steps,
        save_steps=cfg.train.save_steps,
        save_strategy="no",
        evaluation_strategy=evaluation_strategy,
        bf16=cfg.train.bf16,
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        lr_scheduler_type=cfg.train.lr_scheduler_type,
        warmup_ratio=cfg.train.warmup_ratio,
        optim=cfg.train.optim,
        beta=cfg.train.beta,
        max_length=cfg.train.max_length,
        max_prompt_length=cfg.train.max_prompt_length,
        loss_type=cfg.train.loss_type,
        seed=cfg.train.seed,
        remove_unused_columns=False,
        push_to_hub=cfg.train.push_to_hub,
        overwrite_output_dir=cfg.train.overwrite_output_dir,
        report_to=[],
    )


def _build_redpo_args(cfg: ExperimentConfig, num_annotators: int) -> Any:
    from .re_dpo_trainer import ReDPOConfig

    if cfg.rpo is None:
        raise ValueError("re_dpo method requires rpo section in config")

    if cfg.rpo.num_annotators == "auto":
        resolved_num_annotators = num_annotators
    else:
        resolved_num_annotators = int(cfg.rpo.num_annotators)

    evaluation_strategy = "steps" if cfg.train.do_eval else "no"
    return ReDPOConfig(
        output_dir=cfg.train.output_dir,
        run_name=cfg.train.run_name,
        learning_rate=cfg.train.learning_rate,
        num_train_epochs=cfg.train.num_train_epochs,
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.train.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        logging_steps=cfg.train.logging_steps,
        eval_steps=cfg.train.eval_steps,
        save_steps=cfg.train.save_steps,
        save_strategy="no",
        evaluation_strategy=evaluation_strategy,
        bf16=cfg.train.bf16,
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        lr_scheduler_type=cfg.train.lr_scheduler_type,
        warmup_ratio=cfg.train.warmup_ratio,
        optim=cfg.train.optim,
        beta=cfg.train.beta,
        max_length=cfg.train.max_length,
        max_prompt_length=cfg.train.max_prompt_length,
        loss_type=cfg.train.loss_type,
        seed=cfg.train.seed,
        remove_unused_columns=False,
        push_to_hub=cfg.train.push_to_hub,
        overwrite_output_dir=cfg.train.overwrite_output_dir,
        report_to=[],
        num_annotators=resolved_num_annotators,
        eta_init=cfg.rpo.eta_init,
        eta_update_rate=cfg.rpo.eta_update_rate,
        use_batched_m_step=cfg.rpo.use_batched_m_step,
        eta_update_every_n_steps=cfg.rpo.eta_update_every_n_steps,
    )


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    def _sanitize(value: Any) -> Any:
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {k: _sanitize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_sanitize(v) for v in value]
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_sanitize(payload), f, ensure_ascii=True, indent=2)


def _is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def list_available_methods() -> list[str]:
    builtins = ["dpo", "re_dpo"]
    return builtins + list_registered_methods()


def _build_trainer_for_method(
    *,
    cfg: ExperimentConfig,
    method: str,
    bundle: DatasetBundle,
    datasets: Any,
    model: Any,
    ref_model: Any,
    tokenizer: Any,
) -> Any:
    normalized = method.lower()
    if normalized == "dpo":
        from trl import DPOTrainer

        training_args = _build_dpo_args(cfg)
        return DPOTrainer(
            model=model,
            ref_model=ref_model,
            args=training_args,
            train_dataset=datasets["train"],
            eval_dataset=datasets["test"],
            tokenizer=tokenizer,
        )
    if normalized == "re_dpo":
        from .re_dpo_trainer import ReDPOTrainer

        training_args = _build_redpo_args(cfg, bundle.num_annotators)
        return ReDPOTrainer(
            model=model,
            ref_model=ref_model,
            args=training_args,
            train_dataset=datasets["train"],
            eval_dataset=datasets["test"],
            tokenizer=tokenizer,
        )

    factory = get_method_factory(normalized)
    if factory is None:
        raise ValueError(
            f"Unsupported method: {method}. Available methods: {', '.join(list_available_methods())}"
        )
    context = MethodContext(
        cfg=cfg,
        bundle=bundle,
        datasets=datasets,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        build_dpo_args=_build_dpo_args,
        build_redpo_args=_build_redpo_args,
    )
    return factory(context)


def run_training(cfg: ExperimentConfig, method: str, dry_run: bool = False) -> None:
    set_seed(cfg.train.seed)

    bundle: DatasetBundle = load_pairwise_datasets(cfg.data)
    datasets = bundle.datasets

    out_root = Path(cfg.train.output_dir) / str(cfg.train.seed)
    out_root.mkdir(parents=True, exist_ok=True)

    if cfg.rpo is not None and cfg.rpo.num_annotators == "auto":
        cfg.rpo.num_annotators = bundle.num_annotators

    is_main_process = _is_main_process()
    if is_main_process:
        save_resolved_config(cfg, out_root / "config.resolved.yaml")
        (out_root / "git_state.txt").write_text(_safe_git_state(), encoding="utf-8")

    if dry_run:
        if is_main_process:
            summary_payload = {
                "experiment_name": cfg.experiment_name,
                "method": method,
                "seed": cfg.train.seed,
                "train_samples": len(datasets["train"]),
                "eval_samples": len(datasets["test"]),
                "num_annotators": bundle.num_annotators,
                "dry_run": True,
            }
            _save_json(
                out_root / "dry_run_summary.json",
                summary_payload,
            )
            _save_json(out_root / "run_summary.json", summary_payload)
            print(json.dumps({"status": "dry_run_ok", "output_dir": str(out_root)}, ensure_ascii=True))
        return

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name_or_path, trust_remote_code=cfg.model.trust_remote_code)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = _build_model_kwargs(cfg)
    print(
        f"model_load_kwargs: torch_dtype={model_kwargs.get('torch_dtype')} "
        f"attn_impl={model_kwargs.get('attn_implementation', 'default')}",
        flush=True,
    )
    model = _load_model_with_attn_fallback(cfg.model.name_or_path, model_kwargs)
    ref_model = _load_model_with_attn_fallback(cfg.model.name_or_path, model_kwargs)

    trainer = _build_trainer_for_method(
        cfg=cfg,
        method=method,
        bundle=bundle,
        datasets=datasets,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
    )

    train_result = trainer.train()
    if is_main_process:
        _save_json(out_root / "train_metrics.json", train_result.metrics)

    eval_metrics: Dict[str, Any] = {}
    if cfg.train.do_eval:
        eval_metrics = trainer.evaluate()
        if is_main_process:
            _save_json(out_root / "eval_metrics.json", eval_metrics)

    trainer.save_model(str(out_root / "model"))
    if is_main_process:
        _save_json(
            out_root / "run_summary.json",
            {
                "experiment_name": cfg.experiment_name,
                "method": method,
                "seed": cfg.train.seed,
                "train_samples": len(datasets["train"]),
                "eval_samples": len(datasets["test"]),
                "train_metrics_file": str(out_root / "train_metrics.json"),
                "eval_metrics_file": str(out_root / "eval_metrics.json"),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DPO or RE-DPO for RE-PO reproducibility")
    parser.add_argument("--config", required=False, help="Path to yaml config")
    parser.add_argument("--method", required=False, help="Method name: dpo, re_dpo, or registered extension")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--list_methods", action="store_true")
    args = parser.parse_args()

    if args.list_methods:
        print(json.dumps({"methods": list_available_methods()}, ensure_ascii=True))
        return
    if not args.config:
        parser.error("--config is required unless --list_methods is used")
    if not args.method:
        parser.error("--method is required unless --list_methods is used")

    logging_format = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()
    transformers.utils.logging.set_verbosity_info()
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "info")
    _ = logging_format

    cfg = load_experiment_config(args.config)
    run_training(cfg=cfg, method=args.method.lower(), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
