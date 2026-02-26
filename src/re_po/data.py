from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from datasets import Dataset, DatasetDict, load_dataset

from .config import DataConfig


def _stable_hash_0_1(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def _extract_prompt_chosen_rejected(example: Dict[str, Any]) -> Dict[str, Any]:
    chosen = example["chosen"]
    rejected = example["rejected"]

    if isinstance(chosen, list) and chosen and isinstance(chosen[0], dict):
        prompt_messages = chosen[:-1]
        prompt_text = "\n".join([m.get("content", "") for m in prompt_messages])
        chosen_text = chosen[-1].get("content", "")
        rejected_text = rejected[-1].get("content", "")
    else:
        prompt_text = str(example.get("prompt", example.get("text", "")))
        chosen_text = str(chosen)
        rejected_text = str(rejected)

    return {
        "prompt": prompt_text,
        "chosen": chosen_text,
        "rejected": rejected_text,
        "annotator_id": int(example.get("annotator_id", 0)),
    }


def _map_pref_to_choice(pref: str) -> Optional[str]:
    if pref is None:
        return None
    pref = str(pref)
    if pref.startswith("A-is"):
        return "A"
    if pref.startswith("B-is"):
        return "B"
    return None


@dataclass
class DatasetBundle:
    datasets: DatasetDict
    num_annotators: int


def _iter_multipref_rows(
    row: Dict[str, Any],
    include_normal: bool,
    include_expert: bool,
    preference_key: str,
) -> Iterable[Tuple[str, str, str, str]]:
    worker_lists: List[List[Dict[str, Any]]] = []
    if include_normal:
        worker_lists.append(row.get("normal_worker_annotations", []))
    if include_expert:
        worker_lists.append(row.get("expert_worker_annotations", []))

    for ann_list in worker_lists:
        for ann in ann_list:
            choice = _map_pref_to_choice(ann.get(preference_key))
            if choice is None:
                continue
            evaluator = str(ann.get("evaluator", "unknown"))
            prompt = str(row["text"])
            if choice == "A":
                chosen = str(row["completion_a"])
                rejected = str(row["completion_b"])
            else:
                chosen = str(row["completion_b"])
                rejected = str(row["completion_a"])
            key = str(row.get("comparison_id", ""))
            yield key, prompt, chosen, rejected, evaluator


def _load_ultrafeedback(data_cfg: DataConfig) -> DatasetBundle:
    dset = load_dataset(data_cfg.dataset_name)
    train_name = data_cfg.train_split
    test_name = data_cfg.test_split
    if train_name not in dset:
        raise ValueError(f"Missing split '{train_name}' in dataset {data_cfg.dataset_name}")
    if test_name not in dset:
        raise ValueError(f"Missing split '{test_name}' in dataset {data_cfg.dataset_name}")

    train_src = dset[train_name]
    test_src = dset[test_name]

    if data_cfg.max_train_samples is not None:
        train_src = train_src.select(range(min(len(train_src), data_cfg.max_train_samples)))
    if data_cfg.max_eval_samples is not None:
        test_src = test_src.select(range(min(len(test_src), data_cfg.max_eval_samples)))

    train = train_src.map(_extract_prompt_chosen_rejected)
    test = test_src.map(_extract_prompt_chosen_rejected)

    cols = ["prompt", "chosen", "rejected", "annotator_id"]
    train = train.remove_columns([c for c in train.column_names if c not in cols])
    test = test.remove_columns([c for c in test.column_names if c not in cols])

    return DatasetBundle(datasets=DatasetDict(train=train, test=test), num_annotators=1)


def _load_multipref(data_cfg: DataConfig) -> DatasetBundle:
    dset = load_dataset(data_cfg.dataset_name, split=data_cfg.train_split)

    split_ratio = data_cfg.multipref.train_ratio
    include_normal = data_cfg.multipref.include_normal
    include_expert = data_cfg.multipref.include_expert
    preference_key = data_cfg.multipref.preference_key

    expanded_rows: List[Dict[str, Any]] = []
    evaluator_set = set()

    for row in dset:
        for key, prompt, chosen, rejected, evaluator in _iter_multipref_rows(
            row=row,
            include_normal=include_normal,
            include_expert=include_expert,
            preference_key=preference_key,
        ):
            evaluator_set.add(evaluator)
            expanded_rows.append(
                {
                    "split_key": key,
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "evaluator": evaluator,
                }
            )

    evaluator_to_id = {name: idx for idx, name in enumerate(sorted(evaluator_set))}

    train_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []

    for row in expanded_rows:
        sample = {
            "prompt": row["prompt"],
            "chosen": row["chosen"],
            "rejected": row["rejected"],
            "annotator_id": evaluator_to_id[row["evaluator"]],
        }
        split_val = _stable_hash_0_1(f"{row['split_key']}::{row['evaluator']}")
        if split_val < split_ratio:
            train_rows.append(sample)
        else:
            test_rows.append(sample)

    train = Dataset.from_list(train_rows)
    test = Dataset.from_list(test_rows)

    if data_cfg.max_train_samples is not None:
        train = train.select(range(min(len(train), data_cfg.max_train_samples)))
    if data_cfg.max_eval_samples is not None:
        test = test.select(range(min(len(test), data_cfg.max_eval_samples)))

    return DatasetBundle(
        datasets=DatasetDict(train=train, test=test),
        num_annotators=max(1, len(evaluator_to_id)),
    )


def _load_local_jsonl(data_cfg: DataConfig) -> DatasetBundle:
    data_root = Path(data_cfg.dataset_name).expanduser()
    train_path = data_root / f"{data_cfg.train_split}.jsonl"
    test_path = data_root / f"{data_cfg.test_split}.jsonl"
    if not train_path.exists():
        raise ValueError(f"Missing local train file: {train_path}")
    if not test_path.exists():
        raise ValueError(f"Missing local test file: {test_path}")

    train_src = load_dataset("json", data_files=str(train_path), split="train")
    test_src = load_dataset("json", data_files=str(test_path), split="train")

    def _normalize_local_row(example: Dict[str, Any]) -> Dict[str, Any]:
        if "prompt" not in example or "chosen" not in example or "rejected" not in example:
            raise ValueError("local_jsonl rows must contain prompt/chosen/rejected")
        annotator_id = example.get("annotator_id")
        if annotator_id is None:
            annotator_id = 0
        return {
            "prompt": str(example["prompt"]),
            "chosen": str(example["chosen"]),
            "rejected": str(example["rejected"]),
            "annotator_id": int(annotator_id),
        }

    train = train_src.map(_normalize_local_row)
    test = test_src.map(_normalize_local_row)

    cols = ["prompt", "chosen", "rejected", "annotator_id"]
    train = train.remove_columns([c for c in train.column_names if c not in cols])
    test = test.remove_columns([c for c in test.column_names if c not in cols])

    if data_cfg.max_train_samples is not None:
        train = train.select(range(min(len(train), data_cfg.max_train_samples)))
    if data_cfg.max_eval_samples is not None:
        test = test.select(range(min(len(test), data_cfg.max_eval_samples)))

    annotators = set(train["annotator_id"]) | set(test["annotator_id"])
    return DatasetBundle(
        datasets=DatasetDict(train=train, test=test),
        num_annotators=max(1, len(annotators)),
    )


def load_pairwise_datasets(data_cfg: DataConfig) -> DatasetBundle:
    source = data_cfg.source.lower()
    if source == "ultrafeedback":
        return _load_ultrafeedback(data_cfg)
    if source == "multipref":
        return _load_multipref(data_cfg)
    if source == "local_jsonl":
        return _load_local_jsonl(data_cfg)
    raise ValueError(f"Unsupported data.source: {data_cfg.source}")
