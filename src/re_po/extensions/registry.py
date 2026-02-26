from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from re_po.config import ExperimentConfig
from re_po.data import DatasetBundle


@dataclass
class MethodContext:
    cfg: ExperimentConfig
    bundle: DatasetBundle
    datasets: Any
    model: Any
    ref_model: Any
    tokenizer: Any
    build_dpo_args: Callable[[ExperimentConfig], Any]
    build_redpo_args: Callable[[ExperimentConfig, int], Any]


MethodFactory = Callable[[MethodContext], Any]

_METHOD_REGISTRY: Dict[str, MethodFactory] = {}


def register_method(name: str, factory: MethodFactory) -> None:
    key = name.strip().lower()
    if not key:
        raise ValueError("Method name cannot be empty")
    if key in {"dpo", "re_dpo"}:
        raise ValueError("Built-in methods dpo/re_dpo cannot be overwritten")
    _METHOD_REGISTRY[key] = factory


def unregister_method(name: str) -> None:
    _METHOD_REGISTRY.pop(name.strip().lower(), None)


def get_method_factory(name: str) -> Optional[MethodFactory]:
    return _METHOD_REGISTRY.get(name.strip().lower())


def list_registered_methods() -> List[str]:
    return sorted(_METHOD_REGISTRY.keys())
