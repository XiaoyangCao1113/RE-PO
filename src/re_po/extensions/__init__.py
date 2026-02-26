from __future__ import annotations

from .example_method import register_example_method
from .registry import (
    MethodContext,
    get_method_factory,
    list_registered_methods,
    register_method,
    unregister_method,
)

register_example_method()

__all__ = [
    "MethodContext",
    "get_method_factory",
    "list_registered_methods",
    "register_method",
    "unregister_method",
]
