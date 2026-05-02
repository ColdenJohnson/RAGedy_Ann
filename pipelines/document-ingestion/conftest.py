"""
Stub out the unstructured package so tests can run without installing it.
The actual chunk_by_title and dict_to_elements calls are patched per-test.
"""
from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock

def _make_stub(name: str) -> ModuleType:
    mod = ModuleType(name)
    sys.modules[name] = mod
    return mod

for _name in (
    "unstructured",
    "unstructured.chunking",
    "unstructured.chunking.title",
    "unstructured.staging",
    "unstructured.staging.base",
):
    _make_stub(_name)

sys.modules["unstructured.chunking.title"].chunk_by_title = MagicMock()
sys.modules["unstructured.staging.base"].dict_to_elements = MagicMock()
