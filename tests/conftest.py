"""Shared pytest configuration for the quantum-memory-graph suite.

The suite has to stay runnable on a **core** install (`pip install -e .`), where
the optional extras are absent. Two guards implement that:

* `quantum` tests skip when `qiskit` is gone — see ``tests/test_optional_quantum.py``.
* graph-backed tests skip when the embedding stack (``sentence-transformers``,
  the optional ``embed`` extra) is gone — ``requires_embedder`` below.

CI installs ``.[all,test]``, so both groups run there. The guards exist so a
contributor working from a light checkout gets skips instead of a wall of
``ModuleNotFoundError`` from tests that never exercise their change.
"""

import importlib.util

import pytest

HAS_EMBEDDER = importlib.util.find_spec("sentence_transformers") is not None

HAS_QISKIT = importlib.util.find_spec("qiskit") is not None

requires_embedder = pytest.mark.skipif(
    not HAS_EMBEDDER,
    reason=(
        "sentence-transformers is the optional `embed` extra; "
        "graph-backed tests skip on a core-only install"
    ),
)

requires_quantum = pytest.mark.skipif(
    not HAS_QISKIT,
    reason=(
        "qiskit is the optional `quantum` extra; tests that monkeypatch the "
        "optimiser skip when only the `embed` extra is installed"
    ),
)
