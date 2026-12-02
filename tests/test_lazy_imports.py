# -*- coding: utf-8 -*-
"""Lazy heavy imports: chromadb and langchain_text_splitters must not load at
import time of the MCP server module tree.

INDEXING_MODE=fast (SQLite-only mode) never touches the vector layer, but
src.main imports src.indexer and src.search unconditionally — the heavy deps
used to be imported at module top level, paying ~seconds of import time (and
requiring the packages) even in fast mode. Now they are imported lazily where
they are constructed.

Runs the import in a subprocess with a meta-path hook that blocks the heavy
packages, so the check is independent of this process's import cache.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BLOCKED = ("chromadb", "langchain_text_splitters", "langchain_openai", "langchain_cohere")

PROBE = r"""
import sys

class _Block:
    def find_module(self, name, path=None):
        blocked = {blocked}
        if name in blocked or name.split(".")[0] in blocked:
            raise ImportError(f"{{name}} is blocked in lazy-import test")
        return None

sys.meta_path.insert(0, _Block())

import src.main  # noqa: F401  — must import without the heavy deps
print("ok")
"""


def test_main_imports_without_heavy_deps():
    result = subprocess.run(
        [sys.executable, "-c", PROBE.format(blocked=repr(set(BLOCKED)))],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"src.main imports heavy deps at module load:\n{result.stderr[-2000:]}"
    )
    assert "ok" in result.stdout


def test_full_mode_still_works_with_real_imports():
    """Sanity: with the real packages available the vector layer still imports."""
    from src.indexer.embeddings import ChromaDBEmbeddingFunction
    from src.indexer.vector_indexer import VectorIndexer
    from src.search.hybrid import HybridSearch

    assert ChromaDBEmbeddingFunction is not None
    assert VectorIndexer is not None
    assert HybridSearch is not None
