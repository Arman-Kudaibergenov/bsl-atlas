# -*- coding: utf-8 -*-
"""Streaming file batches in index_directory: collect → index → free memory
per batch of files, instead of holding every chunk of the corpus in one list.

Verifies that batching (a) splits work into batches no larger than
INDEX_BATCH_FILES files, (b) indexes exactly the same chunks as a single
oversized batch, and (c) is tunable via INDEX_BATCH_FILES.
"""
import hashlib
from pathlib import Path

import pytest

from src.config import Config
from src.indexer.vector_indexer import VectorIndexer

BSL = """\
Функция ПримернаяФункция{N}(Аргумент) Экспорт
    Шаг = Аргумент + {N};
    Результат = ОбработатьШаг(Шаг);
    Возврат Результат;
КонецФункции
"""


def _fake_embed(texts):
    result = []
    for t in texts:
        h = hashlib.md5(t.encode()).digest()
        result.append([((b / 255.0) - 0.5) * 2 for b in h])
    return result


class FakeProvider:
    def embed_documents(self, texts):
        return _fake_embed(texts)

    def embed_query(self, text):
        return _fake_embed([text])[0]


class SpyIndexer(VectorIndexer):
    """Records chunk-batch sizes passed to _batch_index_chunks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_sizes: list[int] = []

    def _batch_index_chunks(self, collection, chunks, collection_name, id_prefix):
        self.batch_sizes.append(len(chunks))
        return super()._batch_index_chunks(collection, chunks, collection_name, id_prefix)


def _write_modules(tmp_path: Path, count: int) -> None:
    for n in range(1, count + 1):
        d = tmp_path / "cf" / "CommonModules" / f"Модуль{n}" / "Ext"
        d.mkdir(parents=True)
        (d / "Module.bsl").write_text(BSL.format(N=n), encoding="utf-8")


@pytest.fixture
def make_indexer(monkeypatch, tmp_path):
    import src.indexer.vector_indexer as vi

    monkeypatch.setattr(
        vi, "create_embedding_provider", lambda **kwargs: FakeProvider()
    )

    counter = {"n": 0}

    def _make(spy: bool) -> VectorIndexer:
        # Distinct chroma_path per indexer: the file tracker lives inside it,
        # and a shared tracker would report files as unchanged for the second
        # indexer created over the same source.
        counter["n"] += 1
        config = Config()
        config.source_path = tmp_path
        config.chroma_path = tmp_path / f"chroma_{counter['n']}"
        cls = SpyIndexer if spy else VectorIndexer
        return cls(config)

    return _make


def test_batches_no_wider_than_limit(make_indexer, tmp_path):
    """4 files, batch of 2 → each _batch_index_chunks call sees one batch of
    chunks (<= batch file count here: 1 chunk per file)."""
    _write_modules(tmp_path, 4)
    indexer = make_indexer(spy=True)
    stats = indexer.index_directory(batch_files=2)
    assert stats["code"] == 4
    assert indexer.batch_sizes == [2, 2]


def test_streaming_totals_match_single_batch(make_indexer, tmp_path):
    """Chunk totals are identical regardless of the batch size."""
    _write_modules(tmp_path, 5)

    small = make_indexer(spy=True)
    s_small = small.index_directory(batch_files=2)

    single = make_indexer(spy=False)
    s_single = single.index_directory(batch_files=1000)

    assert s_small["code"] == s_single["code"] == 5
    assert s_small["metadata"] == s_single["metadata"] == 0


def test_batch_files_env_override(monkeypatch, make_indexer, tmp_path):
    """INDEX_BATCH_FILES env is honored when batch_files is not passed."""
    _write_modules(tmp_path, 3)
    monkeypatch.setenv("INDEX_BATCH_FILES", "2")
    indexer = make_indexer(spy=True)
    indexer.index_directory()
    assert indexer.batch_sizes == [2, 1]
