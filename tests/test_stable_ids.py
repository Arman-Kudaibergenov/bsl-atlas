# -*- coding: utf-8 -*-
"""Issue #9 regression: DuplicateIDError on ChromaDB upsert when the same
function name exists in both branches of a #Если/#И_else preprocessor
conditional (legal BSL — only one branch compiles at runtime).

The stable id now includes line_start, so both branches get distinct ids and
both remain searchable; a residual id collision inside a sub-batch is dropped
with a warning instead of aborting the whole indexing run.
"""
import hashlib
from pathlib import Path

import pytest

from src.config import Config
from src.indexer.vector_indexer import VectorIndexer

BRANCHES_BSL = """\
#Если Не ВебКлиент Тогда
Функция СохранитьXMLФайл(СохранениеВФайл = Ложь)
    Данные = ПолучитьДанные();
    ЗаписатьВФайл(Данные);
    Возврат Истина;
КонецФункции
#Иначе
Функция СохранитьXMLФайл(СохранениеВФайл = Ложь)
    Сообщить("Веб-клиент не поддерживает сохранение");
    ЗаписатьЖурналРегистрации("Отказ", ДанныеЖурнала());
    Возврат Ложь;
КонецФункции
#КонецЕсли
"""


def _fake_embed(texts):
    """Deterministic 16-dim vectors, no network calls."""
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


@pytest.fixture
def indexer(monkeypatch, tmp_path):
    import src.indexer.vector_indexer as vi

    monkeypatch.setattr(
        vi, "create_embedding_provider", lambda **kwargs: FakeProvider()
    )
    config = Config()
    config.source_path = tmp_path
    config.chroma_path = tmp_path / "chroma"
    return VectorIndexer(config)


def test_stable_id_line_start_disambiguates():
    """Same file+name with different line numbers must produce different ids."""
    a = VectorIndexer._stable_id("f.bsl", "Fn", 0, 10)
    b = VectorIndexer._stable_id("f.bsl", "Fn", 0, 200)
    assert a != b

    # Legacy formula (no line_start) stays byte-compatible
    legacy = hashlib.sha256(
        "f.bsl::Fn::0".encode("utf-8", errors="replace")
    ).hexdigest()[:32]
    assert VectorIndexer._stable_id("f.bsl", "Fn", 0) == f"fn_{legacy}"


def test_chunk_id_reads_line_start(indexer):
    chunk = {
        "content": "x",
        "metadata": {"source_file": "f.bsl", "name": "Fn", "chunk_index": 0, "line_start": 42},
    }
    expected = VectorIndexer._stable_id("f.bsl", "Fn", 0, 42)
    assert indexer._chunk_id(chunk, "code_all", 0) == expected


def test_preprocessor_branches_both_indexed(indexer, tmp_path):
    """Index a module with the same function name in #Если/#Иначе branches.

    Before the fix: two chunks collided on one id → DuplicateIDError aborted
    the batch. After: both branches are indexed as separate vectors.
    """
    module_dir = tmp_path / "cf" / "CommonModules" / "МойМодуль" / "Ext"
    module_dir.mkdir(parents=True)
    (module_dir / "Module.bsl").write_text(BRANCHES_BSL, encoding="utf-8")

    stats = indexer.index_directory()
    assert stats["code"] == 2, "both preprocessor branches must be indexed"

    got = indexer.code_collection.get()
    assert len(got["ids"]) == 2
    assert len(set(got["ids"])) == 2, "ids must be unique"
    line_starts = {md["line_start"] for md in got["metadatas"]}
    assert len(line_starts) == 2
