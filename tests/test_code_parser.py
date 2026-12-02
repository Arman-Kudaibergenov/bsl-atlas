# -*- coding: utf-8 -*-
"""BSL code parser (CodeParser) — replacement for the legacy test_bsl_parser.py,
which targeted a non-existent src/parsers/bsl_parser.py module and never ran.
"""
from pathlib import Path

import pytest

from src.parsers.code import CodeParser

SIMPLE = """\
Функция ПолучитьДанныеКлиента(КодКлиента) Экспорт
    Запрос = Новый Запрос;
    Результат = ОбщегоНазначения.ВыполнитьЗапрос(Запрос);
    Возврат Результат;
КонецФункции
"""

MULTI = SIMPLE + """\
Процедура СохранитьДанныеКлиента(Клиент) Экспорт
    Клиент.Записать();
КонецПроцедуры

Процедура Локальная()
КонецПроцедуры
"""


@pytest.fixture
def parser() -> CodeParser:
    return CodeParser()


def _write(tmp_path: Path, name: str, content: str) -> Path:
    f = tmp_path / name
    f.write_text(content, encoding="utf-8")
    return f


def test_simple_function(parser: CodeParser, tmp_path: Path):
    f = _write(tmp_path, "Module.bsl", SIMPLE)
    docs = parser.parse_file(f)
    assert len(docs) == 1
    doc = docs[0]
    fns = doc["functions"]
    assert fns[0]["name"] == "ПолучитьДанныеКлиента"
    assert fns[0]["is_export"] is True
    assert doc["line_count"] >= 5


def test_multiple_functions(parser: CodeParser, tmp_path: Path):
    f = _write(tmp_path, "Module.bsl", MULTI)
    fns = parser.parse_file(f)[0]["functions"]
    assert [fn["name"] for fn in fns] == [
        "ПолучитьДанныеКлиента", "СохранитьДанныеКлиента", "Локальная",
    ]
    assert [fn["is_export"] for fn in fns] == [True, True, False]


def test_function_calls_extraction(parser: CodeParser, tmp_path: Path):
    f = _write(tmp_path, "Module.bsl", SIMPLE)
    fns = parser.parse_file_functions(f)
    assert len(fns) == 1
    fn = fns[0]
    assert fn.type == "Функция" and fn.is_export
    names = {c.name for c in fn.calls}
    assert "ВыполнитьЗапрос" in names
    quals = {c.qualifier for c in fn.calls if c.qualifier}
    assert "ОбщегоНазначения" in quals


def test_module_type_detection(parser: CodeParser, tmp_path: Path):
    f = _write(tmp_path, "ObjectModule.bsl", SIMPLE)
    fns = parser.parse_file_functions(f)
    assert fns[0].module_type == "ObjectModule"


def test_object_path_extraction(parser: CodeParser, tmp_path: Path):
    """object_path from directory layout — parent dir is the object name."""
    f = _write(tmp_path, "Module.bsl", SIMPLE)
    doc = parser.parse_file(f)[0]
    assert doc["object_type"] == "КодМодуля"
    assert doc["name"] == "Module"


def test_real_cyrillic_body(parser: CodeParser, tmp_path: Path):
    f = _write(tmp_path, "Module.bsl", MULTI)
    fn = parser.parse_file_functions(f)[0]
    assert "Запрос" in fn.body
    assert fn.line_start >= 1 and fn.line_end > fn.line_start
