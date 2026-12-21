"""Чтение JSONL прогона, обычного или сжатого: trace.jsonl, predictions*.jsonl и log.jsonl.

Прогоны лежат в git сжатыми (trace.jsonl.gz), а свежий прогон пишет обычные файлы. Читатели
просят файл по обычному имени и получают его, если он есть, иначе соседний .gz.
"""

import gzip
import json
from pathlib import Path

GZIP_SUFFIX = ".gz"


def gzipped(path: Path) -> Path:
    """Путь обычного файла -> путь его сжатой копии."""
    return path.with_name(path.name + GZIP_SUFFIX)


def find_jsonl(path: Path) -> Path | None:
    """Обычное имя файла -> существующий файл: обычный, если есть, иначе .gz; None, если нет обоих."""
    for candidate in (path, gzipped(path)):
        if candidate.exists():
            return candidate
    return None


def read_text(path: Path) -> str:
    """Текст файла; .gz распаковывается по суффиксу."""
    if path.suffix == GZIP_SUFFIX:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            return file.read()
    return path.read_text(encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    """Обычное имя JSONL -> строки обычного файла или его .gz; пустые строки пропускаются."""
    found = find_jsonl(path)
    if found is None:
        raise FileNotFoundError(f"{path}: neither {path.name} nor {gzipped(path).name} exists")
    return [json.loads(line) for line in read_text(found).splitlines() if line.strip()]
