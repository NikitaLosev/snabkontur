"""Код системы для живого режима в браузере: python -m demo.build_browser [--out demo/py].

Собирает demo/py/snab.zip: модули snab из графа импорта snab.demo_browser и snab.wasm, промпты
snab/prompts/*.md и eval/score.py (схемы предложений берет оттуда contracts.py). Дерево в архиве
как в репозитории: воркер распаковывает его в корень и импортирует тот же код, что раннер.
Рядом пишет cases.json с карточками и реестром полномочий кейсов-примеров и bundle.json
с sha256 архива: страница показывает его под "Для проверяющих". Вывод детерминирован.
"""

import argparse
import ast
import hashlib
import json
import logging
import zipfile
from pathlib import Path

from snab.demo_server import load_cases

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "demo" / "py"
ENTRY_MODULES = ("snab.demo_browser", "snab.wasm")
EXTRA_FILES = ("eval/score.py",)
PROMPTS_GLOB = "snab/prompts/*.md"
PACKAGE = "snab"
# Постоянная дата в архиве: тот же код дает тот же zip байт в байт
ZIP_DATE = (2026, 1, 1, 0, 0, 0)


def module_path(module: str) -> Path:
    """Имя модуля snab -> путь файла в репозитории: модуль или __init__.py пакета."""
    base = REPO_ROOT.joinpath(*module.split("."))
    return base / "__init__.py" if base.is_dir() else base.with_suffix(".py")


def imported_modules(path: Path) -> set[str]:
    """Файл Python -> модули snab, которые он импортирует, вместе с родительскими пакетами."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        else:
            continue
        for name in names:
            parts = name.split(".")
            found.update(".".join(parts[:end]) for end in range(1, len(parts) + 1) if parts[0] == PACKAGE)
    # from snab.x import name: name - чаще функция, чем модуль; оставляем только существующие файлы
    return {module for module in found if module_path(module).exists()}


def import_graph(entries: tuple[str, ...]) -> list[str]:
    """Входные модули -> все модули snab, до которых они дотягиваются импортами, по алфавиту."""
    seen, queue = set(), list(entries)
    while queue:
        module = queue.pop()
        if module in seen:
            continue
        seen.add(module)
        queue.extend(imported_modules(module_path(module)) - seen)
    return sorted(seen)


def bundle_files() -> list[Path]:
    """Файлы архива относительно корня репозитория: модули графа, промпты, оценщик."""
    modules = [module_path(module).relative_to(REPO_ROOT) for module in import_graph(ENTRY_MODULES)]
    prompts = [path.relative_to(REPO_ROOT) for path in REPO_ROOT.glob(PROMPTS_GLOB)]
    return sorted({*modules, *prompts, *map(Path, EXTRA_FILES)})


def write_zip(files: list[Path], out: Path) -> str:
    """Файлы репозитория -> zip с постоянной датой; sha256 архива."""
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            info = zipfile.ZipInfo(path.as_posix(), ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (REPO_ROOT / path).read_bytes())
    return hashlib.sha256(out.read_bytes()).hexdigest()


def write_json(data: object, out: Path) -> None:
    """JSON с кириллицей без экранирования, в порядке ключей: первый кейс - карточка по умолчанию."""
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def build(out_dir: Path) -> dict:
    """Архив кода, карточки примеров и описание архива в out_dir -> описание архива."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = bundle_files()
    zip_path = out_dir / "snab.zip"
    digest = write_zip(files, zip_path)
    write_json(load_cases(), out_dir / "cases.json")
    bundle = {"sha256": digest, "bytes": zip_path.stat().st_size, "files": [path.as_posix() for path in files]}
    write_json(bundle, out_dir / "bundle.json")
    return bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    bundle = build(args.out)
    logger.info(
        "wrote %s: %d files, %d bytes, sha256 %s", args.out, len(bundle["files"]), bundle["bytes"], bundle["sha256"]
    )


if __name__ == "__main__":
    main()
