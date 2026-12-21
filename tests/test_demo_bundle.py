"""Бандл кода для браузера: в snab.zip есть все, что импортирует воркер, и нет ничего лишнего."""

import json
import re
import subprocess
import sys
import zipfile

from demo.build_browser import build
from snab.contracts import REPO_ROOT

MAX_BUNDLE_BYTES = 300 * 1024
# Токены Hugging Face и OpenAI-подобных сервисов: в странице и бандле их быть не должно
SECRET = re.compile(rb"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}")
FORBIDDEN_PREFIXES = ("runs/", "tests/", ".env", "demo/")


def test_bundle_imports_demo_browser_from_its_own_files(tmp_path) -> None:
    build(tmp_path / "py")
    root = tmp_path / "repo"
    with zipfile.ZipFile(tmp_path / "py" / "snab.zip") as archive:
        archive.extractall(root)
    script = REPO_ROOT / "tests" / "wasm_check.py"
    done = subprocess.run(
        [sys.executable, "-I", str(script), "--root", str(root), "--imports-only"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    files = json.loads(done.stdout)["files"]
    assert files
    assert all(file.startswith(str(root)) for file in files)


def test_bundle_is_small_and_has_no_runs_or_secrets(tmp_path) -> None:
    bundle = build(tmp_path)
    with zipfile.ZipFile(tmp_path / "snab.zip") as archive:
        names = archive.namelist()
        leaked = [name for name in names if SECRET.search(archive.read(name))]
    assert bundle["bytes"] < MAX_BUNDLE_BYTES
    assert "eval/score.py" in names
    assert not [name for name in names if name.startswith(FORBIDDEN_PREFIXES)]
    assert leaked == []


def test_bundle_is_deterministic(tmp_path) -> None:
    first, second = build(tmp_path / "a"), build(tmp_path / "b")
    assert first["sha256"] == second["sha256"]
    assert (tmp_path / "a" / "cases.json").read_bytes() == (tmp_path / "b" / "cases.json").read_bytes()


def test_page_files_have_no_tokens() -> None:
    page_files = [REPO_ROOT / "demo" / "index.html", *sorted((REPO_ROOT / "demo" / "browser").glob("*.js"))]
    assert [path.name for path in page_files if SECRET.search(path.read_bytes())] == []
