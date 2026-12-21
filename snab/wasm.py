"""Заглушки модулей, которых нет в Pyodide: браузерный разбор B1.1 импортирует тот же код, что раннер.

tokenizers (snab/tokens.py), ollama и httpx (OllamaClient в snab/systems/llm.py) импортируются
на уровне модулей, но в браузере не вызываются: токены считает токенизатор модели на странице,
а модель отвечает через BrowserClient. Любое обращение к заглушке - RuntimeError, поэтому
случайный вызов виден сразу, а не подменяется пустым ответом.
"""

import importlib
import sys
from types import ModuleType

MISSING_IN_PYODIDE = {
    "tokenizers": ("AddedToken", "Regex", "Tokenizer", "decoders", "models", "pre_tokenizers"),
    "ollama": ("ChatResponse", "Client", "ResponseError"),
    "httpx": ("BaseTransport", "HTTPError"),
}


def unavailable(module: str, name: str) -> type:
    """Имя модуля, которого нет в Pyodide -> класс, создание которого падает."""

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError(f"{module}.{name} is not available in Pyodide")

    # Базовый Exception: OllamaClient ловит ollama.ResponseError в except, это должно оставаться валидным
    return type(name, (Exception,), {"__init__": fail})


def install_stubs() -> list[str]:
    """Модули из MISSING_IN_PYODIDE, которых нет в окружении -> заглушки в sys.modules; имена подложенных."""
    installed = []
    for module, names in MISSING_IN_PYODIDE.items():
        try:
            importlib.import_module(module)
        except ImportError:
            stub = ModuleType(module)
            for name in names:
                setattr(stub, name, unavailable(module, name))
            sys.modules[module] = stub
            installed.append(module)
    return installed
