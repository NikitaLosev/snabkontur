"""Статика demo/ с заголовками изоляции, как у Space: python scripts/serve_isolated.py [--port 8766].

Модели в браузере нужен SharedArrayBuffer, а он есть только на странице с COOP same-origin и
COEP require-corp. Те же заголовки Space задает в custom_headers README; ручек api/* здесь нет,
поэтому страница не уходит в живой режим сервера и предлагает модель в браузере.
"""

import argparse
import logging
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
DEFAULT_PORT = 8766
DEMO_DIR = Path(__file__).resolve().parent.parent / "demo"
ISOLATION_HEADERS = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "cross-origin",
}


class IsolatedHandler(SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler с заголовками изоляции на каждом ответе."""

    def end_headers(self) -> None:
        for name, value in ISOLATION_HEADERS.items():
            self.send_header(name, value)
        super().end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - сигнатура http.server
        logger.debug(format, *args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    server = ThreadingHTTPServer((HOST, args.port), partial(IsolatedHandler, directory=str(DEMO_DIR)))
    print(f"Демо с моделью в браузере: http://localhost:{server.server_port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
