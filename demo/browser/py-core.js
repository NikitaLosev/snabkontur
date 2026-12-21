// Запуск кода системы в Pyodide: бандл snab.zip в корень как у репозитория, заглушки модулей,
// которых нет в Pyodide, и BrowserDemo с функциями страницы. Без DOM и воркеров: тот же код
// запускает node-тест на настоящем Pyodide.
import {PYODIDE_PACKAGES} from "./models.js";

export const REPO_DIR = "/home/pyodide/repo";

// pyodide – загруженный Pyodide, bundle – байты snab.zip. Возвращает PyProxy BrowserDemo:
// route(path, body) -> JSON {status, payload}, advance() -> идут ли шаги разбора
export async function startPython({pyodide, bundle, casesJson, wait, countText, post, model, digest}) {
  await pyodide.loadPackage(PYODIDE_PACKAGES);
  pyodide.unpackArchive(bundle, "zip", {extractDir: REPO_DIR});
  pyodide.runPython(`
import sys
sys.path.insert(0, ${JSON.stringify(REPO_DIR)})
from snab.wasm import install_stubs
install_stubs()
`);
  const {boot} = pyodide.pyimport("snab.demo_browser");
  return boot(casesJson, wait, countText, post, model, digest);
}
