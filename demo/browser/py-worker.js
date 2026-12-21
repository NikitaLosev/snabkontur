// Воркер Python: snab в Pyodide. Python синхронный, поэтому вызов модели ждет ответ воркера WebLLM
// через Atomics.wait на общем буфере (channel.js); воркер в это время не разбирает сообщения.
// Страница шлет сюда POST-ручки живого режима, журнал разбора уходит ей запись за записью.
import {beginRequest, views, waitReply} from "./channel.js";
import {BUNDLE_URL, CASES_URL, PYODIDE_URL, TOKENIZERS_URL} from "./models.js";
import {startPython} from "./py-core.js";

let demo = null;
let channel = null;
let llmPort = null;
let requestId = 0;

function post(message) {
  self.postMessage(message);
}

async function fetchBytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.arrayBuffer();
}

// Вызов модели из Python: запрос воркеру WebLLM и ожидание ответа не дольше timeoutS
function wait(request, timeoutS) {
  requestId += 1;
  const id = requestId;
  beginRequest(channel.header, id);
  llmPort.postMessage({type: "chat", id, request});
  const reply = waitReply(channel.header, channel.data, id, timeoutS * 1000);
  if (reply.status === "timeout") llmPort.postMessage({type: "interrupt", id});
  return JSON.stringify(reply);
}

async function init(message) {
  channel = views(message.buffer);
  llmPort = message.port;
  post({type: "py_progress", text: "Загружаем Python"});
  // web-tokenizers – UMD-сборка без ESM-экспортов: при import() она кладет себя в self.tokenizers
  const [{loadPyodide}] = await Promise.all([import(`${PYODIDE_URL}pyodide.mjs`), import(TOKENIZERS_URL)]);
  const {Tokenizer} = self.tokenizers;
  const [pyodide, bundle, cases, tokenizerJson] = await Promise.all([
    loadPyodide({indexURL: PYODIDE_URL}),
    fetchBytes(BUNDLE_URL),
    fetch(CASES_URL).then((res) => res.text()),
    fetchBytes(`${message.model.base}tokenizer.json`),
  ]);
  post({type: "py_progress", text: "Загружаем код системы"});
  const tokenizer = await Tokenizer.fromJSON(tokenizerJson);
  demo = await startPython({
    pyodide,
    bundle,
    casesJson: cases,
    wait,
    countText: (text) => tokenizer.encode(text).length,
    post: (record) => post({type: "log", record: JSON.parse(record)}),
    model: message.model.id,
    digest: message.model.revision,
  });
  post({type: "py_ready", health: JSON.parse(demo.route("api/health", "")).payload});
}

// Шаги разбора после ответа ручке: страница уже получила ответ, журнал идет следом
function step() {
  try {
    demo.advance();
  } catch (error) {
    // Ошибки разбора job_steps пишет в журнал сам; сюда доходит только сбой моста или Pyodide
    console.error(error);
    post({type: "log", record: {seq: -1, type: "error", message: "Разбор остановился на ошибке в браузере, подробности в консоли"}});
  }
}

self.onmessage = async (event) => {
  const message = event.data;
  if (message.type === "init") {
    try {
      await init(message);
    } catch (error) {
      console.error(error);
      post({type: "py_error", message: String(error?.message ?? error)});
    }
    return;
  }
  if (message.type === "api") {
    let answer;
    try {
      answer = JSON.parse(demo.route(message.path, message.body));
    } catch (error) {
      console.error(error);
      answer = {status: 500, payload: {error: {code: "browser_error", message: "Ошибка кода в браузере, подробности в консоли"}}};
    }
    post({type: "api", id: message.id, answer});
    setTimeout(step, 0);
  }
};
