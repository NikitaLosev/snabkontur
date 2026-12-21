// Модель в браузере на странице демо: проверка возможностей, блок модели с согласием, загрузка
// в четыре этапа, прогрев, кэш и ручки живого режима без сервера. Разбор и анимации стадий –
// те же функции живого режима в index.html: им отличается только транспорт api().
import {BrowserBackend, chooseMode} from "./backend.js";
import {createChannel} from "./channel.js";
import {BUNDLE_INFO_URL, MIN_FREE_BYTES, MODELS, SLOW_CHUNK_S, chunkSeconds, downloadBytes} from "./models.js";

const page = window.SnabPage;
const $ = (selector, root = document) => root.querySelector(selector);
const STEPS = ["Скачиваем веса", "Готовим видеокарту", "Загружаем Python и код системы", "Прогрев"];
const SPEED_WINDOW_MS = 5000;
const MODEL_CACHE = "webllm/model";
const NUMBER = new Intl.NumberFormat("ru-RU", {maximumFractionDigits: 2, minimumFractionDigits: 2});
const SHORT = new Intl.NumberFormat("ru-RU", {maximumFractionDigits: 1});
const REASONS = {
  no_webgpu: "В этом браузере модель не запустить: разбираем примеры по записи прогона. Нужен Chrome или Edge 113+, Safari 26 или Firefox 141+ (Windows) на компьютере с 8 ГБ памяти",
  framed: "Модель запускается только на отдельной вкладке: здесь разбираем примеры по записи прогона",
  not_isolated: "Страница открыта без заголовков изоляции COOP/COEP: модель не запустить, разбираем примеры по записи прогона",
  no_f16: "Видеокарта не поддерживает shader-f16, а веса модели в f16: разбираем примеры по записи прогона",
};

const state = {
  caps: null, sizes: {}, model: null, llm: null, py: null, backend: null, calls: new Map(), callSeq: 0,
  loading: null, active: false, health: null, warm: null, call: null,
};

const gb = (bytes) => NUMBER.format(bytes / 1024 ** 3);
const sizeText = (model) => (state.sizes[model.id] ? `${gb(state.sizes[model.id].bytes)} ГБ` : "");

async function detectCaps() {
  const caps = {
    webgpu: Boolean(navigator.gpu), adapter: false, shaderF16: false, isolated: self.crossOriginIsolated === true,
    framed: window.self !== window.top, freeBytes: null, minFreeBytes: MIN_FREE_BYTES,
  };
  if (caps.webgpu) {
    const adapter = await navigator.gpu.requestAdapter().catch(() => null);
    caps.adapter = Boolean(adapter);
    caps.shaderF16 = adapter?.features.has("shader-f16") ?? false;
  }
  const estimate = await navigator.storage?.estimate?.().catch(() => null);
  if (estimate?.quota) caps.freeBytes = estimate.quota - (estimate.usage ?? 0);
  return caps;
}

// Модель уже в Cache API этого браузера: WebLLM кладет туда манифест шардов вместе с весами
async function isCached(model) {
  if (!self.caches || !(await caches.has(MODEL_CACHE))) return false;
  const cache = await caches.open(MODEL_CACHE);
  return Boolean(await cache.match(`${model.base}tensor-cache.json`));
}

/* ---------- блок модели на экране загрузки ---------- */
function consentText(model, cached) {
  if (cached) return `Модель ${model.title} уже в кэше этого браузера: загрузка без скачивания. Ваш файл не покидает компьютер: разбор идет на вашей видеокарте`;
  const size = sizeText(model);
  return `Скачаем модель ${model.title}${size ? `, ${size},` : ""} в кэш этого браузера, один раз. Ваш файл не покидает компьютер: разбор идет на вашей видеокарте. Лучше по Wi-Fi`;
}

async function renderModelBlock(note = "") {
  const main = MODELS.main, small = MODELS.small;
  const [cached, bundle] = await Promise.all([isCached(main).catch(() => false), fetch(BUNDLE_INFO_URL).then((res) => res.json()).catch(() => null)]);
  const lowStorage = state.caps.freeBytes !== null && state.caps.freeBytes < MIN_FREE_BYTES;
  const box = $("#model");
  box.hidden = false;
  box.innerHTML = `<p class="model-k mono">[ модель в браузере ]</p>
    <h2 id="model-h">Разобрать моделью в браузере</h2>
    <p>${page.esc(consentText(main, cached))}</p>
    <p class="muted">Скачивание идет минуты, разбор примера – от минуты до нескольких: точное время на кусок покажем после прогрева. Без модели примеры ниже разбираются по записи прогона</p>
    <div class="row-b"><button class="btn btn-main" type="button" data-model-load="main"${lowStorage ? " disabled" : ""}>Разобрать моделью в браузере</button>
      <button class="link" type="button" data-model-load="small"${lowStorage ? " disabled" : ""}>меньшая модель${sizeText(small) ? `, ${sizeText(small)}` : ""}, не B1.1</button></div>
    ${lowStorage ? `<p class="model-warn">Браузер дает этой странице ${gb(state.caps.freeBytes)} ГБ хранилища, а модели нужно 3 ГБ. Освободите место на диске или закройте приватное окно</p>` : ""}
    ${note ? `<p class="model-warn" role="status">${page.esc(note)}</p>` : ""}
    <details class="dev"><summary>Для проверяющих</summary>
      <p>${page.esc(MODELS.main.label)}. Метрики в отчете и на слайдах получены для qwen3:4b-instruct-2507 q4_K_M в Ollama. Здесь те же веса и тот же код проверок (snab в Pyodide), но квантизация q4f16_1 и движок WebLLM другие, поэтому ответы могут отличаться. В журнале и трейсе модель – настоящий id модели браузера</p>
      <p>Лимиты шага в браузере: вызов модели 240 с, кусок 540 с (в eval 90 и 180 с): видеокарта посетителя медленнее ноутбука с Ollama</p>
      ${bundle ? `<p class="mono">snab.zip, файлов: ${bundle.files.length}, sha256 ${page.esc(bundle.sha256.slice(0, 16))}…</p>` : ""}</details>`;
}

/* ---------- загрузка: четыре этапа, нить от HF Hub к карточке ---------- */
function stepsHtml() {
  return STEPS.map((name, i) => `<li data-step="${i + 1}"><span class="mono">[ ${String(i + 1).padStart(2, "0")} / 04 ]</span> ${name}<small></small></li>`).join("");
}

function threadSvg(shards) {
  const x0 = 70, x1 = 530, knots = Array.from({length: shards}, (_, i) => `<circle cx="${x0 + ((i + 0.5) / shards) * (x1 - x0)}" cy="30" r="3"/>`).join("");
  return `<svg class="load-thread" viewBox="0 0 600 60" aria-hidden="true">
    <text x="0" y="34" class="mono">HF Hub</text>
    <path class="base" d="M${x0},30 L${x1},30"/>
    <path class="run" d="M${x0},30 L${x1},30" pathLength="1"/>
    <g class="knots">${knots}</g>
    <rect x="${x1 + 10}" y="14" width="48" height="32" rx="4"/><text x="${x1 + 16}" y="34" class="mono">CRM</text></svg>`;
}

function renderLoading(model) {
  const shards = state.sizes[model.id]?.shards ?? 0;
  $("#model").innerHTML = `<p class="model-k mono">[ модель в браузере ] ${page.esc(model.title)}</p>
    <ol class="load-steps">${stepsHtml()}</ol>
    ${threadSvg(shards)}
    <p class="load-num mono"><b id="load-bytes">0,00 / ${sizeText(model) || "…"}</b><span id="load-speed"></span></p>
    <p class="load-text" id="load-text" aria-live="polite">Начинаем загрузку</p>
    <button class="btn btn-line" type="button" data-model-stop>Остановить</button>`;
}

function setStep(n, status, text = "") {
  const li = $(`.load-steps li[data-step="${n}"]`);
  if (!li) return;
  li.className = status;
  $("small", li).textContent = text;
}

function drawThread(share, shardsDone) {
  const run = $(".load-thread .run");
  if (!run) return;
  run.style.strokeDashoffset = String(1 - share);
  [...document.querySelectorAll(".load-thread .knots circle")].forEach((knot, i) => knot.classList.toggle("tied", i < shardsDone));
}

// Скорость – скользящее среднее за SPEED_WINDOW_MS, остаток – по ней
function speedText(loading, bytes) {
  const now = performance.now();
  loading.samples.push({now, bytes});
  while (loading.samples.length > 2 && now - loading.samples[0].now > SPEED_WINDOW_MS) loading.samples.shift();
  const first = loading.samples[0], seconds = (now - first.now) / 1000;
  if (seconds < 0.5) return "";
  const perS = (bytes - first.bytes) / seconds;
  const left = perS > 0 ? (loading.total - bytes) / perS : null;
  return `${SHORT.format(perS / 1024 ** 2)} МБ/с${left !== null ? ` · ≈ ${Math.ceil(left)} с` : ""}`;
}

const SHARD_TEXT = /(Fetching param cache|Loading model from cache)\[(\d+)\/(\d+)\]/;

function onLoadProgress(report) {
  const loading = state.loading;
  const match = SHARD_TEXT.exec(report.text);
  if (match?.[1] === "Fetching param cache" || (!match && report.text.startsWith("Start to fetch"))) {
    const bytes = report.progress * loading.total;
    setStep(1, "now");
    loading.fetched = bytes;
    $("#load-bytes").textContent = `${gb(bytes)} / ${gb(loading.total)} ГБ`;
    $("#load-speed").textContent = speedText(loading, bytes);
    drawThread(report.progress, match ? Number(match[2]) : 0);
  } else if (match) {
    setStep(1, "done", "в кэше браузера");
    $("#load-bytes").textContent = `${gb(loading.total)} ГБ в кэше`;
    setStep(2, "now", `${match[2]} из ${match[3]}`);
    drawThread(1, Number(match[3]));
    $(".load-thread")?.classList.add("stitch");
  }
  $("#load-text").textContent = report.text.replace(/ It can take.*$/, "");
}

function startWorkers(model) {
  const buffer = createChannel();
  const link = new MessageChannel();
  const llm = new Worker(new URL("./llm-worker.js", import.meta.url), {type: "module"});
  const py = new Worker(new URL("./py-worker.js", import.meta.url), {type: "module"});
  llm.onmessage = (event) => onLlmMessage(event.data);
  py.onmessage = (event) => onPyMessage(event.data);
  llm.postMessage({type: "init", buffer, port: link.port1, model}, [link.port1]);
  py.postMessage({type: "init", buffer, port: link.port2, model}, [link.port2]);
  return {llm, py};
}

async function loadModel(key) {
  const model = MODELS[key];
  state.model = model;
  if (!state.sizes[model.id]) state.sizes[model.id] = await downloadBytes(model).catch(() => null);
  state.loading = {total: state.sizes[model.id]?.bytes ?? 0, fetched: 0, samples: [], llmReady: false, pyReady: false};
  renderLoading(model);
  page.setMode("Модель в браузере", `Загружаем ${model.title}`, false);
  setStep(3, "now", "параллельно со скачиванием");
  Object.assign(state, startWorkers(model));
}

function stopWorkers() {
  state.llm?.terminate();
  state.py?.terminate();
  Object.assign(state, {llm: null, py: null, active: false});
}

// Отмена загрузки: скачанные шарды остаются в Cache API, следующий запуск докачает остальное
function stopLoading() {
  const loading = state.loading;
  stopWorkers();
  state.loading = null;
  const note = loading?.total ? `Остановили. Скачано ${gb(loading.fetched)} из ${gb(loading.total)} ГБ, при следующем запуске докачаем` : "Остановили загрузку";
  page.setMode("Модель в браузере", "Готова к загрузке", false);
  renderModelBlock(note);
}

function onLlmMessage(message) {
  if (message.type === "load_progress") onLoadProgress(message.report);
  else if (message.type === "loaded") {
    setStep(2, "done", "шейдеры готовы");
    state.loading.llmReady = true;
    maybeWarm();
  } else if (message.type === "warm") onWarm(message);
  else if (message.type === "tokens") onTokens(message);
  else if (message.type === "chat_error" && /lost/i.test(message.message)) onDeviceLost();
  else if (message.type === "error") {
    if (message.lost) return onDeviceLost();
    stopWorkers();
    state.loading = null;
    renderModelBlock(`Модель не загрузилась: ${message.message}`);
    page.setMode("Модель в браузере", "Готова к загрузке", false);
  }
}

function onPyMessage(message) {
  if (message.type === "py_progress") setStep(3, "now", message.text);
  else if (message.type === "py_ready") {
    setStep(3, "done", "snab в Pyodide");
    state.health = message.health;
    state.loading.pyReady = true;
    maybeWarm();
  } else if (message.type === "py_error") {
    stopWorkers();
    state.loading = null;
    renderModelBlock(`Python в браузере не запустился: ${message.message}`);
    page.setMode("Модель в браузере", "Готова к загрузке", false);
  } else if (message.type === "api") {
    state.calls.get(message.id)?.(message.answer);
    state.calls.delete(message.id);
  } else if (message.type === "log") {
    if (message.record.type === "model_start") onModelStart();
    if (message.record.type === "model_end") onModelEnd();
    state.backend?.onLog(message.record);
  }
}

function maybeWarm() {
  if (!state.loading?.llmReady || !state.loading.pyReady) return;
  setStep(4, "now", "короткий вызов модели");
  state.llm.postMessage({type: "warmup"});
}

// Скорость берется из usage.extra WebLLM; если движок ее не отдал, оценки куска нет
function speedLine(warm) {
  if (!Number.isFinite(warm.seconds)) return "Скорость видеокарты не замерена";
  return `Ваша видеокарта: префилл ≈ ${Math.round(warm.prefill_tok_s)} ток/с, ответ ≈ ${Math.round(warm.decode_tok_s)} ток/с. Кусок будет идти ≈ ${Math.round(warm.seconds)} с`;
}

function onWarm(message) {
  state.warm = {...message, seconds: chunkSeconds(message.prefill_tok_s, message.decode_tok_s)};
  setStep(4, "done", "скорость замерена");
  state.loading = null;
  activate();
}

/* ---------- модель загружена: живой режим на этой странице ---------- */
function callPython(path, body) {
  state.callSeq += 1;
  const id = state.callSeq;
  return new Promise((resolve) => {
    state.calls.set(id, resolve);
    state.py.postMessage({type: "api", id, path, body});
  });
}

function activate() {
  const model = state.model, warm = state.warm;
  state.backend = new BrowserBackend(callPython);
  state.active = true;
  const who = model.is_b11 ? `система ${state.health.system}` : `код ${state.health.system} на меньшей модели, метрики отчета к ней не относятся`;
  page.enterLive({...state.health, chunk_estimate_s: warm.seconds}, "Модель в браузере", `${model.title} на вашей видеокарте: любой файл .txt разбирает ${who}, в CRM пишет код после вашего решения`);
  const slow = warm.seconds > SLOW_CHUNK_S && model.is_b11;
  $("#model").innerHTML = `<p class="model-k mono">[ модель в браузере ] ${page.esc(model.title)} <span class="dot" aria-hidden="true"></span> загружена</p>
    <p>${speedLine(warm)}</p>
    ${slow ? `<p class="model-warn">Это дольше ${SLOW_CHUNK_S} с на кусок. Можно взять меньшую модель: быстрее, но это не B1.1 <button class="btn-s" type="button" data-model-switch="small">Взять меньшую</button></p>` : ""}
    <p class="muted">${page.esc(model.label)}</p>
    <label class="model-replay"><input type="checkbox" id="replay-samples"> Показать запись прогона для примеров</label>
    <p class="muted">Модель в кэше браузера: следующий заход за секунды. <button class="link" type="button" data-model-delete>Удалить модель из кэша</button></p>`;
}

function onModelStart() {
  state.call = {started: performance.now(), tokens: 0, ttft: null};
  drawThink();
}

function onModelEnd() {
  state.call = null;
  $(".think")?.remove();
}

function onTokens(message) {
  if (!state.call) return;
  Object.assign(state.call, {tokens: message.tokens, ttft: message.ttft_ms});
  drawThink();
}

// "Думание" модели под стадией 2: до первого токена нить натягивается (читаем кусок), потом стежки
function drawThink() {
  const li = $('.st[data-s="2"]');
  const call = state.call;
  if (!li || !call) return;
  let box = $(".think", li);
  if (!box) {
    li.insertAdjacentHTML("beforeend", `<div class="think"><span class="needle" aria-hidden="true"><i></i></span><small class="mono"></small>
      <button class="ghost sm" type="button" data-model-cancel>Остановить разбор</button></div>`);
    box = $(".think", li);
  }
  const elapsed = (performance.now() - call.started) / 1000;
  const writing = call.ttft !== null;
  box.classList.toggle("writing", writing);
  const rate = writing && elapsed * 1000 > call.ttft ? call.tokens / (elapsed - call.ttft / 1000) : 0;
  $("small", box).textContent = writing
    ? `ttft ${SHORT.format(call.ttft / 1000)} с · ${call.tokens} ток · ${Math.round(rate)} ток/с`
    : "читаем кусок";
  $(".needle i", box).style.width = `${writing ? (call.tokens % 64) / 0.64 : 100}%`;
}

function cancelRun() {
  state.llm?.postMessage({type: "interrupt"});
}

// Видеокарта сбросила модель: разбор кончается ошибкой, модель надо загрузить заново
function onDeviceLost() {
  const backend = state.backend;
  stopWorkers();
  if (backend?.job) backend.onLog({seq: backend.job.log.length + 1, type: "error", message: "Видеокарта сбросила модель (часто от нехватки памяти). Загрузите модель заново или возьмите меньшую"});
  page.setMode("Модель в браузере", "Готова к загрузке", false);
  page.leaveLive();
  renderModelBlock("Видеокарта сбросила модель (часто от нехватки памяти)");
}

async function deleteCache() {
  const model = state.model;
  stopWorkers();
  page.leaveLive();
  const worker = new Worker(new URL("./llm-worker.js", import.meta.url), {type: "module"});
  await new Promise((resolve) => {
    worker.onmessage = (event) => { if (event.data.type === "cache_deleted" || event.data.type === "error") resolve(); };
    worker.postMessage({type: "delete_cache", model});
  });
  worker.terminate();
  page.setMode("Модель в браузере", "Готова к загрузке", false);
  renderModelBlock("Модель удалена из кэша браузера");
}

document.addEventListener("click", (event) => {
  const target = event.target;
  const load = target.closest("[data-model-load]");
  if (load) return loadModel(load.dataset.modelLoad);
  if (target.closest("[data-model-stop]")) return stopLoading();
  if (target.closest("[data-model-cancel]")) return cancelRun();
  if (target.closest("[data-model-delete]")) return deleteCache();
  const swap = target.closest("[data-model-switch]");
  if (swap) {
    stopWorkers();
    page.leaveLive();
    return loadModel(swap.dataset.modelSwitch);
  }
});
document.addEventListener("change", (event) => {
  if (event.target.id === "replay-samples") document.body.dataset.replaySamples = event.target.checked ? "1" : "";
});

async function start() {
  if (await page.liveChecked) return;
  state.caps = await detectCaps();
  const {mode, reason} = chooseMode(state.caps);
  if (mode === "replay") {
    if (reason === "framed") page.setMode("Онлайн-демо", REASONS.framed, false, location.href);
    else page.setMode("Онлайн-демо", REASONS[reason], false);
    return;
  }
  page.setMode("Модель в браузере", "Готова к загрузке", false);
  await Promise.all([MODELS.main, MODELS.small].map(async (model) => {
    state.sizes[model.id] = await downloadBytes(model).catch(() => null);
  }));
  await renderModelBlock();
  window.registerSnabBrowser({
    get active() { return state.active; },
    api: (path, body) => state.backend.api(path, body),
    cancelRun,
  });
}

start();
