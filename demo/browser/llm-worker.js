// Воркер модели: WebLLM на WebGPU. Запросы приходят от воркера Python через MessagePort, ответ
// пишется в общий буфер (channel.js), ход стрима и загрузки уходит странице для анимации.
import {reportProgress, views, writeReply} from "./channel.js";
import {WEBLLM_URL, appConfig} from "./models.js";

// Движок грузится по первому сообщению: onmessage должен быть назначен до любого await модуля
let webllm = null;
let engine = null;
let model = null;
let channel = null;
let pyPort = null;
// Вызовы идут строго по одному: прерванный по таймауту вызов дописывает ответ до следующего
let queue = Promise.resolve();

function post(message) {
  self.postMessage(message);
}

async function loadLibrary() {
  webllm ??= await import(WEBLLM_URL);
  return webllm;
}

async function load({model: wanted}) {
  await loadLibrary();
  model = wanted;
  const config = appConfig(model, webllm.prebuiltAppConfig);
  engine = await webllm.CreateMLCEngine(model.id, {
    appConfig: config,
    initProgressCallback: (report) => post({type: "load_progress", report}),
  });
  post({type: "loaded", model: model.id});
}

// Один вызов chat.completions со стримом: ttft и число токенов по ходу, итог с usage в конце
async function complete(request, onToken) {
  const started = performance.now();
  let content = "", tokens = 0, ttft = null, finish = null, usage = null;
  const stream = await engine.chat.completions.create({...request, stream: true});
  for await (const chunk of stream) {
    const delta = chunk.choices[0]?.delta?.content ?? "";
    if (delta) {
      ttft ??= performance.now() - started;
      content += delta;
      tokens += 1;
      onToken(tokens, ttft);
    }
    finish = chunk.choices[0]?.finish_reason ?? finish;
    usage = chunk.usage ?? usage;
  }
  return {content, finish, usage, ttft, ms: performance.now() - started};
}

async function chat({id, request}) {
  const {header, data} = channel;
  try {
    const result = await complete(JSON.parse(request), (tokens, ttft) => {
      reportProgress(header, id, tokens, ttft);
      post({type: "tokens", id, tokens, ttft_ms: ttft, ms: performance.now()});
    });
    if (result.finish === "abort") {
      writeReply(header, data, id, {status: "cancelled"});
    } else {
      writeReply(header, data, id, {
        status: "ok",
        content: result.content,
        finish_reason: result.finish,
        usage: {prompt_tokens: result.usage.prompt_tokens, completion_tokens: result.usage.completion_tokens},
        ttft_ms: result.ttft,
        model: model.id,
      });
    }
    post({type: "chat_done", id, finish: result.finish, usage: result.usage, ms: result.ms});
  } catch (error) {
    writeReply(header, data, id, {status: "error", message: String(error?.message ?? error)});
    post({type: "chat_error", id, message: String(error?.message ?? error)});
  }
}

// Прогрев: вызов без схемы, по usage.extra – скорость префилла и генерации этой видеокарты.
// usage приходит только с include_usage. Промпт ~1000 токенов, один чанк префилла: на коротком
// промпте префилл на токен в разы медленнее, и оценка куска выходила бы завышенной
const WARMUP_PROMPT = `${"Проверка скорости видеокарты. ".repeat(200)}\nОтветь одним словом: готово`;

async function warmup() {
  const result = await complete(
    {
      messages: [{role: "user", content: WARMUP_PROMPT}], max_tokens: 32, temperature: 0,
      stream_options: {include_usage: true}, extra_body: {enable_thinking: false},
    },
    () => {},
  );
  const extra = result.usage?.extra ?? {};
  post({type: "warm", prefill_tok_s: extra.prefill_tokens_per_s, decode_tok_s: extra.decode_tokens_per_s, ms: result.ms});
}

function onPyMessage(event) {
  const message = event.data;
  // Заголовок буфера для запроса уже подготовил воркер Python (beginRequest) до отправки
  if (message.type === "chat") {
    queue = queue.then(() => chat(message));
  } else if (message.type === "interrupt") {
    engine?.interruptGenerate();
  }
}

self.onmessage = async (event) => {
  const message = event.data;
  try {
    if (message.type === "init") {
      channel = views(message.buffer);
      pyPort = message.port;
      pyPort.onmessage = onPyMessage;
      await load(message);
    } else if (message.type === "warmup") {
      await warmup();
    } else if (message.type === "interrupt") {
      await engine?.interruptGenerate();
    } else if (message.type === "delete_cache") {
      await loadLibrary();
      await webllm.deleteModelAllInfoInCache(message.model.id, appConfig(message.model, webllm.prebuiltAppConfig));
      post({type: "cache_deleted"});
    }
  } catch (error) {
    post({type: "error", stage: message.type, message: String(error?.message ?? error), lost: /device.*lost|lost.*device/i.test(String(error))});
  }
};
