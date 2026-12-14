// Модели и движки живого режима в браузере: версии закреплены, токенов и ключей здесь нет.
// Движки берутся с jsDelivr: он отдает Cross-Origin-Resource-Policy: cross-origin и ACAO *, поэтому
// страница с COEP require-corp грузит их без своего зеркала. Веса качаются с Hugging Face Hub.

export const WEBLLM_URL = "https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/lib/index.js";
export const TOKENIZERS_URL = "https://cdn.jsdelivr.net/npm/@mlc-ai/web-tokenizers@0.1.6/lib/index.js";
// Pyodide 314 – CPython 3.14, как у харнесса; sqlite3 в нем входит в stdlib
export const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
export const PYODIDE_PACKAGES = ["pydantic"];
// От адреса модуля, а не документа: воркер разрешает относительный путь от своего файла (browser/)
export const BUNDLE_URL = new URL("../py/snab.zip", import.meta.url).href;
export const CASES_URL = new URL("../py/cases.json", import.meta.url).href;
export const BUNDLE_INFO_URL = new URL("../py/bundle.json", import.meta.url).href;

// Как у B1.1 в eval: окно NUM_CTX, ответ до REPLY_TOKENS (snab/systems/llm.py)
export const NUM_CTX = 8192;
// Официальные библиотеки Qwen3 собраны с чанком префилла 1024 (суффикс _cs1k в имени wasm)
export const PREFILL_CHUNK = 1024;
// Меньше свободной квоты – кнопка неактивна: 2,3 ГБ весов, токенизатор и wasm
export const MIN_FREE_BYTES = 3 * 1024 ** 3;
// Прогрев дольше – предлагаем меньшую модель
export const SLOW_CHUNK_S = 120;
// Типичный кусок B1.1 на записанном прогоне: промпт ~2500 токенов, ответ ~300
export const TYPICAL_PROMPT_TOKENS = 2500;
export const TYPICAL_REPLY_TOKENS = 300;

const HF = "https://huggingface.co/";
// Сборки Qwen3-4B-Instruct-2507 в списке моделей WebLLM нет. Берем только данные (шарды весов,
// tokenizer.json, mlc-chat-config.json) из стороннего репозитория, закрепленного на коммите; чужой
// wasm не берем. Библиотека – официальная, из репозитория библиотек WebLLM: у нее rope_theta 5 000 000,
// как у 2507, а у библиотеки Qwen3-4B – 1 000 000, и на ней модель путала числа. Подробности – demo/README.md
const INSTRUCT_2507 = {
  repo: "yusakuno1/Qwen3-4B-Instruct-2507-q4f16_1-MLC",
  revision: "963768f82b27e50c1743707299843936b39ae1b9",
  lib_of: "Qwen3-4B-q4f16_1-MLC",
  lib_file: "Qwen3-4B-Instruct-2507-q4f16_1_cs1k-webgpu.wasm",
};

export const MODELS = {
  main: {
    id: "Qwen3-4B-Instruct-2507-q4f16_1-MLC",
    title: "Qwen3-4B-Instruct-2507",
    base: `${HF}${INSTRUCT_2507.repo}/resolve/${INSTRUCT_2507.revision}/`,
    revision: INSTRUCT_2507.revision,
    lib_of: INSTRUCT_2507.lib_of,
    lib_file: INSTRUCT_2507.lib_file,
    is_b11: true,
    label: "B1.1: те же веса Qwen3-4B-Instruct-2507, другая квантизация и движок",
  },
  small: {
    id: "Qwen3-1.7B-q4f16_1-MLC",
    title: "Qwen3-1.7B",
    base: `${HF}mlc-ai/Qwen3-1.7B-q4f16_1-MLC/resolve/main/`,
    revision: "main",
    lib_of: "Qwen3-1.7B-q4f16_1-MLC",
    is_b11: false,
    label: "Меньшая модель, не B1.1: метрики отчета к ней не относятся",
  },
  // Только для smoke-проверки на этой машине: в интерфейсе ее нет
  smoke: {
    id: "Qwen3-0.6B-q4f16_1-MLC",
    title: "Qwen3-0.6B",
    base: `${HF}mlc-ai/Qwen3-0.6B-q4f16_1-MLC/resolve/main/`,
    revision: "main",
    lib_of: "Qwen3-0.6B-q4f16_1-MLC",
    is_b11: false,
    label: "Smoke-проверка, не B1.1",
  },
};

// Запись appConfig WebLLM: wasm из официального списка, веса из base, окно и чанк как у B1.1.
// lib_file – другая библиотека из того же официального каталога той же версии движка
export function modelRecord(model, prebuiltAppConfig) {
  const official = prebuiltAppConfig.model_list.find((record) => record.model_id === model.lib_of);
  if (!official) throw new Error(`в WebLLM нет библиотеки ${model.lib_of}`);
  return {
    model: model.base,
    model_id: model.id,
    model_lib: model.lib_file
      ? official.model_lib.replace(/[^/]+$/, model.lib_file)
      : official.model_lib,
    required_features: official.required_features,
    overrides: {context_window_size: NUM_CTX, prefill_chunk_size: PREFILL_CHUNK},
  };
}

export function appConfig(model, prebuiltAppConfig) {
  return {model_list: [modelRecord(model, prebuiltAppConfig)], cacheBackend: "cache"};
}

// Размер скачивания – сумма шардов из tensor-cache.json модели, а не число из кода
export async function downloadBytes(model, fetcher = fetch) {
  const res = await fetcher(`${model.base}tensor-cache.json`);
  if (!res.ok) throw new Error(`tensor-cache.json: HTTP ${res.status}`);
  const manifest = await res.json();
  return {bytes: manifest.records.reduce((sum, record) => sum + record.nbytes, 0), shards: manifest.records.length};
}

// Оценка куска по прогреву: префилл типичного промпта и генерация типичного ответа
export function chunkSeconds(prefillTokPerS, decodeTokPerS) {
  return TYPICAL_PROMPT_TOKENS / prefillTokPerS + TYPICAL_REPLY_TOKENS / decodeTokPerS;
}
