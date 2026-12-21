// Ручки живого режима без сервера и выбор режима страницы: node --test demo/browser/tests
import assert from "node:assert/strict";
import {test} from "node:test";

import {BrowserBackend, chooseMode} from "../backend.js";
import {chunkSeconds, downloadBytes, modelRecord, MODELS, NUM_CTX} from "../models.js";

const CAPS = {webgpu: true, adapter: true, shaderF16: true, isolated: true, framed: false, freeBytes: 10e9, minFreeBytes: 3e9};

test("mode is chosen from browser capabilities", () => {
  const cases = [
    [{}, {mode: "model", reason: null}],
    [{webgpu: false}, {mode: "replay", reason: "no_webgpu"}],
    [{adapter: false}, {mode: "replay", reason: "no_webgpu"}],
    [{isolated: false}, {mode: "replay", reason: "not_isolated"}],
    // Внутри iframe huggingface.co/spaces изоляции нет: страница предлагает открыть вкладку
    [{isolated: false, framed: true}, {mode: "replay", reason: "framed"}],
    [{shaderF16: false}, {mode: "replay", reason: "no_f16"}],
    [{freeBytes: 1e9}, {mode: "model", reason: "low_storage"}],
    [{freeBytes: null}, {mode: "model", reason: null}],
  ];
  for (const [change, expected] of cases) assert.deepEqual(chooseMode({...CAPS, ...change}), expected, JSON.stringify(change));
});

// Воркер Python: отвечает на POST, как BrowserDemo.route
function fakePython(answers) {
  const calls = [];
  const call = async (path, body) => {
    calls.push([path, body]);
    return answers[path];
  };
  return {calls, call};
}

const STARTED = {status: 201, payload: {job_id: "abc123", chunks: 2}};

test("long poll returns entries after seq as soon as the worker posts them", async () => {
  const python = fakePython({"api/jobs": STARTED});
  const backend = new BrowserBackend(python.call, 5000);
  await backend.api("api/jobs", {filename: "a.txt", text: "x", case_id: "T"});
  const page = backend.api("api/jobs/abc123?after=0");
  backend.onLog({seq: 1, type: "chunk_start", chunk: 1});
  backend.onLog({seq: 2, type: "model_start", chunk: 1});
  assert.deepEqual(await page, {status: "running", log: [{seq: 1, type: "chunk_start", chunk: 1}, {seq: 2, type: "model_start", chunk: 1}]});
  backend.onLog({seq: 3, type: "awaiting_decision", chunk: 1});
  assert.deepEqual(await backend.api("api/jobs/abc123?after=2"), {status: "awaiting_decision", log: [{seq: 3, type: "awaiting_decision", chunk: 1}]});
});

test("long poll without new entries ends empty after the timeout", async () => {
  const backend = new BrowserBackend(fakePython({"api/jobs": STARTED}).call, 20);
  await backend.api("api/jobs", {});
  assert.deepEqual(await backend.api("api/jobs/abc123?after=0"), {status: "running", log: []});
});

test("second upload while a chunk runs is busy without asking the worker", async () => {
  const python = fakePython({"api/jobs": STARTED});
  const backend = new BrowserBackend(python.call, 20);
  await backend.api("api/jobs", {});
  backend.onLog({seq: 1, type: "chunk_start", chunk: 1});
  await assert.rejects(backend.api("api/jobs", {}), {code: "busy", status: 409});
  assert.equal(python.calls.length, 1);
});

test("error of the Python route becomes an error with its code, unknown job is 404", async () => {
  const python = fakePython({
    "api/jobs": {status: 413, payload: {error: {code: "too_large", message: "Файл больше 64 КБ"}}},
  });
  const backend = new BrowserBackend(python.call, 20);
  await assert.rejects(backend.api("api/jobs", {}), {code: "too_large", message: "Файл больше 64 КБ"});
  await assert.rejects(backend.api("api/jobs/ffff?after=0"), {code: "unknown_job", status: 404});
});

test("model record takes the official wasm of 2507 and the window of B1.1", () => {
  const prebuilt = {model_list: [{model_id: "Qwen3-4B-q4f16_1-MLC", model_lib: "https://lib/v1/Qwen3-4B.wasm", required_features: ["shader-f16"]}]};
  const record = modelRecord(MODELS.main, prebuilt);
  assert.equal(record.model_lib, "https://lib/v1/Qwen3-4B-Instruct-2507-q4f16_1_cs1k-webgpu.wasm");
  assert.equal(modelRecord(MODELS.small, {model_list: [{model_id: "Qwen3-1.7B-q4f16_1-MLC", model_lib: "https://lib/v1/Qwen3-1.7B.wasm"}]}).model_lib, "https://lib/v1/Qwen3-1.7B.wasm");
  assert.match(record.model, /\/resolve\/[0-9a-f]{40}\/$/);
  assert.equal(record.overrides.context_window_size, NUM_CTX);
  assert.throws(() => modelRecord(MODELS.main, {model_list: []}), /Qwen3-4B-q4f16_1-MLC/);
});

test("download size is the sum of shard sizes from tensor-cache.json", async () => {
  const fetcher = async (url) => ({ok: url.endsWith("tensor-cache.json"), json: async () => ({records: [{nbytes: 100}, {nbytes: 250}]})});
  assert.deepEqual(await downloadBytes(MODELS.main, fetcher), {bytes: 350, shards: 2});
});

test("chunk estimate adds prefill of the typical prompt and generation of the typical reply", () => {
  // 2500 токенов по 250 ток/с и 300 токенов по 10 ток/с
  assert.equal(chunkSeconds(250, 10), 40);
});
