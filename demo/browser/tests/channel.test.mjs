// Протокол общего буфера между воркером Python и воркером модели: node --test demo/browser/tests
import assert from "node:assert/strict";
import {test} from "node:test";
import {Worker} from "node:worker_threads";

import {OVERFLOW, STATE, beginRequest, createChannel, reportProgress, views, waitReply, writeReply} from "../channel.js";

const CHANNEL_URL = new URL("../channel.js", import.meta.url).href;

// Воркер-модель в отдельном потоке: через delayMs пишет ответ на запрос id, как llm-worker.js
function replyFromThread(buffer, id, reply, delayMs) {
  const source = `
    import {workerData} from "node:worker_threads";
    import {views, writeReply, reportProgress} from ${JSON.stringify(CHANNEL_URL)};
    const {header, data} = views(workerData.buffer);
    reportProgress(header, workerData.id, 7, 120);
    setTimeout(() => writeReply(header, data, workerData.id, workerData.reply), workerData.delayMs);
  `;
  return new Worker(new URL(`data:text/javascript,${encodeURIComponent(source)}`), {workerData: {buffer, id, reply, delayMs}});
}

test("waitReply blocks until the model thread writes the reply", async () => {
  const buffer = createChannel();
  const {header, data} = views(buffer);
  beginRequest(header, 1);
  const worker = replyFromThread(buffer, 1, {status: "ok", content: "{\"changes\": []}"}, 50);
  const reply = waitReply(header, data, 1, 5000);
  await worker.terminate();
  assert.deepEqual(reply, {status: "ok", content: "{\"changes\": []}", id: 1});
});

test("timeout returns what the stream reported so far", async () => {
  const buffer = createChannel();
  const {header, data} = views(buffer);
  beginRequest(header, 2);
  const worker = replyFromThread(buffer, 2, {status: "ok", content: "late"}, 2000);
  await new Promise((resolve) => setTimeout(resolve, 100));
  const reply = waitReply(header, data, 2, 50);
  await worker.terminate();
  assert.deepEqual(reply, {status: "timeout", ttft_ms: 120, content: "", tokens: 7});
});

test("late reply of an interrupted request is not read by the next one", () => {
  const {header, data} = views(createChannel());
  beginRequest(header, 3);
  beginRequest(header, 4);
  assert.equal(writeReply(header, data, 3, {status: "ok", content: "old"}), false);
  assert.equal(reportProgress(header, 3, 99, 1), false);
  assert.equal(waitReply(header, data, 4, 20).status, "timeout");
});

test("reply that slipped past the header check is skipped by its id", () => {
  const {header, data} = views(createChannel());
  beginRequest(header, 5);
  writeReply(header, data, 5, {status: "ok", content: "old"});
  // Новый запрос начат, а заголовок еще READY с телом прошлого ответа
  Atomics.store(header, 1, 6);
  assert.equal(waitReply(header, data, 6, 20).status, "timeout");
});

test("reply larger than the buffer is an error, not a cut JSON", () => {
  const {header, data} = views(createChannel(16));
  beginRequest(header, 7);
  writeReply(header, data, 7, {status: "ok", content: "x".repeat(100)});
  assert.equal(Atomics.load(header, STATE), OVERFLOW);
  assert.equal(waitReply(header, data, 7, 20).status, "error");
});

test("cancelled generation reaches Python as status cancelled", () => {
  const {header, data} = views(createChannel());
  beginRequest(header, 8);
  writeReply(header, data, 8, {status: "cancelled"});
  assert.deepEqual(waitReply(header, data, 8, 20), {status: "cancelled", id: 8});
});
