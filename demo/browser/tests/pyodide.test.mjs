// Код системы на настоящем Pyodide, как в воркере страницы. Нужен пакет pyodide той же версии,
// что в models.js: PYODIDE_DIR=<путь к node_modules/pyodide> node --test demo/browser/tests
// Без PYODIDE_DIR тест пропускается. Пакеты Pyodide (pydantic) node качает с jsDelivr.
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {test} from "node:test";
import {Worker} from "node:worker_threads";

import {beginRequest, createChannel, views, waitReply} from "../channel.js";
import {REPO_DIR, startPython} from "../py-core.js";

const PYODIDE_DIR = process.env.PYODIDE_DIR;
const REPO = new URL("../../../", import.meta.url);
const SAMPLE_CASES = ["T-WOR-14", "T-WOR-23", "T-CRM-02"];
const RUN = "runs/kt4-test-llm_single";
const PRICE = "по 12600 рублей за штуку";
const TEXT = `Марина: По P-T714 заказ.\nПоставщик: Договорились ${PRICE}.`;
const CHANNEL_URL = new URL("../channel.js", import.meta.url).href;
const skip = PYODIDE_DIR ? false : "PYODIDE_DIR не задан";

const read = (path) => readFile(new URL(path, REPO), "utf-8");
// unpackArchive Pyodide не принимает Buffer node: нужен Uint8Array
const readBundle = async () => new Uint8Array(await readFile(new URL("demo/py/snab.zip", REPO)));
const readJsonl = async (path) => (await read(path)).split("\n").filter((line) => line.trim()).map((line) => JSON.parse(line));

// Модель-подделка в отдельном потоке, как llm-worker.js: цену из куска отдает правкой с цитатой
function fakeModel(buffer, port) {
  const source = `
    import {workerData} from "node:worker_threads";
    import {views, writeReply} from ${JSON.stringify(CHANNEL_URL)};
    const {header, data} = views(workerData.buffer);
    workerData.port.on("message", ({id, request}) => {
      const body = JSON.parse(request);
      const events = JSON.parse(body.messages[1].content).events;
      const changes = events.filter((e) => e.text.includes(${JSON.stringify(PRICE)})).map((e) => ({
        action: "set_field", purchase_id: "P-T714", field: "unit_price", value: "12600.00", status: "agreed",
        evidence: [{event_id: e.id, quote: ${JSON.stringify(PRICE)}}],
      }));
      writeReply(header, data, id, {
        status: "ok", content: JSON.stringify({changes, issues: []}), finish_reason: "stop",
        usage: {prompt_tokens: 2000, completion_tokens: 40}, ttft_ms: 12, model: "fake-webllm",
        schema_seen: Boolean(body.response_format?.schema), thinking: "extra_body" in body,
      });
    });
  `;
  return new Worker(new URL(`data:text/javascript,${encodeURIComponent(source)}`), {workerData: {buffer, port}, transferList: [port]});
}

async function bootPyodide() {
  const {loadPyodide} = await import(`${PYODIDE_DIR}/pyodide.mjs`);
  return loadPyodide({indexURL: `${PYODIDE_DIR}/`});
}

test("BrowserDemo in Pyodide parses a file through the shared buffer and writes CRM after approve", {skip, timeout: 300000}, async (t) => {
  const pyodide = await bootPyodide();
  const buffer = createChannel();
  const {header, data} = views(buffer);
  const link = new MessageChannel();
  const model = fakeModel(buffer, link.port2);
  t.after(async () => {
    await model.terminate();
    link.port1.close();
  });
  const journal = [];
  const requests = [];
  let id = 0;
  const wait = (request, timeoutS) => {
    id += 1;
    beginRequest(header, id);
    link.port1.postMessage({id, request});
    const reply = waitReply(header, data, id, timeoutS * 1000);
    requests.push(reply);
    return JSON.stringify(reply);
  };
  const demo = await startPython({
    pyodide,
    bundle: await readBundle(),
    casesJson: await read("demo/py/cases.json"),
    wait,
    countText: (text) => Math.ceil(text.length / 3),
    post: (record) => journal.push(JSON.parse(record)),
    model: "fake-webllm",
    digest: null,
  });
  const route = (path, body) => JSON.parse(demo.route(path, body === undefined ? "" : JSON.stringify(body)));
  const started = route("api/jobs", {filename: "чат.txt", text: TEXT, case_id: "T-WOR-14"});
  assert.equal(started.status, 201);
  demo.advance();
  const waiting = journal.at(-1);
  assert.equal(waiting.type, "awaiting_decision");
  const approved = route(`api/jobs/${started.payload.job_id}/decide`, {proposal_id: waiting.proposal_ids[0], decision: "approve"});
  demo.advance();
  assert.equal(approved.payload.card.purchases["P-T714"].fields.unit_price, "12600.00");
  assert.equal(journal.at(-1).type, "done");
  assert.deepEqual([requests[0].schema_seen, requests[0].thinking], [true, false]);
});

test("recorded B1.1 answers replay in Pyodide to the same predictions as the KT-4 run", {skip, timeout: 300000}, async () => {
  const pyodide = await bootPyodide();
  await startPython({
    pyodide, bundle: await readBundle(), casesJson: "{}",
    wait: () => "{}", countText: () => 0, post: () => {}, model: "unused", digest: null,
  });
  // Записи только трех кейсов-примеров: весь трейс прогона в память Pyodide не нужен
  const wanted = (row) => SAMPLE_CASES.includes(row.case_id ?? row.id);
  const files = {
    [`${RUN}/meta.json`]: await read(`${RUN}/meta.json`),
    [`${RUN}/trace.jsonl`]: (await readJsonl(`${RUN}/trace.jsonl`)).filter((row) => wanted(row) && row.repeat === 1),
    [`${RUN}/predictions-r1.jsonl`]: (await readJsonl(`${RUN}/predictions-r1.jsonl`)).filter(wanted),
    "eval/test.jsonl": (await readJsonl("eval/test.jsonl")).filter(wanted),
    "snab/replay.py": await read("snab/replay.py"),
    "snab/jsonl.py": await read("snab/jsonl.py"),
  };
  for (const [path, content] of Object.entries(files)) {
    const text = Array.isArray(content) ? content.map((row) => JSON.stringify(row)).join("\n") + "\n" : content;
    pyodide.FS.mkdirTree(`${REPO_DIR}/${path.split("/").slice(0, -1).join("/")}`);
    pyodide.FS.writeFile(`${REPO_DIR}/${path}`, text);
  }
  const result = pyodide.runPython(`
import json
from snab.contracts import REPO_ROOT
from snab.jsonl import read_jsonl
from snab.replay import TRACE_FILE, predictions_path, replay_case
from snab.run import read_cases

run_dir = REPO_ROOT / ${JSON.stringify(RUN)}
meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
cases = {case["id"]: case for case in read_cases(REPO_ROOT / "eval" / "test.jsonl")}
rows = {row["id"]: row for row in read_jsonl(predictions_path(run_dir, meta, 1))}
records = read_jsonl(run_dir / TRACE_FILE)
json.dumps({
    case_id: replay_case(cases[case_id], [r for r in records if r["case_id"] == case_id], rows[case_id], meta, inline=True)
    for case_id in ${JSON.stringify(SAMPLE_CASES)}
})
`);
  assert.deepEqual(JSON.parse(result), {"T-WOR-14": null, "T-WOR-23": null, "T-CRM-02": null});
});
