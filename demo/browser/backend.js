// Ручки живого режима без сервера: те же api/*, что у snab/demo_server.py, но разбор идет в воркере.
// POST и api/health уходят в Python (snab.demo_browser.BrowserDemo.route), а журнал разбора воркер
// присылает записью за записью; long-poll api/jobs/{id}?after=N отвечает из него с теми же правилами.

export const POLL_TIMEOUT_MS = 25000;
const LOG_PATH = /^api\/jobs\/([0-9a-f]+)\?after=(\d+)$/;
const STATUS_OF = {chunk_start: "running", awaiting_decision: "awaiting_decision", done: "done", error: "error", cancelled: "cancelled"};

// Режим страницы по возможностям браузера. Модель нужна WebGPU с shader-f16 (веса q4f16) и
// cross-origin isolation (SharedArrayBuffer для синхронного Python)
export function chooseMode(caps) {
  if (!caps.webgpu || !caps.adapter) return {mode: "replay", reason: "no_webgpu"};
  if (!caps.isolated) return {mode: "replay", reason: caps.framed ? "framed" : "not_isolated"};
  if (!caps.shaderF16) return {mode: "replay", reason: "no_f16"};
  return {mode: "model", reason: caps.freeBytes !== null && caps.freeBytes < caps.minFreeBytes ? "low_storage" : null};
}

export class ApiError extends Error {
  constructor(message, code, status) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

export class BrowserBackend {
  // callPython(path, body) -> Promise<{status, payload}>: ручка BrowserDemo в воркере Python
  constructor(callPython, pollTimeoutMs = POLL_TIMEOUT_MS) {
    this.callPython = callPython;
    this.pollTimeoutMs = pollTimeoutMs;
    this.job = null;
  }

  // Запись журнала от воркера; записи относятся к последнему начатому разбору
  onLog(record) {
    const job = this.job;
    if (!job) return;
    job.log.push(record);
    job.status = STATUS_OF[record.type] ?? job.status;
    job.waiters.splice(0).forEach((wake) => wake());
  }

  async api(path, body) {
    const log = LOG_PATH.exec(path);
    if (log) return this.readLog(log[1], Number(log[2]));
    // Воркер Python занят куском и ответит только после него: занятость видна здесь сразу
    if (path === "api/jobs" && this.job?.status === "running") {
      throw new ApiError("Идет разбор другого файла: дождитесь его конца", "busy", 409);
    }
    const {status, payload} = await this.callPython(path, body === undefined ? "" : JSON.stringify(body));
    if (status >= 400) throw new ApiError(payload.error.message, payload.error.code, status);
    if (path === "api/jobs") {
      if (this.job) this.job.waiters.splice(0).forEach((wake) => wake());
      this.job = {id: payload.job_id, log: [], status: "running", waiters: []};
    }
    return payload;
  }

  async readLog(jobId, after) {
    const job = this.job;
    if (!job || job.id !== jobId) throw new ApiError("Разбор не найден: загрузите файл заново", "unknown_job", 404);
    if (job.log.length <= after) {
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, this.pollTimeoutMs);
        job.waiters.push(() => { clearTimeout(timer); resolve(); });
      });
    }
    return {status: job.status, log: job.log.slice(after)};
  }
}
