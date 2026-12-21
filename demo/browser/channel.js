// Канал между воркерами Python и модели: SharedArrayBuffer с заголовком Int32 и телом ответа.
// Синхронный Python ждет ответ модели через Atomics.wait, воркер WebLLM пишет ответ и будит его.
// Заголовок: [состояние, id запроса, длина ответа, токенов сгенерировано, ttft в мс или -1].
// id отсекает поздний ответ прерванного по таймауту вызова: следующий вызов его не прочтет.

export const HEADER_INTS = 8;
export const STATE = 0;
export const ID = 1;
export const LENGTH = 2;
export const TOKENS = 3;
export const TTFT_MS = 4;
export const PENDING = 0;
export const READY = 1;
export const OVERFLOW = 2;
// Ответ на кусок до 1024 токенов – это единицы КБ JSON; 512 КБ хватает с большим запасом
export const DEFAULT_BYTES = 512 * 1024;

export function createChannel(bytes = DEFAULT_BYTES) {
  return new SharedArrayBuffer(HEADER_INTS * 4 + bytes);
}

export function views(buffer) {
  return {header: new Int32Array(buffer, 0, HEADER_INTS), data: new Uint8Array(buffer, HEADER_INTS * 4)};
}

// Новый запрос: ответ еще не готов, счетчики стрима обнулены
export function beginRequest(header, id) {
  Atomics.store(header, ID, id);
  Atomics.store(header, LENGTH, 0);
  Atomics.store(header, TOKENS, 0);
  Atomics.store(header, TTFT_MS, -1);
  Atomics.store(header, STATE, PENDING);
}

// Ход стрима для запроса id; ответ на уже брошенный запрос буфер не трогает
export function reportProgress(header, id, tokens, ttftMs) {
  if (Atomics.load(header, ID) !== id) return false;
  Atomics.store(header, TOKENS, tokens);
  if (ttftMs !== null) Atomics.store(header, TTFT_MS, Math.round(ttftMs));
  return true;
}

// Ответ воркера модели: JSON со status ok, cancelled или error. Не влез в буфер – состояние OVERFLOW.
// id пишется и в сам JSON: поздний ответ мог проскочить проверку заголовка до нового beginRequest
export function writeReply(header, data, id, reply) {
  if (Atomics.load(header, ID) !== id) return false;
  const bytes = new TextEncoder().encode(JSON.stringify({...reply, id}));
  if (bytes.length > data.length) {
    Atomics.store(header, STATE, OVERFLOW);
  } else {
    data.set(bytes);
    Atomics.store(header, LENGTH, bytes.length);
    Atomics.store(header, STATE, READY);
  }
  Atomics.notify(header, STATE);
  return true;
}

// Ждет ответ на запрос id не дольше timeoutMs. Таймаут – ответ status timeout с тем, что успел стрим.
// TextDecoder не читает память SharedArrayBuffer напрямую, поэтому тело сначала копируется
export function waitReply(header, data, id, timeoutMs, now = () => performance.now()) {
  const deadline = now() + timeoutMs;
  for (;;) {
    const state = Atomics.load(header, STATE);
    if (state === OVERFLOW && Atomics.load(header, ID) === id) {
      return {status: "error", message: `ответ модели больше буфера ${data.length} байт`};
    }
    if (state === READY) {
      const reply = JSON.parse(new TextDecoder().decode(data.slice(0, Atomics.load(header, LENGTH))));
      if (reply.id === id) return reply;
      Atomics.compareExchange(header, STATE, READY, PENDING);
    }
    const left = deadline - now();
    if (left <= 0) {
      const ttft = Atomics.load(header, TTFT_MS);
      return {status: "timeout", ttft_ms: ttft < 0 ? null : ttft, content: "", tokens: Atomics.load(header, TOKENS)};
    }
    Atomics.wait(header, STATE, PENDING, left);
  }
}
