#!/bin/sh
# Память Ollama раз в INTERVAL секунд до Ctrl+C: sh scripts/ollama_memory.sh runs/<файл>.csv [INTERVAL] [COUNT]
#
# Колонки CSV:
#   ts_utc          время замера в UTC, ISO 8601
#   rss_mb          сумма RSS всех процессов ollama (сервер и раннеры моделей), MB
#   ollama_ps_size  SIZE загруженных моделей из ollama ps, несколько моделей через "+"
# Путь к CSV задается относительно текущей папки. В существующий файл строки дописываются,
# если у него тот же заголовок. COUNT ограничивает число замеров, по умолчанию без ограничения.
set -eu

HEADER="ts_utc,rss_mb,ollama_ps_size"
OUT="${1:?usage: sh scripts/ollama_memory.sh runs/<file>.csv [interval_s] [count]}"
INTERVAL="${2:-30}"
COUNT="${3:-0}"

if [ -s "$OUT" ]; then
    if [ "$(head -n 1 "$OUT")" != "$HEADER" ]; then
        echo "$OUT: header differs from $HEADER, choose another file" >&2
        exit 1
    fi
else
    mkdir -p "$(dirname "$OUT")"
    echo "$HEADER" > "$OUT"
fi

rss_mb() {
    # ps -o rss= дает КБ и на macOS, и на Linux. Раннер модели (llama-server) узнается по пути
    # к Ollama или к ~/.ollama/models в командной строке; сам замер в сумму не входит
    ps -e -o rss= -o args= | awk '{
        rss = $1; $1 = ""; line = tolower($0)
        if (line ~ /ollama/ && line !~ /ollama_memory/) total += rss
    } END { printf "%d", total / 1024 }'
}

ps_size() {
    # Строки ollama ps после заголовка: NAME ID SIZE UNIT ...
    ollama ps | awk 'NR > 1 && NF >= 4 { sizes = sizes (sizes == "" ? "" : "+") $3 " " $4 } END { print sizes }'
}

taken=0
while [ "$COUNT" -eq 0 ] || [ "$taken" -lt "$COUNT" ]; do
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),$(rss_mb),$(ps_size)" >> "$OUT"
    taken=$((taken + 1))
    if [ "$COUNT" -eq 0 ] || [ "$taken" -lt "$COUNT" ]; then
        sleep "$INTERVAL"
    fi
done
