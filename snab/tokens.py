"""Число токенов промпта токенизатором модели перед вызовом Ollama.

Токенизатор собирается из GGUF той же модели, что лежит в Ollama: словарь, слияния BPE и
претокенизатор qwen2. Промпт рендерится по шаблону чата модели, поэтому в счет входят
инструкция, JSON куска, результаты инструментов и сообщения повтора. Собранный токенизатор
кэшируется по digest модели, повторная сборка занимает около 4 с.

Сверка с prompt_eval_count Ollama на трейсах КТ-3: у вызовов без инструментов (B1, B1.1, S1.2)
совпадение до токена на всех 201 вызове; у вызовов с инструментами (S1, S1.1) счет меньше
на 1-21 токен из ~2300: часть сериализации инструментов Ollama делает иначе. Это поглощает
резерв ответа 1024 токена в бюджете окна.
"""

import json
from functools import cache
from pathlib import Path

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

OLLAMA_DIR = Path.home() / ".ollama" / "models"
CACHE_DIR = Path.home() / ".cache" / "snabkontur"
MODEL_LAYER = "application/vnd.ollama.image.model"
# Претокенизатор qwen2 из llama.cpp: разбиение до byte-level BPE
QWEN2_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
CONTROL_TOKEN_TYPE = 3
GO_JSON_ESCAPES = {"<": "\\u003c", ">": "\\u003e", "&": "\\u0026"}
TOOLS_HEADER = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)
TOOLS_FOOTER = (
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
    'within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, '
    '"arguments": <args-json-object>}\n</tool_call>'
)


def model_blob(model: str) -> tuple[Path, str]:
    """Имя модели Ollama вида name:tag -> путь к GGUF и его digest."""
    name, tag = model.split(":", 1)
    manifest = OLLAMA_DIR / "manifests" / "registry.ollama.ai" / "library" / name / tag
    layers = json.loads(manifest.read_text(encoding="utf-8"))["layers"]
    digest = next(layer["digest"] for layer in layers if layer["mediaType"] == MODEL_LAYER)
    return OLLAMA_DIR / "blobs" / digest.replace(":", "-"), digest


def build_tokenizer(gguf_path: Path) -> Tokenizer:
    """GGUF -> byte-level BPE с претокенизатором qwen2 и управляющими токенами чата."""
    from gguf import GGUFReader

    reader = GGUFReader(gguf_path)

    def strings(key: str) -> list[str]:
        field = reader.fields[key]
        return [bytes(field.parts[index]).decode("utf-8") for index in field.data]

    tokens = strings("tokenizer.ggml.tokens")
    merges = [tuple(merge.split(" ", 1)) for merge in strings("tokenizer.ggml.merges")]
    types_field = reader.fields["tokenizer.ggml.token_type"]
    types = [int(types_field.parts[index][0]) for index in types_field.data]
    tokenizer = Tokenizer(models.BPE(vocab={token: index for index, token in enumerate(tokens)}, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN2_SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    control = [token for token, kind in zip(tokens, types, strict=True) if kind == CONTROL_TOKEN_TYPE]
    tokenizer.add_special_tokens([AddedToken(token, special=True, normalized=False) for token in control])
    return tokenizer


@cache
def load_tokenizer(model: str) -> Tokenizer:
    """Токенизатор модели из кэша по digest или собранный из GGUF."""
    gguf_path, digest = model_blob(model)
    cached = CACHE_DIR / f"tokenizer-{digest.replace(':', '-')}.json"
    if cached.exists():
        return Tokenizer.from_file(str(cached))
    tokenizer = build_tokenizer(gguf_path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(cached))
    return tokenizer


def render_tools(tool_schemas: list[dict]) -> str:
    """Блок описаний инструментов, как его вставляет шаблон qwen3 в системное сообщение."""
    lines = [TOOLS_HEADER]
    for schema in tool_schemas:
        function = schema["function"]
        parameters = function["parameters"]
        ordered = {
            "name": function["name"],
            "description": function.get("description", ""),
            "parameters": {
                "type": parameters["type"],
                "required": parameters.get("required", []),
                "properties": parameters["properties"],
            },
        }
        # Ollama сериализует функцию через Go encoding/json: компактно и с экранированием <, >, &
        encoded = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))
        for char, escape in GO_JSON_ESCAPES.items():
            encoded = encoded.replace(char, escape)
        lines.append('{"type": "function", "function": ' + encoded + "}")
    return "\n".join(lines) + TOOLS_FOOTER


def render_prompt(messages: list[dict], tool_schemas: list[dict] | None = None) -> str:
    """Сообщения чата -> текст промпта по шаблону qwen3 из Ollama."""
    system = "".join(message["content"] for message in messages if message["role"] == "system")
    parts = []
    if system or tool_schemas:
        tools = render_tools(tool_schemas) if tool_schemas else ""
        parts.append(f"<|im_start|>system\n{system + chr(10) * 2 if system else ''}{tools}<|im_end|>\n")
    dialog = [message for message in messages if message["role"] != "system"]
    for index, message in enumerate(dialog):
        last = index == len(dialog) - 1
        if message["role"] == "user":
            parts.append(f"<|im_start|>user\n{message['content']}<|im_end|>\n")
        elif message["role"] == "assistant":
            calls = "".join(
                '\n<tool_call>\n{"name": "'
                + call["function"]["name"]
                + '", "arguments": '
                + json.dumps(call["function"].get("arguments") or {}, ensure_ascii=False)
                + "}\n</tool_call>"
                for call in message.get("tool_calls") or []
            )
            parts.append(f"<|im_start|>assistant\n{message.get('content') or ''}{calls}")
            if not last:
                parts.append("<|im_end|>\n")
        elif message["role"] == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{message['content']}\n</tool_response><|im_end|>\n")
        if message["role"] != "assistant" and last:
            parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def count_prompt_tokens(model: str, messages: list[dict], tool_schemas: list[dict] | None = None) -> int:
    """Сообщения и схемы инструментов -> число токенов промпта, которое получит модель."""
    return len(load_tokenizer(model).encode(render_prompt(messages, tool_schemas), add_special_tokens=False).ids)
