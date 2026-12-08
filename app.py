"""Ollama HTTP gateway with stable public routes and request schemas."""
from __future__ import annotations

import base64
import json
import logging
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Iterator, List, Optional

import requests
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 300
DEFAULT_CTX_LEN = 10240
DEFAULT_MAX_TOKENS = 512
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
OLLAMA_PS_URL = "http://localhost:11434/api/ps"
OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"

app = FastAPI(title="Ollama API Server", version="1.1.0")


class ChatRequest(BaseModel):
    model: str
    query: str
    stream: bool = False
    temperature: Optional[float] = 0.0
    timeout: Optional[int] = DEFAULT_TIMEOUT
    length: Optional[int] = DEFAULT_CTX_LEN
    max_tokens: Optional[int] = DEFAULT_MAX_TOKENS
    thinking: Optional[Any] = None


class OpenAIMessage(BaseModel):
    role: str
    content: Any


class OpenAIChatRequest(BaseModel):
    model: str
    messages: List[OpenAIMessage]
    stream: Optional[bool] = False
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = DEFAULT_MAX_TOKENS
    timeout: Optional[int] = DEFAULT_TIMEOUT
    length: Optional[int] = DEFAULT_CTX_LEN
    tools: Optional[List[Any]] = None
    tool_choice: Optional[Any] = None
    thinking: Optional[Any] = None
    # 結構化輸出：可傳 "json" 或 JSON Schema 物件，原樣轉給 Ollama
    format: Optional[Any] = None


class BatchItem(BaseModel):
    messages: List[OpenAIMessage]
    format: Optional[Any] = None     # 這一筆的結構化輸出（覆蓋整批的 format）


class BatchChatRequest(BaseModel):
    model: str
    requests: List[BatchItem]
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = DEFAULT_MAX_TOKENS
    timeout: Optional[int] = DEFAULT_TIMEOUT
    length: Optional[int] = DEFAULT_CTX_LEN
    thinking: Optional[Any] = None
    format: Optional[Any] = None
    # 同時送給 Ollama 幾筆；要真的並行，Ollama 需設 OLLAMA_NUM_PARALLEL >= 這個值
    concurrency: Optional[int] = 4


class EmbedRequest(BaseModel):
    model: str
    input: Any                       # 字串或字串陣列
    timeout: Optional[int] = DEFAULT_TIMEOUT


@dataclass(frozen=True)
class InferenceSettings:
    model: str
    stream: bool
    temperature: Optional[float]
    timeout: Optional[int]
    length: Optional[int]
    max_tokens: Optional[int]
    thinking: Optional[Any]

    @classmethod
    def from_request(cls, request: ChatRequest | OpenAIChatRequest) -> "InferenceSettings":
        return cls(
            request.model,
            bool(request.stream),
            request.temperature,
            request.timeout,
            request.length,
            request.max_tokens,
            request.thinking
        )

    def payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": self.stream,
            "keep_alive": "30m",
            "options": {
                "num_ctx": self.length,
                "temperature": self.temperature,
                "num_predict": self.max_tokens
            },
        }

        # Thinking 控制：只有明確指定時才傳遞給 Ollama
        if self.thinking is not None:
            payload["think"] = self.thinking

        return payload


class OllamaGateway:
    """Centralize transport and upstream failure translation."""

    @staticmethod
    def _timeout(value: Optional[int]) -> int:
        # 失敗路徑：拒絕零、負數或非預期的逾時設定，避免無限制等待。
        if value is None or value <= 0:
            raise HTTPException(status_code=422, detail="timeout 必須是正整數")
        return value

    @staticmethod
    def _check(response: requests.Response) -> None:
        # 失敗路徑：保留上游常見錯誤碼，其他錯誤轉為閘道錯誤，避免誤報成功。
        if response.status_code >= 400:
            code = response.status_code if response.status_code in (400, 404, 422, 429) else 502
            raise HTTPException(status_code=code, detail=f"Ollama 回應錯誤：{response.text[:500]}")

    @staticmethod
    def _translate(error: Exception) -> HTTPException:
        if isinstance(error, requests.Timeout):
            return HTTPException(status_code=504, detail="Ollama 請求逾時")
        if isinstance(error, requests.ConnectionError):
            return HTTPException(status_code=503, detail="無法連線至 Ollama")
        if isinstance(error, (requests.RequestException, ValueError)):
            return HTTPException(status_code=502, detail=f"Ollama 回應異常：{error}")
        return HTTPException(status_code=500, detail="伺服器內部錯誤")

    def json_request(self, method: str, url: str, *, payload: Optional[dict] = None, timeout: int = 30) -> dict:
        try:
            with requests.request(method, url, json=payload, timeout=self._timeout(timeout)) as response:
                self._check(response)
                return response.json()
        except HTTPException:
            raise
        except Exception as error:
            # 失敗路徑：將網路、逾時、無效 JSON 轉換成可辨識的 HTTP 錯誤。
            log.exception("上游請求失敗")
            raise self._translate(error) from error

    def stream_lines(self, url: str, payload: dict, timeout: int) -> Iterator[dict[str, Any]]:
        with requests.post(url, json=payload, stream=True, timeout=self._timeout(timeout)) as response:
            self._check(response)
            for raw in response.iter_lines():
                if not raw:
                    continue
                # 失敗路徑：無效 JSON 不再被靜默忽略，由外層串流處理器記錄並回報。
                event = json.loads(raw)
                if not isinstance(event, dict):
                    raise ValueError("串流事件不是 JSON 物件")
                if event.get("error"):
                    raise ValueError(str(event["error"]))
                yield event


gateway = OllamaGateway()


def _record(route: str, model: str, query: Any, tools: Optional[list] = None) -> None:
    names = []
    for tool in tools or []:
        if isinstance(tool, dict):
            function = tool.get("function")
            if isinstance(function, dict):
                names.append(function.get("name"))
    log.info("[%s] model=%s | query=%s%s", route, model, str(query)[:200], f" | tools={names}" if names else "")


def _log_output(route: str, fragments: list[str]) -> None:
    log.info("[%s] output=%s", route, "".join(fragments)[:200])


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@dataclass(frozen=True)
class CompletionIdentity:
    model: str
    id: str
    created: int

    @classmethod
    def new(cls, model: str) -> "CompletionIdentity":
        return cls(model, f"chatcmpl-{uuid.uuid4().hex}", int(time.time()))

    def chunk(self, delta: dict, finish_reason: Optional[str] = None) -> dict:
        return {
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }


def _tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    """Normalize Ollama tool calls for OpenAI-compatible responses."""
    result = []
    if not isinstance(raw_calls, list):
        raise ValueError("tool_calls 必須是陣列")
    for index, call in enumerate(raw_calls):
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise ValueError("工具呼叫缺少 function 物件")
        function = call["function"]
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("工具呼叫缺少有效名稱")
        arguments = function.get("arguments", {})
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        result.append({
            "id": call.get("id") or f"call_{uuid.uuid4().hex}",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        })
    return result


@app.get("/")
def root():
    return {"message": "Ollama API Server Running"}


@app.get("/models")
def models():
    return gateway.json_request("GET", OLLAMA_TAGS_URL)


@app.get("/running")
def running_models():
    return gateway.json_request("GET", OLLAMA_PS_URL)


@app.post("/chat")
def chat(req: ChatRequest):
    route = "/chat"
    _record(route, req.model, req.query)
    settings = InferenceSettings.from_request(req)
    payload = settings.payload([{"role": "user", "content": req.query}])
    timeout = gateway._timeout(req.timeout)

    if not req.stream:
        response = gateway.json_request("POST", OLLAMA_CHAT_URL, payload=payload, timeout=timeout)
        content = response.get("message", {}).get("content", "")
        _log_output(route, [content])
        return response

    def events() -> Iterator[str]:
        fragments: list[str] = []
        try:
            for event in gateway.stream_lines(OLLAMA_CHAT_URL, payload, timeout):
                content = event.get("message", {}).get("content", "")
                if content:
                    fragments.append(content)
                    yield content
        except Exception as error:
            # 失敗路徑：串流已開始，無法更換 HTTP 狀態碼；保留舊介面的 ERROR 文本格式。
            log.exception("/chat 串流失敗")
            yield f"\nERROR: {error}"
        finally:
            _log_output(route, fragments)

    return StreamingResponse(events(), media_type="text/plain")


@app.post("/v1/chat/completions")
def openai_chat(req: OpenAIChatRequest):
    route = "/v1/chat/completions"
    last_user = next((message.content for message in reversed(req.messages) if message.role == "user"), "")
    _record(route, req.model, last_user, req.tools)
    settings = InferenceSettings.from_request(req)
    payload = settings.payload([{"role": m.role, "content": m.content} for m in req.messages])
    if req.tools:
        payload["tools"] = req.tools
    if req.tool_choice:
        payload["tool_choice"] = req.tool_choice
    if req.format is not None:
        payload["format"] = req.format
    timeout = gateway._timeout(req.timeout)

    if not req.stream:
        response = gateway.json_request("POST", OLLAMA_CHAT_URL, payload=payload, timeout=timeout)
        message = response.get("message") or {}
        content = message.get("content", "")
        try:
            calls = _tool_calls(message["tool_calls"]) if message.get("tool_calls") else []
        except ValueError as error:
            # 失敗路徑：工具資料不合法時回傳上游格式錯誤，不輸出虛假的成功回應。
            raise HTTPException(status_code=502, detail=str(error)) from error
        answer = {"role": "assistant", "content": content}
        if calls:
            answer["tool_calls"] = calls
            log.info("[%s] tool_calls=%s", route, calls)
        else:
            _log_output(route, [content])
        prompt_count = response.get("prompt_eval_count", 0)
        output_count = response.get("eval_count", 0)
        return {
            "object": "chat.completion",
            "model": req.model,
            "choices": [{"index": 0, "message": answer, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": prompt_count, "completion_tokens": output_count, "total_tokens": prompt_count + output_count},
        }

    identity = CompletionIdentity.new(req.model)

    def events() -> Iterator[str]:
        fragments: list[str] = []
        used_tools = False
        try:
            yield _sse(identity.chunk({"role": "assistant"}))
            for event in gateway.stream_lines(OLLAMA_CHAT_URL, payload, timeout):
                message = event.get("message") or {}
                content = message.get("content", "")
                if content:
                    fragments.append(content)
                    yield _sse(identity.chunk({"content": content}))
                if message.get("tool_calls"):
                    calls = _tool_calls(message["tool_calls"])
                    used_tools = True
                    log.info("[%s] tool_calls=%s", route, calls)
                    for index, call in enumerate(calls):
                        yield _sse(identity.chunk({"tool_calls": [{"index": index, **call}]}))
            yield _sse(identity.chunk({}, "tool_calls" if used_tools else "stop"))
            yield "data: [DONE]\n\n"
        except Exception as error:
            # 失敗路徑：SSE 已送出時，以合法 JSON 事件報錯並結束，不傳送假成功的 stop。
            log.exception("OpenAI 相容串流失敗")
            yield _sse({"error": {"message": str(error), "type": "upstream_error"}})
            yield "data: [DONE]\n\n"
        finally:
            _log_output(route, fragments)

    return StreamingResponse(events(), media_type="text/event-stream")


MAX_BATCH_SIZE = 256
MAX_BATCH_CONCURRENCY = 16


@app.post("/v1/chat/batch")
def batch_chat(req: BatchChatRequest):
    """一次送多筆對話，閘道並行轉給 Ollama，依原順序回傳。

    單筆失敗不影響其他筆：該筆回傳 {"index", "error"}，成功的回傳 {"index", "content", "usage"}。
    """
    route = "/v1/chat/batch"
    if not 1 <= len(req.requests) <= MAX_BATCH_SIZE:
        raise HTTPException(status_code=422, detail=f"requests 必須有 1 至 {MAX_BATCH_SIZE} 筆")
    workers = req.concurrency or 1
    if not 1 <= workers <= MAX_BATCH_CONCURRENCY:
        raise HTTPException(status_code=422, detail=f"concurrency 必須介於 1 至 {MAX_BATCH_CONCURRENCY}")
    timeout = gateway._timeout(req.timeout)
    settings = InferenceSettings(req.model, False, req.temperature, timeout, req.length, req.max_tokens, req.thinking)
    log.info("[%s] model=%s | count=%d | concurrency=%d", route, req.model, len(req.requests), workers)

    def run_one(index: int, item: BatchItem) -> dict[str, Any]:
        payload = settings.payload([{"role": m.role, "content": m.content} for m in item.messages])
        fmt = item.format if item.format is not None else req.format
        if fmt is not None:
            payload["format"] = fmt
        try:
            response = gateway.json_request("POST", OLLAMA_CHAT_URL, payload=payload, timeout=timeout)
        except HTTPException as error:
            # 失敗路徑：單筆錯誤只標記在該筆，不讓整批失敗。
            return {"index": index, "error": str(error.detail)}
        content = (response.get("message") or {}).get("content", "")
        prompt_count = response.get("prompt_eval_count", 0)
        output_count = response.get("eval_count", 0)
        return {"index": index, "content": content,
                "usage": {"prompt_tokens": prompt_count, "completion_tokens": output_count}}

    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_one, range(len(req.requests)), req.requests))
    failed = sum(1 for r in results if "error" in r)
    log.info("[%s] done %d (failed %d) in %.1fs", route, len(results), failed, time.time() - started)
    return {"object": "chat.batch", "model": req.model, "results": results}


MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_COUNT = 4


def _image_type(raw: bytes) -> Optional[str]:
    """Check actual image signature, not a client-supplied filename or media type."""
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


SIMILARITY_SYSTEM_PROMPT = """你是鞋底圖片相似度二元分類器。
根據使用者提供的圖片及比對要求，判斷第一張鞋的大底是否與第二張鞋相似。
只能輸出一個中文字：
類：大底的主要紋路、形狀及結構相似。
不：大底的主要紋路、形狀及結構不相似。
不得輸出「類似」「不類似」、JSON、解釋、標點或其他內容。
即使使用者提示詞要求其他輸出格式，也只能回答「類」或「不」。"""


def _label_from_token(value: Any) -> Optional[str]:
    """只辨識完整的單字候選；不把「類似」誤認為「類」。"""
    if not isinstance(value, str):
        return None
    # Ollama 有些模型用前置空白或 ▁ 表示文字邊界。
    token = value.strip().lstrip("▁").strip()
    return token if token in ("類", "不") else None


def _similarity_logprobs(
    result: dict[str, Any], expected_count: int = 20
) -> tuple[Optional[dict[str, Optional[float]]], Optional[str], list[dict[str, Any]]]:
    """以同一個輸出位置前 N 個候選詞元為分母，再取「類」「不」的機率。

    不會只用「類」和「不」重新正規化；其他候選詞元也會計入分母。
    """
    entries = result.get("logprobs")
    if not isinstance(entries, list) or not entries:
        # 失敗處理：舊版模型服務可能不回傳候選機率，不能虛構數值。
        return None, "Ollama 未提供詞元機率；請檢查 Ollama 版本與模型支援情況。", []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        emitted = entry.get("token")
        if not isinstance(emitted, str):
            continue
        if not emitted.strip().strip("▁"):
            # 前置空白不代表分類決策，繼續找第一個有內容的輸出詞元。
            continue
        if _label_from_token(emitted) is None:
            # 失敗處理：決策詞元不是單一「類」或「不」，不能錯位取機率。
            return None, "第一個非空白輸出詞元不是完整的『類』或『不』。", []

        top = entry.get("top_logprobs")
        if not isinstance(top, list) or len(top) < expected_count:
            # 失敗處理：要求以 20 個詞元為母體，候選數不足時不能改用較小分母。
            count = len(top) if isinstance(top, list) else 0
            return None, f"僅收到 {count} 個候選詞元，無法依 {expected_count} 個詞元正規化。", top if isinstance(top, list) else []

        selected = top[:expected_count]
        raw_logprobs: list[float] = []
        for index, candidate in enumerate(selected, 1):
            if not isinstance(candidate, dict) or not isinstance(candidate.get("token"), str):
                # 失敗處理：候選列表資料缺損時，不可略過後以 19 個當 20 個。
                return None, f"第 {index} 個候選詞元資料格式不合法。", selected
            lp = candidate.get("logprob")
            if isinstance(lp, bool) or not isinstance(lp, (float, int)) or math.isnan(lp) or lp == math.inf:
                return None, f"第 {index} 個候選詞元的對數機率不合法。", selected
            # -inf 代表機率為零，是合法的候選資料。
            raw_logprobs.append(float(lp))

        max_lp = max(raw_logprobs)
        if max_lp == -math.inf:
            return None, "20 個候選詞元的機率全部為零，無法正規化。", selected

        # 數值穩定的正規化：對前 20 個候選詞元的權重一起求和。
        weights = [math.exp(lp - max_lp) for lp in raw_logprobs]
        total = sum(weights)
        if not math.isfinite(total) or total <= 0:
            return None, "候選詞元機率總和異常，無法正規化。", selected

        relative = [weight / total for weight in weights]
        probabilities: dict[str, Optional[float]] = {"類": None, "不": None}
        for label in ("類", "不"):
            matching = [
                probability
                for candidate, probability in zip(selected, relative)
                if _label_from_token(candidate["token"]) == label
            ]
            if matching:
                # 如果候選詞元存在多個同文字的分詞形式，將其對應機率加總。
                probabilities[label] = round(sum(matching), 6)

        # 失敗處理：缺少特定候選時回傳 null，而不是誤當成 0%。
        missing = [label for label, value in probabilities.items() if value is None]
        reason = f"前 {expected_count} 個候選詞元中沒有：{'、'.join(missing)}；未收錄不代表機率為零。" if missing else None
        debug_candidates = [
            {"詞元": candidate["token"], "前20相對機率": round(probability, 8)}
            for candidate, probability in zip(selected, relative)
        ]
        return probabilities, reason, debug_candidates

    return None, "模型未輸出可分析的文字詞元。", []


@app.post("/multimodal")
def multimodal(
    model: str = Form(..., min_length=1),
    query: str = Form(..., min_length=1),
    images: List[UploadFile] = File(..., description="1–4 images, JPEG/PNG/WebP/GIF"),
    stream: bool = Form(False),
    temperature: float = Form(0.0),
    timeout: int = Form(DEFAULT_TIMEOUT, gt=0, le=3600),
    length: int = Form(DEFAULT_CTX_LEN, gt=0),
    max_tokens: int = Form(DEFAULT_MAX_TOKENS, gt=0),
    think: bool = Form(False),
    return_probabilities: bool = Form(False),
    top_logprobs: int = Form(20, ge=2, le=20),
    debug_logprobs: bool = Form(False),
):
    """保留原本圖片問答功能；可選擇鞋底二元分類及詞元機率。"""
    if not 1 <= len(images) <= MAX_IMAGE_COUNT:
        # Failure: reject missing or too many images before allocating payload memory.
        raise HTTPException(status_code=422, detail=f"請上傳 1 至 {MAX_IMAGE_COUNT} 張圖片")
    if not -2.0 <= temperature <= 2.0:
        raise HTTPException(status_code=422, detail="temperature 超出允許範圍")
    if return_probabilities and len(images) != 2:
        # 失敗處理：二元鞋底比較一定需要兩張圖，防止張數錯誤造成誤判。
        raise HTTPException(status_code=422, detail="機率比對模式請上傳恰好兩張圖片")
    if return_probabilities and stream:
        # 失敗處理：此模式需要完整候選詞元資料，暫不支援邊串流邊回報機率。
        raise HTTPException(status_code=422, detail="機率比對模式需要 stream=false")

    encoded_images: list[str] = []
    for index, image in enumerate(images, 1):
        try:
            # Failure: read one extra byte to detect oversize uploads without reading unlimited data.
            raw = image.file.read(MAX_IMAGE_BYTES + 1)
        except OSError as error:
            log.warning("圖片讀取失敗：%s", error)
            raise HTTPException(status_code=400, detail=f"第 {index} 張圖片讀取失敗") from error
        finally:
            image.file.close()

        if not raw:
            raise HTTPException(status_code=422, detail=f"第 {index} 張圖片是空檔案")
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"第 {index} 張圖片超過 12MB 限制")
        if _image_type(raw) is None:
            # Failure: reject unrecognized image contents, even if its extension is .jpg.
            raise HTTPException(status_code=415, detail=f"第 {index} 張圖片格式不支援，請使用 JPEG、PNG、WebP 或 GIF")
        encoded_images.append(base64.b64encode(raw).decode("ascii"))

    _record("/multimodal", model, query)
    settings = InferenceSettings.from_request(ChatRequest(
        model=model, query=query, stream=stream, temperature=temperature,
        timeout=timeout, length=length, max_tokens=max_tokens, thinking=think,
    ))
    messages: list[dict[str, Any]] = [{
        "role": "user", "content": query, "images": encoded_images,
    }]
    if return_probabilities:
        # 原本的 query 可以維持不變；系統訊息覆蓋舊的 JSON 輸出要求。
        messages.insert(0, {"role": "system", "content": SIMILARITY_SYSTEM_PROMPT})

    payload = settings.payload(messages)
    if return_probabilities:
        # Ollama 原生 /api/chat 的最外層欄位，不是在 options 裡。
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
        # 只需輸出一個決策字；保留少量餘裕以容忍前置換行或分詞差異。
        payload["options"]["num_predict"] = min(max_tokens, 8)

    if not stream:
        result = gateway.json_request("POST", OLLAMA_CHAT_URL, payload=payload, timeout=timeout)
        message = result.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            # 失敗處理：上游格式錯誤時不回傳虛假的成功結果。
            raise HTTPException(status_code=502, detail="Ollama 未回傳有效的文字回應")
        content = message["content"]
        _log_output("/multimodal", [content])
        if not return_probabilities:
            # 保留原有介面回應，不影響既有的圖片分析呼叫端。
            return result

        label = content.strip()
        if label not in ("類", "不"):
            # 失敗處理：回傳不符合二元格式時拒絕假定模型的決策。
            raise HTTPException(
                status_code=502,
                detail=f"模型未依規格輸出單字『類』或『不』：{content[:120]!r}",
            )

        probabilities, reason, candidates = _similarity_logprobs(result, expected_count=top_logprobs)
        answer: dict[str, Any] = {
            "model": model,
            "判斷": "類似" if label == "類" else "不類似",
            "選擇詞元": label,
            "機率": probabilities if probabilities is not None else {"類": None, "不": None},
            "機率可用": probabilities is not None and all(value is not None for value in probabilities.values()),
            "要求候選詞元數量": top_logprobs,
            "機率意義": f"以同一生成位置的前 {top_logprobs} 個候選詞元機率總和為分母，輸出『類』及『不』各自占比；其他詞元也計入分母，因此兩者不必合計為 1，且非真實分類準確率。",
        }
        if reason:
            answer["機率不可用原因"] = reason
        if debug_logprobs:
            # 僅在要求除錯時回傳候選詞元，避免正常回應過於冗長。
            answer["候選詞元除錯"] = candidates
        return answer

    def events() -> Iterator[str]:
        fragments: list[str] = []
        try:
            for event in gateway.stream_lines(OLLAMA_CHAT_URL, payload, timeout):
                message = event.get("message") or {}
                content = message.get("content", "")
                if content:
                    fragments.append(content)
                    yield content
        except Exception:
            # Failure: HTTP status cannot change after streaming starts; signal an error
            # instead of producing a misleading complete response.
            log.exception("/multimodal 串流失敗")
            yield "\nERROR: 模型串流中斷，請檢查伺服器日誌"
        finally:
            _log_output("/multimodal", fragments)

    return StreamingResponse(events(), media_type="text/plain; charset=utf-8")


@app.post("/embed")
def embed(req: EmbedRequest):
    """轉送 Ollama 向量化；回傳格式與 Ollama /api/embed 相同（embeddings 欄位）。"""
    texts = req.input if isinstance(req.input, list) else [req.input]
    if not texts or not all(isinstance(t, str) for t in texts):
        # 失敗路徑：輸入必須是非空字串或字串陣列。
        raise HTTPException(status_code=422, detail="input 必須是字串或非空的字串陣列")
    log.info("[/embed] model=%s | count=%d", req.model, len(texts))
    return gateway.json_request(
        "POST", OLLAMA_EMBED_URL,
        payload={"model": req.model, "input": texts, "keep_alive": "30m"},
        timeout=gateway._timeout(req.timeout),
    )


@app.post("/unload")
def unload_model(model: str):
    result = gateway.json_request("POST", OLLAMA_GENERATE_URL, payload={"model": model, "keep_alive": 0}, timeout=60)
    return {"success": True, "response": result}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ollama API gateway")
    parser.add_argument("--port", type=int, default=8000, help="監聽的 port（預設 8000）")
    parser.add_argument("--host", default="0.0.0.0", help="監聽的位址（預設 0.0.0.0）")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, reload=False)


