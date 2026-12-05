"""远程推理后端：本地只做预处理，推理请求发给 GPU 服务器。

为什么要这个
------------
本地开发机没有可用的 CUDA（``nvidia-smi`` 起不来、没有 26GB 权重），但
``Transcriber`` 的编排逻辑、切页、按行切条、复读检测、JSON 落盘全在本地跑最方便。
所以把「推理」这一层抽出来走网络，其余一律不动。

分工是刻意的：

* **本地**：读图、切页、按行切条、拼提示词、清洗输出、打分、落盘（只依赖 Pillow）
* **远程**：``apply_chat_template`` → ``processor`` → ``model.generate``（唯一需要 torch 的部分）

这样切的好处是 **切条参数改一次不用重传整页**，而且服务端可以换成任何实现了同一
HTTP 契约的推理框架（自写 FastAPI、vLLM 的 OpenAI 兼容层、甚至 Triton）。

与本地后端的等价性
------------------
``RemoteInference`` 故意做成与 ``VLMInference`` 同签名（``run()`` + ``device`` +
``handle.dtype``），因此 ``Transcriber`` 不需要知道自己在跑远程。唯一的差别是
``peak_gpu_memory_mb`` 来自服务端上报，而不是本地 ``torch.cuda.max_memory_allocated``。

本模块**只用标准库**（urllib / base64 / json），不引入 requests，也不 import torch。
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .result import InferenceResult

# 单张图编码后的体积上限（base64 后）。超过 8MB 基本说明没做预处理就直传整页，
# 服务端也会拒收，这里提前拦住并给出可操作的报错。
MAX_PAYLOAD_BYTES = 8 * 1024 * 1024

DEFAULT_TIMEOUT = 300.0
# 网络抖动 / 服务端重启时的重试次数。推理是幂等的（贪心解码），重试安全。
DEFAULT_RETRIES = 2


class RemoteInferenceError(RuntimeError):
    """远程推理失败：连不上、认证失败、服务端报错或返回格式不对。"""


@dataclass
class RemoteHandle:
    """冒充 ``ModelHandle``：只提供 ``Transcriber`` 会读的那几个字段。"""

    model_name: str = "remote"
    dtype: str = "unknown"
    extra: dict = field(default_factory=dict)


class _RemoteDevice:
    """冒充 ``torch.device``。``Transcriber`` 只用它做 ``str()``。

    ``type`` 故意不是 ``"cuda"``：本地没有任何 CUDA 上下文，任何
    ``torch.cuda.synchronize`` 之类的分支都不该被触发。
    """

    type = "remote"

    def __init__(self, label: str) -> None:
        self.label = label

    def __str__(self) -> str:  # noqa: D105
        return f"remote:{self.label}"

    def __repr__(self) -> str:  # noqa: D105
        return f"<remote device {self.label}>"


def encode_image(image, quality: int = 92) -> tuple[str, tuple[int, int]]:
    """把 PIL 图片编码成 base64 JPEG。

    JPEG 而不是 PNG：手写扫描件用 PNG 会大 3~5 倍，而质量 92 的 JPEG 对
    OCR 没有可测影响（服务端还会再按 ``max_pixels`` 重采样）。
    """
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    raw = buf.getvalue()
    if len(raw) * 4 // 3 > MAX_PAYLOAD_BYTES:
        raise RemoteInferenceError(
            f"单张图编码后约 {len(raw) * 4 // 3 / 1024 / 1024:.1f}MB，超过 "
            f"{MAX_PAYLOAD_BYTES / 1024 / 1024:.0f}MB 上限。请先切页/切条再发送，"
            "不要直传整页原图。"
        )
    return base64.b64encode(raw).decode("ascii"), tuple(image.size)


class RemoteInference:
    """把推理请求发给 ``common/serve_api.py``（或任何同契约服务）。"""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        retries: int = DEFAULT_RETRIES,
        jpeg_quality: int = 92,
        default_gen: dict | None = None,
    ) -> None:
        base_url = (base_url or "").strip().rstrip("/")
        if not base_url.startswith(("http://", "https://")):
            raise RemoteInferenceError(
                f"API 地址必须以 http:// 或 https:// 开头，收到: {base_url!r}"
            )
        self.base_url = base_url
        self.token = token
        self.timeout = float(timeout)
        self.retries = max(0, int(retries))
        self.jpeg_quality = int(jpeg_quality)
        self.default_gen = default_gen or {}
        self.device = _RemoteDevice(base_url)

        # 握手一次拿到模型信息，失败就早报——不要等到批量跑到第 300 块才发现地址写错。
        info = self.health()
        self.handle = RemoteHandle(
            model_name=info.get("model_name") or "remote",
            dtype=info.get("dtype") or "unknown",
            extra={"remote": True, "base_url": base_url},
        )

    # ------------------------------------------------------------------ #
    def health(self) -> dict:
        """``GET /health``。连不上/认证失败时抛 :class:`RemoteInferenceError`。"""
        return self._request("GET", "/health", None, timeout=min(self.timeout, 30.0))

    def describe(self) -> dict:
        info = self.health()
        return {
            "backend": "remote",
            "base_url": self.base_url,
            "model_name": self.handle.model_name,
            "dtype": self.handle.dtype,
            "device": info.get("device"),
            "gpu": info.get("gpu"),
        }

    # ------------------------------------------------------------------ #
    def run(
        self,
        image,
        system_prompt: str = "",
        user_prompt: str = "",
        max_new_tokens: int | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        repetition_penalty: float | None = None,
        no_repeat_ngram_size: int = 0,
    ) -> InferenceResult:
        """与 ``VLMInference.run`` 同签名、同返回类型。"""
        image_b64, size = encode_image(image, quality=self.jpeg_quality)
        payload = {
            "image_b64": image_b64,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "max_new_tokens": max_new_tokens,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": int(no_repeat_ngram_size or 0),
        }
        started = time.perf_counter()
        data = self._request("POST", "/v1/transcribe", payload)
        round_trip = time.perf_counter() - started

        # 服务端报的耗时是纯推理耗时；差值就是网络 + 编解码开销，值得记下来。
        server_seconds = data.get("inference_time_seconds")
        if server_seconds is None:
            server_seconds = round_trip
        result = InferenceResult(
            text=data.get("text") or "",
            inference_time_seconds=float(server_seconds),
            peak_gpu_memory_mb=float(data.get("peak_gpu_memory_mb") or 0.0),
            model_name=data.get("model_name") or self.handle.model_name,
            generation_config=dict(data.get("generation_config") or {}),
            device=str(data.get("device") or self.device),
            dtype=str(data.get("dtype") or self.handle.dtype),
            prompt_tokens=int(data.get("prompt_tokens") or 0),
            output_tokens=int(data.get("output_tokens") or 0),
            image_size=tuple(data["image_size"]) if data.get("image_size") else size,
            finish_reason=data.get("finish_reason") or "eos",
        )
        result.generation_config.setdefault("transport_round_trip_seconds", round(round_trip, 3))
        return result

    # ------------------------------------------------------------------ #
    def _request(
        self, method: str, path: str, payload: dict | None, timeout: float | None = None
    ) -> dict:
        url = self.base_url + path
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload else None
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        last_error: Exception | None = None
        attempts = 1 + (self.retries if method == "POST" else 0)
        for attempt in range(attempts):
            request = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=timeout or self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace")[:400]
                except Exception:  # noqa: BLE001
                    pass
                # 4xx 是调用方的问题（认证/参数/图太大），重试没有意义
                if 400 <= exc.code < 500:
                    raise RemoteInferenceError(
                        f"{method} {url} 返回 {exc.code}: {detail or exc.reason}"
                    ) from exc
                last_error = RemoteInferenceError(
                    f"{method} {url} 返回 {exc.code}: {detail or exc.reason}"
                )
            except urllib.error.URLError as exc:
                last_error = RemoteInferenceError(f"连不上 {url}: {exc.reason}")
            except TimeoutError:
                last_error = RemoteInferenceError(f"{method} {url} 超时（{timeout or self.timeout}s）")
            except json.JSONDecodeError as exc:
                raise RemoteInferenceError(f"{url} 返回的不是合法 JSON: {exc}") from exc

            if attempt < attempts - 1:
                time.sleep(min(2**attempt, 5))

        raise last_error or RemoteInferenceError(f"{method} {url} 失败（未知原因）")


__all__ = [
    "DEFAULT_RETRIES",
    "DEFAULT_TIMEOUT",
    "MAX_PAYLOAD_BYTES",
    "RemoteHandle",
    "RemoteInference",
    "RemoteInferenceError",
    "encode_image",
]
