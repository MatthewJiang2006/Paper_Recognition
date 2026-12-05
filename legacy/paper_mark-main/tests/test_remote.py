"""远程推理后端的测试：起一个假服务端，跑通完整链路（不需要 torch / GPU）。

这些测试的价值在于「本地没显卡也能验证远程链路」——包括握手失败、认证错误、
超时不重试 4xx、图片过大提前拦，以及最关键的：``Transcriber`` 能否完全不知道
自己在跑远程。
"""

from __future__ import annotations

import base64
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402

from paper_mark.vlm.remote import (  # noqa: E402
    MAX_PAYLOAD_BYTES,
    RemoteInference,
    RemoteInferenceError,
    encode_image,
)


class FakeHandler(BaseHTTPRequestHandler):
    """按 ``SERVER_STATE`` 里的配置回包，用来模拟各种服务端行为。"""

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        st = self.server.state  # type: ignore[attr-defined]
        st["get_count"] += 1
        if st.get("health_status", 200) != 200:
            self._send(st["health_status"], {"error": "boom"})
            return
        self._send(
            200,
            {"status": "ok", "model_name": "Qwen3-VL-4B-Instruct",
             "dtype": "bfloat16", "device": "cuda:0", "gpu": "RTX 5060 Ti"},
        )

    def do_POST(self) -> None:  # noqa: N802
        st = self.server.state  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        st["post_count"] += 1
        st["last_body"] = body
        st["last_auth"] = self.headers.get("Authorization")

        if st.get("post_status", 200) != 200:
            self._send(st["post_status"], {"error": st.get("post_error", "nope")})
            return
        self._send(
            200,
            {
                "text": "  转录结果  ",
                "inference_time_seconds": 3.21,
                "peak_gpu_memory_mb": 10234.5,
                "model_name": "Qwen3-VL-4B-Instruct",
                "generation_config": {"max_new_tokens": 512},
                "device": "cuda:0",
                "dtype": "bfloat16",
                "prompt_tokens": 1287,
                "output_tokens": 301,
                "finish_reason": "eos",
                "image_size": [320, 96],
            },
        )


@pytest.fixture()
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    httpd.state = {"get_count": 0, "post_count": 0}  # type: ignore[attr-defined]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()


def _url(httpd: ThreadingHTTPServer) -> str:
    host, port = httpd.server_address[:2]
    return f"http://{host}:{port}"


@pytest.fixture()
def image() -> Image.Image:
    return Image.new("RGB", (320, 96), "white")


# --------------------------------------------------------------------------- #
# 编码
# --------------------------------------------------------------------------- #
def test_encode_image_returns_base64_and_size(image: Image.Image) -> None:
    b64, size = encode_image(image)
    assert size == (320, 96)
    assert base64.b64decode(b64, validate=True)[:2] == b"\xff\xd8"  # JPEG SOI


def test_encode_image_rejects_oversized(monkeypatch: pytest.MonkeyPatch) -> None:
    """超过载荷上限要提前报错，而不是让服务端 413。"""
    import paper_mark.vlm.remote as remote_mod

    monkeypatch.setattr(remote_mod, "MAX_PAYLOAD_BYTES", 10)
    with pytest.raises(RemoteInferenceError, match="超过"):
        encode_image(Image.new("RGB", (64, 64), "black"))


def test_encode_image_under_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    import paper_mark.vlm.remote as remote_mod

    monkeypatch.setattr(remote_mod, "MAX_PAYLOAD_BYTES", MAX_PAYLOAD_BYTES)
    b64, _ = encode_image(Image.new("RGB", (100, 40), "white"))
    assert len(b64) > 0


# --------------------------------------------------------------------------- #
# 握手
# --------------------------------------------------------------------------- #
def test_handshake_reads_model_info(server) -> None:
    inference = RemoteInference(_url(server))
    assert inference.handle.model_name == "Qwen3-VL-4B-Instruct"
    assert inference.handle.dtype == "bfloat16"
    assert inference.handle.extra["remote"] is True
    assert server.state["get_count"] == 1  # type: ignore[attr-defined]


def test_describe_shape(server) -> None:
    info = RemoteInference(_url(server)).describe()
    assert info["backend"] == "remote"
    assert info["gpu"] == "RTX 5060 Ti"


def test_handshake_failure_is_loud() -> None:
    """地址写错必须立刻报错，不能等到批量跑到第 300 块才发现。"""
    with pytest.raises(RemoteInferenceError):
        RemoteInference("http://127.0.0.1:1", retries=0, timeout=2)


def test_bad_url_scheme_rejected() -> None:
    with pytest.raises(RemoteInferenceError, match="http"):
        RemoteInference("10.0.0.5:8100")


# --------------------------------------------------------------------------- #
# 推理
# --------------------------------------------------------------------------- #
def test_run_returns_inference_result(server, image: Image.Image) -> None:
    inference = RemoteInference(_url(server))
    result = inference.run(
        image,
        system_prompt="SYS",
        user_prompt="USER",
        max_new_tokens=512,
        max_pixels=4704000,
        repetition_penalty=1.05,
    )
    assert result.text == "  转录结果  "  # 清洗交给 formatter，客户端不擅自动
    assert result.inference_time_seconds == 3.21
    assert result.peak_gpu_memory_mb == 10234.5
    assert result.output_tokens == 301
    assert result.finish_reason == "eos"
    assert result.truncated is False
    assert result.image_size == (320, 96)
    # 网络往返与纯推理耗时分开记，便于判断瓶颈
    assert "transport_round_trip_seconds" in result.generation_config


def test_run_forwards_prompts_and_budget(server, image: Image.Image) -> None:
    inference = RemoteInference(_url(server))
    inference.run(
        image,
        system_prompt="SYS",
        user_prompt="USER",
        max_new_tokens=256,
        min_pixels=1254400,
        max_pixels=4704000,
        repetition_penalty=1.05,
        no_repeat_ngram_size=48,
    )
    body = server.state["last_body"]  # type: ignore[attr-defined]
    assert body["system_prompt"] == "SYS"
    assert body["user_prompt"] == "USER"
    assert body["max_new_tokens"] == 256
    assert body["min_pixels"] == 1254400
    assert body["max_pixels"] == 4704000
    assert body["no_repeat_ngram_size"] == 48
    assert base64.b64decode(body["image_b64"], validate=True)


def test_token_is_sent_as_bearer(server, image: Image.Image) -> None:
    inference = RemoteInference(_url(server), token="secret-token")
    inference.run(image, system_prompt="S", user_prompt="U")
    assert server.state["last_auth"] == "Bearer secret-token"  # type: ignore[attr-defined]


def test_4xx_is_not_retried(server, image: Image.Image) -> None:
    """认证失败重试没有意义，只会拖慢批处理并放大日志。"""
    server.state["post_status"] = 401  # type: ignore[attr-defined]
    server.state["post_error"] = "unauthorized"  # type: ignore[attr-defined]
    inference = RemoteInference(_url(server), retries=3)
    with pytest.raises(RemoteInferenceError, match="401"):
        inference.run(image, system_prompt="S", user_prompt="U")
    assert server.state["post_count"] == 1  # type: ignore[attr-defined]


def test_5xx_is_retried(server, image: Image.Image) -> None:
    server.state["post_status"] = 500  # type: ignore[attr-defined]
    inference = RemoteInference(_url(server), retries=2)
    with pytest.raises(RemoteInferenceError, match="500"):
        inference.run(image, system_prompt="S", user_prompt="U")
    assert server.state["post_count"] == 3  # type: ignore[attr-defined]  # 1 + 2 次重试


def test_non_json_response_raises() -> None:
    class HtmlHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):  # noqa: N802
            body = b"<html>not json</html>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), HtmlHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        host, port = httpd.server_address[:2]
        with pytest.raises(RemoteInferenceError, match="JSON"):
            RemoteInference(f"http://{host}:{port}", retries=0, timeout=5)
    finally:
        httpd.shutdown()
        httpd.server_close()


# --------------------------------------------------------------------------- #
# 模型名推断：跑 8B 时不能把记录标成 4B
# --------------------------------------------------------------------------- #
def test_model_name_from_path() -> None:
    """此前 model_name 写死为 MODEL_SHORT_NAME，8B 的每一份 JSON 都会标成 4B。"""
    from paper_mark.config import MODEL_SHORT_NAME, model_name_from_path

    assert model_name_from_path("models/Qwen3-VL-4B-Instruct") == "Qwen3-VL-4B-Instruct"
    assert model_name_from_path("/data/models/Qwen3-VL-8B-Instruct") == "Qwen3-VL-8B-Instruct"
    # 默认目录要等于配置里的名字，避免改变现有记录
    assert model_name_from_path(MODEL_SHORT_NAME) == MODEL_SHORT_NAME
    # 超长目录名退回默认
    assert model_name_from_path("x" * 200) == MODEL_SHORT_NAME
