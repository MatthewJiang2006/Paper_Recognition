#!/usr/bin/env python3
"""把 llama-server 的 OpenAI 接口桥接成项目现有的 ``/v1/transcribe`` 契约。

为什么需要这一层
----------------
项目里 ``src/paper_mark/vlm/remote.py`` 的 ``RemoteInference`` 认的是自定义契约
（``POST /v1/transcribe``，字段 ``image_b64`` / ``system_prompt`` / ``user_prompt``），
而 llama.cpp 的 ``llama-server`` 只讲 OpenAI 兼容的 ``/v1/chat/completions``。
两者之间差一层翻译，就这一层。加它的好处是不动 Transcriber 已有的任何编排逻辑，
也不需要为本地部署再写一个后端分支。

启动：
    python3 scripts/vlm_bridge.py --upstream http://127.0.0.1:8080 --port 8000

然后在配置里把 base_url 指到 http://127.0.0.1:8000 即可。
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request

from flask import Flask, jsonify, request

app = Flask(__name__)

UPSTREAM = "http://127.0.0.1:8080"
MODEL_NAME = "qwen3-vl"
TIMEOUT = 1800


def _upstream_chat(image_b64: str, system_prompt: str, user_prompt: str,
                   max_tokens: int, temperature: float) -> dict:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({
        "role": "user",
        "content": [
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": user_prompt},
        ],
    })
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    req = urllib.request.Request(
        UPSTREAM.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read())


@app.get("/health")
def health():
    try:
        with urllib.request.urlopen(UPSTREAM.rstrip("/") + "/health", timeout=10) as r:
            upstream = r.status == 200
    except (urllib.error.URLError, OSError):
        upstream = False
    return jsonify({"status": "ok" if upstream else "degraded", "upstream": upstream})


@app.post("/v1/transcribe")
def transcribe():
    body = request.get_json(silent=True) or {}
    image_b64 = body.get("image_b64")
    if not image_b64:
        return jsonify({"error": "缺少 image_b64"}), 400

    started = time.perf_counter()
    try:
        data = _upstream_chat(
            image_b64=image_b64,
            system_prompt=body.get("system_prompt") or "",
            user_prompt=body.get("user_prompt") or "",
            max_tokens=int(body.get("max_new_tokens") or 2048),
            temperature=0.0,
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore")[:500]
        return jsonify({"error": f"上游返回 {exc.code}: {detail}"}), 502
    except (urllib.error.URLError, OSError) as exc:
        return jsonify({"error": f"连不上上游 {UPSTREAM}: {exc}"}), 502

    elapsed = time.perf_counter() - started
    choice = (data.get("choices") or [{}])[0]
    usage = data.get("usage") or {}
    return jsonify({
        "text": (choice.get("message") or {}).get("content") or "",
        "inference_time_seconds": round(elapsed, 3),
        "peak_gpu_memory_mb": 0.0,
        "model_name": MODEL_NAME,
        "generation_config": {"temperature": 0.0},
        "device": "vulkan",
        "dtype": "Q8_0",
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "finish_reason": choice.get("finish_reason") or "stop",
    })


def main():
    global UPSTREAM, MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default=UPSTREAM)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model-name", default=MODEL_NAME)
    args = ap.parse_args()
    UPSTREAM = args.upstream
    MODEL_NAME = args.model_name
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
