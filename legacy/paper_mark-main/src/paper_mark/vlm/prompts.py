"""推理引擎的**兜底** prompt。

这里只放与具体任务无关的通用默认值。**业务 prompt 不放这里**——
试卷转录的专用提示（数学公式规范、题号约定等）在
``transcription/prompts.py``，由调用方显式传进来。

为什么单独有这个文件
--------------------
``vlm`` 是底层推理引擎，原来它 ``from ..transcription.prompts import ...``，
即**引擎依赖上层业务模块**。方向是反的，后果是：改 ``transcription/prompts.py``
（哪怕只是改错别字）都可能让 ``vlm`` 直接 ImportError，两个模块就没法独立更新了。

现在 ``vlm`` 自带默认值，``transcription`` 每次调用都显式传自己的 prompt，
依赖只剩「业务 → 引擎」一个方向。

实测所有调用点（``transcriber._system_prompt()``、``eval/bench_semantic.py``、
``eval/eval_lora.py``）都显式传 prompt，所以这两个默认值实际只作兜底。
"""

SYSTEM_PROMPT: str = (
    "你是一个专业的手写内容转录系统。"
    "请准确识别图片中的印刷体与手写体，保留原有的结构、换行与公式格式。"
)

USER_PROMPT: str = "请转录这张图片中的全部内容，只输出正文，不要解释。"
