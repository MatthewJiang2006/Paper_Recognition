#!/usr/bin/env python3
"""PaperMark 阅卷结果界面（零依赖，标准库 http.server）。

能力：
  GET  /                      单页前端
  GET  /api/paper?no=550      读取某卷的整卷结果（已有缓存则秒出）
  GET  /api/papers            列出当前有结果的卷号
  GET  /api/status?no=550     评分任务进度
  POST /api/grade?no=550      对未评卷启动完整链路（prepare -> 填空 -> 主观）

评分链路只调用既有脚本，评分能力仍只来自 ARK 豆包 与 智谱 GLM：
  选择   本地 OMR 代码
  填空   grade_fill_doubao.py（豆包单模型，Q13 用固定 1060 裁图）
  主观   run_q15_q19_agentarts_trial.py（云端豆包 + GLM + N05 校验）

启动： ./pm paper_mark-main/scripts/gui_server.py --port 8848
"""

import argparse
import json
import shutil
import subprocess
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import sleep, time
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "paper_mark-main/.cache"
GUIDIR = Path(__file__).resolve().parent / "gui"
CONFIG = ROOT / "data/cache/mid500_full_config.json"
FILL_KEY = CACHE / "hangzhou-2611-fill-materials.json"
# 主观题材料（题干/参考解/评分细则）单独存一份稳定副本：
# 强制重批会清空该卷的批次目录，若材料只存在某个批次里会被一起删掉。
MATERIALS = CACHE / "paper-materials/math-2611-questions.json"
MATERIALS_FALLBACK = CACHE / "agentarts-paper-400-1796482307864/cloud/questions.json"
MASK = ROOT / "data/Mask_Data/Math/Math_masked"
PM = ROOT / "pm"

PAPER_TITLE = "2611 高二杭州（含周边）2026 学年第一学期期中"
CHOICE_KEY = ["D", "B", "B", "C", "A", "C", "B", "D", "AB", "BD", "ABD"]
# 选择满分：1-8 每题 5 分，9-11 每题 6 分，共 58
CHOICE_MAX = {str(i): (5 if i <= 8 else 6) for i in range(1, 12)}
MAX_PAPER = 150

TASKS = {}
LOCK = threading.Lock()


def _full_marks():
    """主观满分取整卷评分配置；填空满分取答案键。缺失时按已知值兜底。"""
    marks = {n: 5 for n in range(12, 15)}
    try:
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))["questions"]
        for number in range(15, 20):
            marks[number] = int(cfg[str(number)]["question"]["max"])
    except Exception:
        marks.update({15: 13, 16: 15, 17: 15, 18: 17, 19: 17})
    try:
        key = json.loads(FILL_KEY.read_text(encoding="utf-8"))["questions"]
        for number in range(12, 15):
            marks[number] = int(key[str(number)]["max"])
    except Exception:
        pass
    return marks


MARKS = _full_marks()

# 判分失败原因的人话版：代码校验 / 豆包识读抛出的错误码原样保留在 raw 里
REASON_TEXT = {
    "UNREADABLE_OR_UNCOVERED": "裁图看不清或被遮挡",
    "INVALID_OR_UNREADABLE_BLIND_EVIDENCE": "豆包识读结果不合规（看不清或结构缺失）",
    "MISSING_POINT_DECISION": "漏判某个给分点",
    "MISSING_POINT_REASON": "给分点缺判分理由",
    "INVALID_POINT_SCORE": "给分点分值超出上限",
    "CROSS_PART": "引用了别的小问的句子",
    "UNKNOWN_OR_MIXED": "引用的句子编号不存在",
    "DUPLICATE": "同一句重复引用",
    "NOT_LIST": "证据引用格式不合规",
    "NOT_STRING": "证据引用格式不合规",
    "MISSING_FOR_POSITIVE": "给了分却没引证据",
    "IMAGE_UNREADABLE": "填空裁图读不出笔迹",
    "INCOMPLETE_OUTPUT": "模型输出缺字段",
    "INVALID_JSON": "模型输出不是合法 JSON",
    "unreadable": "笔迹看不清",
}


def reason_text(code):
    """把校验错误码翻成一句能看懂的原因；翻不出就原样返回。"""
    if not code:
        return "本次没有给出结果"
    code = str(code)
    if code in REASON_TEXT:
        return REASON_TEXT[code]
    if code.startswith("INVALID_POINT_EVIDENCE_ID__"):
        place, _, issue = code[len("INVALID_POINT_EVIDENCE_ID__"):].partition("__")
        point = place[1:].replace("_", ".").lower() if place.startswith("R") else place
        return f"给分点 {point} {REASON_TEXT.get(issue, '证据引用不合规')}"
    if code.startswith("INVALID_POINT_SCORE__"):
        return "给分点分值超出上限"
    return code


def find_dirs(number):
    """定位批次目录与运行目录，兼容历史命名（如 400 号带随机后缀）。"""
    base = CACHE / f"agentarts-paper-{number}"
    runs = [CACHE / f"agentarts-paper-{number}-run"]
    if not base.is_dir():
        cands = [p for p in CACHE.glob(f"agentarts-paper-{number}-*")
                 if p.is_dir() and "-run" not in p.name]
        base = sorted(cands)[0] if cands else None
    for cand in CACHE.glob(f"agentarts-paper-{number}-run*"):
        if cand.is_dir() and cand not in runs:
            runs.append(cand)
    return base, [r for r in runs if r and r.is_dir()]


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _status_path(number):
    folder = CACHE / "gui"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"status-{number}.json"


def load_status(number):
    data = _read_json(_status_path(number))
    if data is None:
        return {"no": number, "stage": "idle", "message": "", "progress": 0}
    return data


def save_status(number, **fields):
    data = load_status(number)
    data.update(fields)
    data["no"] = number
    data["updated"] = time()
    _status_path(number).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _save_pending(number, run, items, status):
    """把「没有出结果」的题号落盘，后期人工复核照着这份清单走。"""
    path = run / "pending_review.json"
    old = _read_json(path)
    if old and old.get("items") == items and old.get("status") == status:
        return path
    payload = {"no": number, "title": PAPER_TITLE, "status": status,
               "written": time(), "items": items}
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    except OSError:
        pass
    return path


def load_paper(number):
    base, runs = find_dirs(number)
    run = runs[0] if runs else None

    sections = {"choice": [], "fill": [], "subj": []}
    choice_max = sum(CHOICE_MAX.values())
    fill_max = sum(MARKS[n] for n in range(12, 15))
    subj_max = sum(MARKS[n] for n in range(15, 20))

    choice = _read_json(base / "choice.json") if base else None
    for number_key in sorted(CHOICE_MAX, key=int):
        item = {"no": number_key, "max": CHOICE_MAX[number_key]}
        if choice and number_key in (choice.get("scores") or {}):
            item["score"] = choice["scores"][number_key]
            item["answer"] = (choice.get("answers") or {}).get(number_key)
            item["state"] = "ok"
            item["flagged"] = number_key in (choice.get("flags") or [])
        else:
            item["score"] = None
            item["state"] = "ungraded"
        sections["choice"].append(item)

    fill_dir = run / "fill_graded" if run else None
    for number_key in range(12, 15):
        item = {"no": str(number_key), "max": MARKS[number_key]}
        data = _read_json(fill_dir / f"q{number_key}.json") if fill_dir else None
        if data:
            item["state"] = "ok" if data.get("status") == "ok" else "incomplete"
            item["score"] = data.get("score") if item["state"] == "ok" else None
            item["observed"] = data.get("observed")
            if item["state"] == "ok":
                item["why"] = data.get("reason")
            else:
                item["why"] = reason_text(data.get("error_code") or data.get("reason"))
                item["why_raw"] = data.get("error_code")
                item["attempts"] = data.get("attempts")
        else:
            item["state"] = "ungraded"
            item["score"] = None
        sections["fill"].append(item)

    subj_dir = run / "graded_agentarts_q15_q19_trial" if run else None
    for number_key in range(15, 20):
        item = {"no": str(number_key), "max": MARKS[number_key]}
        data = _read_json(subj_dir / f"q{number_key}.json") if subj_dir else None
        if data:
            item["state"] = "ok" if data.get("status") == "ok" else "incomplete"
            item["score"] = data.get("total_score") if item["state"] == "ok" else None
            item["parts"] = data.get("part_scores")
            if item["state"] != "ok":
                item["why"] = reason_text(data.get("error_code") or data.get("error"))
                item["why_raw"] = data.get("error_code")
                item["attempts"] = data.get("attempts")
        else:
            item["state"] = "ungraded"
            item["score"] = None
        sections["subj"].append(item)

    def summarize(items):
        got = sum(i["score"] for i in items if i["score"] is not None)
        pending = sum(1 for i in items if i["state"] != "ok")
        return got, pending

    result = {
        "no": number,
        "title": PAPER_TITLE,
        "base": str(base) if base else None,
        "run": str(run) if run else None,
        "max_total": MAX_PAPER,
        "sections": [
            {"key": key, "name": name, "max": total, "score": summarize(sections[key])[0],
             "pending": summarize(sections[key])[1], "items": sections[key]}
            for key, name, total in (("choice", "选择题", choice_max),
                                     ("fill", "填空题", fill_max),
                                     ("subj", "解答题", subj_max))
        ],
    }
    result["confirmed"] = sum(s["score"] for s in result["sections"])
    result["pending"] = sum(s["pending"] for s in result["sections"])
    status = load_status(number)
    result["graded_at"] = status.get("finished")
    result["forced"] = bool(status.get("force"))
    if result["pending"] == 0:
        result["status"] = "complete"
    elif result["confirmed"] == 0 and result["pending"] == 19:
        result["status"] = "none"
    else:
        result["status"] = "partial"

    pending_items = []
    for key, name in (("choice", "选择题"), ("fill", "填空题"), ("subj", "解答题")):
        for item in sections[key]:
            if item["state"] != "ok":
                pending_items.append({
                    "no": item["no"],
                    "section": name,
                    "section_key": key,
                    "max": item["max"],
                    "state": item["state"],
                    "reason": item.get("why") or (
                        "本次没有给出结果" if item["state"] == "incomplete" else "本轮没有批到"),
                    "attempts": item.get("attempts"),
                    "raw": item.get("why_raw"),
                })
    result["pending_items"] = pending_items
    result["pending_file"] = (str(_save_pending(number, run, pending_items, result["status"]))
                              if run else None)
    return result


def _run(step, args, number):
    """执行一条既有脚本，失败即抛。"""
    save_status(number, stage=step, message="启动", progress=load_status(number).get("progress", 0))
    proc = subprocess.run(
        [str(PM)] + args, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise RuntimeError(f"{step} 失败：{' | '.join(tail) or proc.returncode}")
    return proc.stdout


def ensure_materials():
    """材料的稳定副本；缺失时从历史批次补一份。"""
    if MATERIALS.is_file():
        return True
    MATERIALS.parent.mkdir(parents=True, exist_ok=True)
    if MATERIALS_FALLBACK.is_file():
        shutil.copy2(MATERIALS_FALLBACK, MATERIALS)
        return True
    return False


def _stash(number, base, runs):
    """强制重批：把旧批次与运行目录整体改名归档，而不是删掉。

    改成 move 而非 rmtree 有两个原因：
      1) 改名是同文件系统内的原子操作，1.5 MB 的目录也是毫秒级；
      2) 本机 shell 带批量删除守卫（CODEBUDDY_SAFE_DELETE_BULK_GUARD），
         一次删几十个文件会被拦下来确认，rmtree 在这里会卡住不动。
    归档到 .cache/archive/<原目录名>-<时间戳>/，需要对比两轮分数时还能翻出来。
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive = CACHE / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    moved = []
    for path in [p for p in [base, *runs] if p and p.is_dir()]:
        target = archive / f"{path.name}-{stamp}"
        n = 1
        while target.exists():
            target = archive / f"{path.name}-{stamp}-{n}"
            n += 1
        save_status(number, stage="prepare", message=f"归档旧结果 · {path.name}",
                    progress=5)
        shutil.move(str(path), str(target))
        moved.append(target)
    return moved


def _run_cloud(run, number):
    """云端主观题：边跑边按已落盘的题数推进度，避免长时间停在 40%。"""
    out_dir = run / "graded_agentarts_q15_q19_trial"
    save_status(number, stage="cloud", message="云端识读与判分 · 0/5 题", progress=40)
    proc = subprocess.Popen(
        [str(PM), "paper_mark-main/scripts/run_q15_q19_agentarts_trial.py",
         str(run.relative_to(ROOT)), "--allow-agentarts-upload"],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    while proc.poll() is None:
        done = sum(1 for q in range(15, 20) if (out_dir / f"q{q}.json").is_file())
        save_status(number, stage="cloud",
                    message=f"云端识读与判分 · {done}/5 题完成", progress=40 + 12 * done)
        sleep(4)
    output = proc.communicate()[0] or ""
    if proc.returncode != 0:
        produced = sum(1 for q in range(15, 20) if (out_dir / f"q{q}.json").is_file())
        if produced == 0:
            tail = (output or "").strip().splitlines()[-3:]
            raise RuntimeError(f"cloud 失败：{' | '.join(tail) or proc.returncode}")
        # 个别题判不出（incomplete）不该毁掉整卷：照常展示，未定的题在结果页标灰
        save_status(number, stage="cloud", progress=95,
                    message=f"云端完成 {produced}/5 题，其余未定")
    return output


def pipeline(number, only=None, force=False):
    base, runs = find_dirs(number)
    try:
        if force and only != "fill":
            if not ensure_materials():
                raise RuntimeError("缺少主观题材料模板，无法整卷重批")
            _stash(number, base, runs)
            base, runs = None, []
        base = base or (CACHE / f"agentarts-paper-{number}")
        run = runs[0] if runs else (CACHE / f"agentarts-paper-{number}-run")
        if not (base / "choice.json").is_file():
            save_status(number, stage="prepare", message="组卷与读卡", progress=8)
            _run("prepare", [
                "paper_mark-main/scripts/prepare_agentarts_paper.py",
                "--paper", PAPER_TITLE,
                "--config", str(CONFIG.relative_to(ROOT)),
                "--materials", str(MATERIALS.relative_to(ROOT)),
                "--choice-key", *CHOICE_KEY,
                "--student", str(number),
                "--out", str(base.relative_to(ROOT)),
            ], number)

        save_status(number, stage="prepare", message="整理运行目录", progress=15)
        run.mkdir(parents=True, exist_ok=True)
        src = base / "cloud" / "questions.json"
        if src.is_file() and not (run / "questions.json").exists():
            shutil.copy2(src, run / "questions.json")
        crops = base / "cloud" / "crops"
        if crops.is_dir() and not (run / "crops").exists():
            shutil.copytree(crops, run / "crops")

        fill_dir = run / "fill_graded"
        if only == "fill" and fill_dir.exists():
            shutil.rmtree(fill_dir)
        if not (fill_dir / "summary.json").is_file():
            save_status(number, stage="fill", message="豆包判填空题", progress=28)
            args = ["paper_mark-main/scripts/grade_fill_doubao.py",
                    "--batch", str(base.relative_to(ROOT)),
                    "--key", str(FILL_KEY.relative_to(ROOT)),
                    "--out", str(fill_dir.relative_to(ROOT))]
            page = MASK / str(number) / "数学原卷扫描_第1页.jpg"
            if page.is_file():
                args += ["--q13-page", str(page.relative_to(ROOT))]
            _run("fill", args, number)

        graded = run / "graded_agentarts_q15_q19_trial"
        if only != "fill" and not graded.is_dir():
            _run_cloud(run, number)

        save_status(number, stage="done", message="完成", progress=100, error=None,
                    finished=time())
        load_paper(number)  # 顺手把待复核清单落盘
    except Exception as error:  # noqa: BLE001 —— 前端需要看到任何失败原因
        save_status(number, stage="error", message=str(error), progress=0,
                    error=str(error), finished=time())


def start(number, only=None, force=False):
    with LOCK:
        t = TASKS.get(number)
        if t and t.is_alive():
            return False
        save_status(number, stage="prepare", message="排队", progress=2, error=None,
                    started=time(), force=force)
        t = threading.Thread(target=pipeline, args=(number, only, force), daemon=True)
        TASKS[number] = t
        t.start()
        return True


class Handler(BaseHTTPRequestHandler):
    server_version = "PaperMarkGUI/1.0"

    def log_message(self, fmt, *args):  # 静音访问日志
        return

    def _send(self, code, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _number(self, query):
        raw = (query.get("no") or [""])[0].strip()
        if not raw.isdigit():
            return None
        number = int(raw)
        return number if 1 <= number <= 1120 else None

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            page = GUIDIR / "index.html"
            if not page.is_file():
                return self._send(500, {"error": "缺少前端文件 gui/index.html"})
            return self._send(200, page.read_text(encoding="utf-8"),
                              "text/html; charset=utf-8")
        if parsed.path == "/api/paper":
            number = self._number(query)
            if number is None:
                return self._send(400, {"error": "卷号需为 1-1120 的整数"})
            return self._send(200, load_paper(number))
        if parsed.path == "/api/status":
            number = self._number(query)
            if number is None:
                return self._send(400, {"error": "卷号需为 1-1120 的整数"})
            return self._send(200, load_status(number))
        if parsed.path == "/api/papers":
            found = []
            for folder in CACHE.glob("agentarts-paper-*"):
                name = folder.name
                if "-run" in name:
                    continue
                digits = name.replace("agentarts-paper-", "").split("-")[0]
                if digits.isdigit() and (folder / "choice.json").is_file():
                    found.append(int(digits))
            return self._send(200, {"papers": sorted(set(found))})
        if parsed.path == "/api/pending":
            # 全卷汇总的待人工复核清单：哪份卷、哪一题、为什么没出结果
            numbers = set()
            for folder in CACHE.glob("agentarts-paper-*"):
                if "-run" in folder.name:
                    continue
                digits = folder.name.replace("agentarts-paper-", "").split("-")[0]
                if digits.isdigit() and (folder / "choice.json").is_file():
                    numbers.add(int(digits))
            items = []
            for number in sorted(numbers):
                for item in load_paper(number)["pending_items"]:
                    items.append({"paper": number, "no": item["no"],
                                  "section": item["section"], "reason": item["reason"],
                                  "state": item["state"]})
            return self._send(200, {"items": items})
        return self._send(404, {"error": "未知路径"})

    def do_POST(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path != "/api/grade":
            return self._send(404, {"error": "未知路径"})
        number = self._number(query)
        if number is None:
            return self._send(400, {"error": "卷号需为 1-1120 的整数"})
        if not (MASK / str(number)).is_dir():
            return self._send(400, {"error": f"答卷目录不存在：{number}"})
        only = (query.get("only") or [""])[0]
        if only not in ("", "fill"):
            return self._send(400, {"error": "不支持的补评范围"})
        force = (query.get("force") or [""])[0].lower() in ("1", "true", "yes", "on")
        if not start(number, only or None, force):
            return self._send(409, {"error": "该卷正在评分中", "no": number})
        return self._send(200, {"started": True, "no": number,
                                "only": only or None, "force": force})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8848)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"PaperMark GUI 已启动：http://{args.host}:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
