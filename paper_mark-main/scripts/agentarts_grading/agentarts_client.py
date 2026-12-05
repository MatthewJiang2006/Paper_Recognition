"""PaperMark / AgentArts client, Python 3.11. Importing this module performs no I/O.

Contract: actual console API + official IAM, image-input and SSE documentation.
See API-CONTRACT.zh-CN.txt for credentials, private OBS setup and limitations.
"""
from __future__ import annotations

import io
import json
import os
import re
import time
import uuid
import warnings
from pathlib import Path
from urllib.parse import urlencode, urlsplit

API_URL = (
    "https://defaultgw-geytgzbrgj.cn-southwest-2.huaweicloud-agentarts.com"
    "/runtimes/agent-arts-5e9e08c5475545d494aeed82d4ece252/invocations"
)
# Frozen 2026-12-05: shared release validated on paper 600 and paper 400.
VERSION = "1796482307864"
REGION = "cn-southwest-2"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class _Failure(Exception):
    def __init__(self, stage: str, code: str):
        self.stage, self.code = stage, code


def _error(request_id, stage, code):
    return {"status": "error", "request_id": request_id,
            "error_stage": stage, "error_code": code}


def _loads(value):
    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = item
        return result

    def constant(_):
        raise ValueError("nonfinite JSON")

    return json.loads(value, object_pairs_hook=pairs, parse_constant=constant)


def _required(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise _Failure("client_config", "MISSING_" + name)
    return value


def _validated_image(image_path):
    from PIL import Image

    try:
        # Read once, verify these bytes, then upload these same bytes (no TOCTOU).
        with Path(image_path).open("rb") as image_file:
            data = image_file.read(MAX_IMAGE_BYTES + 1)
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise _Failure("input", "IMAGE_SIZE_INVALID")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as picture:
                fmt = picture.format
                if fmt not in ("PNG", "JPEG") or getattr(picture, "n_frames", 1) != 1:
                    raise _Failure("input", "UNSUPPORTED_IMAGE_FORMAT")
                picture.verify()
            # Decode in addition to verify; preserve the original bytes unchanged.
            with Image.open(io.BytesIO(data)) as picture:
                picture.load()
        return data, ("png", "image/png") if fmt == "PNG" else ("jpg", "image/jpeg")
    except _Failure:
        raise
    except Exception:
        raise _Failure("input", "IMAGE_UNREADABLE") from None


def _events(response, deadline):
    """Parse SSE frames, including multi-line data, without retaining node traces."""
    size = 0
    frame = []
    for line in response.iter_lines(decode_unicode=True):
        if time.monotonic() > deadline:
            raise _Failure("transport", "WORKFLOW_DEADLINE_EXCEEDED")
        size += len(line.encode("utf-8")) + 1
        if size > MAX_RESPONSE_BYTES:
            raise _Failure("transport", "RESPONSE_TOO_LARGE")
        if not line:
            if frame:
                raw = "\n".join(frame)
                frame = []
                if raw == "[DONE]":
                    # This is not the documented workflow end event.
                    continue
                event = _loads(raw)
                if not isinstance(event, dict):
                    raise _Failure("transport", "INVALID_SSE_EVENT")
                yield event
        elif line.startswith("data:"):
            frame.append(line[5:].lstrip(" "))
        elif line.startswith((":", "event:", "id:", "retry:")):
            continue
        else:
            raise _Failure("transport", "INVALID_SSE_EVENT")
    if frame:
        raise _Failure("transport", "TRUNCATED_SSE_FRAME")


def _read_workflow(response, deadline):
    if not 200 <= response.status_code < 300:
        raise _Failure("transport", "HTTP_" + str(response.status_code))
    if "text/event-stream" not in response.headers.get("Content-Type", "").lower():
        # Never interpret an arbitrary HTTP 200 response as a grading result.
        raise _Failure("transport", "UNEXPECTED_CONTENT_TYPE")
    response.encoding = "utf-8"
    final = None
    ended = False
    failed = False
    reported_failure = None
    for event in _events(response, deadline):
        kind = event.get("event")
        if kind in ("error", "exception", "node_wait", "workflow_blocked"):
            failed = True
            details = event.get("data")
            if kind in ("error", "exception") and isinstance(details, dict):
                code = details.get("error_code") or details.get("code")
                if isinstance(code, (str, int)) and re.fullmatch(r"(?:AgentArts\.)?[0-9]{3,12}", str(code)):
                    node = details.get("node_id")
                    stage = "glm" if node == "node_pm_glm" else "platform"
                    error_code = "AGENTARTS_" + str(code).rsplit(".", 1)[-1]
                    message = details.get("message")
                    if (stage == "glm" and error_code == "AGENTARTS_100025"
                            and isinstance(message, str) and re.search(
                                r"""the return model is \{['"]error['"]:\s*\{['"]code['"]:\s*['"]1305['"]""",
                                message)):
                        error_code = "GLM_1305"
                    reported_failure = _Failure(stage, error_code)
        elif kind == "workflow_finished":
            if final is not None:
                raise _Failure("transport", "DUPLICATE_WORKFLOW_FINISH")
            final = event.get("data")
        elif kind == "end":
            ended = True
            break
    if failed:
        raise reported_failure or _Failure("platform", "WORKFLOW_FAILED")
    if not ended or not isinstance(final, dict):
        raise _Failure("transport", "INCOMPLETE_WORKFLOW_RESPONSE")
    status = final.get("status")
    if (not isinstance(status, dict) or type(status.get("code")) is not int
            or status["code"] != 1 or status.get("desc") != "succeeded"
            or final.get("error_code") or final.get("error_message")):
        raise _Failure("platform", "WORKFLOW_FAILED")
    outputs = final.get("outputs")
    if not isinstance(outputs, dict) or not isinstance(outputs.get("responseContent"), str):
        raise _Failure("transport", "INVALID_WORKFLOW_OUTPUT")
    # End.response_template emits one JSON string. Read only the final End output.
    return _loads(outputs["responseContent"])


def _check_result(result, *, request_id, anonymous_id, question_no):
    if not isinstance(result, dict) or result.get("request_id") != request_id:
        raise _Failure("response", "RESULT_ID_MISMATCH")
    if result.get("status") == "error":
        if (set(result) != {"status", "request_id", "error_stage", "error_code"}
                or not all(isinstance(result.get(k), str) and result[k].strip()
                           for k in ("error_stage", "error_code"))):
            raise _Failure("response", "INVALID_ERROR_RESULT")
        return result
    if "blind_evidence" in result or "point_scores" in result:
        if __package__:
            from .evidence_nodes import score_points
        else:
            from evidence_nodes import score_points

        identity = {"status": "ok", "grading_mode": "trial", "request_id": request_id,
                    "anonymous_id": anonymous_id, "question_no": question_no}
        try:
            grading = result["point_scores"]
            policy_name = result.get("scoring_policy")
            coordinate_policy = policy_name in ("coordinate_v2", "coordinate_v3", "coordinate_v4")
            if coordinate_policy:
                identity["scoring_policy"] = policy_name
                if question_no == 17 and isinstance(grading, list):
                    grading = [row for row in grading if row.get("rule_id") not in ("1.3", "1.4")]
            verified = score_points(question_no, result["blind_evidence"], grading,
                                    coordinate_policy=coordinate_policy,
                                    trace_fixed_point=policy_name == "coordinate_v4")
        except (ValueError, KeyError, TypeError, AttributeError):
            raise _Failure("response", "INVALID_FIXED_EVIDENCE_RESULT") from None
        if (type(result.get("question_no")) is not int
                or type(result.get("total_score")) is not int
                or not isinstance(result.get("part_scores"), dict)
                or any(type(score) is not int for score in result["part_scores"].values())
                or result != {**identity, **verified}):
            raise _Failure("response", "INVALID_FIXED_EVIDENCE_RESULT")
        return result
    keys = {"status", "grading_mode", "request_id", "anonymous_id", "question_no",
            "part_scores", "total_score", "evidence", "uncertainties"}
    if (set(result) != keys or result.get("status") != "ok"
            or result.get("grading_mode") != "trial"
            or result.get("anonymous_id") != anonymous_id
            or type(result.get("question_no")) is not int or result["question_no"] != question_no):
        raise _Failure("response", "INVALID_SUCCESS_RESULT")
    model_payload = {k: result[k] for k in ("part_scores", "evidence", "uncertainties")}
    validated = _loads(_validate_model_output({
        "request_id": request_id, "anonymous_id": anonymous_id, "question_no": question_no,
        "response_source": "native_raw", "response_body": json.dumps(model_payload, ensure_ascii=False,
                                                                   allow_nan=False)
    })["result_json"])
    if type(result.get("total_score")) is not int or validated != result:
        raise _Failure("response", "INVALID_EVIDENCE_RESULT")
    return result


def _require_private_bucket(obs_client, bucket, visibility):
    """Fail closed; use an enforced bucket-level public-access block on 405 only."""
    if visibility.status == 405 and visibility.errorCode == "MethodNotAllowed":
        block = obs_client.getBucketPublicAccessBlock(bucket)
        if not 200 <= block.status < 300:
            raise _Failure("image_upload", "OBS_PUBLIC_ACCESS_BLOCK_CHECK_FAILED")
        if not all(getattr(block.body, field, None) is True for field in (
                "blockPublicAcls", "ignorePublicAcls", "blockPublicPolicy", "restrictPublicBuckets")):
            raise _Failure("image_upload", "OBS_PUBLIC_ACCESS_BLOCK_REQUIRED")
        return
    if not 200 <= visibility.status < 300:
        raise _Failure("image_upload", "OBS_PUBLIC_STATUS_CHECK_FAILED")
    if getattr(visibility.body, "status", None) is not False:
        raise _Failure("image_upload", "PRIVATE_BUCKET_REQUIRED")


def grade_question(image_path, *, request_id, anonymous_id, question_no,
                   question_text, reference_solution, rubric) -> dict:
    """Upload one original image privately, invoke the pinned trial version once.

    Credentials: HUAWEICLOUD_SDK_AK / HUAWEICLOUD_SDK_SK;
    optional HUAWEICLOUD_SDK_SECURITY_TOKEN. OBS credentials may be separate:
    PAPERMARK_OBS_AK / PAPERMARK_OBS_SK / PAPERMARK_OBS_SECURITY_TOKEN.
    PAPERMARK_OBS_BUCKET and PAPERMARK_OBS_ENDPOINT must refer to a private bucket.
    Does not retry a model/ workflow call or write official grades.
    """
    obs_client = None
    object_key = None
    uploaded = False
    bucket = None
    outcome = None
    stage = "client_config"
    try:
        import requests
        from obs import ObsClient, PutObjectHeader, HeadPermission
        if __package__:
            from .apig_sdk import signer
        else:
            from apig_sdk import signer

        if type(question_no) is not int or not 15 <= question_no <= 19:
            raise _Failure("input", "UNSUPPORTED_QUESTION")
        values = dict(request_id=request_id, anonymous_id=anonymous_id, question_text=question_text,
                      reference_solution=reference_solution, rubric=rubric)
        for name, value in values.items():
            if not isinstance(value, str) or not value.strip():
                raise _Failure("input", "INVALID_" + name.upper())
        data, (extension, mime) = _validated_image(image_path)
        ak, sk = _required("HUAWEICLOUD_SDK_AK"), _required("HUAWEICLOUD_SDK_SK")
        token = os.environ.get("HUAWEICLOUD_SDK_SECURITY_TOKEN") or None
        bucket, endpoint = _required("PAPERMARK_OBS_BUCKET"), _required("PAPERMARK_OBS_ENDPOINT")
        prefix = os.environ.get("PAPERMARK_OBS_PREFIX", "papermark-q17-trial/")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}/", prefix):
            raise _Failure("client_config", "INVALID_OBS_PREFIX")
        parsed = urlsplit(endpoint)
        if (parsed.scheme != "https" or not parsed.hostname
                or not parsed.hostname.startswith("obs.")
                or not parsed.hostname.endswith(".myhuaweicloud.com")
                or parsed.username or parsed.password or parsed.port or parsed.query or parsed.fragment
                or parsed.path not in ("", "/") or "." in bucket):
            raise _Failure("client_config", "INVALID_OBS_CONFIGURATION")
        separate_obs = bool(os.environ.get("PAPERMARK_OBS_AK") or os.environ.get("PAPERMARK_OBS_SK"))
        obs_ak = _required("PAPERMARK_OBS_AK") if separate_obs else ak
        obs_sk = _required("PAPERMARK_OBS_SK") if separate_obs else sk
        obs_token = (os.environ.get("PAPERMARK_OBS_SECURITY_TOKEN") or None) if separate_obs else token
        obs_client = ObsClient(access_key_id=obs_ak, secret_access_key=obs_sk, security_token=obs_token,
                               server=endpoint, signature="obs", is_signature_negotiation=False,
                               ssl_verify=requests.certs.where(), max_retry_count=0, timeout=30)
        # The SDK only loads a trust store for a CA path and disables hostname
        # checking on its context by default. Require both chain and host checks.
        obs_client.context.check_hostname = True
        stage = "image_upload"
        visibility = obs_client.getBucketPublicStatus(bucket)
        _require_private_bucket(obs_client, bucket, visibility)
        # A fresh random key has no student ID, request ID or original filename.
        object_key = prefix + uuid.uuid4().hex + "." + extension
        headers = PutObjectHeader(acl=HeadPermission.PRIVATE, contentType=mime)
        uploaded = True  # Cleanup even if upload completion is uncertain.
        put = obs_client.putContent(bucket, object_key, data, headers=headers)
        if not 200 <= put.status < 300:
            raise _Failure(stage, "OBS_UPLOAD_FAILED")
        uploaded = True
        signed_url = obs_client.createSignedUrl(method="GET", bucketName=bucket, objectKey=object_key,
                                                 expires=900).signedUrl
        payload = {"inputs": {**values, "question_no": question_no, "image": [signed_url]}}
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        session_id = uuid.uuid4().hex  # Fits the actual console's <=32 lower-case restriction.
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream",
                   "X-Sdk-Content-Sha256": "UNSIGNED-PAYLOAD", "X-Invoke-Mode": "published",
                   "x-hw-agentarts-session-id": session_id}
        if token:
            headers["X-Security-Token"] = token
        url = API_URL + "?" + urlencode({"version": VERSION})
        sig = signer.Signer(algorithm="V11-HMAC-SHA256", region_id=REGION)
        sig.Key, sig.Secret = ak, sk
        # The runtime gateway verifies the path-only V11 signature. The
        # fixed version is sent over TLS and resolved by the workflow service.
        req = signer.HttpRequest("POST", API_URL, headers, body)
        sig.Sign(req)
        # The gateway owns this correlation header and excludes it from V11.
        req.headers["X-Request-Id"] = request_id if re.fullmatch(r"[0-9a-f]{32}", request_id) else session_id
        stage = "transport"
        deadline = time.monotonic() + 660
        # No redirects, automatic retries, public image service or debug mode.
        with requests.Session() as session:
            session.trust_env = False
            with session.post(url, headers=req.headers, data=req.body, stream=True,
                              allow_redirects=False, timeout=(15, 660)) as response:
                result = _read_workflow(response, deadline)
        stage = "response"
        outcome = _check_result(result, request_id=request_id, anonymous_id=anonymous_id,
                                question_no=question_no)
    except _Failure as exc:
        outcome = _error(request_id, exc.stage, exc.code)
    except ImportError:
        outcome = _error(request_id, "client_config", "CLIENT_DEPENDENCY_MISSING")
    except (ValueError, KeyError, TypeError, RecursionError):
        outcome = _error(request_id, stage, "INVALID_RESPONSE_OR_CONFIGURATION")
    except Exception:
        # Exception text can include signed URLs/headers. Never return or log it.
        outcome = _error(request_id, stage, "CLIENT_OPERATION_FAILED")
    finally:
        if obs_client is not None:
            if uploaded:
                try:
                    deleted = obs_client.deleteObject(bucket, object_key)
                    if not 200 <= deleted.status < 300:
                        outcome = _error(request_id, "image_cleanup", "OBS_DELETE_FAILED")
                except Exception:
                    outcome = _error(request_id, "image_cleanup", "OBS_DELETE_FAILED")
            try:
                obs_client.close()
            except Exception:
                outcome = _error(request_id, "image_cleanup", "OBS_CLOSE_FAILED")
    return outcome



# Same strict evidence/score validator as the workflow and uploaded Skill.
def _validate_model_output(args: dict) -> dict:
    """N05. Paste entire file into AgentArts Python 3.9 code node.

    Inputs: request_id, anonymous_id, question_no <- START only;
    response_source = 'native_raw' or 'http' (fixed node setting);
    response_body <- GLM.raw_output (String) or HTTP.body (String/Object);
    status_code <- HTTP.status_code (native: fixed 200);
    error_message <- HTTP.error_message (native: fixed empty string).
    Output: result_json (String). No I/O, model call, score storage, type() or network.
    Native node exceptions must use a dedicated error branch, not success defaults.
    """
    import json

    def pack(value):
        return {"result_json": json.dumps(value, ensure_ascii=False, allow_nan=False)}

    def fail(stage, code):
        return pack({"status": "error", "request_id": args.get("request_id"),
                     "error_stage": stage, "error_code": code})

    def string(value, nonempty=False):
        return isinstance(value, str) and (not nonempty or bool(value.strip()))

    def integer(value):
        return isinstance(value, int) and not isinstance(value, bool)

    def no_constants(value):
        raise ValueError("nonfinite")

    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def loads(value):
        if not string(value, True):
            raise ValueError("expected raw JSON text")
        return json.loads(value, object_pairs_hook=no_duplicates, parse_constant=no_constants)

    if not string(args.get("request_id"), True) or not string(args.get("anonymous_id"), True):
        return fail("input", "INVALID_ID")
    part_limits = {
        15: {"1": 6, "2": 7},
        16: {"1": 7, "2": 8},
        17: {"1": 7, "2": 8},
        18: {"1": 6, "2i": 5, "2ii": 6},
        19: {"1": 3, "2": 8, "3": 6},
    }
    if not integer(args.get("question_no")) or args["question_no"] not in part_limits:
        return fail("input", "UNSUPPORTED_QUESTION")
    limits = part_limits[args["question_no"]]
    raw = args.get("response_body")
    source = args.get("response_source")
    if source == "http":
        status = args.get("status_code")
        if (not integer(status) or status < 200 or status >= 300 or args.get("error_message")):
            return fail("glm", "UPSTREAM_HTTP_ERROR")
        try:
            body = loads(raw) if isinstance(raw, str) else raw
            if not isinstance(body, dict) or body.get("error"):
                return fail("glm", "UPSTREAM_API_ERROR")
            choices = body.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                return fail("glm", "INVALID_UPSTREAM_RESPONSE")
            choice = choices[0]
            if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
                return fail("glm", "INCOMPLETE_MODEL_OUTPUT")
            message = choice.get("message")
            if not isinstance(message, dict) or message.get("refusal"):
                return fail("glm", "UPSTREAM_REFUSAL")
            raw = message.get("content")
        except (ValueError, KeyError, IndexError, AttributeError, RecursionError):
            return fail("glm", "INVALID_UPSTREAM_RESPONSE")
    elif source != "native_raw":
        return fail("validation", "RESPONSE_MAPPING_UNCONFIGURED")
    try:
        data = loads(raw)
    except (ValueError, RecursionError):
        return fail("glm", "INVALID_JSON")
    if not isinstance(data, dict):
        return fail("validation", "INVALID_GRADING_SCHEMA")
    if "error" in data:
        error = data.get("error")
        if (set(data) == {"error"} and isinstance(error, dict)
                and set(error) == {"code"} and error.get("code") == "IMAGE_UNREADABLE"):
            return fail("glm", "IMAGE_UNREADABLE")
        return fail("validation", "INVALID_GRADING_SCHEMA")
    if set(data) != {"part_scores", "evidence", "uncertainties"}:
        return fail("validation", "INVALID_GRADING_SCHEMA")
    scores = data.get("part_scores")
    if not isinstance(scores, dict) or scores.keys() != limits.keys():
        return fail("validation", "INVALID_PART_KEYS")
    for part, maximum in limits.items():
        score = scores[part]
        if not integer(score):
            return fail("validation", "SCORE_NOT_INTEGER")
        if score < 0 or score > maximum:
            return fail("validation", "SCORE_OUT_OF_RANGE")
    evidence = data.get("evidence")
    if not isinstance(evidence, dict) or evidence.keys() != limits.keys():
        return fail("validation", "INVALID_EVIDENCE")
    for part in limits:
        entry = evidence[part]
        if not isinstance(entry, dict) or set(entry) != {"answer_state", "items"}:
            return fail("validation", "INVALID_EVIDENCE")
        state = entry.get("answer_state")
        if state == "unreadable":
            return fail("glm", "IMAGE_UNREADABLE")
        if state not in ("answered", "blank"):
            return fail("validation", "INVALID_EVIDENCE")
        items = entry.get("items")
        if not isinstance(items, list) or not items:
            return fail("validation", "INVALID_EVIDENCE")
        for item in items:
            if not isinstance(item, dict) or set(item) != {"location", "observed", "inferred", "reason"}:
                return fail("validation", "INVALID_EVIDENCE")
            if (not string(item.get("location"), True) or not string(item.get("reason"), True)
                    or not string(item.get("observed")) or not string(item.get("inferred"))):
                return fail("validation", "INVALID_EVIDENCE")
        if state == "blank":
            if scores[part] != 0 or any(item["observed"].strip() or item["inferred"].strip() for item in items):
                return fail("validation", "CONTRADICTORY_BLANK_STATE")
        elif not any(item["observed"].strip() for item in items):
            return fail("validation", "MISSING_OBSERVED_EVIDENCE")
    uncertainties = data.get("uncertainties")
    if not isinstance(uncertainties, list):
        return fail("validation", "INVALID_UNCERTAINTIES")
    for doubt in uncertainties:
        keys = {"part", "location", "candidates", "selected", "basis", "score_impact"}
        if not isinstance(doubt, dict) or set(doubt) != keys:
            return fail("validation", "INVALID_UNCERTAINTIES")
        candidates = doubt.get("candidates")
        if (doubt.get("part") not in tuple(limits) or not isinstance(candidates, list)
                or len(candidates) < 2 or not all(string(x, True) for x in candidates)):
            return fail("validation", "INVALID_UNCERTAINTIES")
        if (not all(string(doubt.get(k), True) for k in ("location", "selected", "basis", "score_impact"))
                or doubt["selected"] not in candidates):
            return fail("validation", "INVALID_UNCERTAINTIES")
    return pack({
        "status": "ok", "grading_mode": "trial",
        "request_id": args["request_id"], "anonymous_id": args["anonymous_id"],
        "question_no": args["question_no"], "part_scores": scores,
        "total_score": sum(scores.values()),
        "evidence": evidence, "uncertainties": uncertainties
    })
