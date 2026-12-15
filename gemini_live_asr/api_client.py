# -*- coding: utf-8 -*-
"""
Gemini Transcribe 1 (Interactions API + Files API) 生产级客户端模块：
- 安全读取 GEMINI_API_KEY（环境变量 + Windows 注册表兜底，绝不打印明文）；
- Files API 可恢复上传与 ACTIVE 状态轮询；
- Interactions API 逐字 + 词级时间戳转录，内置 HTTP 429 限流退避与瞬时错误重试；
- 词级时间戳健康度质检。
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_MODEL = "gemini-transcribe-1"
DEFAULT_POLYPHONY_MODEL = "gemini-3.8-flash"
POLYPHONY_FALLBACK_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
)
INTERACTIONS_API_REVISION = "2026-05-20"


def _load_key_from_dotenv() -> str:
    """零依赖轻量解析当前目录或仓库根 .env 中的 GEMINI_API_KEY / GOOGLE_API_KEY。"""
    repo_env = Path(__file__).resolve().parent.parent / ".env"
    candidates = [Path.cwd() / ".env", repo_env]
    seen: set[str] = set()
    for env_path in candidates:
        key_str = str(env_path)
        if key_str in seen or not env_path.is_file():
            continue
        seen.add(key_str)
        try:
            lines = env_path.read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            continue
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            k, v = line.split("=", 1)
            k = k.strip()
            if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                val = v.strip().strip('"').strip("'")
                if val and not val.startswith("your_"):
                    return val
    return ""


def resolve_api_key() -> str:
    """全平台读取 GEMINI_API_KEY / GOOGLE_API_KEY：环境变量 -> .env 文件 -> Windows 注册表兜底。"""
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    dotenv_val = _load_key_from_dotenv()
    if dotenv_val:
        return dotenv_val
    if sys.platform == "win32":
        import winreg

        for root, subkey in (
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        ):
            for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                try:
                    with winreg.OpenKey(root, subkey) as reg_key:
                        val, _ = winreg.QueryValueEx(reg_key, key_name)
                        if val and str(val).strip():
                            return str(val).strip()
                except OSError:
                    continue
    raise RuntimeError("未找到 GEMINI_API_KEY（或 GOOGLE_API_KEY），请通过环境变量或 .env 文件配置")


def has_api_key() -> bool:
    """仅检查凭据是否存在，不暴露任何明文信息。"""
    try:
        return bool(resolve_api_key())
    except RuntimeError:
        return False


def http_json(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None = None,
    timeout: int = 300,
) -> tuple[int, dict[str, str], dict]:
    """发送 HTTP 请求并返回 (status, headers, json_body)。"""
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, dict(resp.headers), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {url}: {err_body}") from exc


def parse_offset_seconds(val: str | None) -> float | None:
    """将 '123.450s' 转为秒数浮点数。"""
    if not val:
        return None
    text = str(val).strip()
    if text.endswith("s"):
        text = text[:-1]
    return float(text)


def extract_word_infos(resp: dict) -> list[dict]:
    """从 Interactions API 响应中提取所有 word_info 词级时间戳。"""
    words: list[dict] = []
    for step in resp.get("steps") or []:
        for content in step.get("content") or []:
            for ann in content.get("annotations") or []:
                if ann.get("type") == "word_info":
                    words.append(
                        {
                            "text": ann.get("text", ""),
                            "start": parse_offset_seconds(ann.get("start_offset")),
                            "end": parse_offset_seconds(ann.get("end_offset")),
                        }
                    )
    if not words:
        for out in resp.get("outputs") or []:
            for ann in out.get("annotations") or []:
                if ann.get("type") == "word_info":
                    words.append(
                        {
                            "text": ann.get("text", ""),
                            "start": parse_offset_seconds(ann.get("start_offset")),
                            "end": parse_offset_seconds(ann.get("end_offset")),
                        }
                    )
    return words


def inspect_word_health(words: list[dict]) -> dict:
    """统计分片词级时间戳健康指标：总数、零/负时长词数、时间戳倒退次数。"""
    zero = 0
    back = 0
    missing = 0
    prev_start = -1.0
    for w in words:
        st, ed = w.get("start"), w.get("end")
        if st is None or ed is None:
            missing += 1
            continue
        if ed <= st:
            zero += 1
        if st < prev_start - 0.5:
            back += 1
        prev_start = st
    return {"total": len(words), "zero": zero, "back": back, "missing": missing}


class GeminiTranscribeClient:
    """封装 Files API 上传与 gemini-transcribe-1 调用。"""

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL, language_code: str = "ja-JP"):
        self.api_key = api_key or resolve_api_key()
        self.model = model
        self.language_code = language_code

    def upload_audio(self, audio_path: Path, mime_type: str = "audio/mpeg", max_retries: int = 4) -> dict:
        """通过 Files API 可恢复协议上传音频并轮询至 ACTIVE（内置网络/5xx/429 指数退避重试）。"""
        num_bytes = audio_path.stat().st_size
        start_url = f"{BASE_URL}/upload/v1beta/files"
        meta = json.dumps({"file": {"display_name": audio_path.name}}).encode("utf-8")
        init_headers = {
            "x-goog-api-key": self.api_key,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(num_bytes),
            "X-Goog-Upload-Header-Content-Type": mime_type,
            "Content-Type": "application/json",
        }
        data = audio_path.read_bytes()
        for attempt in range(1, max_retries + 1):
            try:
                req = urllib.request.Request(start_url, data=meta, headers=init_headers, method="POST")
                with urllib.request.urlopen(req, timeout=60) as resp:
                    upload_url = resp.headers.get("x-goog-upload-url") or resp.headers.get("X-Goog-Upload-URL")
                if not upload_url:
                    raise RuntimeError("Files API 未返回 x-goog-upload-url")

                up_headers = {
                    "Content-Length": str(num_bytes),
                    "X-Goog-Upload-Offset": "0",
                    "X-Goog-Upload-Command": "upload, finalize",
                }
                _, _, info = http_json("POST", upload_url, up_headers, body=data, timeout=300)
                file_obj = info.get("file", info)
                return self.wait_file_active(file_obj["name"])
            except Exception as exc:
                msg = str(exc)
                retryable = (
                    isinstance(exc, (urllib.error.URLError, TimeoutError, OSError))
                    or any(code in msg for code in ("HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504"))
                )
                if retryable and attempt < max_retries:
                    time.sleep(3 * attempt)
                    continue
                raise

    def wait_file_active(self, file_name: str, max_polls: int = 60) -> dict:
        """轮询 Files API 文件状态直至 ACTIVE（容忍瞬时网络/5xx 抖动）。"""
        url = f"{BASE_URL}/v1beta/{file_name}"
        headers = {"x-goog-api-key": self.api_key}
        consec_err = 0
        for _ in range(max_polls):
            try:
                _, _, info = http_json("GET", url, headers, timeout=30)
                consec_err = 0
            except Exception as exc:
                consec_err += 1
                if consec_err >= 4:
                    raise
                time.sleep(2.0 * consec_err)
                continue
            state = info.get("state")
            if state == "ACTIVE":
                return info
            if state == "FAILED":
                raise RuntimeError(f"远端音频处理失败: {info}")
            time.sleep(1.5)
        raise RuntimeError(f"等待文件 ACTIVE 超时: {file_name}")

    def delete_file_quiet(self, file_name: str) -> None:
        """静默清理远端临时文件，避免占用 20GB 配额。"""
        try:
            url = f"{BASE_URL}/v1beta/{file_name}"
            http_json("DELETE", url, {"x-goog-api-key": self.api_key}, timeout=15)
        except Exception:
            pass

    def transcribe_file_uri(
        self,
        file_uri: str,
        mime_type: str = "audio/mpeg",
        tag: str = "",
        max_retries: int = 5,
    ) -> dict:
        """调用 Interactions API 执行逐字+词级时间戳转录，自动处理 429 限流与 5xx 退避。"""
        url = f"{BASE_URL}/v1beta/interactions"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "input": [{"type": "audio", "uri": file_uri, "mime_type": mime_type}],
            "generation_config": {
                "transcription_config": {
                    "language_codes": [self.language_code] if self.language_code else [],
                    "mode": {
                        "type": "verbatim",
                        "timestamp_granularities": ["word"],
                    },
                }
            },
        }
        body = json.dumps(payload).encode("utf-8")

        for attempt in range(1, max_retries + 1):
            try:
                _, _, resp = http_json("POST", url, headers, body=body, timeout=600)
                if resp.get("status") in ("queued", "in_progress") and resp.get("id"):
                    resp = self._poll_interaction(resp["id"])
                return resp
            except Exception as exc:
                msg = str(exc)
                is_429 = "HTTP 429" in msg
                is_5xx = any(code in msg for code in ("HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504"))
                is_net = isinstance(exc, (urllib.error.URLError, TimeoutError, OSError))
                if (is_429 or is_5xx or is_net) and attempt < max_retries:
                    if is_429:
                        m = re.search(r"retry in (\d+)s", msg, re.IGNORECASE)
                        wait_s = (int(m.group(1)) + 3) if m else (25 * attempt)
                    else:
                        wait_s = 5 * attempt
                    print(f"  [重试退避] {tag} 第{attempt}次遇限流/波动，等待 {wait_s}s...", flush=True)
                    time.sleep(wait_s)
                    continue
                raise

    def _poll_interaction(self, inter_id: str, max_polls: int = 180) -> dict:
        poll_url = (
            f"{BASE_URL}/v1beta/{inter_id}"
            if inter_id.startswith("interactions/")
            else f"{BASE_URL}/v1beta/interactions/{inter_id}"
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Api-Revision": INTERACTIONS_API_REVISION,
        }
        consec_err = 0
        for _ in range(max_polls):
            time.sleep(4)
            try:
                _, _, resp = http_json("GET", poll_url, headers, timeout=60)
                consec_err = 0
            except Exception:
                consec_err += 1
                if consec_err >= 5:
                    raise
                time.sleep(2 * consec_err)
                continue
            if resp.get("status") not in ("queued", "in_progress"):
                return resp
        raise RuntimeError(f"轮询 Interactions 任务超时 ({max_polls * 4}s): {inter_id}")

    def analyze_audio_json(
        self,
        file_uri: str,
        prompt: str,
        json_schema: dict,
        mime_type: str = "audio/mpeg",
        model: str = DEFAULT_POLYPHONY_MODEL,
        tag: str = "",
        max_retries: int = 3,
        fallback_models: tuple[str, ...] = POLYPHONY_FALLBACK_MODELS,
    ) -> tuple[dict, str]:
        """
        调用 Gemini Interactions API 多模态音频理解并返回 (严格符合 JSON Schema 的 dict, 实际命中的模型名)。
        当主模型遇 503/429 过载或不可用时，自动沿 fallback_models 优雅降级切换。
        """
        url = f"{BASE_URL}/v1beta/interactions"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
            "Api-Revision": INTERACTIONS_API_REVISION,
        }

        # 构造去重后的候选模型链（优先用户指定的 model）
        model_chain: list[str] = [model]
        for fm in fallback_models:
            if fm and fm not in model_chain:
                model_chain.append(fm)

        last_exc: Exception | None = None
        for m_idx, cur_model in enumerate(model_chain):
            payload = {
                "model": cur_model,
                "input": [
                    {"type": "text", "text": prompt},
                    {"type": "audio", "uri": file_uri, "mime_type": mime_type},
                ],
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": json_schema,
                },
                "generation_config": {
                    "temperature": 0.1,
                },
            }
            body = json.dumps(payload).encode("utf-8")

            # 主模型最多重试 2 次即快速切换备选，避免白等
            attempts_for_model = min(2, max_retries) if m_idx < len(model_chain) - 1 else max_retries
            for attempt in range(1, attempts_for_model + 1):
                try:
                    _, _, resp = http_json("POST", url, headers, body=body, timeout=300)
                    if resp.get("status") in ("queued", "in_progress") and resp.get("id"):
                        resp = self._poll_interaction(resp["id"])
                    raw_text = extract_interaction_text(resp)
                    if not raw_text:
                        raise RuntimeError(f"Interactions API 未返回文本内容: {json.dumps(resp)[:400]}")
                    return _parse_json_relaxed(raw_text), cur_model
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc)
                    is_429 = "HTTP 429" in msg
                    is_5xx = any(code in msg for code in ("HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504"))
                    is_404 = "HTTP 404" in msg or "HTTP 400" in msg
                    is_net = isinstance(exc, (urllib.error.URLError, TimeoutError, OSError))
                    if is_404:
                        print(f"  [L2模型切换] {tag} {cur_model} 不可用，尝试下一备选模型...", flush=True)
                        break
                    if (is_429 or is_5xx or is_net) and attempt < attempts_for_model:
                        wait_s = 12 * attempt if is_429 else 4 * attempt
                        print(f"  [L2复核退避] {tag} ({cur_model}) 第{attempt}次遇限流/波动，等待 {wait_s}s...", flush=True)
                        time.sleep(wait_s)
                        continue
                    if m_idx < len(model_chain) - 1 and (is_429 or is_5xx or is_net):
                        print(
                            f"  [L2模型降级] {tag} {cur_model} 持续繁忙，自动切换至 {model_chain[m_idx + 1]}...",
                            flush=True,
                        )
                        break
                    raise
        raise RuntimeError(f"L2 多模态音频复核所有候选模型均失败: {last_exc}")


def extract_interaction_text(resp: dict) -> str:
    """兼容提取 Interactions API REST 响应中的最终文本输出。"""
    if isinstance(resp.get("output_text"), str) and resp["output_text"].strip():
        return resp["output_text"].strip()
    texts: list[str] = []
    for step in resp.get("steps") or []:
        for content in step.get("content") or []:
            if content.get("type") == "text" and content.get("text"):
                texts.append(str(content["text"]))
    if not texts:
        for out in resp.get("outputs") or []:
            if out.get("type") == "text" and out.get("text"):
                texts.append(str(out["text"]))
    return "\n".join(texts).strip()


def _parse_json_relaxed(raw: str) -> dict:
    """容错解析 JSON 文本（自动剥离偶发 Markdown 代码块围栏）。"""
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return json.loads(s)
