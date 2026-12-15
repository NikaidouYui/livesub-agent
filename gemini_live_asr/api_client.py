# -*- coding: utf-8 -*-
"""
Gemini Transcribe 1 (Interactions API + Files API) 生产级客户端模块：
- 支持单 Key 与多 Key 轮询池（GEMINI_API_KEYS / GEMINI_API_KEY / GEMINI_API_KEY_1..N，环境变量 + .env + Windows 注册表，绝不打印明文）；
- 线程安全 Round-Robin 轮询与 429/RPD 配额耗尽自动故障切换（确保 Files API 上传、转录与远端清理严格绑定同一 Key）；
- Files API 可恢复上传与 ACTIVE 状态轮询；
- Interactions API 逐字 + 词级时间戳转录，内置限流退避与瞬时错误重试；
- 词级时间戳健康度质检。
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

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

_NUMBERED_KEY_RE = re.compile(r"^(?:GEMINI|GOOGLE)_API_KEY_(\d+)$")
_SINGLE_OR_MULTI_NAMES = (
    "GEMINI_API_KEYS",
    "GOOGLE_API_KEYS",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
)


def mask_api_key(key: str) -> str:
    """脱敏显示 API Key（仅保留末 4 位，严禁暴露明文）。"""
    s = (key or "").strip()
    if len(s) <= 4:
        return "****"
    return f"...{s[-4:]}"


def _split_api_keys(raw: str | None) -> list[str]:
    """解析单个或逗号/分号/竖线/换行分隔的多个 API Key，过滤空值与占位符。"""
    if not raw:
        return []
    out: list[str] = []
    for token in re.split(r"[,;\|\r\n]+", str(raw)):
        val = token.strip().strip('"').strip("'").strip()
        if not val or val.lower().startswith("your_"):
            continue
        out.append(val)
    return out


def _collect_keys_from_mapping(mapping: Mapping[str, str]) -> list[str]:
    """按优先级从键值映射中提取所有 Gemini API Key（支持 *_KEYS、*_KEY 与 *_KEY_1..N）。"""
    keys: list[str] = []
    for name in _SINGLE_OR_MULTI_NAMES:
        keys.extend(_split_api_keys(mapping.get(name)))

    numbered: list[tuple[int, str, str]] = []
    for k, v in mapping.items():
        m = _NUMBERED_KEY_RE.match(k)
        if m:
            numbered.append((int(m.group(1)), k, v))
    numbered.sort(key=lambda item: (item[0], item[1]))
    for _, _, v in numbered:
        keys.extend(_split_api_keys(v))
    return keys


def _parse_dotenv_file(env_path: Path) -> dict[str, str]:
    """零依赖轻量解析单个 .env 文件。"""
    result: dict[str, str] = {}
    if not env_path.is_file():
        return result
    try:
        lines = env_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return result
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            result[k] = v
    return result


def _load_keys_from_dotenv(dotenv_paths: Iterable[Path] | None = None) -> list[str]:
    """从当前目录与仓库根 .env 提取所有配置的 API Key。"""
    if dotenv_paths is None:
        repo_env = Path(__file__).resolve().parent.parent / ".env"
        candidates = [Path.cwd() / ".env", repo_env]
    else:
        candidates = list(dotenv_paths)

    keys: list[str] = []
    seen_paths: set[str] = set()
    for env_path in candidates:
        p_str = str(env_path.resolve()) if env_path.exists() else str(env_path)
        if p_str in seen_paths or not env_path.is_file():
            continue
        seen_paths.add(p_str)
        keys.extend(_collect_keys_from_mapping(_parse_dotenv_file(env_path)))
    return keys


def _load_keys_from_windows_registry() -> list[str]:
    """Windows 注册表用户/系统环境变量兜底读取。"""
    if sys.platform != "win32":
        return []
    import winreg

    reg_map: dict[str, str] = {}
    for root, subkey in (
        (winreg.HKEY_CURRENT_USER, r"Environment"),
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
    ):
        try:
            with winreg.OpenKey(root, subkey) as reg_key:
                idx = 0
                while True:
                    try:
                        name, val, _ = winreg.EnumValue(reg_key, idx)
                        idx += 1
                    except OSError:
                        break
                    if name in _SINGLE_OR_MULTI_NAMES or _NUMBERED_KEY_RE.match(name):
                        if name not in reg_map and val and str(val).strip():
                            reg_map[name] = str(val).strip()
        except OSError:
            continue
    return _collect_keys_from_mapping(reg_map)


def resolve_api_keys(
    env: Mapping[str, str] | None = None,
    dotenv_paths: Iterable[Path] | None = None,
    include_dotenv: bool = True,
    include_registry: bool = True,
) -> list[str]:
    """
    全平台聚合解析所有可用的 Gemini API Key（去重保序）：
    - 支持 GEMINI_API_KEYS / GOOGLE_API_KEYS（逗号/分号/换行分隔）；
    - 支持 GEMINI_API_KEY / GOOGLE_API_KEY（单 Key 或分隔符多 Key）；
    - 支持 GEMINI_API_KEY_1, GEMINI_API_KEY_2, ... 编号变量；
    - 依次聚合环境变量 -> .env 文件 -> Windows 注册表，去重保序。
    """
    env_map = os.environ if env is None else env
    raw_keys: list[str] = []
    raw_keys.extend(_collect_keys_from_mapping(env_map))
    if include_dotenv:
        raw_keys.extend(_load_keys_from_dotenv(dotenv_paths))
    if include_registry and env is None:
        raw_keys.extend(_load_keys_from_windows_registry())

    deduped: list[str] = []
    seen: set[str] = set()
    for k in raw_keys:
        if k not in seen:
            seen.add(k)
            deduped.append(k)

    if not deduped:
        raise RuntimeError(
            "未找到 GEMINI_API_KEY / GEMINI_API_KEYS（或 GOOGLE_API_KEY），请通过环境变量或 .env 文件配置"
        )
    return deduped


def resolve_api_key() -> str:
    """向后兼容：返回首个可用的 GEMINI_API_KEY。"""
    return resolve_api_keys()[0]


def has_api_key() -> bool:
    """仅检查凭据是否存在，不暴露任何明文信息。"""
    try:
        return bool(resolve_api_keys())
    except RuntimeError:
        return False


def get_api_key_count() -> int:
    """返回已配置的去重 API Key 数量，不暴露任何明文信息。"""
    try:
        return len(resolve_api_keys())
    except RuntimeError:
        return 0


def _parse_retry_delay_seconds(msg: str) -> float | None:
    """从 Gemini API 错误文本解析建议重试秒数（支持 '16h37m29s'、'5m10s'、'42.5s' 等格式）。"""
    if not msg:
        return None
    m = re.search(
        r"retry\s+in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(\d+(?:\.\d+)?)s",
        msg,
        re.IGNORECASE,
    )
    if m and any(m.groups()):
        hours = int(m.group(1) or 0)
        mins = int(m.group(2) or 0)
        secs = float(m.group(3) or 0.0)
        return hours * 3600.0 + mins * 60.0 + secs
    m_hm = re.search(r"retry\s+in\s+(\d+)h\s*(\d+)m", msg, re.IGNORECASE)
    if m_hm:
        return int(m_hm.group(1)) * 3600.0 + int(m_hm.group(2)) * 60.0
    m_delay = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', msg, re.IGNORECASE)
    if m_delay:
        return float(m_delay.group(1))
    return None


def _classify_api_error(exc: Exception) -> tuple[str, float]:
    """
    判定异常类别与建议冷却时长，返回 (category, wait_sec)：
    - 'exhausted'：每日配额耗尽（RPD）或 Key 无效/被拒（401/403），需长冷却并立即切换 Key；
    - 'rate_limit'：短时 429 限流（RPM/TPM），短冷却并优先切至其他健康 Key；
    - 'server'：服务端 5xx 或瞬时网络抖动，可重试；
    - 'fatal'：客户端请求错误（如 400），不应切换重试。
    """
    msg = str(exc)
    low = msg.lower()
    retry_s = _parse_retry_delay_seconds(msg)

    if any(tok in low for tok in ("http 401", "http 403", "api_key_invalid", "api key not valid", "permission_denied")):
        return "exhausted", 24 * 3600.0

    if "http 429" in low or "too_many_requests" in low or "resource_exhausted" in low:
        is_daily = (
            "per day" in low
            or "daily" in low
            or (retry_s is not None and retry_s > 180.0)
        )
        if is_daily:
            return "exhausted", max(retry_s or 3600.0, 3600.0)
        return "rate_limit", max((retry_s + 3.0) if retry_s is not None else 25.0, 5.0)

    if any(code in msg for code in ("HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")) or isinstance(
        exc, (urllib.error.URLError, TimeoutError, OSError)
    ):
        return "server", 5.0

    return "fatal", 0.0


@dataclass
class _KeySlot:
    index: int  # 0-based
    key: str
    masked: str
    cooldown_until: float = 0.0
    exhausted_until: float = 0.0
    success_count: int = 0
    error_count: int = 0
    last_error: str = ""

    @property
    def label(self) -> str:
        return f"Key #{self.index + 1} ({self.masked})"


class ApiKeyPool:
    """
    线程安全多 Key 轮询与故障切换池：
    - 正常调用按 Round-Robin 均匀分配至健康 Key；
    - 某 Key 遇短时 429 仅标记短冷却，并发/下一次调用零等待切至其余健康 Key；
    - 某 Key 遇每日 RPD 配额耗尽或 401/403 无效时标记长冷却，彻底跳过不再重试。
    """

    def __init__(self, keys: Iterable[str]):
        deduped: list[str] = []
        seen: set[str] = set()
        for k in keys:
            for item in _split_api_keys(k):
                if item not in seen:
                    seen.add(item)
                    deduped.append(item)
        if not deduped:
            raise RuntimeError("ApiKeyPool 初始化失败：未提供任何有效的 API Key")
        self._slots = [_KeySlot(index=i, key=k, masked=mask_api_key(k)) for i, k in enumerate(deduped)]
        self._cursor = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._slots)

    @property
    def primary_key(self) -> str:
        return self._slots[0].key

    def has_other_available(self, current_index: int) -> bool:
        """检查池中是否存在除 current_index 外当前立即可用（未耗尽且未冷却）的 Key。"""
        now = time.monotonic()
        with self._lock:
            for slot in self._slots:
                if slot.index == current_index:
                    continue
                if slot.exhausted_until <= now and slot.cooldown_until <= now:
                    return True
            return False

    def has_other_non_exhausted(self, current_index: int) -> bool:
        """检查池中是否存在除 current_index 外尚未耗尽（含短冷却）的 Key。"""
        now = time.monotonic()
        with self._lock:
            return any(
                slot.index != current_index and slot.exhausted_until <= now
                for slot in self._slots
            )

    def acquire(self, exclude_indices: set[int] | None = None) -> tuple[_KeySlot | None, float]:
        """
        轮询领取一个可用 Key 槽位，返回 (slot, wait_seconds)：
        - 优先返回立即可用的健康 Key（wait_seconds == 0.0）；
        - 若全部未排除 Key 仅处于短时冷却，返回最快解冻的槽位及剩余等待秒数；
        - 若全部未排除 Key 均已耗尽（exhausted），返回 (None, 0.0)。
        """
        excluded = exclude_indices or set()
        now = time.monotonic()
        with self._lock:
            n = len(self._slots)
            # 第一遍：严格按游标轮询找立即可用的健康 Key
            for offset in range(n):
                idx = (self._cursor + offset) % n
                if idx in excluded:
                    continue
                slot = self._slots[idx]
                if slot.exhausted_until <= now and slot.cooldown_until <= now:
                    self._cursor = (idx + 1) % n
                    return slot, 0.0

            # 第二遍：没有立即可用的，找未耗尽且最快结束短冷却的 Key
            best_slot: _KeySlot | None = None
            best_wait = float("inf")
            for offset in range(n):
                idx = (self._cursor + offset) % n
                if idx in excluded:
                    continue
                slot = self._slots[idx]
                if slot.exhausted_until <= now:
                    wait_s = max(0.0, slot.cooldown_until - now)
                    if wait_s < best_wait:
                        best_wait = wait_s
                        best_slot = slot
            if best_slot is not None:
                self._cursor = (best_slot.index + 1) % n
                return best_slot, best_wait
            return None, 0.0

    def mark_success(self, index: int) -> None:
        with self._lock:
            slot = self._slots[index]
            slot.success_count += 1
            slot.cooldown_until = 0.0

    def mark_cooldown(self, index: int, wait_sec: float, reason: str = "") -> None:
        now = time.monotonic()
        with self._lock:
            slot = self._slots[index]
            slot.error_count += 1
            slot.last_error = reason[:200]
            slot.cooldown_until = max(slot.cooldown_until, now + max(1.0, wait_sec))

    def mark_exhausted(self, index: int, wait_sec: float, reason: str = "") -> None:
        now = time.monotonic()
        with self._lock:
            slot = self._slots[index]
            slot.error_count += 1
            slot.last_error = reason[:200]
            slot.exhausted_until = max(slot.exhausted_until, now + max(60.0, wait_sec))

    def summary(self) -> list[dict]:
        """返回不含任何明文 Key 的脱敏健康统计。"""
        now = time.monotonic()
        with self._lock:
            return [
                {
                    "slot": s.index + 1,
                    "masked": s.masked,
                    "success": s.success_count,
                    "errors": s.error_count,
                    "exhausted": s.exhausted_until > now,
                }
                for s in self._slots
            ]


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
    """封装 Files API 上传与 gemini-transcribe-1 调用，内置多 Key 轮询与自动故障切换。"""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        language_code: str = "ja-JP",
        api_keys: Iterable[str] | None = None,
    ):
        if api_keys is not None:
            keys = list(api_keys)
        elif api_key is not None:
            keys = _split_api_keys(api_key)
        else:
            keys = resolve_api_keys()
        self.key_pool = ApiKeyPool(keys)
        self.api_key = self.key_pool.primary_key
        self.model = model
        self.language_code = language_code

    @property
    def key_count(self) -> int:
        return len(self.key_pool)

    def upload_audio(
        self,
        audio_path: Path,
        mime_type: str = "audio/mpeg",
        max_retries: int = 4,
        api_key: str | None = None,
        fail_fast_on_key_error: bool = False,
    ) -> dict:
        """通过 Files API 可恢复协议上传音频并轮询至 ACTIVE（内置网络/5xx/429 指数退避重试）。"""
        key = api_key or self.api_key
        num_bytes = audio_path.stat().st_size
        start_url = f"{BASE_URL}/upload/v1beta/files"
        meta = json.dumps({"file": {"display_name": audio_path.name}}).encode("utf-8")
        init_headers = {
            "x-goog-api-key": key,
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
                return self.wait_file_active(file_obj["name"], api_key=key)
            except Exception as exc:
                cat, _ = _classify_api_error(exc)
                if cat == "exhausted" or (fail_fast_on_key_error and cat == "rate_limit"):
                    raise
                if cat in ("rate_limit", "server") and attempt < max_retries:
                    time.sleep(3 * attempt)
                    continue
                raise

    def wait_file_active(self, file_name: str, max_polls: int = 60, api_key: str | None = None) -> dict:
        """轮询 Files API 文件状态直至 ACTIVE（容忍瞬时网络/5xx 抖动）。"""
        key = api_key or self.api_key
        url = f"{BASE_URL}/v1beta/{file_name}"
        headers = {"x-goog-api-key": key}
        consec_err = 0
        for _ in range(max_polls):
            try:
                _, _, info = http_json("GET", url, headers, timeout=30)
                consec_err = 0
            except Exception as exc:
                cat, _ = _classify_api_error(exc)
                if cat == "exhausted":
                    raise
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

    def delete_file_quiet(self, file_name: str, api_key: str | None = None) -> None:
        """静默清理远端临时文件，避免占用 20GB 配额（必须使用上传该文件的同一 Key）。"""
        key = api_key or self.api_key
        try:
            url = f"{BASE_URL}/v1beta/{file_name}"
            http_json("DELETE", url, {"x-goog-api-key": key}, timeout=15)
        except Exception:
            pass

    def transcribe_file_uri(
        self,
        file_uri: str,
        mime_type: str = "audio/mpeg",
        tag: str = "",
        max_retries: int = 5,
        api_key: str | None = None,
        fail_fast_on_key_error: bool = False,
    ) -> dict:
        """调用 Interactions API 执行逐字+词级时间戳转录，自动处理 429 限流与 5xx 退避。"""
        key = api_key or self.api_key
        url = f"{BASE_URL}/v1beta/interactions"
        headers = {
            "x-goog-api-key": key,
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
                    resp = self._poll_interaction(resp["id"], api_key=key)
                return resp
            except Exception as exc:
                cat, wait_hint = _classify_api_error(exc)
                # 每日配额耗尽/无效 Key 立即抛出，不浪费无意义退避等待；
                # 多 Key 模式下普通 429 同样快速抛出交由上层零等待切换至其他健康 Key
                if cat == "exhausted" or (fail_fast_on_key_error and cat == "rate_limit"):
                    raise
                if cat in ("rate_limit", "server") and attempt < max_retries:
                    wait_s = int(wait_hint) if cat == "rate_limit" else (5 * attempt)
                    if cat == "rate_limit" and _parse_retry_delay_seconds(str(exc)) is None:
                        wait_s = 25 * attempt
                    print(f"  [重试退避] {tag} 第{attempt}次遇限流/波动，等待 {wait_s}s...", flush=True)
                    time.sleep(wait_s)
                    continue
                raise

    def transcribe_audio_file(
        self,
        audio_path: Path,
        mime_type: str = "audio/mpeg",
        tag: str = "",
        clean_remote: bool = True,
        max_retries: int = 5,
    ) -> dict:
        """
        多 Key 轮询原子事务：自动从 Key 池轮询领取健康 Key，完成“上传 -> 转录 -> 清理远端文件”；
        若当前 Key 触发 429 / 每日配额耗尽 / 401 / 403，自动切换下一枚健康 Key 重新上传并转录。
        """
        total_keys = len(self.key_pool)
        tried_exhausted: set[int] = set()
        last_exc: Exception | None = None
        # 允许跨全池最多多轮短冷却切换（单 Key 时仅跑 1 轮，由内层 max_retries 负责退避）
        max_rounds = max(total_keys * 2, 1)

        for _ in range(max_rounds):
            slot, wait_s = self.key_pool.acquire(exclude_indices=tried_exhausted)
            if slot is None:
                break
            if wait_s > 0.0:
                print(
                    f"  [Key冷却等待] {tag} 所有可用 Key 均在短时冷却，等待 {wait_s:.1f}s 后重试 {slot.label}...",
                    flush=True,
                )
                time.sleep(wait_s)

            # 只要池里还有其他未耗尽 Key，429 立即快速切换而不傻等单 Key 5 次退避
            can_switch = self.key_pool.has_other_non_exhausted(slot.index)
            key_tag = f"{tag}[{slot.label}]" if total_keys > 1 else tag
            file_info: dict | None = None
            try:
                file_info = self.upload_audio(
                    audio_path,
                    mime_type=mime_type,
                    max_retries=2 if can_switch else 4,
                    api_key=slot.key,
                    fail_fast_on_key_error=can_switch,
                )
                resp = self.transcribe_file_uri(
                    file_info["uri"],
                    mime_type=file_info.get("mimeType") or mime_type,
                    tag=key_tag,
                    max_retries=3 if can_switch else max_retries,
                    api_key=slot.key,
                    fail_fast_on_key_error=can_switch,
                )
                self.key_pool.mark_success(slot.index)
                return resp
            except Exception as exc:
                last_exc = exc
                cat, cooldown_s = _classify_api_error(exc)
                if cat == "exhausted":
                    self.key_pool.mark_exhausted(slot.index, cooldown_s, str(exc))
                    tried_exhausted.add(slot.index)
                    if self.key_pool.has_other_non_exhausted(slot.index):
                        print(
                            f"  [Key配额耗尽->切换] {tag} {slot.label} 已达日限/不可用，立即切换下一 Key 重试...",
                            flush=True,
                        )
                        continue
                    raise
                if cat == "rate_limit":
                    self.key_pool.mark_cooldown(slot.index, cooldown_s, str(exc))
                    if can_switch:
                        print(
                            f"  [Key限流->切换] {tag} {slot.label} 触发 429 限流（冷却 {cooldown_s:.0f}s），切换下一 Key...",
                            flush=True,
                        )
                        continue
                    raise
                if cat == "server" and can_switch:
                    self.key_pool.mark_cooldown(slot.index, 10.0, str(exc))
                    print(
                        f"  [服务端抖动->切Key重试] {tag} {slot.label} 持续 5xx/网络波动，尝试切换下一 Key...",
                        flush=True,
                    )
                    continue
                raise
            finally:
                if clean_remote and file_info and file_info.get("name"):
                    self.delete_file_quiet(file_info["name"], api_key=slot.key)

        if last_exc is not None:
            raise RuntimeError(
                f"全部 {total_keys} 个 Gemini API Key 均已耗尽或不可用（最后错误: {last_exc}）"
            ) from last_exc
        raise RuntimeError(f"全部 {total_keys} 个 Gemini API Key 当前均不可用")

    def _poll_interaction(self, inter_id: str, max_polls: int = 180, api_key: str | None = None) -> dict:
        key = api_key or self.api_key
        poll_url = (
            f"{BASE_URL}/v1beta/{inter_id}"
            if inter_id.startswith("interactions/")
            else f"{BASE_URL}/v1beta/interactions/{inter_id}"
        )
        headers = {
            "x-goog-api-key": key,
            "Api-Revision": INTERACTIONS_API_REVISION,
        }
        consec_err = 0
        for _ in range(max_polls):
            time.sleep(4)
            try:
                _, _, resp = http_json("GET", poll_url, headers, timeout=60)
                consec_err = 0
            except Exception as exc:
                cat, _ = _classify_api_error(exc)
                if cat == "exhausted":
                    raise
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
        api_key: str | None = None,
        fail_fast_on_key_error: bool = False,
    ) -> tuple[dict, str]:
        """
        调用 Gemini Interactions API 多模态音频理解并返回 (严格符合 JSON Schema 的 dict, 实际命中的模型名)。
        当主模型遇 503/429 过载或不可用时，自动沿 fallback_models 优雅降级切换。
        """
        key = api_key or self.api_key
        url = f"{BASE_URL}/v1beta/interactions"
        headers = {
            "x-goog-api-key": key,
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
                        resp = self._poll_interaction(resp["id"], api_key=key)
                    raw_text = extract_interaction_text(resp)
                    if not raw_text:
                        raise RuntimeError(f"Interactions API 未返回文本内容: {json.dumps(resp)[:400]}")
                    return _parse_json_relaxed(raw_text), cur_model
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc)
                    cat, _ = _classify_api_error(exc)
                    if cat == "exhausted" or (fail_fast_on_key_error and cat == "rate_limit"):
                        raise
                    is_429 = cat == "rate_limit"
                    is_5xx = cat == "server"
                    is_404 = "HTTP 404" in msg or "HTTP 400" in msg
                    if is_404:
                        print(f"  [L2模型切换] {tag} {cur_model} 不可用，尝试下一备选模型...", flush=True)
                        break
                    if (is_429 or is_5xx) and attempt < attempts_for_model:
                        wait_s = 12 * attempt if is_429 else 4 * attempt
                        print(f"  [L2复核退避] {tag} ({cur_model}) 第{attempt}次遇限流/波动，等待 {wait_s}s...", flush=True)
                        time.sleep(wait_s)
                        continue
                    if m_idx < len(model_chain) - 1 and (is_429 or is_5xx):
                        print(
                            f"  [L2模型降级] {tag} {cur_model} 持续繁忙，自动切换至 {model_chain[m_idx + 1]}...",
                            flush=True,
                        )
                        break
                    raise
        raise RuntimeError(f"L2 多模态音频复核所有候选模型均失败: {last_exc}")

    def analyze_audio_file_json(
        self,
        audio_path: Path,
        prompt: str,
        json_schema: dict,
        mime_type: str = "audio/mpeg",
        model: str = DEFAULT_POLYPHONY_MODEL,
        tag: str = "",
        clean_remote: bool = True,
        max_retries: int = 3,
        fallback_models: tuple[str, ...] = POLYPHONY_FALLBACK_MODELS,
    ) -> tuple[dict, str]:
        """多 Key 轮询原子事务：自动分配健康 Key 上传并执行 L2 多模态 JSON 复核，遇 429/耗尽无缝切 Key。"""
        total_keys = len(self.key_pool)
        tried_exhausted: set[int] = set()
        last_exc: Exception | None = None
        max_rounds = max(total_keys * 2, 1)

        for _ in range(max_rounds):
            slot, wait_s = self.key_pool.acquire(exclude_indices=tried_exhausted)
            if slot is None:
                break
            if wait_s > 0.0:
                time.sleep(wait_s)

            can_switch = self.key_pool.has_other_non_exhausted(slot.index)
            key_tag = f"{tag}[{slot.label}]" if total_keys > 1 else tag
            uploaded: dict | None = None
            try:
                uploaded = self.upload_audio(
                    audio_path,
                    mime_type=mime_type,
                    max_retries=2 if can_switch else 4,
                    api_key=slot.key,
                    fail_fast_on_key_error=can_switch,
                )
                res, used_model = self.analyze_audio_json(
                    file_uri=uploaded["uri"],
                    prompt=prompt,
                    json_schema=json_schema,
                    mime_type=uploaded.get("mimeType") or mime_type,
                    model=model,
                    tag=key_tag,
                    max_retries=max_retries,
                    fallback_models=fallback_models,
                    api_key=slot.key,
                    fail_fast_on_key_error=can_switch,
                )
                self.key_pool.mark_success(slot.index)
                return res, used_model
            except Exception as exc:
                last_exc = exc
                cat, cooldown_s = _classify_api_error(exc)
                if cat == "exhausted":
                    self.key_pool.mark_exhausted(slot.index, cooldown_s, str(exc))
                    tried_exhausted.add(slot.index)
                    if self.key_pool.has_other_non_exhausted(slot.index):
                        print(f"  [L2切Key] {tag} {slot.label} 配额耗尽，切换下一 Key...", flush=True)
                        continue
                    raise
                if cat == "rate_limit" and can_switch:
                    self.key_pool.mark_cooldown(slot.index, cooldown_s, str(exc))
                    print(f"  [L2切Key] {tag} {slot.label} 遇 429 限流，切换下一 Key...", flush=True)
                    continue
                raise
            finally:
                if clean_remote and uploaded and uploaded.get("name"):
                    self.delete_file_quiet(uploaded["name"], api_key=slot.key)

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"全部 {total_keys} 个 Gemini API Key 当前均不可用")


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
