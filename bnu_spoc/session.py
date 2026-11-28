# -*- coding: utf-8 -*-
"""HTTP 会话层封装。

针对学堂云 / SPOC 定制域名（`xtbz=cloud`）提供：
- 默认开启 `bypass_proxy=True`（`session.trust_env = False`）强制校园网直连，绕过本机系统代理
- 统一的 SPOC 认证与业务请求头（`xtbz` / `university-id` / `uv-id` / `X-CSRFToken`）
- 429 / 403 / `Expected available in X seconds` 限流退避重试
- `DEBUG` 级全链路协议报文诊断记录（写入 `logs/` 专用日志文件，自动脱敏）
- 线程协作式停止事件（`stop_event`），确保 Ctrl+C 快速干净退出
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from typing import Any, Dict, Optional

import requests
from requests.structures import CaseInsensitiveDict

from .logger import get_logger

logger = get_logger("session")

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0"
)

_BLOCK_PATTERN = re.compile(r"Expected available in\s*([\d.]+)\s*second", re.I)


class SpocSession:
    """带自动退避重试与免代理直连支持的 SPOC HTTP 会话。"""

    def __init__(
        self,
        domain: str,
        cookies: Optional[Dict[str, str]] = None,
        university_id: str = "2600",
        csrf_token: str = "",
        xtbz: str = "cloud",
        platform_id: str = "3",
        bypass_proxy: bool = True,
        max_retries: int = 3,
        timeout: int = 18,
        user_id: str = "",
    ) -> None:
        self.domain = domain
        self.base_url = f"https://{domain}"
        self.university_id = str(university_id or "2600")
        self.csrf_token = csrf_token or ""
        self.xtbz = xtbz or "cloud"
        self.platform_id = str(platform_id or "3")
        self.bypass_proxy = bypass_proxy
        self.user_id = str(user_id or "")
        self.max_retries = max(1, max_retries)
        self.timeout = timeout
        self.stop_event = threading.Event()

        self.session = requests.Session()
        if bypass_proxy:
            self.session.trust_env = False
            self.session.proxies = {"http": "", "https": ""}

        if cookies:
            self.session.cookies.update(cookies)

        self.headers: CaseInsensitiveDict[str] = CaseInsensitiveDict({
            "User-Agent": DEFAULT_UA,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Content-Type": "application/json",
            "Origin": self.base_url,
            "Referer": f"{self.base_url}/pro/portal/home/",
            "X-Client": "web",
            "Terminal-Type": "web",
            "Platform-Id": self.platform_id,
            "University-Id": self.university_id,
            "uv-id": self.university_id,
            "xtbz": self.xtbz,
            "X-CSRFToken": self.csrf_token,
        })

    def sync_csrf_from_cookies(self) -> None:
        """若请求过程中服务端下发了新的 csrftoken，同步更新请求头。"""
        token = self.session.cookies.get("csrftoken")
        if token and token != self.csrf_token:
            self.csrf_token = token
            self.headers["X-CSRFToken"] = token

    def request(
        self,
        method: str,
        url: str,
        *,
        retry: bool = True,
        **kwargs: Any,
    ) -> Optional[requests.Response]:
        if not url.startswith("http"):
            url = f"{self.base_url}{url}"

        extra_headers = kwargs.pop("headers", None)
        merged_headers = CaseInsensitiveDict(self.headers)
        if extra_headers:
            merged_headers.update(extra_headers)

        kwargs.setdefault("timeout", self.timeout)
        attempts = self.max_retries if retry else 1

        for attempt in range(1, attempts + 1):
            if self.stop_event.is_set():
                return None
            t0 = time.monotonic()
            try:
                resp = self.session.request(
                    method, url, headers=merged_headers, **kwargs
                )
                self.sync_csrf_from_cookies()
            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
                requests.exceptions.SSLError,
            ) as exc:
                cost_ms = (time.monotonic() - t0) * 1000.0
                logger.warning(
                    "网络异常 (%s %s, %.0fms) 第 %d/%d 次重试：%s",
                    method, url, cost_ms, attempt, attempts, exc,
                )
                if attempt < attempts:
                    self.stop_event.wait(min(2 ** attempt, 10) + random.uniform(0, 1))
                    continue
                return None
            except requests.exceptions.RequestException as exc:
                logger.error("请求失败：%s %s -> %s", method, url, exc)
                return None

            if self.stop_event.is_set():
                return None

            cost_ms = (time.monotonic() - t0) * 1000.0
            ctype = resp.headers.get("Content-Type", "")
            preview = ""
            if "application/json" in ctype and len(resp.content) < 600:
                preview = f" body={' '.join(resp.text.strip().split())[:240]}"
            logger.debug(
                "HTTP %s %s -> %d (%.0fms, %dB)%s",
                method, url, resp.status_code, cost_ms, len(resp.content), preview,
            )

            if resp.status_code == 429 or "Expected available in" in resp.text:
                match = _BLOCK_PATTERN.search(resp.text)
                delay = float(match.group(1)) + 1.2 if match else 5.0
                logger.warning("触发服务端频率限制，自动退避等待 %.1f 秒后重试…", delay)
                if attempt < attempts:
                    self.stop_event.wait(delay)
                    continue
                return resp

            if resp.status_code >= 500 and attempt < attempts:
                logger.warning(
                    "服务端 %d 错误，第 %d/%d 次重试：%s",
                    resp.status_code, attempt, attempts, url,
                )
                self.stop_event.wait(min(2 ** attempt, 10))
                continue

            return resp

        return None

    def get(self, url: str, **kwargs: Any) -> Optional[requests.Response]:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> Optional[requests.Response]:
        return self.request("POST", url, **kwargs)

    def get_json(self, url: str, **kwargs: Any) -> Optional[Dict[str, Any]]:
        resp = self.get(url, **kwargs)
        return self._parse_json(resp, url)

    def post_json(
        self, url: str, payload: Any = None, **kwargs: Any
    ) -> Optional[Dict[str, Any]]:
        if payload is not None and "json" not in kwargs and "data" not in kwargs:
            kwargs["json"] = payload
        resp = self.post(url, **kwargs)
        return self._parse_json(resp, url)

    @staticmethod
    def _parse_json(
        resp: Optional[requests.Response], url: str
    ) -> Optional[Dict[str, Any]]:
        if resp is None:
            return None
        if resp.status_code != 200:
            logger.debug("非 200 响应 (%d): %s -> %s", resp.status_code, url, resp.text[:240])
            return None
        try:
            return resp.json()
        except (json.JSONDecodeError, ValueError):
            logger.debug("非 JSON 响应: %s -> %s", url, resp.text[:240])
            return None
