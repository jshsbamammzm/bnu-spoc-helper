# -*- coding: utf-8 -*-
"""北京师范大学 SPOC 独立认证模块（不依赖浏览器运行态）。

支持两种凭证获取与认证方式：
1. **用户凭证直连（推荐）**：直接读取 `.env` 或命令行传入的 `SESSION_ID` + `CSRF_TOKEN`，
   通过 `/edu_admin/get_user_basic_info/` 校验身份并同步 `user_id`、`anti_brushing` 等属性。
2. **WebSocket 微信扫码登录**：连接 `wss://spoc.bnu.edu.cn/wsapp/` 获取登录二维码，
   手机微信扫码确认后换取 `sessionid` 与 `csrftoken` 并自动持久化到 `.env`。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional

import requests

from .config import Config
from .logger import get_logger, ok, step, warn
from .session import DEFAULT_UA, SpocSession

logger = get_logger("login")


class LoginError(Exception):
    """认证失败异常。"""


@dataclass
class UserProfile:
    """已认证用户信息与学校全局开关。"""

    user_id: str
    name: str
    user_number: str
    school_name: str
    university_id: str
    anti_brushing: bool = False


class QrcodeLogin:
    """通过 WebSocket (`wss://<domain>/wsapp/`) 获取微信扫码凭证。"""

    def __init__(self, domain: str, timeout: int = 180) -> None:
        self.domain = domain
        self.timeout = timeout
        self.login_message: str = ""
        self._ws = None
        self._timer: Optional[threading.Timer] = None
        self._done = threading.Event()

    def _show_qrcode(self, qr_url: str) -> None:
        try:
            import qrcode
        except ImportError:
            print(f"\n请用微信访问或生成二维码扫描以下链接完成登录：\n{qr_url}\n")
            return

        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=10,
            border=4,
        )
        qr.add_data(qr_url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")

        qr_file = os.path.join(tempfile.gettempdir(), "bnu_spoc_qrcode.png")
        img.save(qr_file, format="PNG")

        print("\n" + "=" * 64)
        print("请使用绑定学堂云/雨课堂的【微信】扫描二维码完成登录")
        print(f"二维码图片：{qr_file}")
        print(f"扫码链接  ：{qr_url}")
        print("=" * 64 + "\n")

        try:
            if sys.platform == "darwin":
                subprocess.call(["open", qr_file])
            elif os.name == "nt":
                os.startfile(qr_file)  # type: ignore[attr-defined]
            else:
                subprocess.call(["xdg-open", qr_file])
        except Exception as exc:  # pragma: no cover
            warn(f"无法自动弹出图片查看器，请手动打开：{qr_file} ({exc})")

    def _request_qr(self) -> None:
        if self._ws is not None:
            try:
                self._ws.send(
                    json.dumps(
                        {
                            "op": "requestlogin",
                            "role": "web",
                            "version": 1.4,
                            "type": "qrcode",
                        }
                    )
                )
            except Exception as exc:
                logger.debug("发送二维码请求失败：%s", exc)

    def _on_open(self, _ws) -> None:
        self._request_qr()
        self._timer = threading.Timer(60, self._request_qr)
        self._timer.daemon = True
        self._timer.start()

    def _on_message(self, _ws, message: str) -> None:
        try:
            msg = json.loads(message)
        except (json.JSONDecodeError, ValueError):
            return
        if msg.get("ticket") and msg.get("qrcode"):
            self._show_qrcode(msg["qrcode"])
        if msg.get("op") == "loginsuccess":
            self.login_message = message
            self._done.set()
            self.close()

    def _on_error(self, _ws, error) -> None:
        logger.debug("WebSocket 错误：%s", error)

    def _on_close(self, _ws, _code, _msg) -> None:
        self._done.set()

    def close(self) -> None:
        if self._timer:
            self._timer.cancel()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass

    def run(self) -> Dict[str, object]:
        try:
            import websocket
        except ImportError as exc:
            raise LoginError(
                "扫码登录需要 websocket-client，请先安装：pip install websocket-client qrcode Pillow"
            ) from exc

        step(f"正在连接 wss://{self.domain}/wsapp/ 获取微信登录二维码…")
        self._ws = websocket.WebSocketApp(
            f"wss://{self.domain}/wsapp/",
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        worker = threading.Thread(target=self._ws.run_forever, daemon=True)
        worker.start()

        if not self._done.wait(timeout=self.timeout):
            self.close()
            raise LoginError("扫码等待超时（180 秒），请重新执行登录命令")
        if not self.login_message:
            raise LoginError("扫码连接提前关闭，未收到登录凭证")
        return json.loads(self.login_message)


class AuthManager:
    """SPOC 凭证校验与持久化管理。"""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.profile: Optional[UserProfile] = None

    def login(self, force_qrcode: bool = False, allow_qrcode_fallback: bool = False) -> SpocSession:
        """构建并校验已认证的 `SpocSession`。"""
        if not force_qrcode and self.config.has_credentials:
            mode_txt = "校园网直连 (免代理)" if self.config.bypass_proxy else "系统代理"
            step(f"正在校验 SPOC 登录凭证 [{mode_txt}]…")
            session = self._build_session()
            # 若未显式提供 csrftoken，先访问公开站点信息接口触发 Set-Cookie 下发 csrftoken
            if not session.csrf_token:
                self._prime_csrf_cookie(session)
            profile = self.verify_session(session)
            if profile is not None:
                self.profile = profile
                ok(
                    f"凭证认证成功：{profile.school_name} | {profile.name} "
                    f"(学号={profile.user_number}, user_id={profile.user_id}, "
                    f"防刷检测={'开启' if profile.anti_brushing else '关闭'})"
                )
                return session
            if not allow_qrcode_fallback:
                raise LoginError(
                    "当前 SESSION_ID / CSRF_TOKEN 已过期或无效。"
                    "请更新 .env 中的凭证，或运行 `.\\spoc login --qrcode` 扫码重新获取。"
                )
            warn("现有 Cookie 已失效，切换为微信扫码登录…")

        if force_qrcode or allow_qrcode_fallback:
            return self._qrcode_login()

        raise LoginError(
            "未检测到登录凭证！请在 `.env` 中填写 `SESSION_ID` 和 `CSRF_TOKEN`，"
            "或运行 `.\\spoc login --qrcode` 扫码登录。"
        )

    def _build_session(self) -> SpocSession:
        return SpocSession(
            domain=self.config.domain,
            cookies=self.config.build_cookies(),
            university_id=self.config.university_id,
            csrf_token=self.config.csrf_token,
            xtbz=self.config.xtbz,
            platform_id=self.config.platform_id,
            bypass_proxy=self.config.bypass_proxy,
            max_retries=self.config.max_retries,
            user_id=self.config.user_id,
        )

    def _prime_csrf_cookie(self, session: SpocSession) -> None:
        url = (
            f"{session.base_url}/edu_admin/get_custom_university_info/"
            f"?current=1&_={int(time.time() * 1000)}"
        )
        session.get(url, retry=False)
        session.sync_csrf_from_cookies()
        if session.csrf_token:
            self.config.csrf_token = session.csrf_token

    def verify_session(self, session: SpocSession) -> Optional[UserProfile]:
        """调用 SPOC 用户基本信息接口校验登录态。"""
        url = (
            f"{session.base_url}/edu_admin/get_user_basic_info/"
            f"?term=latest&uv_id={self.config.university_id}"
        )
        data = session.get_json(url)
        if not data or not data.get("success") or not data.get("login_status"):
            return None

        payload = data.get("data") or {}
        user_info = payload.get("user_info") or {}
        uid = str(user_info.get("user_id") or "")
        if not uid:
            return None

        school_id = str(payload.get("school_id") or self.config.university_id)
        self.config.user_id = uid
        self.config.university_id = school_id
        session.user_id = uid
        session.university_id = school_id
        session.headers["University-Id"] = school_id
        session.headers["uv-id"] = school_id

        return UserProfile(
            user_id=uid,
            name=str(user_info.get("name") or "未知用户"),
            user_number=str(payload.get("user_number") or ""),
            school_name=str(payload.get("school_name") or ""),
            university_id=school_id,
            anti_brushing=bool(payload.get("anti_brushing", False)),
        )

    def _qrcode_login(self) -> SpocSession:
        university_id = self.config.university_id or self._fetch_university_id()
        if not university_id:
            raise LoginError("无法自动获取 UNIVERSITY_ID，请在 .env 中配置 UNIVERSITY_ID=2600")

        ws_msg = QrcodeLogin(self.config.domain).run()
        auth_token = ws_msg.get("Auth")
        origin_uid = ws_msg.get("UserID")
        if not auth_token or not origin_uid:
            raise LoginError("扫码响应缺少 Auth / UserID 字段")

        verify_url = (
            f"{self.config.base_url}/edu_admin/account/login/"
            f"verify-origin-system-bind?term=latest&uv_id={university_id}"
        )
        headers = {
            "User-Agent": DEFAULT_UA,
            "Content-Type": "application/json",
            "Referer": f"{self.config.base_url}/pro/portal/home/",
            "Origin": self.config.base_url,
            "Cookie": (
                f"university_id={university_id};platform_id={self.config.platform_id};"
                f"xtbz={self.config.xtbz};platform_type=1;"
            ),
            "Platform-Id": self.config.platform_id,
            "University-Id": str(university_id),
            "uv-id": str(university_id),
            "Terminal-Type": "web",
            "X-Client": "web",
            "X-CSRFToken": "undefined",
            "xtbz": self.config.xtbz,
        }
        req_session = requests.Session()
        if self.config.bypass_proxy:
            req_session.trust_env = False
            req_session.proxies = {"http": "", "https": ""}
        try:
            resp = req_session.post(
                verify_url,
                json={"auth": auth_token, "origin_user_id": str(origin_uid)},
                headers=headers,
                timeout=15,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LoginError(f"扫码后换取 Cookie 失败：{exc}") from exc
        finally:
            req_session.close()

        session_id = req_session.cookies.get("sessionid", "")
        csrf_token = req_session.cookies.get("csrftoken", "")
        if not session_id:
            raise LoginError(
                "该账号可能尚未绑定微信，请使用北师大统一身份认证在网页登录后复制 SESSION_ID 与 CSRF_TOKEN 到 .env"
            )

        self.config.session_id = session_id
        self.config.csrf_token = csrf_token
        self.config.university_id = str(university_id)

        spoc_session = self._build_session()
        if not spoc_session.csrf_token:
            self._prime_csrf_cookie(spoc_session)
        profile = self.verify_session(spoc_session)
        if profile is None:
            raise LoginError("扫码换取 Cookie 后会话校验未通过")

        self.profile = profile
        self.save_credentials(
            session_id=self.config.session_id,
            csrf_token=self.config.csrf_token,
            university_id=self.config.university_id,
        )
        ok(f"扫码登录成功，凭证已自动保存至 .env（欢迎 {profile.name}）")
        return spoc_session

    def _fetch_university_id(self) -> str:
        url = (
            f"{self.config.base_url}/edu_admin/get_custom_university_info/"
            f"?current=1&_={int(time.time() * 1000)}"
        )
        sess = requests.Session()
        if self.config.bypass_proxy:
            sess.trust_env = False
            sess.proxies = {"http": "", "https": ""}
        try:
            resp = sess.get(url, timeout=10)
            uid = (resp.json().get("data") or {}).get("university_id")
            return str(uid) if uid else ""
        except Exception:
            return ""
        finally:
            sess.close()

    def save_credentials(
        self, session_id: str, csrf_token: str, university_id: str = ""
    ) -> None:
        """将登录凭证写入项目根目录 `.env`。"""
        env_path = self.config.project_root / ".env"
        example_path = self.config.project_root / ".env.example"
        if not env_path.exists() and example_path.exists():
            env_path.write_text(example_path.read_text(encoding="utf-8"), encoding="utf-8")

        lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
        updates = {
            "SESSION_ID": session_id,
            "CSRF_TOKEN": csrf_token,
        }
        if university_id:
            updates["UNIVERSITY_ID"] = university_id

        seen = set()
        out_lines = []
        for line in lines:
            stripped = line.strip()
            if "=" in stripped and not stripped.startswith("#"):
                k = stripped.split("=", 1)[0].strip()
                if k in updates:
                    out_lines.append(f"{k}={updates[k]}")
                    seen.add(k)
                    continue
            out_lines.append(line)

        for k, v in updates.items():
            if k not in seen:
                out_lines.append(f"{k}={v}")

        env_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
