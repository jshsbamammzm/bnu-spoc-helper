# -*- coding: utf-8 -*-
"""环境变量与运行参数管理。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]


def _load_env_file(env_path: Path) -> None:
    """加载 .env 文件（若未安装 python-dotenv 则使用内置解析器兜底）。"""
    if not env_path.is_file():
        return
    if load_dotenv is not None:
        load_dotenv(env_path, override=False)
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _resolve_dir(root: Path, env_key: str, default_rel: str) -> Path:
    raw = os.getenv(env_key, default_rel).strip() or default_rel
    p = Path(raw)
    return p if p.is_absolute() else (root / p)


@dataclass
class Config:
    """北京师范大学 SPOC 运行配置。"""

    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent
    )
    domain: str = "spoc.bnu.edu.cn"
    university_id: str = "2600"
    xtbz: str = "cloud"
    platform_id: str = "3"
    bypass_proxy: bool = True

    session_id: str = ""
    csrf_token: str = ""
    user_id: str = ""

    # 视频参数
    video_speed: float = 1.5
    heartbeat_interval: int = 15
    max_concurrent_videos: int = 1
    skip_completed: bool = True
    max_retries: int = 3

    # DeepSeek AI 参数（课程画像提炼 + 习题三轮并发校验 + 讨论合群生成）
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-reasoner"
    deepseek_profile_model: str = "deepseek-chat"
    deepseek_bypass_proxy: bool = True
    ai_concurrency: int = 10
    discuss_concurrency: int = 5

    # 习题与讨论单线程错峰防风控提交间隔（秒）
    homework_submit_delay_min: float = 3.5
    homework_submit_delay_max: float = 6.5
    discussion_submit_delay_min: float = 5.0
    discussion_submit_delay_max: float = 10.0

    # 目录配置
    log_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "logs"
    )
    draft_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "drafts"
    )
    data_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "data"
    )

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Config":
        root = Path(__file__).resolve().parent.parent
        _load_env_file(env_file or (root / ".env"))

        hw_min = max(1.5, _env_float("HOMEWORK_SUBMIT_DELAY_MIN", 3.5))
        hw_max = max(hw_min, _env_float("HOMEWORK_SUBMIT_DELAY_MAX", 6.5))
        disc_min = max(2.0, _env_float("DISCUSSION_SUBMIT_DELAY_MIN", 5.0))
        disc_max = max(disc_min, _env_float("DISCUSSION_SUBMIT_DELAY_MAX", 10.0))

        return cls(
            project_root=root,
            domain=os.getenv("SPOC_DOMAIN", "spoc.bnu.edu.cn").strip() or "spoc.bnu.edu.cn",
            university_id=os.getenv("UNIVERSITY_ID", "2600").strip() or "2600",
            xtbz=os.getenv("XTBZ", "cloud").strip() or "cloud",
            platform_id=os.getenv("PLATFORM_ID", "3").strip() or "3",
            bypass_proxy=_env_bool("BYPASS_PROXY", True),
            session_id=os.getenv("SESSION_ID", "").strip(),
            csrf_token=os.getenv("CSRF_TOKEN", "").strip(),
            user_id=os.getenv("USER_ID", "").strip(),
            video_speed=max(0.5, min(_env_float("VIDEO_SPEED", 1.5), 2.0)),
            heartbeat_interval=max(5, _env_int("HEARTBEAT_INTERVAL", 15)),
            max_concurrent_videos=max(1, min(_env_int("MAX_CONCURRENT_VIDEOS", 1), 4)),
            skip_completed=_env_bool("SKIP_COMPLETED", True),
            max_retries=max(1, _env_int("MAX_RETRIES", 3)),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
            deepseek_base_url=(
                os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
                or "https://api.deepseek.com"
            ).rstrip("/"),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-reasoner").strip() or "deepseek-reasoner",
            deepseek_profile_model=(
                os.getenv("DEEPSEEK_PROFILE_MODEL", "deepseek-chat").strip() or "deepseek-chat"
            ),
            deepseek_bypass_proxy=_env_bool("DEEPSEEK_BYPASS_PROXY", True),
            ai_concurrency=max(1, min(_env_int("AI_CONCURRENCY", 10), 25)),
            discuss_concurrency=max(1, min(_env_int("DISCUSS_CONCURRENCY", 5), 10)),
            homework_submit_delay_min=hw_min,
            homework_submit_delay_max=hw_max,
            discussion_submit_delay_min=disc_min,
            discussion_submit_delay_max=disc_max,
            log_dir=_resolve_dir(root, "LOG_DIR", "logs"),
            draft_dir=_resolve_dir(root, "DRAFT_DIR", "drafts"),
            data_dir=_resolve_dir(root, "DATA_DIR", "data"),
        )

    @property
    def base_url(self) -> str:
        return f"https://{self.domain}"

    @property
    def lob(self) -> str:
        """心跳包中的业务线标识（前端逻辑：xtbz 含 cloud 时映射为 cloud4）。"""
        if "cloud" in self.xtbz.lower() or self.xtbz.lower() == "yth":
            return "cloud4"
        return self.xtbz

    @property
    def has_credentials(self) -> bool:
        return bool(self.session_id)

    def build_cookies(self) -> Dict[str, str]:
        cookies: Dict[str, str] = {
            "sessionid": self.session_id,
            "university_id": self.university_id,
            "platform_id": self.platform_id,
            "xtbz": self.xtbz,
            "platform_type": "1",
        }
        if self.csrf_token:
            cookies["csrftoken"] = self.csrf_token
        return cookies
