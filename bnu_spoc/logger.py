# -*- coding: utf-8 -*-
"""分级彩色控制台 + 专用日志文件双路持久化重定向模块。

特性：
1. 控制台保持简洁易读的彩色分级日志（默认 INFO，支持 `--debug` / `--quiet`）；
2. 自动创建 `logs/` 目录并同时写入两份 UTF-8 日志文件：
   - 按次独立归档：`logs/bnu_spoc_YYYYMMDD_HHMMSS.log`
   - 滚动汇总主日志：`logs/bnu_spoc.log`（5MB × 5 自动轮转）
3. 日志文件始终以 `DEBUG` 级别全量记录 HTTP 请求耗时、字体破译置信度、AI 推理与服务端返回报文（脱敏 Cookie/Key）；
4. 通过 `_TeeStream` 接管 `sys.stdout` / `sys.stderr`，使 `print()` 表格与底层异常也同步落盘（自动剥离 ANSI 颜色码）。
"""

from __future__ import annotations

import datetime as _dt
import io
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
import sys
from typing import List, Optional, TextIO

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")

_CONSOLE_LEVEL = logging.INFO
_CONFIGURED = False
_ORIG_STDOUT: TextIO = sys.__stdout__ or sys.stdout
_ORIG_STDERR: TextIO = sys.__stderr__ or sys.stderr
_ACTIVE_LOG_FILE: Optional[Path] = None
_TEE_FILES: List[TextIO] = []


class _ColorFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: "\033[90m",
        logging.INFO: "\033[36m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[1;31m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        ts = self.formatTime(record, "%H:%M:%S")
        color = self.COLORS.get(record.levelno, "")
        reset = self.RESET if color else ""
        msg = record.getMessage()
        if record.exc_info:
            msg = f"{msg}\n{self.formatException(record.exc_info)}"
        return f"{ts} {color}[{record.levelname[0]}]{reset} {msg}"


class _FileDiagnosticFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        dt = _dt.datetime.fromtimestamp(record.created)
        ts = dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{int(record.msecs):03d}"
        clean_msg = _ANSI_ESCAPE_RE.sub("", record.getMessage())
        line = f"{ts} [{record.levelname:<7}] [{record.name}] {clean_msg}"
        if record.exc_info:
            exc_txt = _ANSI_ESCAPE_RE.sub("", self.formatException(record.exc_info))
            line = f"{line}\n{exc_txt}"
        return line


class _TeeStream(io.TextIOBase):
    def __init__(self, console_stream: TextIO, file_streams: List[TextIO]) -> None:
        super().__init__()
        self._console = console_stream
        self._files = file_streams

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return getattr(self._console, "encoding", "utf-8") or "utf-8"

    def isatty(self) -> bool:
        try:
            return self._console.isatty()
        except Exception:
            return False

    def write(self, s: str) -> int:
        if not s:
            return 0
        try:
            self._console.write(s)
            self._console.flush()
        except Exception:
            pass
        clean = _ANSI_ESCAPE_RE.sub("", s)
        for fp in self._files:
            try:
                fp.write(clean)
                fp.flush()
            except Exception:
                pass
        return len(s)

    def flush(self) -> None:
        try:
            self._console.flush()
        except Exception:
            pass
        for fp in self._files:
            try:
                fp.flush()
            except Exception:
                pass


def setup_logging(
    level: int = logging.INFO,
    log_dir: Optional[Path] = None,
    custom_log_file: Optional[Path] = None,
    redirect_stdio: bool = True,
) -> Optional[Path]:
    global _CONSOLE_LEVEL, _CONFIGURED, _ACTIVE_LOG_FILE

    _CONSOLE_LEVEL = level
    root = logging.getLogger("bnu_spoc")
    root.setLevel(logging.DEBUG)

    if _CONFIGURED:
        for h in root.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                h.setLevel(level)
        return _ACTIVE_LOG_FILE

    console_handler = logging.StreamHandler(_ORIG_STDOUT)
    console_handler.setLevel(level)
    console_handler.setFormatter(_ColorFormatter())
    root.addHandler(console_handler)

    resolved_dir = log_dir or (Path(__file__).resolve().parent.parent / "logs")
    try:
        resolved_dir.mkdir(parents=True, exist_ok=True)
        now_str = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_log_path = custom_log_file or (resolved_dir / f"bnu_spoc_{now_str}.log")
        run_log_path.parent.mkdir(parents=True, exist_ok=True)
        rolling_log_path = resolved_dir / "bnu_spoc.log"

        file_fmt = _FileDiagnosticFormatter()

        run_handler = logging.FileHandler(run_log_path, mode="a", encoding="utf-8")
        run_handler.setLevel(logging.DEBUG)
        run_handler.setFormatter(file_fmt)
        root.addHandler(run_handler)

        rolling_handler = RotatingFileHandler(
            rolling_log_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        rolling_handler.setLevel(logging.DEBUG)
        rolling_handler.setFormatter(file_fmt)
        root.addHandler(rolling_handler)

        _ACTIVE_LOG_FILE = run_log_path

        if redirect_stdio:
            _TEE_FILES.clear()
            if run_handler.stream:
                _TEE_FILES.append(run_handler.stream)
            if rolling_handler.stream:
                _TEE_FILES.append(rolling_handler.stream)
            sys.stdout = _TeeStream(_ORIG_STDOUT, _TEE_FILES)  # type: ignore[assignment]
            sys.stderr = _TeeStream(_ORIG_STDERR, _TEE_FILES)  # type: ignore[assignment]
    except OSError as exc:
        console_handler.handle(
            root.makeRecord(
                "bnu_spoc.logger",
                logging.WARNING,
                __file__,
                0,
                f"创建日志文件失败，仅输出至控制台：{exc}",
                args=(),
                exc_info=None,
            )
        )

    root.propagate = False
    _CONFIGURED = True
    return _ACTIVE_LOG_FILE


def get_active_log_file() -> Optional[Path]:
    return _ACTIVE_LOG_FILE


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"bnu_spoc.{name}")


def _ensure_configured() -> None:
    if not _CONFIGURED:
        setup_logging(_CONSOLE_LEVEL)


def step(msg: str) -> None:
    _ensure_configured()
    get_logger("ui").info("▶ %s", msg)


def ok(msg: str) -> None:
    _ensure_configured()
    get_logger("ui").info("✔ %s", msg)


def warn(msg: str) -> None:
    _ensure_configured()
    get_logger("ui").warning("⚠ %s", msg)
