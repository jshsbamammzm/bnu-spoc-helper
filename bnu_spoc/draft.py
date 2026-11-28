# -*- coding: utf-8 -*-
"""草稿文件命名、路径解析与内部课程元数据核验公共模块。"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple, Type

from .course import Course, CourseAPI


def sanitize_course_filename(raw_name: str) -> str:
    """将课程名清洗为安全可读的文件名片段（去除非法路径字符，不含课程 ID）。"""
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", (raw_name or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    return cleaned[:40] if cleaned else "未命名课程"


def list_recent_drafts(draft_dir: Path, prefix: str, count: int = 5) -> List[Path]:
    """按修改时间倒序列出最近生成的指定前缀草稿文件。"""
    if not draft_dir.is_dir():
        return []
    files = sorted(
        draft_dir.glob(f"{prefix}*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return files[:count]


def resolve_draft_file(
    raw_arg: str,
    draft_dir: Path,
    *,
    expected_prefix: str,
    cmd_name: str,
    label_cn: str = "",
    error_cls: Type[Exception] = ValueError,
) -> Path:
    """解析用户传入的草稿文件路径（支持完整路径、相对路径、纯文件名，传 .md 自动映射同名 .json）。"""
    cleaned = (raw_arg or "").strip().strip('"').strip("'")
    if not cleaned:
        recent = list_recent_drafts(draft_dir, expected_prefix)
        hint = ""
        if recent:
            hint = f"\n当前 drafts/ 目录下最近的{label_cn}草稿文件：\n" + "\n".join(
                f"  • {p}" for p in recent
            )
        raise error_cls(
            f"请指定要提交的文件！（例如：.\\spoc {cmd_name} --submit "
            f"\"drafts\\{expected_prefix}<课程名>_<时间戳>.json\"）{hint}"
        )

    cand = Path(cleaned)
    if not cand.is_file():
        in_draft = draft_dir / cand.name
        if in_draft.is_file():
            cand = in_draft

    if cand.suffix.lower() == ".md":
        cand = cand.with_suffix(".json")

    if not cand.is_file():
        recent = list_recent_drafts(draft_dir, expected_prefix)
        hint = ""
        if recent:
            hint = f"\n可参考最近生成的{label_cn}草稿文件：\n" + "\n".join(
                f"  • {p}" for p in recent
            )
        raise error_cls(f"找不到指定的{label_cn}草稿文件：{cand}{hint}")

    return cand.resolve()


def build_new_draft_paths(
    *,
    draft_dir: Path,
    prefix: str,
    course_title: str,
    custom_path: Optional[Path] = None,
    avoid_run_id: Optional[str] = None,
    stop_event: Optional[threading.Event] = None,
) -> Tuple[Path, Path, str]:
    """按 `<prefix><课程名>_<YYYYMMDD_HHMMSS>.json/.md` 规则生成不覆盖历史批次的新草稿路径。"""
    run_ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if avoid_run_id and run_ts == avoid_run_id:
        if stop_event is not None:
            stop_event.wait(1.05)
        run_ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    if custom_path:
        jp = custom_path.with_suffix(".json")
        mp = custom_path.with_suffix(".md")
        jp.parent.mkdir(parents=True, exist_ok=True)
        return jp.resolve(), mp.resolve(), run_ts

    draft_dir.mkdir(parents=True, exist_ok=True)
    safe_title = sanitize_course_filename(course_title)
    base_name = f"{prefix}{safe_title}_{run_ts}"
    jp = (draft_dir / f"{base_name}.json").resolve()
    seq = 2
    while jp.exists():
        jp = (draft_dir / f"{base_name}_{seq}.json").resolve()
        seq += 1
    mp = jp.with_suffix(".md")
    return jp, mp, run_ts


def load_and_verify_draft_course(
    *,
    json_path: Path,
    expected_draft_type: str,
    type_label_cn: str,
    course_api: CourseAPI,
    expected_courses: Optional[List[Course]] = None,
    error_cls: Type[Exception] = ValueError,
) -> Tuple[Dict[str, Any], Course]:
    """加载草稿 JSON 并完全依据内部 `course_info` 元数据向服务端核验课程归属。"""
    if not json_path.is_file():
        raise error_cls(f"找不到指定的{type_label_cn}草稿文件：{json_path}")

    try:
        draft_doc = json.loads(json_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise error_cls(f"草稿文件 {json_path.name} JSON 解析失败：{exc}") from exc

    dtype = draft_doc.get("draft_type")
    if dtype and dtype != expected_draft_type:
        raise error_cls(
            f"草稿类型错误：文件 {json_path.name} 的类型为 '{dtype}'，并非{type_label_cn}草稿！"
        )

    cinfo = dict(draft_doc.get("course_info") or {})
    doc_cid = int(cinfo.get("classroom_id") or 0)
    if not doc_cid:
        raise error_cls(
            f"{type_label_cn}草稿 {json_path.name} 内部缺少有效的 course_info.classroom_id 元数据！"
        )

    if expected_courses:
        allowed_cids = {c.classroom_id for c in expected_courses}
        if doc_cid not in allowed_cids:
            raise error_cls(
                f"课程校验不一致：{type_label_cn}草稿内部记录的课程为 classroom_id={doc_cid} "
                f"({cinfo.get('classroom_name') or cinfo.get('course_name')})，"
                f"与命令行显式指定的课程 {sorted(allowed_cids)} 不符！"
            )

    course = course_api.resolve_course_from_metadata(cinfo)
    if course is None:
        raise error_cls(
            f"无法在当前登录账号下核验{type_label_cn}草稿记录的课程（classroom_id={doc_cid}, "
            f"名称={cinfo.get('classroom_name') or cinfo.get('course_name')}），"
            "请确认是否登录了正确的 SPOC 账号！"
        )

    return draft_doc, course
