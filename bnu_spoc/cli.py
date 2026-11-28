# -*- coding: utf-8 -*-
"""命令行交互入口（支持多课程顺序调度、视频学习、课后习题并发校验/防重提交、讨论区合群生成/发表）。"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import random
import re
import sys
from typing import List, Optional

from .ai import AIError, DeepSeekClient
from .config import Config
from .course import (
    LEAF_DISCUSSION,
    LEAF_EXAM,
    LEAF_HOMEWORK,
    LEAF_VIDEO,
    Course,
    CourseAPI,
)
from .discussion import (
    DiscussionManager,
    DiscussionSafetyError,
    resolve_discussion_draft_file,
)
from .homework import (
    HomeworkManager,
    HomeworkSafetyError,
    resolve_homework_draft_file,
)
from .logger import get_logger, ok, step, setup_logging, warn
from .login import AuthManager, LoginError
from .session import SpocSession
from .video import VideoWatcher

logger = get_logger("cli")


class CourseSelectionError(Exception):
    """未显式指定目标课程或指定课程匹配失败异常。"""


def _split_multi_tokens(raw_values: Optional[List[str]]) -> List[str]:
    if not raw_values:
        return []
    tokens: List[str] = []
    for item in raw_values:
        for part in re.split(r"[,，]+", item or ""):
            cleaned = part.strip()
            if cleaned:
                tokens.append(cleaned)
    return tokens


def _require_explicit_course_target(args: argparse.Namespace, command_label: str) -> None:
    """运行执行类命令（video / homework / discuss 生成或自动提交）时强制要求显式课程参数。"""
    has_c = bool(_split_multi_tokens(getattr(args, "course", None)))
    has_u = bool(_split_multi_tokens(getattr(args, "url", None)))
    has_all = bool(getattr(args, "all", False))
    if not (has_c or has_u or has_all):
        raise CourseSelectionError(
            f"请显式指定目标课程！运行 `{command_label}` 命令必须携带以下参数之一：\n"
            f"  • -c <课程名关键词或classroom_id>（支持一次指定多门，如 `-c \"课程A\" \"课程B\"`）\n"
            f"  • -u <课程学习页URL>\n"
            f"  • --all（按顺序处理当前账号下的全部在修课程）\n"
            f"提示：可先运行 `.\\spoc courses` 或 `.\\spoc status` 查看当前账号在修课程清单。"
        )


def _format_available_courses_hint(courses: List[Course]) -> str:
    if not courses:
        return "（当前账号下未查询到在修 SPOC 课程）"
    lines = ["当前账号可选在修课程："]
    for c in courses:
        lines.append(f"  • classroom_id={c.classroom_id} | 课程名=《{c.course_name}》 | 班级=《{c.classroom_name}》")
    return "\n".join(lines)


def _resolve_target_courses(
    course_api: CourseAPI,
    *,
    course_tokens: Optional[List[str]],
    url_tokens: Optional[List[str]],
    select_all: bool,
    allow_default_all_for_readonly: bool = False,
) -> List[Course]:
    """按用户指定顺序解析一门或多门目标课程（严格去重保序）。"""
    urls = _split_multi_tokens(url_tokens)
    keywords = _split_multi_tokens(course_tokens)

    selected: List[Course] = []
    seen_cids: set[int] = set()

    def _append(c: Course) -> None:
        if c.classroom_id not in seen_cids:
            seen_cids.add(c.classroom_id)
            selected.append(c)

    if urls:
        for u in urls:
            direct = course_api.get_course_from_url(u)
            if direct is None:
                raise CourseSelectionError(f"无法从指定 URL 解析或访问课程：{u}")
            _append(direct)

    if select_all or (allow_default_all_for_readonly and not urls and not keywords):
        for c in course_api.list_courses():
            _append(c)
        return selected

    if keywords:
        all_courses = course_api.list_courses()
        for kw in keywords:
            kw_low = kw.lower()
            matched = [
                c
                for c in all_courses
                if kw == str(c.classroom_id)
                or kw_low in c.course_name.lower()
                or kw_low in c.display_name.lower()
            ]
            if not matched:
                raise CourseSelectionError(
                    f"未找到匹配条件 \"{kw}\" 的课程！\n{_format_available_courses_hint(all_courses)}"
                )
            for m in matched:
                _append(m)

    return selected


def _cmd_login(args: argparse.Namespace, config: Config) -> int:
    auth = AuthManager(config)
    if args.session_id:
        config.session_id = args.session_id.strip()
        if args.csrf_token:
            config.csrf_token = args.csrf_token.strip()
        auth.save_credentials(
            session_id=config.session_id,
            csrf_token=config.csrf_token,
            university_id=config.university_id,
        )
        ok("已将传入的凭证写入 .env，开始在线校验…")

    auth.login(
        force_qrcode=bool(args.qrcode),
        allow_qrcode_fallback=bool(args.qrcode),
    )
    if config.csrf_token:
        auth.save_credentials(
            session_id=config.session_id,
            csrf_token=config.csrf_token,
            university_id=config.university_id,
        )
    return 0


def _cmd_courses(_args: argparse.Namespace, session: SpocSession, config: Config) -> int:
    api = CourseAPI(session, config.university_id)
    courses = api.list_courses()
    if not courses:
        warn("未查询到已选课程")
        return 1

    print("\n" + "=" * 90)
    print(f"{'序号':<4} {'课程名称':<22} {'班级名称':<32} {'classroom_id':<14} {'sign'}")
    print("-" * 90)
    for idx, c in enumerate(courses, 1):
        print(
            f"{idx:<4} {c.course_name[:20]:<22} {c.display_name[:30]:<32} {c.classroom_id:<14} {c.course_sign}"
        )
    print("=" * 90 + "\n")
    return 0


def _cmd_status(args: argparse.Namespace, session: SpocSession, config: Config) -> int:
    api = CourseAPI(session, config.university_id)
    courses = _resolve_target_courses(
        api,
        course_tokens=args.course,
        url_tokens=args.url,
        select_all=bool(args.all),
        allow_default_all_for_readonly=True,
    )
    if not courses:
        warn("未匹配到目标课程")
        return 1

    for course in courses:
        policy = api.get_platform_policy(course)
        schedule = api.get_schedule_map(course)
        all_leaves = api.list_leaves(course)
        videos = [lf for lf in all_leaves if lf.leaf_type == LEAF_VIDEO]
        homeworks = [lf for lf in all_leaves if lf.leaf_type == LEAF_HOMEWORK]
        discussions = [lf for lf in all_leaves if lf.leaf_type == LEAF_DISCUSSION and lf.is_score]
        exams = [lf for lf in all_leaves if lf.leaf_type == LEAF_EXAM]

        done_cnt = 0
        print("\n" + "=" * 88)
        print(
            f"课程：《{course.course_name}》 | 班级：《{course.display_name}》 "
            f"(classroom_id={course.classroom_id}, sku_id={course.sku_id})"
        )
        print(
            f"策略：防刷检测={policy.anti_brushing} | 禁多端并发={policy.video_multiple_play_disabled} "
            f"| 禁倍速={policy.hide_video_speed} | 首遍可拖拽={policy.has_drag}"
        )
        print("-" * 88)
        for idx, vf in enumerate(videos, 1):
            raw_prog = schedule.get(str(vf.leaf_id), 0)
            rate = float(raw_prog) if isinstance(raw_prog, (int, float)) else 0.0
            if rate >= 0.999:
                done_cnt += 1
                tag = "✔ 已完成"
            elif rate > 0:
                tag = f"▶ {rate * 100:5.1f}%"
            else:
                tag = "  0.0%"
            print(f"[{idx:02d}/{len(videos):02d}] {tag:<10} | id={vf.leaf_id:<9} | {vf.chapter_name} / {vf.name}")

        print("-" * 88)
        print(f"📺 视频汇总：已完成 {done_cnt} / {len(videos)}")

        if homeworks:
            print("-" * 88)
            print("📝 课后习题概览（leaf_type=6）：")
            for hw in homeworks:
                sc = schedule.get(str(hw.leaf_id)) or {}
                d_n = sc.get("done", 0) if isinstance(sc, dict) else 0
                t_n = sc.get("total", "?") if isinstance(sc, dict) else "?"
                htag = "✔ 已完成" if (isinstance(t_n, int) and t_n > 0 and d_n >= t_n) else f"  {d_n}/{t_n}题"
                print(f"   {htag:<10} | id={hw.leaf_id:<9} | {hw.chapter_name} / {hw.name}")

        if discussions:
            print("-" * 88)
            print("💬 计分讨论概览（leaf_type=4, is_score=True）：")
            for dc in discussions:
                raw_d = schedule.get(str(dc.leaf_id), 0)
                dtag = "✔ 已参与" if raw_d else "  未参与"
                print(f"   {dtag:<10} | id={dc.leaf_id:<9} | {dc.chapter_name} / {dc.name}")

        if exams:
            print("-" * 88)
            print("🔒 考试节点（脚本硬编码隔离保护，绝不触碰）：")
            for ex in exams:
                print(f"   [隔离保护] | id={ex.leaf_id:<9} | {ex.chapter_name} / {ex.name} (locked={ex.is_locked})")

        print("=" * 88 + "\n")
    return 0


def _cmd_video(args: argparse.Namespace, session: SpocSession, config: Config) -> int:
    api = CourseAPI(session, config.university_id)
    courses = _resolve_target_courses(
        api,
        course_tokens=args.course,
        url_tokens=args.url,
        select_all=bool(args.all),
    )
    if not courses:
        warn("未找到需要学习的课程")
        return 1

    if args.leaf_id is not None and len(courses) > 1:
        raise CourseSelectionError("指定单个节点 `--leaf-id` 时只能针对单门课程，请勿同时指定多门课程！")

    watcher = VideoWatcher(session, config, course_api=api)
    any_failed = False
    total_courses = len(courses)

    for idx, course in enumerate(courses, 1):
        if session.stop_event.is_set():
            break
        if total_courses > 1:
            step(f"=== [多课顺序执行 {idx}/{total_courses}] 视频学习：《{course.display_name}》(cid={course.classroom_id}) ===")
        stats = watcher.watch_course(
            course=course,
            speed=args.speed,
            interval=args.interval,
            skip_completed=None if not args.no_skip else False,
            max_workers=args.workers,
            limit=args.limit,
            leaf_id_filter=args.leaf_id,
            max_seconds=args.max_seconds,
        )
        if stats["failed"] > 0:
            any_failed = True
        if total_courses > 1 and idx < total_courses and stats.get("success", 0) > 0 and not session.stop_event.is_set():
            pause_s = random.uniform(5.0, 10.0)
            logger.info("课间平稳切换停顿 %.1f 秒…", pause_s)
            session.stop_event.wait(pause_s)

    return 1 if any_failed else 0


def _resolve_optional_expected_courses(
    args: argparse.Namespace, api: CourseAPI
) -> Optional[List[Course]]:
    has_explicit_filter = bool(
        _split_multi_tokens(args.course) or _split_multi_tokens(args.url) or args.all
    )
    if not has_explicit_filter:
        return None
    return _resolve_target_courses(
        api,
        course_tokens=args.course,
        url_tokens=args.url,
        select_all=bool(args.all),
    )


def _cmd_homework(args: argparse.Namespace, session: SpocSession, config: Config) -> int:
    is_submit_only = args.submit is not None
    api = CourseAPI(session, config.university_id)

    if is_submit_only:
        submit_draft_path = resolve_homework_draft_file(args.submit, config.draft_dir)
        expected = _resolve_optional_expected_courses(args, api)
        mgr = HomeworkManager(session, config, ai_client=None, course_api=api)
        stats = mgr.submit_draft(
            draft_json_path=submit_draft_path,
            expected_courses=expected,
            leaf_id_filter=args.leaf_id,
            limit_problems=args.limit_problems,
        )
        return 1 if stats["failed"] > 0 else 0

    courses = _resolve_target_courses(
        api,
        course_tokens=args.course,
        url_tokens=args.url,
        select_all=bool(args.all),
    )
    if not courses:
        warn("未匹配到目标课程")
        return 1

    if args.output and len(courses) > 1:
        raise CourseSelectionError("自定义输出路径 `-o/--output` 仅支持单门课程，多门课程将自动按课程名分文件保存！")
    if args.leaf_id is not None and len(courses) > 1:
        raise CourseSelectionError("指定单个章节 `--leaf-id` 时只能针对单门课程！")

    custom_out = Path(args.output).resolve() if args.output else None
    ai_client = DeepSeekClient(
        config,
        stop_event=session.stop_event,
        max_workers_hint=args.workers,
    )
    mgr = HomeworkManager(session, config, ai_client=ai_client, course_api=api)

    total_courses = len(courses)
    generated_files: List[Path] = []
    failed_courses: List[str] = []

    for idx, course in enumerate(courses, 1):
        if session.stop_event.is_set():
            break
        if total_courses > 1:
            step(f"=== [多课顺序执行 {idx}/{total_courses}] 课后习题：《{course.display_name}》(cid={course.classroom_id}) ===")
        try:
            generated_json = mgr.generate_draft(
                course,
                leaf_id_filter=args.leaf_id,
                limit_chapters=args.limit_chapters,
                limit_problems=args.limit_problems,
                workers=args.workers,
                custom_output_path=custom_out,
            )
            if generated_json is not None and generated_json.is_file():
                generated_files.append(generated_json)
                if args.auto:
                    stats = mgr.submit_draft(
                        draft_json_path=generated_json,
                        expected_courses=[course],
                        leaf_id_filter=args.leaf_id,
                        limit_problems=args.limit_problems,
                    )
                    if stats["failed"] > 0:
                        failed_courses.append(f"{course.display_name}（提交失败 {stats['failed']} 题）")
                else:
                    rel_hint = f"drafts\\{generated_json.name}"
                    logger.info(
                        "💡 课程《%s》草稿已生成（未提交）。复查无误后执行：\n"
                        "   .\\spoc homework --submit \"%s\"",
                        course.display_name,
                        rel_hint,
                    )
        except HomeworkSafetyError as exc:
            if total_courses == 1:
                raise
            logger.error("🛑 [课程中断 %d/%d] 《%s》：%s", idx, total_courses, course.display_name, exc)
            failed_courses.append(f"{course.display_name}（{exc}）")

    if total_courses > 1:
        logger.info(
            "📋 多课程习题任务汇总：共指定 %d 门课 | 生成草稿 %d 份 | 中断/异常 %d 门",
            total_courses,
            len(generated_files),
            len(failed_courses),
        )
    return 3 if failed_courses else 0


def _cmd_discuss(args: argparse.Namespace, session: SpocSession, config: Config) -> int:
    is_submit_only = args.submit is not None
    api = CourseAPI(session, config.university_id)

    if is_submit_only:
        submit_draft_path = resolve_discussion_draft_file(args.submit, config.draft_dir)
        expected = _resolve_optional_expected_courses(args, api)
        mgr = DiscussionManager(session, config, ai_client=None, course_api=api)
        stats = mgr.submit_draft(
            draft_json_path=submit_draft_path,
            expected_courses=expected,
            leaf_id_filter=args.leaf_id,
            limit=args.limit,
            include_unscored=bool(args.include_unscored),
            auto_rewrite_sensitive=False,
        )
        return 1 if stats["failed"] > 0 else 0

    courses = _resolve_target_courses(
        api,
        course_tokens=args.course,
        url_tokens=args.url,
        select_all=bool(args.all),
    )
    if not courses:
        warn("未匹配到目标课程")
        return 1

    if args.output and len(courses) > 1:
        raise CourseSelectionError("自定义输出路径 `-o/--output` 仅支持单门课程，多门课程将自动按课程名分文件保存！")
    if args.leaf_id is not None and len(courses) > 1:
        raise CourseSelectionError("指定单个讨论节点 `--leaf-id` 时只能针对单门课程！")

    custom_out = Path(args.output).resolve() if args.output else None
    ai_client = DeepSeekClient(
        config,
        stop_event=session.stop_event,
        max_workers_hint=args.workers,
    )
    mgr = DiscussionManager(session, config, ai_client=ai_client, course_api=api)

    total_courses = len(courses)
    generated_files: List[Path] = []
    failed_courses: List[str] = []

    for idx, course in enumerate(courses, 1):
        if session.stop_event.is_set():
            break
        if total_courses > 1:
            step(f"=== [多课顺序执行 {idx}/{total_courses}] 计分讨论：《{course.display_name}》(cid={course.classroom_id}) ===")
        try:
            generated_json = mgr.generate_draft(
                course,
                leaf_id_filter=args.leaf_id,
                limit=args.limit,
                include_unscored=bool(args.include_unscored),
                workers=args.workers,
                custom_output_path=custom_out,
            )
            if generated_json is not None and generated_json.is_file():
                generated_files.append(generated_json)
                if args.auto:
                    stats = mgr.submit_draft(
                        draft_json_path=generated_json,
                        expected_courses=[course],
                        leaf_id_filter=args.leaf_id,
                        limit=args.limit,
                        include_unscored=bool(args.include_unscored),
                        auto_rewrite_sensitive=True,
                    )
                    if stats["failed"] > 0:
                        failed_courses.append(f"{course.display_name}（提交失败 {stats['failed']} 帖）")
                else:
                    rel_hint = f"drafts\\{generated_json.name}"
                    logger.info(
                        "💡 课程《%s》讨论草稿已生成（未提交）。复查无误后执行：\n"
                        "   .\\spoc discuss --submit \"%s\"",
                        course.display_name,
                        rel_hint,
                    )
        except DiscussionSafetyError as exc:
            if total_courses == 1:
                raise
            logger.error("🛑 [课程中断 %d/%d] 《%s》：%s", idx, total_courses, course.display_name, exc)
            failed_courses.append(f"{course.display_name}（{exc}）")

    if total_courses > 1:
        logger.info(
            "📋 多课程讨论任务汇总：共指定 %d 门课 | 生成草稿 %d 份 | 中断/异常 %d 门",
            total_courses,
            len(generated_files),
            len(failed_courses),
        )
    return 3 if failed_courses else 0


def _add_course_target_args(p: argparse.ArgumentParser, required_hint: bool = True) -> None:
    prefix = "【目标指定·三选一必填】" if required_hint else "【可选筛选】"
    p.add_argument(
        "-c",
        "--course",
        nargs="+",
        default=None,
        metavar="COURSE",
        help=f"{prefix} 按课程名关键词或 classroom_id 指定一门或多门课程（支持空格或逗号分隔，按顺序执行）",
    )
    p.add_argument(
        "-u",
        "--url",
        nargs="+",
        default=None,
        metavar="URL",
        help=f"{prefix} 直接指定一门或多门课程学习页 URL（按顺序执行）",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help=f"{prefix} 显式声明按顺序处理当前账号下的全部在修 SPOC 课程",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spoc",
        description="北京师范大学 SPOC (spoc.bnu.edu.cn) 协议级学习辅助工具（视频 / 课后习题 / 讨论区）",
    )
    parser.add_argument("--debug", action="store_true", help="控制台同时打印 DEBUG 级日志（日志文件默认始终保留 DEBUG）")
    parser.add_argument("--quiet", action="store_true", help="控制台仅输出警告与错误信息")
    parser.add_argument("--log-file", type=str, default=None, help="自定义本次独立日志文件路径")

    sub = parser.add_subparsers(dest="command", required=True)

    # login
    p_login = sub.add_parser("login", help="验证 .env 登录凭证或通过微信扫码获取凭证")
    p_login.add_argument("--qrcode", action="store_true", help="使用微信扫码获取并保存凭证")
    p_login.add_argument("--session-id", type=str, default="", help="写入并验证指定的 sessionid")
    p_login.add_argument("--csrf-token", type=str, default="", help="写入并验证指定的 csrftoken")

    # courses
    sub.add_parser("courses", help="列出当前账号下的所有在修 SPOC 课程清单")

    # status
    p_status = sub.add_parser("status", help="查看在修课程的视频、课后习题与计分讨论进度概览（不传参默认展示全部课程）")
    _add_course_target_args(p_status, required_hint=False)

    # video
    p_video = sub.add_parser("video", help="运行协议级心跳模拟完成视频学习（须显式指定 -c / -u / --all）")
    _add_course_target_args(p_video, required_hint=True)
    p_video.add_argument("-s", "--speed", type=float, default=None, help="播放倍速 (0.5~2.0，默认读取 .env)")
    p_video.add_argument("-i", "--interval", type=int, default=None, help="心跳批量提交间隔秒数 (默认 15)")
    p_video.add_argument("-w", "--workers", type=int, default=None, help="并发线程数")
    p_video.add_argument("--leaf-id", type=int, default=None, help="仅处理指定 leaf_id 的单个视频")
    p_video.add_argument("--limit", type=int, default=None, help="每门课仅处理前 N 个视频")
    p_video.add_argument("--max-seconds", type=float, default=None, help="试运行：仅模拟指定真实秒数")
    p_video.add_argument("--no-skip", action="store_true", help="不跳过已完成视频")

    # homework
    p_hw = sub.add_parser(
        "homework",
        help="课后习题：本地双层字体破译 + 课程自适应并发校验（生成时须指定课程；手动提交凭草稿内部元数据认课）",
    )
    _add_course_target_args(p_hw, required_hint=True)
    hw_mode = p_hw.add_mutually_exclusive_group()
    hw_mode.add_argument(
        "--submit",
        nargs="?",
        const="",
        default=None,
        metavar="DRAFT_FILE",
        help="【独立提交步骤】必须指定草稿文件路径或文件名（依据草稿内部课程信息核验与实时查重，无需再传 -c）",
    )
    hw_mode.add_argument(
        "--auto",
        action="store_true",
        help="【全自动模式】按课生成独立时间戳草稿后，自动衔接提交当次生成的草稿",
    )
    p_hw.add_argument("-w", "--workers", type=int, default=None, help="AI 并发题目数（默认读取 AI_CONCURRENCY=10，峰值 20 路 API）")
    p_hw.add_argument("--leaf-id", type=int, default=None, help="仅处理指定章节作业 leaf_id")
    p_hw.add_argument("--limit-chapters", type=int, default=None, help="每门课仅处理前 N 章作业")
    p_hw.add_argument("--limit-problems", type=int, default=None, help="每门课最多推理或提交前 N 道题")
    p_hw.add_argument("-o", "--output", type=str, default=None, help="可选自定义单门课程输出草稿路径")

    # discuss
    p_disc = sub.add_parser(
        "discuss",
        help="讨论区：采样相邻同学发言特征并发生成合群回复（生成时须指定课程；手动提交凭草稿内部元数据认课）",
    )
    _add_course_target_args(p_disc, required_hint=True)
    disc_mode = p_disc.add_mutually_exclusive_group()
    disc_mode.add_argument(
        "--submit",
        nargs="?",
        const="",
        default=None,
        metavar="DRAFT_FILE",
        help="【独立提交步骤】必须指定讨论草稿文件路径或文件名（依据草稿内部课程信息核验与实时查重，无需再传 -c）",
    )
    disc_mode.add_argument(
        "--auto",
        action="store_true",
        help="【全自动模式】按课生成独立时间戳讨论草稿后，自动衔接发表当次生成的草稿",
    )
    p_disc.add_argument("-w", "--workers", type=int, default=None, help="AI 并发讨论帖数（默认读取 DISCUSS_CONCURRENCY=5）")
    p_disc.add_argument("--leaf-id", type=int, default=None, help="仅处理指定讨论节点 leaf_id")
    p_disc.add_argument("--limit", type=int, default=None, help="每门课仅处理前 N 条讨论")
    p_disc.add_argument("--include-unscored", action="store_true", help="同时包含不计分的答疑/公告讨论帖（默认仅处理计分讨论）")
    p_disc.add_argument("-o", "--output", type=str, default=None, help="可选自定义单门课程输出讨论草稿路径")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = Config.from_env()
    custom_log = Path(args.log_file).resolve() if args.log_file else None

    if args.debug:
        console_lvl = logging.DEBUG
    elif args.quiet:
        console_lvl = logging.WARNING
    else:
        console_lvl = logging.INFO

    log_file = setup_logging(
        level=console_lvl,
        log_dir=config.log_dir,
        custom_log_file=custom_log,
    )
    if log_file is not None:
        logger.info("📄 运行日志实时持久化至：%s (滚动汇总：%s)", log_file, config.log_dir / "bnu_spoc.log")
    logger.debug(
        "进程启动 PID=%d | Python=%s | 命令参数=%s",
        os.getpid(),
        sys.executable,
        argv if argv is not None else sys.argv[1:],
    )

    try:
        if args.command == "login":
            return _cmd_login(args, config)

        # 执行类命令在发起网络登录前先行完成本地参数合法性校验（零网络等待拦截）
        if args.command == "video":
            _require_explicit_course_target(args, "spoc video")
        elif args.command == "homework":
            if args.submit is not None:
                resolve_homework_draft_file(args.submit, config.draft_dir)
            else:
                _require_explicit_course_target(args, "spoc homework")
        elif args.command == "discuss":
            if args.submit is not None:
                resolve_discussion_draft_file(args.submit, config.draft_dir)
            else:
                _require_explicit_course_target(args, "spoc discuss")

        session = AuthManager(config).login()
        if args.command == "courses":
            return _cmd_courses(args, session, config)
        if args.command == "status":
            return _cmd_status(args, session, config)
        if args.command == "video":
            return _cmd_video(args, session, config)
        if args.command == "homework":
            return _cmd_homework(args, session, config)
        if args.command == "discuss":
            return _cmd_discuss(args, session, config)
    except LoginError as exc:
        logger.error("认证错误：%s", exc)
        return 2
    except (CourseSelectionError, HomeworkSafetyError, DiscussionSafetyError, AIError) as exc:
        logger.error("🛑 %s", exc)
        return 3
    except KeyboardInterrupt:
        warn("收到 Ctrl+C 中断请求，程序安全退出（已完成进度均已实时写入草稿/日志）")
        return 130
    except Exception as exc:
        logger.exception("发生未预期异常：%s", exc)
        return 1

    return 0
