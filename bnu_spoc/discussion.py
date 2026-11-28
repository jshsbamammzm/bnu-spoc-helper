# -*- coding: utf-8 -*-
"""北师大 SPOC 讨论区双阶段模块：
- 阶段 1 (`generate_draft`)：
  1. 只读拉取计分讨论题与相邻同学最新评论样本；
  2. 调用 1 次 `deepseek-chat`（若同会话已缓存则直接复用）提炼课程画像并注入提示词；
  3. 首帖 1.5s 缓存预热后按默认 5 路并发生成贴合班级群像的纯文本回复，保存至 `drafts/discussion_<课程名>_<时间戳>.json/.md`；
- 阶段 2 (`submit_draft`)：
  1. 依据草稿文件内部的 `course_info` 元数据向服务端核验认课（不依赖解析文件名），提交前实时查重防重复刷帖；
  2. 手动 `--submit` 模式：严格保持原稿文字零改动；若遇 `500600` 敏感词拦截，直接返回报错并列出精确敏感词；
  3. 全自动 `--auto` 模式：若遇 `500600` 敏感词拦截，保持原初稿文件原封不动，按相同命名规则复制派生一份新时间戳草稿文件，
     在新文件上自动调用 `deepseek-chat` 替换敏感词并重试提交（单帖最多重试 3 次）。
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import copy
import datetime as _dt
import json
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .ai import AIError, CourseProfile, DeepSeekClient
from .config import Config
from .course import LEAF_DISCUSSION, Course, CourseAPI, Leaf
from .decrypt import html_to_plain_text
from .draft import (
    build_new_draft_paths,
    load_and_verify_draft_course,
    resolve_draft_file,
)
from .logger import get_logger, ok, step, warn
from .session import SpocSession

logger = get_logger("discussion")

MAX_SENSITIVE_RETRIES = 3


class DiscussionSafetyError(Exception):
    """讨论区草稿元数据校验、敏感词拦截或提交异常。"""


def extract_sensitive_words(res: Optional[Dict[str, Any]]) -> List[str]:
    """从学堂云 500600 敏感词拦截响应中提取平台命中的精确敏感子串列表。"""
    if not isinstance(res, dict):
        return []
    inner = ((res.get("data") or {}).get("data")) if isinstance(res.get("data"), dict) else None
    words: List[str] = []
    if isinstance(inner, dict):
        raw_words = inner.get("words")
        if isinstance(raw_words, list):
            for w in raw_words:
                s = str(w or "").strip()
                if s and s not in words:
                    words.append(s)
        msg_txt = str(inner.get("msg") or "")
        for m in re.findall(r"「([^」]+)」", msg_txt):
            for part in re.split(r"[,，、]+", m):
                p = part.strip()
                if p and p not in words:
                    words.append(p)
    return words


def resolve_discussion_draft_file(raw_arg: str, draft_dir: Path) -> Path:
    """解析用户传入的讨论草稿文件路径。"""
    return resolve_draft_file(
        raw_arg,
        draft_dir,
        expected_prefix="discussion_",
        cmd_name="discuss",
        label_cn="讨论",
        error_cls=DiscussionSafetyError,
    )


class DiscussionManager:
    """讨论区合群草稿并发生成与防重/自动敏感词修订提交管理器。"""

    def __init__(
        self,
        session: SpocSession,
        config: Config,
        ai_client: Optional[DeepSeekClient] = None,
        course_api: Optional[CourseAPI] = None,
    ) -> None:
        self.session = session
        self.config = config
        self.ai = ai_client
        self.course_api = course_api or CourseAPI(session, config.university_id)
        self._save_lock = threading.Lock()

    def create_new_draft_paths(
        self,
        course_title_for_file: str,
        custom_path: Optional[Path] = None,
        avoid_run_id: Optional[str] = None,
    ) -> Tuple[Path, Path, str]:
        return build_new_draft_paths(
            draft_dir=self.config.draft_dir,
            prefix="discussion_",
            course_title=course_title_for_file,
            custom_path=custom_path,
            avoid_run_id=avoid_run_id,
            stop_event=self.session.stop_event,
        )

    # ==================================================================
    #  阶段 1：采样相邻上下文 + 课程画像提炼 + 并发生成独立草稿（零写入网站）
    # ==================================================================
    def generate_draft(
        self,
        course: Course,
        *,
        leaf_id_filter: Optional[int] = None,
        limit: Optional[int] = None,
        include_unscored: bool = False,
        workers: Optional[int] = None,
        custom_output_path: Optional[Path] = None,
    ) -> Optional[Path]:
        if not self.ai or not self.ai.available:
            raise AIError("生成讨论草稿需要配置 DEEPSEEK_API_KEY（请检查 .env）")

        eff_workers = max(1, min(int(workers or self.config.discuss_concurrency), 10))

        all_leaves = self.course_api.list_leaves(course)
        disc_leaves = [lf for lf in all_leaves if lf.leaf_type == LEAF_DISCUSSION]
        if leaf_id_filter is not None:
            disc_leaves = [lf for lf in disc_leaves if lf.leaf_id == leaf_id_filter]
        elif not include_unscored:
            disc_leaves = [lf for lf in disc_leaves if lf.is_score]

        if limit is not None and limit > 0:
            disc_leaves = disc_leaves[:limit]

        if not disc_leaves:
            warn(f"课程《{course.display_name}》未找到需要处理的讨论节点")
            return None

        scope_desc = (
            f"指定讨论 leaf_id={leaf_id_filter}"
            if leaf_id_filter
            else f"共扫描 {len(disc_leaves)} 个讨论节点 (include_unscored={include_unscored})"
        )
        step(
            f"[阶段1：生成讨论草稿] 课程《{course.display_name}》 | 范围：{scope_desc} | 并发={eff_workers}"
        )

        todo_tasks: List[Dict[str, Any]] = []
        skipped_done = 0

        for order_idx, leaf in enumerate(disc_leaves, 1):
            if self.session.stop_event.is_set():
                break
            topic_meta = self._fetch_topic_and_peers(course, leaf)
            if not topic_meta:
                continue
            if topic_meta["already_done"]:
                skipped_done += 1
                logger.info(
                    "   ⏭ 服务端已参与，跳过生成：%s / %s (leaf_id=%d)",
                    leaf.chapter_name, leaf.name, leaf.leaf_id,
                )
                continue
            todo_tasks.append({
                "order_idx": order_idx,
                "leaf": leaf,
                "meta": topic_meta,
            })

        if self.session.stop_event.is_set():
            return None

        if not todo_tasks:
            ok(
                f"课程《{course.display_name}》所选范围内所有讨论均已在服务端参与完成"
                f"（共跳过 {skipped_done} 帖），跳过生成。"
            )
            return None

        chapter_titles = [lf.chapter_name for lf in all_leaves if lf.chapter_name]
        profile: CourseProfile = self.ai.extract_course_profile(
            course_name=course.course_name,
            classroom_name=course.classroom_name,
            chapter_names=chapter_titles,
            classroom_id=course.classroom_id,
        )

        json_path, md_path, run_ts = self.create_new_draft_paths(
            profile.canonical_name or course.course_name, custom_output_path
        )
        logger.info("   📝 本次独立草稿文件：%s", md_path)

        draft_doc: Dict[str, Any] = {
            "draft_type": "discussion",
            "run_timestamp": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_id": run_ts,
            "course_info": course.to_metadata_dict(),
            "course_profile": profile.to_dict(),
            "scope": scope_desc,
            "skipped_already_participated_on_server": skipped_done,
            "token_usage": {},
            "updated_at": "",
            "discussions": [],
        }
        results_by_lid: Dict[int, Dict[str, Any]] = {}

        self.ai.reset_usage_stats()
        total_todo = len(todo_tasks)
        t0 = time.monotonic()

        def _gen_one(task: Dict[str, Any]) -> Dict[str, Any]:
            lf: Leaf = task["leaf"]
            meta = task["meta"]
            gen = self.ai.generate_herd_discussion(  # type: ignore[union-attr]
                profile=profile,
                chapter_name=lf.chapter_name,
                topic_text=meta["question_plain"],
                peer_samples=meta["peer_samples"],
            )
            return {
                "order_idx": task["order_idx"],
                "leaf_id": lf.leaf_id,
                "leaf_name": lf.name,
                "chapter_name": lf.chapter_name,
                "is_score": lf.is_score,
                "topic_id": meta["topic_id"],
                "to_user": meta["to_user"],
                "question_plain": meta["question_plain"],
                "peer_count_total": meta["peer_count_total"],
                "peer_median_len": gen["peer_median_len"],
                "target_len_range": gen["target_range"],
                "peer_samples": meta["peer_samples"][:3],
                "reply_text": gen["reply_text"],
                "char_count": gen["char_count"],
                "latency_sec": gen["latency_sec"],
                "submitted": False,
                "submitted_at": None,
            }

        done_cnt = 0
        pending_futs: set[Future[Dict[str, Any]]] = set()
        pool = ThreadPoolExecutor(max_workers=eff_workers)
        try:
            for i, task in enumerate(todo_tasks):
                if self.session.stop_event.is_set():
                    break
                fut = pool.submit(_gen_one, task)
                pending_futs.add(fut)
                if total_todo > 1 and eff_workers > 1:
                    if i == 0:
                        self.session.stop_event.wait(1.5)
                    elif i < total_todo - 1:
                        self.session.stop_event.wait(0.2)

            while pending_futs and not self.session.stop_event.is_set():
                done_set, pending_futs = wait(pending_futs, timeout=0.5, return_when=FIRST_COMPLETED)
                for f in done_set:
                    entry = f.result()
                    done_cnt += 1
                    with self._save_lock:
                        results_by_lid[int(entry["leaf_id"])] = entry
                        draft_doc["token_usage"] = self.ai.get_usage_stats()
                        self._save_draft_files(draft_doc, results_by_lid, json_path, md_path)
                    logger.info(
                        "   ✍ [%d/%d] %s / %s -> %d 字（相邻中位=%d字，区间=%s字）",
                        done_cnt, total_todo, entry["chapter_name"], entry["leaf_name"],
                        entry["char_count"], entry["peer_median_len"], entry["target_len_range"],
                    )
        except BaseException:
            self.session.stop_event.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            if self.session.stop_event.is_set():
                pool.shutdown(wait=False, cancel_futures=True)
            else:
                pool.shutdown(wait=True)

        draft_doc["token_usage"] = self.ai.get_usage_stats()
        self._save_draft_files(draft_doc, results_by_lid, json_path, md_path)

        if self.session.stop_event.is_set():
            warn(
                f"讨论草稿生成因中断信号提前结束：已将当前完成的 {len(results_by_lid)}/{total_todo} 帖写入草稿 {json_path.name}（未触发自动提交）"
            )
            return None

        elapsed = time.monotonic() - t0
        ok(
            f"课程《{course.display_name}》讨论草稿生成完成（耗时 {elapsed:.1f}s | 共 {len(results_by_lid)} 帖）：\n"
            f"   • 可读预览文件：{md_path}\n"
            f"   • 提交数据文件：{json_path}\n"
            f"   • 📊 {self.ai.format_usage_summary()}"
        )
        return json_path

    # ==================================================================
    #  阶段 2：依据内部元数据认课 + 实时查重 + 手动零篡改报错 / 自动派生副本改词重试
    # ==================================================================
    def submit_draft(
        self,
        *,
        draft_json_path: Path,
        expected_courses: Optional[List[Course]] = None,
        leaf_id_filter: Optional[int] = None,
        limit: Optional[int] = None,
        include_unscored: bool = False,
        auto_rewrite_sensitive: bool = False,
    ) -> Dict[str, Any]:
        orig_json_path = draft_json_path.resolve()
        orig_md_path = orig_json_path.with_suffix(".md")

        draft_doc, course = load_and_verify_draft_course(
            json_path=orig_json_path,
            expected_draft_type="discussion",
            type_label_cn="讨论区",
            course_api=self.course_api,
            expected_courses=expected_courses,
            error_cls=DiscussionSafetyError,
        )

        # 保留原始草稿快照，以便在 --auto 命中 500600 时不改动原文件，复制出全新时间戳副本再修改
        pristine_snapshot = copy.deepcopy(draft_doc)
        active_json_path = orig_json_path
        active_md_path = orig_md_path
        forked_rewrite_copy = False

        cprof = draft_doc.get("course_profile") or {}
        file_course_title = (
            str(cprof.get("canonical_name") or "").strip()
            or course.course_name
            or course.display_name
        )

        def _ensure_forked_copy_for_rewrite() -> None:
            nonlocal active_json_path, active_md_path, forked_rewrite_copy
            if forked_rewrite_copy:
                return
            # 确保原初稿文件保持原封未改状态
            orig_by_lid = {
                int(x["leaf_id"]): x for x in (pristine_snapshot.get("discussions") or [])
            }
            self._save_draft_files(pristine_snapshot, orig_by_lid, orig_json_path, orig_md_path)

            new_jp, new_mp, new_ts = self.create_new_draft_paths(
                file_course_title,
                custom_path=None,
                avoid_run_id=str(draft_doc.get("run_id") or ""),
            )
            draft_doc["derived_from_draft"] = orig_json_path.name
            draft_doc["run_id"] = new_ts
            draft_doc["run_timestamp"] = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            active_json_path = new_jp
            active_md_path = new_mp
            forked_rewrite_copy = True
            logger.info(
                "   📄 [自动改词副本派生] 原草稿 `%s` 保持不变，已按命名规则复制生成修订草稿：`%s`",
                orig_json_path.name,
                active_json_path.name,
            )

        items: List[Dict[str, Any]] = draft_doc.get("discussions") or []
        by_lid: Dict[int, Dict[str, Any]] = {int(x["leaf_id"]): x for x in items}

        candidates: List[Dict[str, Any]] = []
        skipped = 0
        for item in items:
            lid = int(item.get("leaf_id") or 0)
            if leaf_id_filter is not None and lid != leaf_id_filter:
                continue
            if leaf_id_filter is None and not include_unscored and not item.get("is_score", True):
                skipped += 1
                continue
            if item.get("submitted"):
                skipped += 1
                continue
            if not str(item.get("reply_text") or "").strip():
                warn(f"讨论 leaf_id={lid} 回复正文为空，跳过")
                continue
            candidates.append(item)

        if limit is not None and limit > 0:
            candidates = candidates[:limit]

        stats: Dict[str, Any] = {
            "total": len(candidates),
            "success": 0,
            "skipped": skipped,
            "failed": 0,
            "active_draft_path": str(active_json_path),
        }
        if not candidates:
            ok(f"讨论草稿 {orig_json_path.name}（课程《{course.display_name}》）中没有待提交的未交条目（已跳过 {skipped} 帖）")
            return stats

        mode_label = "全自动模式（500600 自动派生副本微调重试≤3次）" if auto_rewrite_sensitive else "手动提交模式（原稿零改动）"
        step(
            f"[阶段2：提交讨论草稿 | {mode_label}] 课程：《{course.display_name}》(cid={course.classroom_id}) "
            f"| 文件：{orig_json_path.name} | 待核验发表 {len(candidates)} 条回复…"
        )

        post_url = (
            f"{self.session.base_url}/v/discussion/v2/comment/"
            f"?term=latest&uv_id={self.config.university_id}"
        )

        for idx, item in enumerate(candidates, 1):
            if self.session.stop_event.is_set():
                break

            lid = int(item["leaf_id"])
            headers = {
                "classroom-id": str(course.classroom_id),
                "Referer": (
                    f"{self.session.base_url}/pro/lms/"
                    f"{course.course_sign or '_'}/{course.classroom_id}/forum/{lid}"
                ),
            }

            if self._is_already_participated_live(course, lid):
                item["submitted"] = True
                item["submitted_at"] = "服务端此前已参与"
                self._save_draft_files(draft_doc, by_lid, active_json_path, active_md_path)
                stats["skipped"] += 1
                logger.info(
                    "   ⏭ [%d/%d] 服务端实时查重：%s / %s (leaf_id=%d) 此前已参与过，自动跳过防重！",
                    idx, len(candidates), item.get("chapter_name"), item.get("leaf_name"), lid,
                )
                continue

            reply_txt = str(item["reply_text"]).strip()

            def _do_post(text_to_send: str) -> Optional[Dict[str, Any]]:
                payload = {
                    "to_user": item["to_user"],
                    "topic_id": item["topic_id"],
                    "content": {
                        "text": text_to_send,
                        "upload_images": [],
                        "accessory_list": [],
                    },
                    "anchor": 0,
                }
                return self.session.post_json(post_url, payload=payload, headers=headers)

            res = _do_post(reply_txt)

            # ── 处理 500600 平台敏感词拦截 ──
            if (not res or not res.get("success")) and (res or {}).get("error_code") == 500600:
                hit_words = extract_sensitive_words(res)

                # 模式 A：手动 --submit 模式 —— 绝不改动草稿文件，直接报错并列出敏感词
                if not auto_rewrite_sensitive:
                    stats["failed"] += 1
                    words_display = f"{hit_words}" if hit_words else "（服务端未返回具体词表）"
                    raise DiscussionSafetyError(
                        f"讨论提交触发平台敏感词拦截 (500600)：《{item.get('chapter_name')} / {item.get('leaf_name')}》(leaf_id={lid})\n"
                        f"   • 平台检测命中敏感词：{words_display}\n"
                        f"   • 手动提交模式保持原文件 `{orig_json_path.name}` 不做任何改动；请替换上述敏感词后重新提交。"
                    )

                # 模式 B：--auto 全自动模式 —— 原文件不改动，复制新时间戳文件并调用 deepseek-chat 重试（最多 3 次）
                if not hit_words or not self.ai or not self.ai.available:
                    stats["failed"] += 1
                    raise DiscussionSafetyError(
                        f"讨论 leaf_id={lid} 触发敏感词拦截 (500600)，但缺少具体敏感词列表或 AI 客户端无法自动改写：{res}"
                    )

                _ensure_forked_copy_for_rewrite()
                stats["active_draft_path"] = str(active_json_path)

                banned_acc: List[str] = list(hit_words)
                rewrite_logs: List[str] = list(item.get("sensitive_rewrites") or [])
                post_succeeded = False

                for retry_no in range(1, MAX_SENSITIVE_RETRIES + 1):
                    if self.session.stop_event.is_set():
                        break
                    warn(
                        f"[{idx}/{len(candidates)}] 讨论命中敏感词 {hit_words}，正在新副本中执行第 {retry_no}/{MAX_SENSITIVE_RETRIES} 次 "
                        f"deepseek-chat 自动微调替换（累计规避词={banned_acc}）…"
                    )
                    new_txt = self.ai.rewrite_discussion_sensitive_words(
                        original_text=reply_txt,
                        banned_words=banned_acc,
                        course_name=file_course_title,
                    )
                    residual = [w for w in banned_acc if w in new_txt]
                    if residual:
                        stats["failed"] += 1
                        self._save_draft_files(draft_doc, by_lid, active_json_path, active_md_path)
                        raise DiscussionSafetyError(
                            f"第 {retry_no} 次改写后文本仍残留已知敏感词 {residual}，已安全停止（修订草稿：{active_json_path.name}）"
                        )

                    reply_txt = new_txt
                    item["reply_text"] = reply_txt
                    item["char_count"] = len(reply_txt)
                    rewrite_logs.append(f"第{retry_no}次重试：规避 {hit_words} -> 改后 {len(reply_txt)} 字")
                    item["sensitive_rewrites"] = rewrite_logs
                    self._save_draft_files(draft_doc, by_lid, active_json_path, active_md_path)

                    # 模拟真人在前端看到敏感词红字提示后微调字句的自然停顿
                    self.session.stop_event.wait(random.uniform(3.5, 6.0))
                    res = _do_post(reply_txt)
                    if res and res.get("success"):
                        post_succeeded = True
                        break

                    if (res or {}).get("error_code") == 500600:
                        hit_words = extract_sensitive_words(res)
                        if not hit_words:
                            break
                        for w in hit_words:
                            if w not in banned_acc:
                                banned_acc.append(w)
                    else:
                        break

                if not post_succeeded:
                    stats["failed"] += 1
                    self._save_draft_files(draft_doc, by_lid, active_json_path, active_md_path)
                    raise DiscussionSafetyError(
                        f"讨论 leaf_id={lid} 经 {MAX_SENSITIVE_RETRIES} 次自动敏感词替换仍未通过审核"
                        f"（累计探明敏感词：{banned_acc}，修订副本已留存：{active_json_path.name}）：{res}"
                    )

            elif not res or not res.get("success"):
                stats["failed"] += 1
                if auto_rewrite_sensitive:
                    self._save_draft_files(draft_doc, by_lid, active_json_path, active_md_path)
                raise DiscussionSafetyError(
                    f"安全熔断：提交讨论 leaf_id={lid} ({item.get('chapter_name')}) 失败：{res}"
                )

            item["submitted"] = True
            item["submitted_at"] = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            stats["success"] += 1
            self._save_draft_files(draft_doc, by_lid, active_json_path, active_md_path)

            rewrite_tag = (
                f" [经敏感词自动微调，保存于 {active_json_path.name}]"
                if item.get("sensitive_rewrites")
                else ""
            )
            ok(
                f"[{idx}/{len(candidates)}] 讨论发帖成功：{item.get('chapter_name')} / {item.get('leaf_name')} "
                f"(leaf_id={lid}, {len(reply_txt)}字){rewrite_tag}"
            )

            if idx < len(candidates) and not self.session.stop_event.is_set():
                delay = random.uniform(
                    self.config.discussion_submit_delay_min,
                    self.config.discussion_submit_delay_max,
                )
                self.session.stop_event.wait(delay)

        logger.info(
            "讨论提交汇总（%s）：本次新发成功 %d | 防重跳过已交 %d | 失败 %d",
            active_json_path.name, stats["success"], stats["skipped"], stats["failed"],
        )
        return stats

    def _is_already_participated_live(self, course: Course, leaf_id: int) -> bool:
        info = self.course_api.get_leaf_info(course, leaf_id) or {}
        if info.get("finish"):
            return True
        sku_id = int(info.get("sku_id") or course.sku_id or 0)
        unit_url = (
            f"{self.session.base_url}/v/discussion/v2/unit/discussion/"
            f"?_date={int(time.time() * 1000)}&classroom_id={course.classroom_id}"
            f"&sku_id={sku_id}&leaf_id={leaf_id}&channel=xt"
            f"&term=latest&uv_id={self.config.university_id}"
        )
        headers = {"classroom-id": str(course.classroom_id)}
        unit_res = self.session.get_json(unit_url, headers=headers)
        if unit_res and unit_res.get("success"):
            udata = unit_res.get("data") or {}
            if int(udata.get("user_comment_num") or 0) > 0:
                return True
        return False

    # ==================================================================
    #  内部只读拉取话题与相邻同学发言样本
    # ==================================================================
    def _fetch_topic_and_peers(self, course: Course, leaf: Leaf) -> Optional[Dict[str, Any]]:
        info = self.course_api.get_leaf_info(course, leaf.leaf_id) or {}
        sku_id = int(info.get("sku_id") or leaf.sku_id or course.sku_id or 0)
        cinfo = info.get("content_info") or {}
        raw_ctx = str(cinfo.get("context") or "")

        unit_url = (
            f"{self.session.base_url}/v/discussion/v2/unit/discussion/"
            f"?_date={int(time.time() * 1000)}&classroom_id={course.classroom_id}"
            f"&sku_id={sku_id}&leaf_id={leaf.leaf_id}&channel=xt"
            f"&term=latest&uv_id={self.config.university_id}"
        )
        headers = {
            "classroom-id": str(course.classroom_id),
            "Referer": (
                f"{self.session.base_url}/pro/lms/"
                f"{course.course_sign or '_'}/{course.classroom_id}/forum/{leaf.leaf_id}"
            ),
        }
        unit_res = self.session.get_json(unit_url, headers=headers)
        if not unit_res or not unit_res.get("success"):
            warn(f"拉取讨论单元详情失败：{leaf.chapter_name} / {leaf.name} -> {unit_res}")
            return None

        udata = unit_res.get("data") or {}
        topic_id = udata.get("id")
        to_user = udata.get("user_id")
        if not topic_id:
            warn(f"讨论节点缺少 topic_id：{leaf.name}")
            return None

        topic_html = str(((udata.get("content") or {}).get("text")) or raw_ctx)
        question_plain = html_to_plain_text(topic_html) or leaf.name
        user_comment_num = int(udata.get("user_comment_num") or 0)
        already_done = bool(info.get("finish")) or user_comment_num > 0

        peer_samples: List[str] = []
        if not already_done:
            list_url = (
                f"{self.session.base_url}/v/discussion/v2/comment/list/{topic_id}/"
                f"?offset=0&limit=8&term=latest&uv_id={self.config.university_id}"
            )
            list_res = self.session.get_json(list_url, headers=headers)
            if list_res and list_res.get("success"):
                ldata = list_res.get("data") or {}
                results = (
                    (ldata.get("new_comment_list") or {}).get("results")
                    or ldata.get("results")
                    or []
                )
                for c_item in results:
                    c_txt = html_to_plain_text(str(((c_item.get("content") or {}).get("text")) or ""))
                    if 20 <= len(c_txt) <= 500:
                        peer_samples.append(c_txt)

        return {
            "topic_id": topic_id,
            "to_user": to_user,
            "question_plain": question_plain,
            "already_done": already_done,
            "peer_count_total": int(udata.get("commented") or len(peer_samples)),
            "peer_samples": peer_samples,
        }

    @staticmethod
    def _save_draft_files(
        draft_doc: Dict[str, Any],
        by_lid: Dict[int, Dict[str, Any]],
        json_path: Path,
        md_path: Path,
    ) -> None:
        ordered = sorted(
            by_lid.values(),
            key=lambda x: (int(x.get("order_idx") or 999), int(x.get("leaf_id") or 0)),
        )
        draft_doc["updated_at"] = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        draft_doc["discussions"] = ordered
        json_path.write_text(
            json.dumps(draft_doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        cinfo = draft_doc.get("course_info") or {}
        cprof = draft_doc.get("course_profile") or {}
        disp_title = cinfo.get("classroom_name") or cinfo.get("course_name") or ""

        done_cnt = sum(1 for x in ordered if x.get("submitted"))
        usage = draft_doc.get("token_usage") or {}
        usage_line = ""
        if usage:
            usage_line = (
                f" ｜ **Token 缓存命中率**：`{usage.get('cache_hit_rate_pct', 0)}%` "
                f"(`{usage.get('cache_hit_tokens', 0)}/{usage.get('prompt_tokens', 0)}`)"
            )

        lines: List[str] = [
            f"# 课程讨论区独立批次草稿：《{disp_title}》",
            "",
            (
                f"- **课程元数据**：课程名=`{cinfo.get('course_name', '')}` ｜ 班级名=`{cinfo.get('classroom_name', '')}` "
                f"｜ `classroom_id={cinfo.get('classroom_id', '')}` ｜ `course_id={cinfo.get('course_id', '')}` "
                f"｜ `sku_id={cinfo.get('sku_id', '')}` ｜ `sign={cinfo.get('course_sign', '')}`"
            ),
        ]
        if cprof.get("canonical_name"):
            lines.append(
                f"- **AI 提炼课程画像**：标准课名=`《{cprof.get('canonical_name')}》` ｜ 学科背景={cprof.get('discipline_norms')}"
            )
        if draft_doc.get("derived_from_draft"):
            lines.append(
                f"- **🔄 敏感词微调派生自原初稿**：`{draft_doc['derived_from_draft']}`（原初稿文件已保持未改动归档）"
            )
        lines.extend([
            f"- **批次执行时间**：`{draft_doc.get('run_timestamp', '')}`（批次号 `{draft_doc.get('run_id', '')}`）",
            f"- **最后更新时间**：`{draft_doc['updated_at']}` ｜ **任务范围**：{draft_doc.get('scope', '')}",
            f"- **本批讨论数**：`{len(ordered)}` 帖 ｜ **已提交**：`{done_cnt}` 帖{usage_line}",
            f"- **手动提交本文件命令**：`.\\spoc discuss --submit \"drafts\\{json_path.name}\"`",
            f"- **手动微调回复方式**：编辑 `{json_path.name}` 中的 `\"reply_text\"` 字段后再执行上述提交命令。",
            "\n---\n",
        ])

        for idx, item in enumerate(ordered, 1):
            badge = "✅ 已提交" if item.get("submitted") else "⏳ 待提交"
            lines.append(
                f"## [{idx}/{len(ordered)}] {item['chapter_name']} / {item['leaf_name']} (`leaf_id={item['leaf_id']}` | {badge})"
            )
            lines.append(
                f"- `topic_id`: `{item['topic_id']}` | 讨论区已有发言：`{item.get('peer_count_total', 0)}` 条 "
                f"| 相邻同学中位字数：`{item.get('peer_median_len', '-')}` 字 | **AI 拟发字数：`{item.get('char_count', 0)}` 字**"
            )
            if item.get("sensitive_rewrites"):
                lines.append(f"- 🔄 **敏感词自动微调记录**：{'；'.join(item['sensitive_rewrites'])}")
            lines.append(f"\n**【讨论原题】**\n> {item['question_plain']}\n")
            lines.append("**【AI 拟提交合群回复正文】**")
            lines.append(f"```text\n{item.get('reply_text') or ''}\n```\n")
            peers = item.get("peer_samples") or []
            if peers:
                lines.append("<details><summary>👀 展开对照：当前讨论区相邻同学真实发言抽样（核验合群度）</summary>\n")
                for p_i, p_txt in enumerate(peers, 1):
                    lines.append(f"- **相邻样本 {p_i}（{len(p_txt)}字）**：{p_txt}")
                lines.append("\n</details>")
            lines.append("\n---\n")

        md_path.write_text("\n".join(lines), encoding="utf-8")
