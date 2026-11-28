# -*- coding: utf-8 -*-
"""北师大 SPOC 课后习题双阶段模块：
- 阶段 1 (`generate_draft`)：
  1. 预扫描章节未交题目，检测题型合法性（仅支持单选 `SingleChoice` / 多选 `MultipleChoice`，遇其他题型立即停止提示「题型不支持」）；
  2. 本地双层混合字形破译（一级 `glyf` 矢量轮廓 SHA-1 直连 + 二级平移容错位图 IoU 兜底）；
  3. 调用 1 次 `deepseek-chat` 实时提炼课程画像（标准课程名 + 题库检索词 + 学科核验基准）并动态注入提示词；
  4. 采用「首题 2.0s 缓存预热 + 0.25s 微错峰 + 默认 10 题并发（峰值 20 路请求）」生成独立草稿 `drafts/homework_<课程名>_<时间戳>.json/.md`；
- 阶段 2 (`submit_draft`)：
  1. 手动提交强制指定草稿文件，完全依据草稿文件内部的 `course_info` 元数据向服务端核验认课（不依赖解析文件名）；
  2. 提交前向服务端实时请求 `get_exercise_list` 二次查重跳过已交题目，保持单线程 `3.5~6.5s` 随机错峰提交；
  3. 双重硬编码拦截 `LEAF_EXAM (5)` 期末考试节点。
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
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
from .course import LEAF_EXAM, LEAF_HOMEWORK, Course, CourseAPI, Leaf
from .decrypt import FontDecryptor, html_to_plain_text
from .draft import (
    build_new_draft_paths,
    load_and_verify_draft_course,
    resolve_draft_file,
)
from .logger import get_logger, ok, step, warn
from .session import SpocSession

logger = get_logger("homework")

SUPPORTED_PROBLEM_TYPES = {"SingleChoice", "MultipleChoice"}


class HomeworkSafetyError(Exception):
    """课后习题安全熔断异常（如题型不支持、误触考试、草稿元数据校验失败或服务端拒绝提交）。"""


def resolve_homework_draft_file(raw_arg: str, draft_dir: Path) -> Path:
    """解析用户传入的课后习题草稿文件路径。"""
    return resolve_draft_file(
        raw_arg,
        draft_dir,
        expected_prefix="homework_",
        cmd_name="homework",
        label_cn="课后习题",
        error_cls=HomeworkSafetyError,
    )


class HomeworkManager:
    """课后习题草稿并发生成与基于内部元数据的防重提交管理器。"""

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
        self.decryptor = FontDecryptor(
            cache_dir=config.data_dir / "font_cache",
            bypass_proxy_for_spoc=config.bypass_proxy,
        )
        self._save_lock = threading.Lock()

    def create_new_draft_paths(
        self, course_title_for_file: str, custom_path: Optional[Path] = None
    ) -> Tuple[Path, Path, str]:
        return build_new_draft_paths(
            draft_dir=self.config.draft_dir,
            prefix="homework_",
            course_title=course_title_for_file,
            custom_path=custom_path,
            stop_event=self.session.stop_event,
        )

    # ==================================================================
    #  阶段 1：破译与题型预检 + 课程画像提炼 + 缓存预热高并发生成独立草稿
    # ==================================================================
    def generate_draft(
        self,
        course: Course,
        *,
        leaf_id_filter: Optional[int] = None,
        limit_chapters: Optional[int] = None,
        limit_problems: Optional[int] = None,
        workers: Optional[int] = None,
        custom_output_path: Optional[Path] = None,
    ) -> Optional[Path]:
        if not self.ai or not self.ai.available:
            raise AIError("生成习题草稿需要配置 DEEPSEEK_API_KEY（请检查 .env）")

        eff_workers = max(1, min(int(workers or self.config.ai_concurrency), 25))

        all_leaves = self.course_api.list_leaves(course)
        if leaf_id_filter is not None:
            matched = [lf for lf in all_leaves if lf.leaf_id == leaf_id_filter]
            for lf in matched:
                if lf.leaf_type == LEAF_EXAM:
                    raise HomeworkSafetyError(
                        f"安全拦截：节点 {lf.leaf_id} ({lf.name}) 属于【考试 (leaf_type=5)】，严禁触碰考试节点！"
                    )
            hw_leaves = [lf for lf in matched if lf.leaf_type == LEAF_HOMEWORK]
        else:
            hw_leaves = [lf for lf in all_leaves if lf.leaf_type == LEAF_HOMEWORK]

        if limit_chapters is not None and limit_chapters > 0:
            hw_leaves = hw_leaves[:limit_chapters]

        if not hw_leaves:
            warn(f"课程《{course.display_name}》未匹配到需要处理的课后习题章节")
            return None

        scope_desc = (
            f"指定章节 leaf_id={leaf_id_filter}"
            if leaf_id_filter
            else f"共 {len(hw_leaves)} 章作业"
        )
        if limit_problems:
            scope_desc += f" (限前 {limit_problems} 道未做题)"

        step(
            f"[阶段1：生成习题草稿] 课程《{course.display_name}》 | 范围：{scope_desc} "
            f"| 题间并发={eff_workers} (峰值API并发={eff_workers * 2})"
        )

        # 第一步：顺序拉取目标章节并完成字体破译与题型合法性预检（零 Token 损耗前完成检查）
        todo_tasks: List[Dict[str, Any]] = []
        skipped_done_on_server = 0

        for ch_order, leaf in enumerate(hw_leaves, 1):
            if self.session.stop_event.is_set():
                break
            if leaf.leaf_type != LEAF_HOMEWORK:
                raise HomeworkSafetyError(f"安全拦截：非作业节点 {leaf.leaf_id} (type={leaf.leaf_type})")

            logger.info(
                "── [预取破译 %d/%d] %s / %s (leaf_id=%d)",
                ch_order, len(hw_leaves), leaf.chapter_name, leaf.name, leaf.leaf_id,
            )
            ex_payload, ex_id, sku_id = self._fetch_exercise_payload(course, leaf)
            if not ex_payload:
                continue

            raw_problems = ex_payload.get("problems") or []
            for prob in raw_problems:
                pid = int(prob.get("problem_id") or 0)
                if not pid:
                    continue

                user_state = prob.get("user") or {}
                my_count = int(user_state.get("my_count") or 0)
                max_retry = int(
                    prob.get("max_retry")
                    or (prob.get("content") or {}).get("max_retry")
                    or 1
                )
                already_done = bool(prob.get("submission_status")) or (my_count >= max_retry > 0)
                if already_done:
                    skipped_done_on_server += 1
                    continue

                parsed = self._decrypt_and_parse_problem(prob)

                # 非单选/多选题型立即熔断停止运行，不发起任何 AI 调用
                if parsed["problem_type"] not in SUPPORTED_PROBLEM_TYPES:
                    raise HomeworkSafetyError(
                        f"题型不支持：检测到《{course.display_name} - {leaf.chapter_name} / {leaf.name}》"
                        f"第 {parsed['index']} 题 (problem_id={pid}) 题型为「{parsed['type_text']} ({parsed['problem_type']})」，"
                        "当前版本仅支持单选题 (SingleChoice) 与多选题 (MultipleChoice)，已安全停止运行。"
                    )

                if parsed["low_conf"]:
                    warn(
                        f"题目 problem_id={pid} ({leaf.name} 第{parsed['index']}题) "
                        f"存在低置信度字符 {parsed['low_conf']}，将在草稿中标记拦截告警！"
                    )

                todo_tasks.append({
                    "ch_order": ch_order,
                    "leaf": leaf,
                    "ex_id": ex_id,
                    "sku_id": sku_id,
                    "pid": pid,
                    "max_retry": max_retry,
                    "parsed": parsed,
                })
                if limit_problems is not None and limit_problems > 0 and len(todo_tasks) >= limit_problems:
                    break

            if limit_problems is not None and limit_problems > 0 and len(todo_tasks) >= limit_problems:
                break

        if self.session.stop_event.is_set():
            return None

        if not todo_tasks:
            ok(
                f"课程《{course.display_name}》所选范围内没有待作答的新题目"
                f"（服务端已完成 {skipped_done_on_server} 题），跳过生成。"
            )
            return None

        # 第二步：单次调用 deepseek-chat 提炼该门课程的标准课名与学科核验画像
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
            "draft_type": "homework",
            "run_timestamp": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_id": run_ts,
            "course_info": course.to_metadata_dict(),
            "course_profile": profile.to_dict(),
            "scope": scope_desc,
            "ai_concurrency": eff_workers,
            "skipped_already_submitted_on_server": skipped_done_on_server,
            "token_usage": {},
            "updated_at": "",
            "problems": [],
        }
        results_by_pid: Dict[int, Dict[str, Any]] = {}

        # 第三步：2.0s 首题 KV 缓存预热 + 0.25s 微错峰 + 10 题并发（峰值 20 路 API）
        self.ai.reset_usage_stats()
        total_todo = len(todo_tasks)
        t_batch_start = time.monotonic()
        logger.info(
            "🚀 开始并发 AI 校验：待答 %d 题（已自动跳过服务端已交 %d 题）…",
            total_todo, skipped_done_on_server,
        )

        def _solve_one_task(task: Dict[str, Any]) -> Dict[str, Any]:
            leaf_obj: Leaf = task["leaf"]
            parsed = task["parsed"]
            opt_lines = [f"{o['key']}. {o['text']}" for o in parsed["options"]]
            valid_keys = [o["key"] for o in parsed["options"]]

            ver = self.ai.verify_choice_problem(  # type: ignore[union-attr]
                profile=profile,
                chapter_name=f"{leaf_obj.chapter_name} - {leaf_obj.name}",
                problem_type=parsed["problem_type"],
                question_body=parsed["body_plain"],
                options=opt_lines,
                valid_keys=valid_keys,
            )
            return {
                "ch_order": task["ch_order"],
                "leaf_id": leaf_obj.leaf_id,
                "leaf_name": leaf_obj.name,
                "chapter_name": leaf_obj.chapter_name,
                "exercise_id": task["ex_id"],
                "sku_id": task["sku_id"],
                "problem_id": task["pid"],
                "index": parsed["index"],
                "problem_type": parsed["problem_type"],
                "problem_type_num": parsed["problem_type_num"],
                "type_text": parsed["type_text"],
                "score": parsed["score"],
                "max_retry": task["max_retry"],
                "body_plain": parsed["body_plain"],
                "options": parsed["options"],
                "decrypt_low_conf": parsed["low_conf"],
                "final_answer": ver.final_answer,
                "consensus": ver.consensus,
                "resolution_tag": ver.resolution_tag,
                "round1": self._serialize_trace(ver.round1),
                "round2": self._serialize_trace(ver.round2),
                "round3": self._serialize_trace(ver.round3) if ver.round3 else None,
                "submitted": False,
                "my_score": None,
                "is_correct": None,
                "submitted_at": None,
            }

        done_count = 0
        pending_futs: set[Future[Dict[str, Any]]] = set()
        pool = ThreadPoolExecutor(max_workers=eff_workers)
        try:
            for idx, task in enumerate(todo_tasks):
                if self.session.stop_event.is_set():
                    break
                fut = pool.submit(_solve_one_task, task)
                pending_futs.add(fut)

                # 首题发出后等待 2.0s 完成 DeepSeek 服务端 KV 缓存预热，后续每题微错峰 0.25s
                if total_todo > 1 and eff_workers > 1:
                    if idx == 0:
                        logger.debug("首题已发出，预热等待 2.0s 以写入服务端 Context Cache…")
                        self.session.stop_event.wait(2.0)
                    elif idx < total_todo - 1:
                        self.session.stop_event.wait(0.25)

                finished_now = {f for f in pending_futs if f.done()}
                for f in finished_now:
                    pending_futs.remove(f)
                    entry = f.result()
                    done_count += 1
                    self._record_finished_entry(
                        entry, done_count, total_todo, draft_doc, results_by_pid, json_path, md_path
                    )

            while pending_futs and not self.session.stop_event.is_set():
                done_set, pending_futs = wait(pending_futs, timeout=0.5, return_when=FIRST_COMPLETED)
                for f in done_set:
                    entry = f.result()
                    done_count += 1
                    self._record_finished_entry(
                        entry, done_count, total_todo, draft_doc, results_by_pid, json_path, md_path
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
        self._save_draft_files(draft_doc, results_by_pid, json_path, md_path)

        if self.session.stop_event.is_set():
            warn(
                f"习题生成因中断信号提前结束：已将当前完成的 {len(results_by_pid)}/{total_todo} 题写入草稿 {json_path.name}（未触发自动提交）"
            )
            return None

        elapsed_total = time.monotonic() - t_batch_start

        consensus_cnt = sum(1 for x in results_by_pid.values() if x.get("consensus"))
        tie_cnt = len(results_by_pid) - consensus_cnt
        ok(
            f"课程《{course.display_name}》习题草稿生成完成（耗时 {elapsed_total:.1f}s | 共 {len(results_by_pid)} 题："
            f"双轮一致 {consensus_cnt} 题，三轮终审 {tie_cnt} 题）：\n"
            f"   • 可读预览文件：{md_path}\n"
            f"   • 提交数据文件：{json_path}\n"
            f"   • 📊 {self.ai.format_usage_summary()}"
        )
        return json_path

    def _record_finished_entry(
        self,
        entry: Dict[str, Any],
        done_count: int,
        total_todo: int,
        draft_doc: Dict[str, Any],
        results_by_pid: Dict[int, Dict[str, Any]],
        json_path: Path,
        md_path: Path,
    ) -> None:
        with self._save_lock:
            results_by_pid[int(entry["problem_id"])] = entry
            if self.ai:
                draft_doc["token_usage"] = self.ai.get_usage_stats()
            self._save_draft_files(draft_doc, results_by_pid, json_path, md_path)

        tag = (
            f"✔ 双轮一致={entry['final_answer']}"
            if entry["consensus"]
            else f"⚖ 三轮裁决={entry['final_answer']} "
            f"(R1={(entry.get('round1') or {}).get('answer')} vs R2={(entry.get('round2') or {}).get('answer')})"
        )
        logger.info(
            "   [%d/%d] %s 第%d题 (%s) -> %s",
            done_count, total_todo, entry["leaf_name"], entry["index"], entry["type_text"], tag,
        )

    # ==================================================================
    #  阶段 2：依据草稿内部 course_info 核验认课 + 服务端实时查重 + 串行错峰提交
    # ==================================================================
    def submit_draft(
        self,
        *,
        draft_json_path: Path,
        expected_courses: Optional[List[Course]] = None,
        leaf_id_filter: Optional[int] = None,
        limit_problems: Optional[int] = None,
    ) -> Dict[str, int]:
        json_path = draft_json_path.resolve()
        md_path = json_path.with_suffix(".md")

        draft_doc, course = load_and_verify_draft_course(
            json_path=json_path,
            expected_draft_type="homework",
            type_label_cn="课后习题",
            course_api=self.course_api,
            expected_courses=expected_courses,
            error_cls=HomeworkSafetyError,
        )

        items: List[Dict[str, Any]] = draft_doc.get("problems") or []
        by_pid: Dict[int, Dict[str, Any]] = {int(x["problem_id"]): x for x in items}

        all_leaves = (
            {lf.leaf_id: lf for lf in self.course_api.list_leaves(course)}
            if items
            else {}
        )
        candidates: List[Dict[str, Any]] = []
        skipped_local = 0

        for item in items:
            lid = int(item.get("leaf_id") or 0)
            if leaf_id_filter is not None and lid != leaf_id_filter:
                continue
            lf_obj = all_leaves.get(lid)
            if lf_obj and lf_obj.leaf_type == LEAF_EXAM:
                raise HomeworkSafetyError(f"安全熔断：草稿包含期末考试节点 leaf_id={lid}，已拒绝提交！")
            p_type = str(item.get("problem_type") or "SingleChoice")
            if p_type not in SUPPORTED_PROBLEM_TYPES:
                raise HomeworkSafetyError(
                    f"题型不支持：草稿题目 problem_id={item.get('problem_id')} 题型为 {p_type}，已停止运行！"
                )
            if item.get("submitted"):
                skipped_local += 1
                continue
            if item.get("decrypt_low_conf"):
                raise HomeworkSafetyError(
                    f"安全熔断：题目 problem_id={item['problem_id']} 存在低置信度字形告警 {item['decrypt_low_conf']}，"
                    "请先核实草稿并清空该字段后再提交！"
                )
            candidates.append(item)

        if limit_problems is not None and limit_problems > 0:
            candidates = candidates[:limit_problems]

        stats = {"total": len(candidates), "success": 0, "skipped": skipped_local, "failed": 0}
        if not candidates:
            ok(f"草稿 {json_path.name}（课程《{course.display_name}》）中没有待提交的未交题目（本地已标已交 {skipped_local} 题）")
            return stats

        step(
            f"[阶段2：提交指定草稿] 课程：《{course.display_name}》(cid={course.classroom_id}) "
            f"| 文件：{json_path.name} | 待核验提交 {len(candidates)} 题…"
        )
        server_done_map = self._fetch_live_submitted_status(course, candidates)

        submit_url = (
            f"{self.session.base_url}/mooc-api/v1/lms/exercise/problem_apply/"
            f"?term=latest&uv_id={self.config.university_id}"
        )

        for idx, item in enumerate(candidates, 1):
            if self.session.stop_event.is_set():
                break

            pid = int(item["problem_id"])
            lid = int(item["leaf_id"])

            if pid in server_done_map:
                srv_info = server_done_map[pid]
                item["submitted"] = True
                item["my_score"] = srv_info.get("my_score")
                item["is_correct"] = srv_info.get("is_right")
                item["submitted_at"] = srv_info.get("submit_time") or "服务端此前已交"
                stats["skipped"] += 1
                self._save_draft_files(draft_doc, by_pid, json_path, md_path)
                logger.info(
                    "   ⏭ [%d/%d] 服务端实时查重：%s 第%s题 (problem_id=%d) 此前已提交过（得分=%s），自动跳过防重！",
                    idx, len(candidates), item.get("leaf_name"), item.get("index"), pid, item["my_score"],
                )
                continue

            ans_list = self._format_answer_array(item.get("final_answer"))
            if not ans_list:
                warn(f"跳过空答案题目 problem_id={pid}")
                stats["failed"] += 1
                continue

            payload = {
                "classroom_id": course.classroom_id,
                "problem_id": pid,
                "answer": ans_list,
            }
            headers = {
                "classroom-id": str(course.classroom_id),
                "Referer": (
                    f"{self.session.base_url}/pro/lms/"
                    f"{course.course_sign or '_'}/{course.classroom_id}/homework/{lid}"
                ),
            }

            res = self.session.post_json(submit_url, payload=payload, headers=headers)
            if not res or not res.get("success"):
                stats["failed"] += 1
                self._save_draft_files(draft_doc, by_pid, json_path, md_path)
                raise HomeworkSafetyError(
                    f"安全熔断：提交 problem_id={pid} 失败，服务端返回：{res}。已立即停止后续提交以保护剩余题目！"
                )

            resp_data = res.get("data") or {}
            my_score = resp_data.get("my_score")
            is_correct = resp_data.get("is_correct", resp_data.get("is_right"))
            item["submitted"] = True
            item["my_score"] = my_score
            item["is_correct"] = is_correct
            item["submitted_at"] = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            stats["success"] += 1
            self._save_draft_files(draft_doc, by_pid, json_path, md_path)

            ok(
                f"[{idx}/{len(candidates)}] 提交成功：{item.get('leaf_name')} 第{item.get('index')}题 "
                f"(problem_id={pid}) | 提交={ans_list} | 得分={my_score}/{item.get('score')} (is_correct={is_correct})"
            )

            if idx < len(candidates) and not self.session.stop_event.is_set():
                delay = random.uniform(
                    self.config.homework_submit_delay_min,
                    self.config.homework_submit_delay_max,
                )
                self.session.stop_event.wait(delay)

        logger.info(
            "习题提交汇总（%s）：本次新交成功 %d | 防重跳过已交 %d | 失败 %d",
            json_path.name, stats["success"], stats["skipped"], stats["failed"],
        )
        return stats

    def _fetch_live_submitted_status(
        self, course: Course, candidates: List[Dict[str, Any]]
    ) -> Dict[int, Dict[str, Any]]:
        seen_chapters: Dict[int, Tuple[int, int]] = {}
        for it in candidates:
            lid = int(it.get("leaf_id") or 0)
            ex_id = int(it.get("exercise_id") or 0)
            sku_id = int(it.get("sku_id") or course.sku_id or 0)
            if lid and ex_id and sku_id and lid not in seen_chapters:
                seen_chapters[lid] = (ex_id, sku_id)

        done_map: Dict[int, Dict[str, Any]] = {}
        for lid, (ex_id, sku_id) in seen_chapters.items():
            url = (
                f"{self.session.base_url}/mooc-api/v1/lms/exercise/get_exercise_list/"
                f"{ex_id}/{sku_id}/?term=latest&uv_id={self.config.university_id}"
            )
            headers = {
                "classroom-id": str(course.classroom_id),
                "Referer": (
                    f"{self.session.base_url}/pro/lms/"
                    f"{course.course_sign or '_'}/{course.classroom_id}/homework/{lid}"
                ),
            }
            res = self.session.get_json(url, headers=headers)
            if not res or not res.get("success"):
                continue
            for prob in ((res.get("data") or {}).get("problems") or []):
                pid = int(prob.get("problem_id") or 0)
                u_info = prob.get("user") or {}
                my_cnt = int(u_info.get("my_count") or 0)
                max_r = int(prob.get("max_retry") or (prob.get("content") or {}).get("max_retry") or 1)
                if pid and (bool(prob.get("submission_status")) or (my_cnt >= max_r > 0)):
                    done_map[pid] = u_info
        return done_map

    # ==================================================================
    #  内部破译与文件落盘辅助方法
    # ==================================================================
    def _fetch_exercise_payload(
        self, course: Course, leaf: Leaf
    ) -> Tuple[Optional[Dict[str, Any]], int, int]:
        info = self.course_api.get_leaf_info(course, leaf.leaf_id) or {}
        if info.get("locked_reason") or leaf.is_locked:
            warn(f"章节已锁定 ({info.get('locked_reason')})，跳过：{leaf.name}")
            return None, 0, 0

        cinfo = info.get("content_info") or {}
        ex_id = int(cinfo.get("leaf_type_id") or leaf.leafinfo_id or 0)
        sku_id = int(info.get("sku_id") or leaf.sku_id or course.sku_id or 0)
        if not ex_id or not sku_id:
            warn(f"缺少 exercise_id/sku_id：{leaf.name}")
            return None, 0, 0

        url = (
            f"{self.session.base_url}/mooc-api/v1/lms/exercise/get_exercise_list/"
            f"{ex_id}/{sku_id}/?term=latest&uv_id={self.config.university_id}"
        )
        headers = {
            "classroom-id": str(course.classroom_id),
            "Referer": (
                f"{self.session.base_url}/pro/lms/"
                f"{course.course_sign or '_'}/{course.classroom_id}/homework/{leaf.leaf_id}"
            ),
        }
        res = self.session.get_json(url, headers=headers)
        if not res or not res.get("success"):
            warn(f"拉取习题列表失败：{leaf.name} -> {res}")
            return None, ex_id, sku_id

        data = res.get("data") or {}
        font_url = str(data.get("font") or "").strip()
        if font_url:
            if not self.decryptor.load_from_url(font_url):
                raise HomeworkSafetyError(f"加载章节 {leaf.name} 加密字体失败：{font_url}")
        return data, ex_id, sku_id

    def _decrypt_and_parse_problem(self, prob: Dict[str, Any]) -> Dict[str, Any]:
        content = prob.get("content") or {}
        raw_body = str(content.get("Body") or "")
        dec_body, low_b = self.decryptor.decrypt_html(raw_body)
        body_plain = html_to_plain_text(dec_body)

        low_all = list(low_b)
        options: List[Dict[str, str]] = []
        for opt in content.get("Options") or []:
            k = str(opt.get("key") or "").strip().upper()
            v_raw = str(opt.get("value") or "")
            v_dec, low_o = self.decryptor.decrypt_html(v_raw)
            low_all.extend(low_o)
            options.append({"key": k, "text": html_to_plain_text(v_dec)})

        return {
            "index": int(prob.get("index") or (int(content.get("index") or 0) + 1)),
            "problem_type": str(content.get("Type") or "SingleChoice"),
            "problem_type_num": int(content.get("ProblemType") or 1),
            "type_text": str(content.get("TypeText") or content.get("Type") or "选择题"),
            "score": float(content.get("Score") or prob.get("score") or 1.0),
            "body_plain": body_plain,
            "options": options,
            "low_conf": [
                {"enc": c, "dec": r, "iou": round(sc, 3)} for c, r, sc in low_all
            ],
        }

    @staticmethod
    def _format_answer_array(raw_ans: Any) -> List[str]:
        if isinstance(raw_ans, list):
            return sorted({str(x).strip().upper() for x in raw_ans if re.match(r"^[A-Fa-f]$", str(x).strip())})
        if isinstance(raw_ans, str):
            return sorted({ch.upper() for ch in re.findall(r"[A-Fa-f]", raw_ans)})
        return []

    @staticmethod
    def _serialize_trace(tr: Any) -> Optional[Dict[str, Any]]:
        if tr is None:
            return None
        return {
            "round": tr.round_num,
            "mode": tr.mode,
            "answer": tr.answer,
            "summary": tr.summary,
            "latency_sec": round(tr.latency_sec, 2),
            "sources": [{"title": s.title, "url": s.url} for s in tr.sources],
        }

    @staticmethod
    def _save_draft_files(
        draft_doc: Dict[str, Any],
        by_pid: Dict[int, Dict[str, Any]],
        json_path: Path,
        md_path: Path,
    ) -> None:
        ordered = sorted(
            by_pid.values(),
            key=lambda x: (
                int(x.get("ch_order") or 999),
                int(x.get("leaf_id") or 0),
                int(x.get("index") or 0),
            ),
        )
        draft_doc["updated_at"] = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        draft_doc["problems"] = ordered
        json_path.write_text(
            json.dumps(draft_doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        cinfo = draft_doc.get("course_info") or {}
        cprof = draft_doc.get("course_profile") or {}
        disp_title = cinfo.get("classroom_name") or cinfo.get("course_name") or ""

        total = len(ordered)
        done_cnt = sum(1 for x in ordered if x.get("submitted"))
        tie_items = [x for x in ordered if not x.get("consensus")]
        usage = draft_doc.get("token_usage") or {}
        usage_line = ""
        if usage:
            usage_line = (
                f" ｜ **Token 缓存命中率**：`{usage.get('cache_hit_rate_pct', 0)}%` "
                f"(`{usage.get('cache_hit_tokens', 0)}/{usage.get('prompt_tokens', 0)}`)"
            )

        lines: List[str] = [
            f"# 课后习题独立批次草稿：《{disp_title}》",
            "",
            (
                f"- **课程元数据**：课程名=`{cinfo.get('course_name', '')}` ｜ 班级名=`{cinfo.get('classroom_name', '')}` "
                f"｜ `classroom_id={cinfo.get('classroom_id', '')}` ｜ `course_id={cinfo.get('course_id', '')}` "
                f"｜ `sku_id={cinfo.get('sku_id', '')}` ｜ `sign={cinfo.get('course_sign', '')}`"
            ),
        ]
        if cprof.get("canonical_name"):
            lines.append(
                f"- **AI 提炼课程画像**：标准课名=`《{cprof.get('canonical_name')}》` "
                f"｜ 检索词=`{cprof.get('search_keywords')}` ｜ 核验基准={cprof.get('discipline_norms')}"
            )
        lines.extend([
            f"- **批次执行时间**：`{draft_doc.get('run_timestamp', '')}`（批次号 `{draft_doc.get('run_id', '')}`）",
            f"- **最后更新时间**：`{draft_doc['updated_at']}` ｜ **任务范围**：{draft_doc.get('scope', '')}",
            f"- **本批题目统计**：共 `{total}` 题 ｜ 双轮直接一致 `{total - len(tie_items)}` 题 ｜ 三轮终审裁决 `{len(tie_items)}` 题 ｜ 已提交 `{done_cnt}` 题{usage_line}",
            f"- **手动提交本文件命令**：`.\\spoc homework --submit \"drafts\\{json_path.name}\"`",
            f"- **手动微调答案方式**：编辑 `{json_path.name}` 中对应题目的 `\"final_answer\"` 字段后再执行上述提交命令。",
        ])
        if tie_items:
            tie_desc = "、".join(
                f"{x['leaf_name']}-第{x['index']}题(定稿={x['final_answer']})" for x in tie_items
            )
            lines.append(f"- **⚖ 三轮终审重点关注题号**：{tie_desc}")
        lines.append("\n---\n")

        cur_leaf = None
        for item in ordered:
            if item["leaf_id"] != cur_leaf:
                cur_leaf = item["leaf_id"]
                lines.append(f"## {item['chapter_name']} / {item['leaf_name']} (`leaf_id={cur_leaf}`)\n")

            sub_badge = (
                f"✅ 已提交 (得分: {item.get('my_score')}/{item.get('score')})"
                if item.get("submitted")
                else "⏳ 待提交"
            )
            ver_badge = "🟢 双轮一致" if item.get("consensus") else "⚖️ 三轮终审裁决"
            lines.append(
                f"### 第 {item['index']} 题 [{item['type_text']} | {item['score']}分] —— 拟交答案：**`{item['final_answer']}`** ({ver_badge} | {sub_badge})"
            )
            lines.append(f"- `problem_id`: `{item['problem_id']}` | `max_retry`: `{item['max_retry']}`")
            if item.get("decrypt_low_conf"):
                lines.append(f"- ⚠️ **低置信度字形提醒**：`{item['decrypt_low_conf']}`")
            lines.append(f"\n**【题干】**\n> {item['body_plain']}\n")
            lines.append("**【选项】**")
            picked = set(re.findall(r"[A-Z]", str(item.get("final_answer") or "").upper()))
            for opt in item.get("options") or []:
                mark = "☑️" if opt["key"] in picked else "⬜"
                lines.append(f"- {mark} **{opt['key']}**. {opt['text']}")

            r1 = item.get("round1")
            r2 = item.get("round2")
            r3 = item.get("round3")
            lines.append("")
            if r1:
                lines.append(f"- **第 1 轮（{r1['mode']} -> `{r1['answer']}`，耗时 {r1['latency_sec']}s）**：{r1['summary']}")
                for s in r1.get("sources") or []:
                    lines.append(f"  - 🔗 [{s['title']}]({s['url']})")
            if r2:
                lines.append(f"- **第 2 轮（{r2['mode']} -> `{r2['answer']}`，耗时 {r2['latency_sec']}s）**：{r2['summary']}")
            if r3:
                lines.append(f"- **第 3 轮（{r3['mode']} -> `{r3['answer']}`，耗时 {r3['latency_sec']}s）**：{r3['summary']}")
                for s in r3.get("sources") or []:
                    lines.append(f"  - 🔗 [{s['title']}]({s['url']})")
            lines.append("\n---\n")

        md_path.write_text("\n".join(lines), encoding="utf-8")
