# -*- coding: utf-8 -*-
"""北京师范大学 SPOC 视频心跳协议模拟模块。

针对 `spoc.bnu.edu.cn` (`xtbz=cloud` / `lob=cloud4`) 的精确协议适配与风控保护：
1. 课程级进度快照预筛：先通过单次 `get_schedule_map` 秒级过滤已完成小节，避免对已看完视频重复请求 `playurl` 与 `detail`；
2. 动态解析 `/api/open/audiovideo/playurl` 提取真实 CDN 标识 `n`（如 `ali-cdn.xuetangx.com`），免代理兜底读取 MP4 时长；
3. 单次合并查询 `/video-log/detail/`（权威总时长 `video_length` 与已覆盖区间 `result`）与
   `/video-log/get_video_watch_progress/`（实时 `watch_length` 与 `rate`），消除重复请求；
4. 完整复刻 SPOC 1.3.x 前端心跳结构（对齐网页端真实倍速档位 `{0.75, 1.0, 1.25, 1.5, 2.0}`、浏览器事件循环微抖动、
   小节间自然切换停顿、`--no-skip` 强制归零重播），自动遵守学校 `video_multiple_play_disabled=true` 风控。
"""

from __future__ import annotations

import math
import random
import string
import struct
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests

from .config import Config
from .course import LEAF_VIDEO, Course, CourseAPI, Leaf, PlatformPolicy
from .logger import get_logger, ok, step, warn
from .session import SpocSession

logger = get_logger("video")

# 学堂云 / SPOC 网页播放器真实可选倍速档位
_VALID_PLAYER_SPEEDS = (0.75, 1.0, 1.25, 1.5, 2.0)


class _VideoCancelled(Exception):
    """收到停止信号时中断心跳等待。"""


class _MultiDeviceConflictError(Exception):
    """触发 200401 多端同时观看冲突。"""


def normalize_player_speed(raw_speed: float) -> float:
    """将输入倍速吸附至 SPOC 网页端播放器真实存在的合法档位，避免上报非标倍速指纹。"""
    clamped = max(0.75, min(float(raw_speed), 2.0))
    return min(_VALID_PLAYER_SPEEDS, key=lambda g: abs(g - clamped))


@dataclass
class VideoParams:
    """单个视频心跳上报所需的全部上下文参数。"""

    user_id: str
    course_id: int
    video_id: int
    sku_id: int
    classroom_id: int
    course_sign: str
    cc_id: str
    duration: float
    cdn_node: str = "ali-cdn.xuetangx.com"
    university_id: str = "2600"

    def is_valid(self) -> bool:
        return all(
            [
                self.user_id,
                self.course_id,
                self.video_id,
                self.sku_id,
                self.classroom_id,
                self.cc_id,
                self.duration > 0,
            ]
        )


class VideoWatcher:
    """SPOC 视频学习进度心跳引擎。"""

    def __init__(
        self,
        session: SpocSession,
        config: Config,
        course_api: Optional[CourseAPI] = None,
    ) -> None:
        self.session = session
        self.config = config
        self.course_api = course_api or CourseAPI(session, config.university_id)
        self._stop_event = session.stop_event

    def _pause(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if self._stop_event.wait(min(0.2, remaining)):
                raise _VideoCancelled()

    # ==================================================================
    #  参数构造与时长/CDN 解析（单次合并返回进度快照，杜绝重复请求）
    # ==================================================================
    def build_params_and_progress(
        self, course: Course, leaf: Leaf
    ) -> Tuple[Optional[VideoParams], Dict[str, Any]]:
        info = self.course_api.get_leaf_info(course, leaf.leaf_id)
        if not info:
            warn(f"无法获取视频节点元数据：{leaf.name} (id={leaf.leaf_id})")
            return None, {}

        content_info = info.get("content_info") or {}
        media = content_info.get("media") or {}

        user_id = str(info.get("user_id") or self.config.user_id or self.session.user_id or "")
        course_id = int(info.get("course_id") or course.course_id or 0)
        sku_id = int(info.get("sku_id") or leaf.sku_id or course.sku_id or 0)
        cc_id = str(
            media.get("ccid")
            or media.get("ccurl")
            or media.get("cc_id")
            or media.get("video_id")
            or ""
        )

        media_duration = 0.0
        for k in ("duration", "video_duration", "length"):
            if media.get(k):
                try:
                    media_duration = float(media[k])
                    break
                except (TypeError, ValueError):
                    pass

        cdn_node, play_url = self._resolve_cdn_and_play_url(cc_id)
        if media_duration <= 0 and play_url:
            media_duration = self._parse_mp4_duration(play_url)

        params = VideoParams(
            user_id=user_id,
            course_id=course_id,
            video_id=leaf.leaf_id,
            sku_id=sku_id,
            classroom_id=course.classroom_id,
            course_sign=course.course_sign,
            cc_id=cc_id,
            duration=media_duration,
            cdn_node=cdn_node,
            university_id=self.config.university_id,
        )

        # 单次读取服务端进度并同步校准权威 video_length，返回复用无需二次重复查询
        detail = self.get_progress(params)
        server_len = detail.get("video_length", 0.0)
        if server_len > 0 and abs(server_len - params.duration) > 0.5:
            logger.debug(
                "校准视频总时长 (id=%s): media=%.1fs -> server=%.1fs",
                params.video_id, params.duration, server_len,
            )
            params.duration = server_len

        if not params.is_valid():
            warn(f"视频参数缺失，跳过：{leaf.name} -> {params}")
            return None, detail
        return params, detail

    def _resolve_cdn_and_play_url(self, cc_id: str) -> tuple[str, str]:
        """调用 SPOC `/api/open/audiovideo/playurl` 获取播放源并按前端规则计算 CDN 标识 `n`。"""
        default_cdn = "ali-cdn.xuetangx.com"
        if not cc_id:
            return default_cdn, ""

        url = (
            f"{self.session.base_url}/api/open/audiovideo/playurl"
            f"?_date={int(time.time() * 1000)}&term=latest"
            f"&video_id={cc_id}&provider=cc&file_type=1&is_single=0"
        )
        data = self.session.get_json(url)
        if not data or not data.get("success"):
            return default_cdn, ""

        sources = ((data.get("data") or {}).get("playurl") or {}).get("sources") or {}
        play_url = ""
        for key in sorted(sources.keys()):
            urls = sources.get(key)
            if isinstance(urls, list) and urls:
                play_url = str(urls[0])
                break

        if not play_url:
            return default_cdn, ""

        return self._extract_cdn_node(play_url), play_url

    @staticmethod
    def _extract_cdn_node(video_url: str) -> str:
        """与前端 chunk 50261 完全一致的 CDN `n` 字段映射逻辑。"""
        if "bokecc.com" in video_url:
            return "cc"
        if "ws.cdn.xuetangx.com" in video_url:
            return "ws"
        if any(x in video_url for x in ("bd.cdn.xuetangx.com", "bd-snap-video.xuetangx.com", "bd-flv-video.xuetangx.com")):
            return "bd"
        if any(x in video_url for x in ("sjy.cdn.xuetangx.com", "vdn-snap.xuetangx.com/", "vdn-hls.xuetangx.com", "vdn-flv.xuetangx.com")):
            return "sjy"
        if "qiniu.cdn.xuetangx.com" in video_url:
            return "qiniu"
        if ":8000" in video_url:
            return "school"
        if "//" in video_url:
            after_scheme = video_url.split("//", 1)[1]
            return after_scheme.split("/", 1)[0]
        return "ali-cdn.xuetangx.com"

    def _parse_mp4_duration(self, play_url: str) -> float:
        """通过 HTTP Range 仅拉取 MP4 的 mvhd Box 头部计算时长（遵循 bypass_proxy 免代理配置）。"""
        sess = requests.Session()
        if self.config.bypass_proxy:
            sess.trust_env = False
            sess.proxies = {"http": "", "https": ""}
        try:
            resp = sess.get(play_url, headers={"Range": "bytes=0-2047"}, timeout=10)
            buf = resp.content
            idx = buf.find(b"mvhd")
            if idx == -1:
                resp = sess.get(play_url, headers={"Range": "bytes=-65536"}, timeout=10)
                buf = resp.content
                idx = buf.find(b"mvhd")
            if idx == -1:
                return 0.0
            version = buf[idx + 4]
            if version == 1:
                timescale = struct.unpack(">I", buf[idx + 24 : idx + 28])[0]
                duration = struct.unpack(">Q", buf[idx + 28 : idx + 36])[0]
            else:
                timescale = struct.unpack(">I", buf[idx + 16 : idx + 20])[0]
                duration = struct.unpack(">I", buf[idx + 20 : idx + 24])[0]
            return float(duration) / float(timescale) if timescale else 0.0
        except Exception:
            return 0.0
        finally:
            sess.close()

    # ==================================================================
    #  进度查询与断点计算
    # ==================================================================
    def get_progress(self, params: VideoParams) -> Dict[str, Any]:
        """联合读取 `get_video_watch_progress` 与 `detail` 接口获取完整覆盖区间与完成率。"""
        result: Dict[str, Any] = {
            "rate": 0.0,
            "watch_length": 0.0,
            "last_point": 0.0,
            "video_length": 0.0,
            "completed": False,
            "intervals": [],
            "available": False,
        }
        headers = {"classroom-id": str(params.classroom_id)}

        prog_url = (
            f"{self.session.base_url}/video-log/get_video_watch_progress/"
            f"?cid={params.course_id}&user_id={params.user_id}"
            f"&classroom_id={params.classroom_id}&video_type=video&vtype=rate"
            f"&video_id={params.video_id}&snapshot=1&term=latest&uv_id={params.university_id}"
        )
        prog_data = self.session.get_json(prog_url, headers=headers)
        vid_key = str(params.video_id)
        if isinstance(prog_data, dict):
            if prog_data.get("code") == 0 or isinstance(prog_data.get("data"), dict):
                result["available"] = True
            entry = (prog_data.get("data") or {}).get(vid_key) or prog_data.get(vid_key)
            if isinstance(entry, dict):
                result["rate"] = max(0.0, min(float(entry.get("rate") or 0.0), 1.0))
                result["watch_length"] = float(entry.get("watch_length") or 0.0)
                result["last_point"] = float(entry.get("last_point") or 0.0)
                result["video_length"] = float(entry.get("video_length") or 0.0)
                result["completed"] = str(entry.get("completed", "")).lower() in {"1", "true"}
                result["available"] = True

        detail_url = (
            f"{self.session.base_url}/video-log/detail/"
            f"?cid={params.course_id}&user_id={params.user_id}"
            f"&classroom_id={params.classroom_id}&video_id={params.video_id}"
            f"&video_type=video&term=latest&uv_id={params.university_id}"
        )
        detail_data = self.session.get_json(detail_url, headers=headers)
        if isinstance(detail_data, dict) and detail_data.get("success") is not False:
            if isinstance(detail_data.get("data"), dict):
                result["available"] = True
            hb = ((detail_data.get("data") or {}).get("heartbeat")) or {}
            if isinstance(hb, dict) and hb:
                result["rate"] = max(result["rate"], min(float(hb.get("rate") or 0.0), 1.0))
                result["last_point"] = float(hb.get("last_point") or result["last_point"])
                if hb.get("video_length"):
                    result["video_length"] = float(hb["video_length"])
                if str(hb.get("completed", "")).lower() in {"1", "true"}:
                    result["completed"] = True
                if isinstance(hb.get("result"), list):
                    result["intervals"] = hb["result"]
                result["available"] = True

        return result

    @staticmethod
    def _is_complete(progress: Dict[str, Any]) -> bool:
        return bool(progress.get("completed")) or float(progress.get("rate") or 0.0) >= 0.999

    @classmethod
    def _resume_position(
        cls,
        params: VideoParams,
        progress: Dict[str, Any],
        force_from_start: bool = False,
    ) -> float:
        """根据服务端连续已观看区间 `[0, covered]` 计算安全续播起点（强制重刷已完成视频时归零）。"""
        if force_from_start or cls._is_complete(progress):
            return 0.0

        intervals = []
        for item in progress.get("intervals") or []:
            if not isinstance(item, dict):
                continue
            try:
                s, e = float(item["s"]), float(item["e"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(s) and math.isfinite(e) and e >= s:
                intervals.append((max(0.0, s), min(params.duration, e)))

        if intervals:
            covered = 0.0
            for s, e in sorted(intervals):
                if s > covered + 1.0:
                    break
                covered = max(covered, e)
            return covered if covered < params.duration - 0.5 else 0.0

        watched = float(progress.get("watch_length") or 0.0)
        return watched if 0.0 < watched < params.duration - 0.5 else 0.0

    # ==================================================================
    #  心跳包构造与批量发送
    # ==================================================================
    def _build_heartbeat_item(
        self,
        params: VideoParams,
        event: str,
        position: float,
        tp_anchor: float,
        speed: float,
        seq: int,
        page_id: str,
    ) -> Dict[str, Any]:
        return {
            "i": 5,
            "et": event,
            "p": "web",
            "n": params.cdn_node,
            "lob": self.config.lob,
            "cp": round(position, 1),
            "fp": 0,
            "tp": 0 if event == "loadstart" else round(tp_anchor, 1),
            "sp": speed,
            "ts": str(int(time.time() * 1000)),
            "u": int(params.user_id) if str(params.user_id).isdigit() else params.user_id,
            "uip": "",
            "c": params.course_id,
            "v": params.video_id,
            "skuid": params.sku_id,
            "classroomid": str(params.classroom_id),
            "cc": params.cc_id,
            "d": round(params.duration, 1),
            "pg": page_id,
            "sq": seq,
            "t": "video",
            "cards_id": 0,
            "slide": 0,
            "v_url": "",
        }

    @staticmethod
    def _random_pg_suffix(length: int = 4) -> str:
        alphabet = string.ascii_lowercase + string.digits
        return "".join(random.choices(alphabet, k=length))

    def _send_heartbeats(self, params: VideoParams, batch: List[Dict[str, Any]]) -> bool:
        if self._stop_event.is_set():
            raise _VideoCancelled()
        if not batch:
            return True

        url = f"{self.session.base_url}/video-log/heartbeat/"
        headers = {
            "xtbz": self.config.xtbz,
            "X-CSRFToken": self.session.csrf_token,
            "X-Requested-With": "XMLHttpRequest",
            "classroom-id": str(params.classroom_id),
            "uv-id": params.university_id,
            "university-id": params.university_id,
            "Referer": (
                f"{self.session.base_url}/pro/lms/"
                f"{params.course_sign or '_'}/{params.classroom_id}/video/{params.video_id}"
            ),
        }
        resp = self.session.post_json(url, payload={"heart_data": batch}, headers=headers)
        if resp is None:
            return False
        if resp.get("code") == 200401:
            raise _MultiDeviceConflictError(
                "服务端返回 200401（检测到多设备/多标签页同时观看视频），请先关闭浏览器中正在播放的视频页后重试"
            )
        if resp.get("message") == "Partial data anomaly" or resp.get("success") is False:
            logger.warning("心跳数据包校验异常：%s", resp)
            return False
        return resp == {} or resp.get("code") in (0, None) or resp.get("success") is True

    # ==================================================================
    #  单视频播放循环与核验
    # ==================================================================
    def _play_pass(
        self,
        params: VideoParams,
        speed: float,
        interval: float,
        start_position: float,
        target_end_position: float,
    ) -> bool:
        position = start_position
        tp_anchor = start_position if start_position > 0 else 0.0
        page_id = f"{params.video_id}_{self._random_pg_suffix(4)}"
        seq = 0
        base_sample_sec = 5.0
        post_interval = max(base_sample_sec, float(interval))
        pending: List[Dict[str, Any]] = []
        last_post = time.monotonic()

        def record(ev: str) -> None:
            nonlocal seq
            seq += 1
            pending.append(
                self._build_heartbeat_item(
                    params=params,
                    event=ev,
                    position=position,
                    tp_anchor=tp_anchor,
                    speed=speed,
                    seq=seq,
                    page_id=page_id,
                )
            )

        def flush() -> bool:
            nonlocal last_post
            if not self._send_heartbeats(params, list(pending)):
                return False
            pending.clear()
            last_post = time.monotonic()
            return True

        record("loadstart")
        self._pause(random.uniform(0.10, 0.22))
        if start_position > 0:
            record("seeking")
            self._pause(random.uniform(0.10, 0.22))
        for ev in ("loadeddata", "play", "playing"):
            record(ev)
            self._pause(random.uniform(0.10, 0.20))

        if not flush():
            warn(f"视频 {params.video_id} 启动心跳握手失败")
            return False

        while position < target_end_position:
            # 模拟真实浏览器 JS 定时器轻微调度抖动 (±0.12s)，避免 cp 永远落在整十机械刻度
            tick_real = base_sample_sec + random.uniform(-0.12, 0.14)
            video_step = tick_real * speed
            advance = min(video_step, target_end_position - position)
            self._pause(advance / speed)
            position = min(position + advance, params.duration)
            record("heartbeat")

            reached_target = position >= target_end_position
            if time.monotonic() - last_post >= post_interval or reached_target:
                if reached_target and position >= params.duration:
                    # 到达片尾时将 videoend 与 pause 合并随末批一并刷出，贴合前端收尾时序
                    self._pause(random.uniform(0.10, 0.20))
                    record("videoend")
                    record("pause")
                elif reached_target:
                    record("pause")

                if not flush():
                    warn(f"视频 {params.video_id} 在 {position:.1f}s 处心跳提交失败")
                    return False
                logger.info(
                    "   上报进度 %.1f%% (%.1f / %.1fs, 倍速=%.2fx)",
                    position / params.duration * 100.0,
                    position,
                    params.duration,
                    speed,
                )

        return True

    def watch_video(
        self,
        params: VideoParams,
        speed: float,
        interval: int,
        initial_progress: Optional[Dict[str, Any]] = None,
        max_seconds: Optional[float] = None,
        force_from_start: bool = False,
    ) -> bool:
        """执行单个视频的心跳模拟，并通过服务端接口核验真实进度增长。"""
        progress = initial_progress or self.get_progress(params)
        start = self._resume_position(params, progress, force_from_start=force_from_start)

        if max_seconds is not None and max_seconds > 0:
            target_end = min(params.duration, start + max_seconds * speed)
            before_watch = float(progress.get("watch_length") or 0.0)
            before_rate = float(progress.get("rate") or 0.0)
            logger.info(
                "试运行模式：从 %.1fs 模拟播放至 %.1fs（总长 %.1fs，倍速 %.2fx）",
                start, target_end, params.duration, speed,
            )
            sent = self._play_pass(params, speed, interval, start, target_end)
            self._pause(1.5)
            after = self.get_progress(params)
            after_watch = float(after.get("watch_length") or 0.0)
            after_rate = float(after.get("rate") or 0.0)
            logger.info(
                "服务端核验：已看时长 %.1fs -> %.1fs | 完成率 %.2f%% -> %.2f%% | 区间=%s",
                before_watch, after_watch,
                before_rate * 100, after_rate * 100,
                after.get("intervals"),
            )
            return sent and (
                after_watch > before_watch + 0.5
                or after_rate > before_rate + 0.0005
                or self._is_complete(after)
            )

        for round_idx in range(1, 4):
            prev_rate = float(progress.get("rate") or 0.0)
            prev_watch = float(progress.get("watch_length") or 0.0)
            logger.info(
                "开始学习视频 id=%s | 总长=%.1fs | 起点=%.1fs | 倍速=%.2fx（第 %d/3 轮）",
                params.video_id, params.duration, start, speed, round_idx,
            )
            sent = self._play_pass(params, speed, interval, start, params.duration)

            for check in range(3):
                self._pause(1.0 if check == 0 else 2.0)
                progress = self.get_progress(params)
                if progress.get("video_length", 0.0) > params.duration:
                    params.duration = float(progress["video_length"])
                if self._is_complete(progress):
                    ok(f"服务端确认完成（完成率 {progress['rate']:.1%}）")
                    return True

            if not sent:
                return False

            cur_rate = float(progress.get("rate") or 0.0)
            cur_watch = float(progress.get("watch_length") or 0.0)
            next_start = self._resume_position(params, progress, force_from_start=False)
            logger.warning(
                "本轮结束尚未满 100%%：完成率 %.2f%% (已看 %.1fs)，下一补看起点 %.1fs",
                cur_rate * 100, cur_watch, next_start,
            )
            if cur_rate <= prev_rate + 1e-5 and cur_watch <= prev_watch + 0.5:
                warn("服务端进度未增长，停止自动重放以避免无效请求")
                return False
            start = next_start

        return False

    # ==================================================================
    #  课程级批量调度（快照预筛 + 小节切换停顿 + 防刷联动）
    # ==================================================================
    def watch_course(
        self,
        course: Course,
        speed: Optional[float] = None,
        interval: Optional[int] = None,
        skip_completed: Optional[bool] = None,
        max_workers: Optional[int] = None,
        limit: Optional[int] = None,
        leaf_id_filter: Optional[int] = None,
        max_seconds: Optional[float] = None,
    ) -> Dict[str, int]:
        policy: PlatformPolicy = self.course_api.get_platform_policy(course)
        raw_speed = self.config.video_speed if speed is None else speed
        eff_speed = normalize_player_speed(raw_speed)
        if abs(eff_speed - raw_speed) > 1e-3:
            logger.info("倍速参数 %.2fx 已自动对齐至网页播放器标准档位 %.2fx", raw_speed, eff_speed)

        eff_interval = self.config.heartbeat_interval if interval is None else interval
        eff_skip = self.config.skip_completed if skip_completed is None else skip_completed
        eff_workers = self.config.max_concurrent_videos if max_workers is None else max_workers

        if policy.hide_video_speed and eff_speed > 1.0:
            warn(f"课程开启了禁止倍速（hide_video_speed=true），自动将倍速从 {eff_speed}x 降为 1.0x")
            eff_speed = 1.0
        if policy.video_multiple_play_disabled and eff_workers > 1:
            warn(
                f"检测到学校开启防多端并发观看（video_multiple_play_disabled=true），"
                f"自动将并发数从 {eff_workers} 降为 1（防止触发 200401 拦截）"
            )
            eff_workers = 1

        step(
            f"课程风控策略审计：anti_brushing={policy.anti_brushing}, "
            f"禁止多视频并发={policy.video_multiple_play_disabled}, "
            f"禁止倍速={policy.hide_video_speed}, 允许首遍拖拽={policy.has_drag}"
        )

        leaves = self.course_api.list_leaves(course, leaf_type=LEAF_VIDEO)
        if leaf_id_filter is not None:
            leaves = [lf for lf in leaves if lf.leaf_id == leaf_id_filter]
        if limit is not None and limit > 0:
            leaves = leaves[:limit]

        if not leaves:
            warn(f"课程《{course.display_name}》未匹配到待处理的视频节点")
            return {"total": 0, "success": 0, "skipped": 0, "failed": 0}

        # 先通过 1 次整课进度快照快速剔除已完成小节，避免对已完成视频发起无谓的 playurl/detail 请求
        schedule_map: Dict[str, Any] = {}
        if eff_skip and len(leaves) > 1:
            schedule_map = self.course_api.get_schedule_map(course)

        logger.info("课程《%s》共选中 %d 个视频任务", course.display_name, len(leaves))
        stats = {"total": len(leaves), "success": 0, "skipped": 0, "failed": 0}

        if eff_workers <= 1:
            for idx, leaf in enumerate(leaves, 1):
                if self._stop_event.is_set():
                    break
                snap_prog = schedule_map.get(str(leaf.leaf_id), 0)
                if eff_skip and isinstance(snap_prog, (int, float)) and float(snap_prog) >= 0.999:
                    logger.info(
                        "── [%d/%d] ⏭ 快照确认已完成 (100%%)，快速跳过：%s / %s (id=%d)",
                        idx, len(leaves), leaf.chapter_name, leaf.name, leaf.leaf_id,
                    )
                    stats["skipped"] += 1
                    continue

                logger.info("── [%d/%d] [%s] %s (id=%d)", idx, len(leaves), leaf.chapter_name, leaf.name, leaf.leaf_id)
                status = self._process_leaf(course, leaf, eff_speed, eff_interval, eff_skip, max_seconds)
                stats[status] += 1

                # 相邻两个实际执行播放的视频之间插入 3.0~6.5s 自然切集停顿
                if status == "success" and idx < len(leaves) and not self._stop_event.is_set():
                    gap_s = random.uniform(3.0, 6.5)
                    logger.debug("小节切换平稳停顿 %.1f 秒…", gap_s)
                    try:
                        self._pause(gap_s)
                    except _VideoCancelled:
                        break
        else:
            todo_leaves: List[Leaf] = []
            for leaf in leaves:
                snap_prog = schedule_map.get(str(leaf.leaf_id), 0)
                if eff_skip and isinstance(snap_prog, (int, float)) and float(snap_prog) >= 0.999:
                    stats["skipped"] += 1
                else:
                    todo_leaves.append(leaf)

            if todo_leaves:
                executor = ThreadPoolExecutor(max_workers=eff_workers)
                futures = {}
                try:
                    futures = {
                        executor.submit(
                            self._process_leaf, course, leaf, eff_speed, eff_interval, eff_skip, max_seconds
                        ): leaf
                        for leaf in todo_leaves
                    }
                    pending = set(futures)
                    while pending:
                        done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                        for fut in done:
                            status = fut.result()
                            stats[status] += 1
                except KeyboardInterrupt:
                    self._stop_event.set()
                    for fut in futures:
                        fut.cancel()
                    raise
                finally:
                    executor.shutdown(wait=True)

        logger.info(
            "课程《%s》执行统计：成功 %d | 跳过 %d | 失败 %d（总计 %d）",
            course.display_name, stats["success"], stats["skipped"], stats["failed"], stats["total"],
        )
        return stats

    def _process_leaf(
        self,
        course: Course,
        leaf: Leaf,
        speed: float,
        interval: int,
        skip_completed: bool,
        max_seconds: Optional[float],
    ) -> str:
        if leaf.is_locked:
            warn(f"视频尚未解锁，跳过：{leaf.name}")
            return "skipped"

        params, progress = self.build_params_and_progress(course, leaf)
        if not params:
            return "failed"

        if not progress.get("available"):
            warn(f"无法读取服务端进度：{leaf.name}")
            return "failed"

        already_done = self._is_complete(progress)
        if skip_completed and already_done:
            logger.info("⏭ 已完成 (%.1f%%)，跳过：%s", progress["rate"] * 100, leaf.name)
            return "skipped"

        force_zero = (not skip_completed) and already_done
        try:
            ok_flag = self.watch_video(
                params=params,
                speed=speed,
                interval=interval,
                initial_progress=progress,
                max_seconds=max_seconds,
                force_from_start=force_zero,
            )
            return "success" if ok_flag else "failed"
        except _VideoCancelled:
            return "skipped"
        except _MultiDeviceConflictError as exc:
            warn(str(exc))
            return "failed"
        except Exception as exc:
            logger.error("处理视频 %s 异常：%s", leaf.name, exc)
            return "failed"
