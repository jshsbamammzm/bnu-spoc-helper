# -*- coding: utf-8 -*-
"""北京师范大学 SPOC 课程、章节树与防刷策略解析模块。

相较于长江雨课堂版的关键适配：
1. 选课列表优先走 SPOC 专属接口 `/mooc-api/v1/lms/user/user-courses/`，直接拿到 `sku_id` 与 `course_sign`；
2. 支持直接解析学习页 URL（如 `https://spoc.bnu.edu.cn/pro/lms/<COURSE_SIGN>/<CLASSROOM_ID>/studycontent`）；
3. 针对 SPOC 视频节点 `leaf["name"] == "Video"` 的占位命名，自动提权使用小节标题 `section["name"]`；
4. 读取 `/c27/api/v1/platfrom/watermark` 审计学校防刷策略（如 `video_multiple_play_disabled`）。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .logger import get_logger
from .session import SpocSession

logger = get_logger("course")

LEAF_VIDEO = 0
LEAF_RICHTEXT = 3
LEAF_DISCUSSION = 4
LEAF_EXAM = 5
LEAF_HOMEWORK = 6

LEAF_TYPE_NAMES = {
    LEAF_VIDEO: "视频",
    LEAF_RICHTEXT: "图文",
    LEAF_DISCUSSION: "讨论",
    LEAF_EXAM: "考试",
    LEAF_HOMEWORK: "作业",
}

_GENERIC_VIDEO_NAMES = {"video", "视频", "未命名"}

# 匹配 /pro/lms/<sign>/<classroom_id>/...
_LMS_URL_RE = re.compile(r"/pro/lms/([^/?#]+)/(\d+)")


@dataclass
class PlatformPolicy:
    """学校与班级维度的防刷课风控配置。"""

    anti_brushing: bool = False
    video_multiple_play_disabled: bool = False
    hide_video_speed: bool = False
    has_drag: bool = False


@dataclass
class Course:
    """SPOC 课程实体。"""

    classroom_name: str
    course_name: str
    classroom_id: int
    course_id: int
    sku_id: int
    course_sign: str
    university_id: str = "2600"

    @property
    def display_name(self) -> str:
        return self.classroom_name or self.course_name

    def to_metadata_dict(self) -> Dict[str, Any]:
        """导出草稿内部持久化的完整课程身份信息（供 --submit 独立核验认课）。"""
        return {
            "classroom_id": self.classroom_id,
            "course_id": self.course_id,
            "sku_id": self.sku_id,
            "course_sign": self.course_sign,
            "university_id": self.university_id,
            "course_name": self.course_name,
            "classroom_name": self.classroom_name,
        }

    def __str__(self) -> str:
        return (
            f"{self.display_name} "
            f"(classroom_id={self.classroom_id}, course_id={self.course_id}, "
            f"sku_id={self.sku_id}, sign={self.course_sign})"
        )


@dataclass
class Leaf:
    """章节树中的单个可学习叶子节点。"""

    leaf_id: int
    name: str
    leaf_type: int
    chapter_name: str = ""
    section_id: int = 0
    sku_id: int = 0
    leafinfo_id: int = 0
    is_locked: bool = False
    is_score: bool = False
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def type_name(self) -> str:
        return LEAF_TYPE_NAMES.get(self.leaf_type, f"未知({self.leaf_type})")


def parse_spoc_url(url: str) -> Optional[Tuple[str, int]]:
    """从 SPOC 学习页 URL 中提取 `(course_sign, classroom_id)`。"""
    match = _LMS_URL_RE.search(url or "")
    if not match:
        return None
    return match.group(1), int(match.group(2))


class CourseAPI:
    """SPOC 课程、章节与风控配置接口。"""

    def __init__(self, session: SpocSession, university_id: str = "2600") -> None:
        self.session = session
        self.university_id = str(university_id or session.university_id or "2600")
        self._courses_cache: Optional[List[Course]] = None

    def list_courses(self, refresh: bool = False) -> List[Course]:
        """获取学生已选 SPOC 课程列表（含完整 `sku_id` 与 `course_sign`，默认同会话内缓存复用）。"""
        if self._courses_cache is not None and not refresh:
            return list(self._courses_cache)

        courses_by_cid: Dict[int, Course] = {}

        # 1. SPOC / 学堂云主接口：返回完整 product_list (含 sku_id, course_sign)
        spoc_url = (
            f"{self.session.base_url}/mooc-api/v1/lms/user/user-courses/"
            f"?status=1&page=1&no_loading=true&term=latest&uv_id={self.university_id}"
        )
        spoc_data = self.session.get_json(spoc_url)
        if spoc_data and spoc_data.get("success"):
            items = (spoc_data.get("data") or {}).get("product_list") or []
            for item in items:
                cid = int(item.get("classroom_id") or 0)
                if not cid:
                    continue
                courses_by_cid[cid] = Course(
                    classroom_name=str(item.get("classroom_name") or item.get("course_name") or "未知班级"),
                    course_name=str(item.get("course_name") or item.get("classroom_name") or "未知课程"),
                    classroom_id=cid,
                    course_id=int(item.get("course_id") or 0),
                    sku_id=int(item.get("sku_id") or 0),
                    course_sign=str(item.get("course_sign") or ""),
                    university_id=self.university_id,
                )

        # 2. 兜底合并 v2 列表（若部分班级仅出现在 v2 接口，自动补齐 sku_id）
        v2_url = f"{self.session.base_url}/v2/api/web/courses/list?identity=2"
        v2_data = self.session.get_json(v2_url)
        if v2_data and v2_data.get("errcode") == 0:
            v2_items = (v2_data.get("data") or {}).get("list") or []
            for item in v2_items:
                cid = int(item.get("classroom_id") or 0)
                if not cid or cid in courses_by_cid:
                    continue
                c_info = item.get("course") or {}
                sku_id = self._fetch_sku_id(cid)
                courses_by_cid[cid] = Course(
                    classroom_name=str(item.get("name") or c_info.get("name") or "未知班级"),
                    course_name=str(c_info.get("name") or item.get("name") or "未知课程"),
                    classroom_id=cid,
                    course_id=int(c_info.get("id") or 0),
                    sku_id=sku_id,
                    course_sign=str(item.get("course_sign") or ""),
                    university_id=self.university_id,
                )

        courses = list(courses_by_cid.values())
        self._courses_cache = list(courses)
        logger.info("共获取到 %d 门 SPOC 课程", len(courses))
        return courses

    def get_course_from_url(self, url: str) -> Optional[Course]:
        """直接通过课程 URL（`/pro/lms/<sign>/<classroom_id>/...`）构造课程对象。"""
        parsed = parse_spoc_url(url)
        if not parsed:
            return None
        sign, classroom_id = parsed

        info_url = (
            f"{self.session.base_url}/mooc-api/v1/lms/learn/classroom_info/"
            f"?classroom_id={classroom_id}&sign={sign}&term=latest&uv_id={self.university_id}"
        )
        data = self.session.get_json(info_url)
        if not data or not data.get("success"):
            return None

        payload = data.get("data") or {}
        sku_id = self._fetch_sku_id(classroom_id)
        return Course(
            classroom_name=str(payload.get("name") or payload.get("course_name") or f"班级-{classroom_id}"),
            course_name=str(payload.get("course_name") or payload.get("name") or f"课程-{classroom_id}"),
            classroom_id=classroom_id,
            course_id=int(payload.get("course_id") or 0),
            sku_id=sku_id,
            course_sign=sign,
            university_id=self.university_id,
        )

    def resolve_course_from_metadata(self, course_info: Dict[str, Any]) -> Optional[Course]:
        """依据草稿文件内部的 `course_info` 向服务端实时核验并还原 `Course` 实体。"""
        cid = int(course_info.get("classroom_id") or 0)
        if not cid:
            return None

        # 优先在当前账号已选课程列表中精确匹配（确保归属当前登录用户）
        for c in self.list_courses():
            if c.classroom_id == cid:
                return c

        # 兜底通过 sign + classroom_id 查询班级详情核验访问权限
        sign = str(course_info.get("course_sign") or "").strip()
        if sign:
            return self.get_course_from_url(
                f"{self.session.base_url}/pro/lms/{sign}/{cid}/studycontent"
            )
        return None

    def _fetch_sku_id(self, classroom_id: int) -> int:
        url = (
            f"{self.session.base_url}/c27/online_courseware/course/classroom/"
            f"{classroom_id}/0/sku_list/?term=latest&uv_id={self.university_id}"
        )
        data = self.session.get_json(url)
        if not data or not data.get("success"):
            return 0
        data_list = (data.get("data") or {}).get("data_list") or []
        if data_list:
            return int(data_list[0].get("sku_id") or 0)
        return 0

    def get_platform_policy(self, course: Course) -> PlatformPolicy:
        """审计目标学校与课程的防刷课策略配置。"""
        policy = PlatformPolicy()
        wm_url = (
            f"{self.session.base_url}/c27/api/v1/platfrom/watermark"
            f"?uv_id={self.university_id}&_date={int(time.time() * 1000)}&term=latest"
        )
        wm_data = self.session.get_json(wm_url)
        if wm_data and wm_data.get("success"):
            d = wm_data.get("data") or {}
            policy.anti_brushing = bool(d.get("anti_brushing", False))
            policy.video_multiple_play_disabled = bool(
                d.get("video_multiple_play_disabled", False)
            )
            policy.hide_video_speed = bool(d.get("hide_video_speed", False))

        if course.sku_id:
            drag_url = (
                f"{self.session.base_url}/mooc-api/v1/lms/learn/video/drag"
                f"?sku_id={course.sku_id}&term=latest&uv_id={self.university_id}"
            )
            drag_data = self.session.get_json(drag_url)
            if drag_data and drag_data.get("success"):
                policy.has_drag = bool((drag_data.get("data") or {}).get("has_drag", False))

        return policy

    def get_chapters(self, course: Course) -> List[Dict[str, Any]]:
        sign_param = f"&sign={course.course_sign}" if course.course_sign else ""
        url = (
            f"{self.session.base_url}/mooc-api/v1/lms/learn/course/chapter"
            f"?cid={course.classroom_id}{sign_param}&term=latest&uv_id={self.university_id}"
        )
        headers = {
            "classroom-id": str(course.classroom_id),
            "Referer": (
                f"{self.session.base_url}/pro/lms/"
                f"{course.course_sign or '_'}/{course.classroom_id}/studycontent"
            ),
        }
        data = self.session.get_json(url, headers=headers)
        if not data or not data.get("success", True):
            logger.error("拉取课程章节树失败：%s", course.display_name)
            return []
        return (data.get("data") or {}).get("course_chapter") or []

    def get_schedule_map(self, course: Course) -> Dict[str, Any]:
        """一次性获取整门课所有叶子节点的完成率快照（用于快速展示进度表）。"""
        sign_param = f"&sign={course.course_sign}" if course.course_sign else ""
        url = (
            f"{self.session.base_url}/mooc-api/v1/lms/learn/course/schedule"
            f"?cid={course.classroom_id}{sign_param}&term=latest&uv_id={self.university_id}"
        )
        headers = {"classroom-id": str(course.classroom_id)}
        data = self.session.get_json(url, headers=headers)
        if not data or not data.get("success"):
            return {}
        return (data.get("data") or {}).get("leaf_schedules") or {}

    def list_leaves(
        self, course: Course, leaf_type: Optional[int] = None
    ) -> List[Leaf]:
        chapters = self.get_chapters(course)
        leaves: List[Leaf] = []
        for chapter in chapters:
            chapter_name = str(chapter.get("name") or "未命名章节")
            for section in chapter.get("section_leaf_list") or []:
                nested = section.get("leaf_list")
                if nested:
                    for item in nested:
                        parsed = self._parse_leaf(item, chapter_name, section, course.sku_id)
                        if parsed:
                            leaves.append(parsed)
                else:
                    parsed = self._parse_leaf(section, chapter_name, section, course.sku_id)
                    if parsed:
                        leaves.append(parsed)

        if leaf_type is not None:
            leaves = [lf for lf in leaves if lf.leaf_type == leaf_type]
        return leaves

    @staticmethod
    def _parse_leaf(
        leaf: Dict[str, Any],
        chapter_name: str,
        section: Dict[str, Any],
        default_sku_id: int = 0,
    ) -> Optional[Leaf]:
        leaf_id = leaf.get("id")
        if leaf_id is None:
            return None

        raw_type = leaf.get("leaf_type")
        try:
            ltype = LEAF_VIDEO if raw_type is None else int(raw_type)
        except (TypeError, ValueError):
            ltype = LEAF_VIDEO

        leaf_name = str(leaf.get("name") or "").strip()
        sec_name = str(section.get("name") or "").strip()
        # SPOC 视频节点常以 "Video" 作为占位名，真实节标题在父级 section["name"]
        if (not leaf_name or leaf_name.lower() in _GENERIC_VIDEO_NAMES) and sec_name:
            display_name = sec_name
        elif sec_name and sec_name != leaf_name and ltype == LEAF_VIDEO:
            display_name = f"{sec_name} ({leaf_name})"
        else:
            display_name = leaf_name or sec_name or f"节点-{leaf_id}"

        return Leaf(
            leaf_id=int(leaf_id),
            name=display_name,
            leaf_type=ltype,
            chapter_name=chapter_name,
            section_id=int(section.get("id") or 0),
            sku_id=int(leaf.get("sku_id") or section.get("sku_id") or default_sku_id or 0),
            leafinfo_id=int(leaf.get("leafinfo_id") or 0),
            is_locked=bool(leaf.get("is_locked", False)),
            is_score=bool(leaf.get("is_score", False)),
            raw=leaf,
        )

    def get_leaf_info(self, course: Course, leaf_id: int) -> Optional[Dict[str, Any]]:
        sign_param = f"sign={course.course_sign}&" if course.course_sign else ""
        url = (
            f"{self.session.base_url}/mooc-api/v1/lms/learn/leaf_info/"
            f"{course.classroom_id}/{leaf_id}/?{sign_param}term=latest&uv_id={self.university_id}"
        )
        headers = {
            "classroom-id": str(course.classroom_id),
            "Referer": (
                f"{self.session.base_url}/pro/lms/"
                f"{course.course_sign or '_'}/{course.classroom_id}/video/{leaf_id}"
            ),
        }
        data = self.session.get_json(url, headers=headers)
        if not data or not data.get("success"):
            return None
        return data.get("data") or {}
