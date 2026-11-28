# -*- coding: utf-8 -*-
"""DeepSeek 官方 API 自适应并发引擎：
- 支持单次轻量调用 `deepseek-chat`（JSON 模式）从课程元数据与章节目录中实时提炼「标准课程名 + 题库检索词 + 学科权威核验基准」；
- 支持课后习题「第1轮选项原句专搜题库与学科规范核验 + 第2轮独立逻辑推演（题内并行） + 第3轮分歧联网终审」；
- 支持讨论区「结合课程画像与相邻同学真实样本的合群纯文本生成」；
- 内置大容量 HTTP 连接池（适配 10 题并发 / 峰值 20 路请求）、同课固定前缀对齐（最大化 64-token 块缓存命中）与线程安全缓存命中率遥测。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import random
import re
import statistics
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter

from .config import Config
from .logger import get_logger, warn

logger = get_logger("ai")

_URL_RE = re.compile(r"https?://[^\s)\]\"'>，。；【】\u4e00-\u9fff]+")

_COURSE_PROFILE_SYSTEM_PROMPT = (
    "你是高校课程元数据提炼助手。请根据给定的【课程原名】、【班级名称】与【章节标题列表】，"
    "提炼该课程的标准名称、题库检索关键词以及所属学科核验基准，严格输出 JSON 对象（不要输出 Markdown 代码块）：\n"
    "{\n"
    '  "canonical_name": "剥离学期/年份/课号/校区/分班/教师姓名等后缀后的纯净标准课程名（若如‘大学物理（上）’等括号属课名本体则保留）",\n'
    '  "search_keywords": "用于在互联网上检索该课雨课堂/慕课题库参考答案的 1～2 个最精准课程关键词（空格分隔）",\n'
    '  "discipline_norms": "简述该课程所属学科领域，以及核验题目对错时应依据的权威教材体系、核心理论或相关法律法规/国家与行业标准（25～60字）"\n'
    "}"
)


class AIError(Exception):
    """DeepSeek API 调用异常。"""


@dataclass
class CourseProfile:
    """实时提炼的单门课程自适应画像（注入该课所有习题与讨论提示词）。"""

    canonical_name: str
    search_keywords: str
    discipline_norms: str
    raw_course_name: str = ""
    raw_classroom_name: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {
            "canonical_name": self.canonical_name,
            "search_keywords": self.search_keywords,
            "discipline_norms": self.discipline_norms,
            "raw_course_name": self.raw_course_name,
            "raw_classroom_name": self.raw_classroom_name,
        }


def build_round1_system_prompt(profile: CourseProfile) -> str:
    """构造同课固定的第 1 轮系统提示词（同课并发题目第 0 个 token 起完全一致，最大化命中服务端 KV 缓存）。"""
    cname = profile.canonical_name
    kw = profile.search_keywords or cname
    norms = profile.discipline_norms
    return (
        f"你是严谨的高校《{cname}》课程考证与勘误专家。本轮你必须执行网络搜索，严禁不检索盲答！\n"
        f"课程学科与核验基准：{norms}。\n"
        "检索与甄别准则：\n"
        f"1. 【专门检索网传参考答案（允许为空）】：你必须专门执行至少 1 次「原题参考答案检索」！构造搜索词时，务必提取「“{kw}” + 1～2 个最具辨识度的选项核心原句片段」（尤其当题干为“请选择正确的答案/以下说法正确的是”等通用问法时，严禁只搜题干，必须搜选项原句！）。\n"
        "   - 空结果兜底：若未搜到匹配本题选项的现成题库或网传参考答案，直接如实填写“未检索到原题参考答案（空）”，严禁拿相似题强行凑数。\n"
        "   - 三级可信度定级：若搜到参考答案，须核对并标注可信度——①[高可信]：带雨课堂/学堂云/MOOC提交回显“正确答案：”、解密导出或满分截图且多源独立一致；②[待甄别]：仅单源网友手填或不同网页答案互相冲突；③[串题/错版]：误抄相邻题答案或明显残缺，须注明剔除。\n"
        f"2. 【学科规范与教材交叉核验】：同时检索或核对《{cname}》对应的权威教材特定表述、学科核心概念及上述核验基准条文，验证参考答案在课程语境下是否成立；若题库检索为空，则完全依此独立判定。\n"
        "3. 信源重质不重量（仅列 1～3 条最关键信源），严格按以下格式紧凑输出：\n"
        "【题库参考答案】：填“未检索到原题参考答案（空）”，或简述搜到的答案、多源一致性及[高可信/待甄别/错版]定级（80字内）\n"
        "【规范与教材核验】：结合课程教材语境或学科权威标准的核验结论（80～140字）\n"
        "【参考信源】：逐行写出 1～3 条 `标题 | URL`（若无匹配信源可写“无”）\n"
        "【最终答案】：仅写出大写选项字母（例如单选写 A，多选写 ABC，严禁附带任何标点或解释）"
    )


def build_round2_system_prompt(profile: CourseProfile) -> str:
    cname = profile.canonical_name
    norms = profile.discipline_norms
    return (
        f"你是一位治学严谨的高校《{cname}》课程教授（学科背景与基准：{norms}）。"
        "本轮不提供外部搜索，请你完全独立地对题目及每一个选项进行严密逻辑与概念推演：\n"
        "推演准则：\n"
        "1. 逐项审视 A/B/C/D 等各选项的专业概念边界、必要与充分条件、因果关系以及绝对化措辞（如“所有”“均属于”“唯一”“只要…就”“仅仅”等）；\n"
        "2. 对多选题尤其注意逐一甄别每个选项是“成立的学科命题”还是“偷换概念/张冠李戴/以偏概全的干扰项”；\n"
        "3. 严格按以下固定格式输出：\n"
        "【推演要点】：逐项简明给出判断理由（100～220字）\n"
        "【最终答案】：仅写出大写选项字母（例如单选写 A，多选写 ABC，严禁附带任何标点或解释）"
    )


def build_round3_system_prompt(profile: CourseProfile) -> str:
    cname = profile.canonical_name
    kw = profile.search_keywords or cname
    norms = profile.discipline_norms
    return (
        f"你是高校《{cname}》课程终审仲裁专家（学科基准：{norms}）。当前题目在第 1 轮（联网检索与题库甄别）与第 2 轮（无网纯逻辑推演）之间出现选项分歧。\n"
        f"请你启用网络搜索（务必提取「争议选项核心原句 + 正确答案/{kw}」专门检索复核），并严格遵循以下【终审裁决优先级】给出唯一明确答案：\n"
        "1. 若核实存在多源一致的课程题库标准答案/雨课堂解密导出/满分回显（[高可信]），且争议选项属于该课程教材特定编译表述或例外设定（未见专门针对该题的权威勘误推翻），【优先采信高可信课程标准答案】，切勿仅凭脱离该教材语境的宽泛常识主观推翻平台判分标准！\n"
        "2. 若网传参考答案为空（未检索到）、各网页答案互相冲突、仅单源无据手填，或确属抄串相邻题答案的错版，则严格依据本学科权威教材、法律法规/国家与行业标准及严密概念逻辑裁定正确选项。\n"
        "严格按以下格式输出：\n"
        "【终审裁决依据】：说明争议选项的题库复核情况与最终裁决理由（100～220字）\n"
        "【参考信源】：逐行写出 1～3 条 `标题 | URL`（若无新增信源可写“无”）\n"
        "【最终答案】：仅写出大写选项字母（如 A 或 ABC）"
    )


def build_discussion_system_prompt(profile: CourseProfile) -> str:
    cname = profile.canonical_name
    return (
        f"你是一名正在修读高校《{cname}》课程的学生，需要在课程讨论区发表一则贴合班级群体的真实回复。\n"
        "【核心合群性与防暴露准则】：\n"
        "1. 严格按照用户消息给定的【目标字数区间】与【段落格式】撰写纯文本；\n"
        "2. 严禁使用任何 Markdown 符号（如 #、*、**、-、>），严禁列 1. 2. 3. 序号或分级小标题；\n"
        "3. 口吻平实自然：参考相邻同学样本的专业深浅度，开门见山直接切入问题，不要写“大家好”“作为一名学生”“综上所述”“总而言之”等套话；\n"
        "4. 绝对原创：只能模仿相邻样本的篇幅尺度与行文节奏，严禁复制、拼接或改写相邻样本的具体句子。\n"
        "直接输出回复正文，不要输出任何前缀、引号或字数说明。"
    )


@dataclass
class SourceRef:
    title: str
    url: str


@dataclass
class RoundTrace:
    round_num: int
    mode: str
    answer: str
    summary: str
    sources: List[SourceRef] = field(default_factory=list)
    latency_sec: float = 0.0


@dataclass
class ProblemVerificationResult:
    final_answer: str
    consensus: bool
    resolution_tag: str  # "双轮一致" | "三轮裁决"
    round1: RoundTrace
    round2: RoundTrace
    round3: Optional[RoundTrace] = None


class DeepSeekClient:
    """线程安全的直连 DeepSeek 官方接口客户端（课程画像缓存 + 大容量连接池 + 缓存命中遥测）。"""

    def __init__(
        self,
        config: Config,
        stop_event: Optional[threading.Event] = None,
        max_workers_hint: Optional[int] = None,
    ) -> None:
        self.config = config
        self.api_key = config.deepseek_api_key
        self.base_url = config.deepseek_base_url.rstrip("/")
        self.model = config.deepseek_model
        self.profile_model = config.deepseek_profile_model
        self.stop_event = stop_event or threading.Event()

        workers = max_workers_hint or config.ai_concurrency
        pool_sz = max(48, workers * 3 + 12)

        self.session = requests.Session()
        if config.deepseek_bypass_proxy:
            self.session.trust_env = False
            self.session.proxies = {"http": "", "https": ""}

        adapter = HTTPAdapter(pool_connections=pool_sz, pool_maxsize=pool_sz)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

        self._stats_lock = threading.Lock()
        self._profile_lock = threading.Lock()
        self._profile_cache: Dict[str, CourseProfile] = {}
        self.reset_usage_stats()

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def reset_usage_stats(self) -> None:
        with self._stats_lock:
            self._calls = 0
            self._prompt_tokens = 0
            self._cache_hit_tokens = 0
            self._cache_miss_tokens = 0
            self._completion_tokens = 0

    def get_usage_stats(self) -> Dict[str, Any]:
        with self._stats_lock:
            total_in = self._prompt_tokens
            hit = self._cache_hit_tokens
            rate = (hit / total_in * 100.0) if total_in > 0 else 0.0
            return {
                "calls": self._calls,
                "prompt_tokens": total_in,
                "cache_hit_tokens": hit,
                "cache_miss_tokens": self._cache_miss_tokens,
                "cache_hit_rate_pct": round(rate, 1),
                "completion_tokens": self._completion_tokens,
            }

    def format_usage_summary(self) -> str:
        st = self.get_usage_stats()
        return (
            f"API调用={st['calls']}次 | 输入Token={st['prompt_tokens']} "
            f"(缓存命中={st['cache_hit_tokens']}, 命中率={st['cache_hit_rate_pct']:.1f}%) "
            f"| 输出Token={st['completion_tokens']}"
        )

    def _record_usage(self, usage: Dict[str, Any]) -> None:
        if not usage:
            return
        with self._stats_lock:
            self._calls += 1
            p_tok = int(usage.get("prompt_tokens") or 0)
            hit_tok = int(usage.get("prompt_cache_hit_tokens") or 0)
            miss_tok = int(usage.get("prompt_cache_miss_tokens") or max(0, p_tok - hit_tok))
            c_tok = int(usage.get("completion_tokens") or 0)
            self._prompt_tokens += p_tok
            self._cache_hit_tokens += hit_tok
            self._cache_miss_tokens += miss_tok
            self._completion_tokens += c_tok

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    #  课程画像单次快速预提炼（deepseek-chat JSON 模式，按课程缓存）
    # ------------------------------------------------------------------
    def extract_course_profile(
        self,
        *,
        course_name: str,
        classroom_name: str,
        chapter_names: Optional[List[str]] = None,
        classroom_id: int = 0,
    ) -> CourseProfile:
        """从实时拉取的课程名称、班级名与章节目录中单次提炼标准课名与学科核验基准。"""
        cache_key = f"{classroom_id}:{course_name}:{classroom_name}"
        with self._profile_lock:
            if cache_key in self._profile_cache:
                return self._profile_cache[cache_key]

        fallback_name = (course_name or classroom_name or "当前课程").strip()
        fallback_profile = CourseProfile(
            canonical_name=fallback_name,
            search_keywords=fallback_name,
            discipline_norms=f"《{fallback_name}》课程对应学科权威教材、核心理论概念及相关国家/行业规范标准",
            raw_course_name=course_name,
            raw_classroom_name=classroom_name,
        )

        if not self.available:
            return fallback_profile

        unique_chapters: List[str] = []
        for ch in chapter_names or []:
            c_clean = ch.strip()
            if c_clean and c_clean not in unique_chapters:
                unique_chapters.append(c_clean)
            if len(unique_chapters) >= 12:
                break

        user_text = (
            f"【课程原名】：{course_name}\n"
            f"【班级名称】：{classroom_name}\n"
            f"【章节标题列表】：{'；'.join(unique_chapters) if unique_chapters else '（暂无章节列表）'}"
        )
        payload: Dict[str, Any] = {
            "model": self.profile_model,
            "messages": [
                {"role": "system", "content": _COURSE_PROFILE_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0.0,
            "max_tokens": 240,
            "response_format": {"type": "json_object"},
        }

        t0 = time.monotonic()
        try:
            resp = self.session.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
                timeout=25,
            )
            cost = time.monotonic() - t0
            if resp.status_code == 200:
                data = resp.json()
                msg = ((data.get("choices") or [{}])[0]).get("message") or {}
                raw_json = str(msg.get("content") or "").strip()
                raw_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json, flags=re.DOTALL).strip()
                parsed = json.loads(raw_json)

                c_name = str(parsed.get("canonical_name") or "").strip() or fallback_name
                s_kw = str(parsed.get("search_keywords") or "").strip() or c_name
                d_norms = str(parsed.get("discipline_norms") or "").strip() or fallback_profile.discipline_norms
                profile = CourseProfile(
                    canonical_name=c_name,
                    search_keywords=s_kw,
                    discipline_norms=d_norms,
                    raw_course_name=course_name,
                    raw_classroom_name=classroom_name,
                )
                logger.info(
                    "🎯 课程画像自适应提炼 (%.2fs)：标准课名=《%s》 | 检索词=\"%s\" | 核验基准=%s",
                    cost,
                    profile.canonical_name,
                    profile.search_keywords,
                    profile.discipline_norms,
                )
                with self._profile_lock:
                    self._profile_cache[cache_key] = profile
                return profile
            logger.warning("课程画像提炼返回 HTTP %d，自动回退原始课名", resp.status_code)
        except Exception as exc:
            logger.warning("课程画像提炼异常（已自动降级回退原始课名）：%s", exc)

        with self._profile_lock:
            self._profile_cache[cache_key] = fallback_profile
        return fallback_profile

    # ------------------------------------------------------------------
    #  底层 Chat Completions 封装
    # ------------------------------------------------------------------
    def _chat(
        self,
        messages: List[Dict[str, str]],
        *,
        enable_web_search: bool = False,
        timeout: int = 95,
    ) -> Tuple[str, str, float]:
        if not self.available:
            raise AIError("未配置 DEEPSEEK_API_KEY，请检查 .env 文件")

        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if enable_web_search:
            payload["tools"] = [
                {"type": "deepseek_web_search", "name": "deepseek_web_search"},
                {"type": "deepseek_read_url", "name": "deepseek_read_url"},
            ]

        last_err: Optional[Exception] = None
        for attempt in range(1, 4):
            if self.stop_event.is_set():
                raise AIError("收到中断信号，已取消 AI 请求")
            t0 = time.monotonic()
            try:
                resp = self.session.post(
                    url, headers=self._headers(), json=payload, timeout=timeout
                )
                cost = time.monotonic() - t0
                if resp.status_code == 429 and attempt < 3:
                    wait_s = 3.0 * attempt + random.uniform(0.3, 1.2)
                    warn(f"DeepSeek 并发限流 (429)，退避 {wait_s:.1f}s 重试…")
                    self.stop_event.wait(wait_s)
                    continue
                if resp.status_code != 200:
                    raise AIError(f"DeepSeek HTTP {resp.status_code}: {resp.text[:300]}")

                data = resp.json()
                usage = data.get("usage") or {}
                self._record_usage(usage)

                msg = ((data.get("choices") or [{}])[0]).get("message") or {}
                content = str(msg.get("content") or "").strip()
                reasoning = str(msg.get("reasoning_content") or "").strip()
                logger.debug(
                    "DeepSeek chat 完成 (web_search=%s, %.1fs, in=%s, cache_hit=%s, out=%s)",
                    enable_web_search,
                    cost,
                    usage.get("prompt_tokens", "-"),
                    usage.get("prompt_cache_hit_tokens", "-"),
                    usage.get("completion_tokens", "-"),
                )
                return content, reasoning, cost
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                if attempt < 3 and not self.stop_event.is_set():
                    self.stop_event.wait(2.0 * attempt)
                    continue
                break

        raise AIError(f"调用 DeepSeek 失败：{last_err}")

    # ------------------------------------------------------------------
    #  课后习题：单题内 R1 + R2 并行独立校验 + 分歧触发 R3 联网终审
    # ------------------------------------------------------------------
    def verify_choice_problem(
        self,
        profile: CourseProfile,
        chapter_name: str,
        problem_type: str,
        question_body: str,
        options: List[str],
        valid_keys: List[str],
    ) -> ProblemVerificationResult:
        is_multi = problem_type == "MultipleChoice"
        type_cn = (
            "多选题（可能有 2 个及以上正确选项，少选、多选、错选均不得分）"
            if is_multi
            else "单选题（仅 1 个正确选项）"
        )
        q_block = (
            f"课程：《{profile.canonical_name}》（班级：{profile.raw_classroom_name or profile.canonical_name} ｜ 章节：{chapter_name}）\n"
            f"题型：{type_cn}\n"
            f"题干：{question_body}\n"
            "选项：\n" + "\n".join(options)
        )

        # 单题内部并行同时发出 R1（联网检索甄别）与 R2（隔离逻辑推演）
        pair_pool = ThreadPoolExecutor(max_workers=2)
        try:
            fut_r1 = pair_pool.submit(
                self._run_round1_search, profile, q_block, is_multi, valid_keys
            )
            fut_r2 = pair_pool.submit(
                self._run_round2_think, profile, q_block, is_multi, valid_keys
            )
            r1 = fut_r1.result()
            r2 = fut_r2.result()
        except BaseException:
            self.stop_event.set()
            pair_pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pair_pool.shutdown(wait=True)

        if r1.answer == r2.answer and r1.answer:
            return ProblemVerificationResult(
                final_answer=r1.answer,
                consensus=True,
                resolution_tag="双轮一致",
                round1=r1,
                round2=r2,
                round3=None,
            )

        # 前两轮存在分歧时，自动串行触发第 3 轮联网终审裁决
        r3 = self._run_round3_tiebreak(profile, q_block, r1, r2, is_multi, valid_keys)
        final_ans = r3.answer or r1.answer or r2.answer
        return ProblemVerificationResult(
            final_answer=final_ans,
            consensus=False,
            resolution_tag="三轮裁决",
            round1=r1,
            round2=r2,
            round3=r3,
        )

    def _run_round1_search(
        self,
        profile: CourseProfile,
        q_block: str,
        is_multi: bool,
        valid_keys: List[str],
    ) -> RoundTrace:
        sys_prompt = build_round1_system_prompt(profile)
        content, reasoning, cost = self._chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": q_block},
            ],
            enable_web_search=True,
        )
        sources = self._extract_sources(content)
        if not sources and not re.search(r"【参考信源】\s*[:：]?\s*无\b", content):
            sources = self._extract_sources(reasoning)

        ans = self._parse_option_answer(content, is_multi, valid_keys)
        ref_ans = self._extract_section(content, "题库参考答案")
        norm_check = self._extract_section(content, "规范与教材核验")
        if ref_ans or norm_check:
            parts = []
            if ref_ans:
                parts.append(f"〖题库参考答案〗{ref_ans}")
            if norm_check:
                parts.append(f"〖规范与教材核验〗{norm_check}")
            summary = " ｜ ".join(parts)
        else:
            summary = self._extract_section(content, "检索依据") or self._compact_text(content, 260)

        return RoundTrace(
            round_num=1,
            mode="联网检索与题库甄别",
            answer=ans,
            summary=summary,
            sources=sources[:4],
            latency_sec=cost,
        )

    def _run_round2_think(
        self,
        profile: CourseProfile,
        q_block: str,
        is_multi: bool,
        valid_keys: List[str],
    ) -> RoundTrace:
        sys_prompt = build_round2_system_prompt(profile)
        content, _reasoning, cost = self._chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": q_block},
            ],
            enable_web_search=False,
        )
        ans = self._parse_option_answer(content, is_multi, valid_keys)
        summary = self._extract_section(content, "推演要点") or self._compact_text(content, 240)
        return RoundTrace(
            round_num=2,
            mode="独立深度思考",
            answer=ans,
            summary=summary,
            sources=[],
            latency_sec=cost,
        )

    def _run_round3_tiebreak(
        self,
        profile: CourseProfile,
        q_block: str,
        r1: RoundTrace,
        r2: RoundTrace,
        is_multi: bool,
        valid_keys: List[str],
    ) -> RoundTrace:
        sys_prompt = build_round3_system_prompt(profile)
        set1, set2 = set(r1.answer), set(r2.answer)
        disputed = sorted(set1 ^ set2)
        src_txt = "\n".join(f"- {s.title}: {s.url}" for s in r1.sources) or "（无）"

        user_msg = (
            f"{q_block}\n\n"
            f"--- 前两轮独立校验出现分歧（争议选项：{', '.join(disputed) or '全部'}）---\n"
            f"• 第 1 轮（联网检索与题库甄别）结论：{r1.answer}\n  依据：{r1.summary}\n  已检索信源：\n{src_txt}\n\n"
            f"• 第 2 轮（独立逻辑推演）结论：{r2.answer}\n  依据：{r2.summary}\n\n"
            "请针对争议选项做最终检索核实并按指定格式输出唯一明确答案。"
        )
        content, reasoning, cost = self._chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            enable_web_search=True,
        )
        sources = self._extract_sources(content)
        if not sources and not re.search(r"【参考信源】\s*[:：]?\s*无\b", content):
            sources = self._extract_sources(reasoning)
        ans = self._parse_option_answer(content, is_multi, valid_keys)
        summary = self._extract_section(content, "终审裁决依据") or self._compact_text(content, 240)
        return RoundTrace(
            round_num=3,
            mode="联网终审裁决",
            answer=ans,
            summary=summary,
            sources=sources[:4],
            latency_sec=cost,
        )

    # ------------------------------------------------------------------
    #  讨论区：基于课程画像与相邻同学真实发言的「合群性」单次生成
    # ------------------------------------------------------------------
    def generate_herd_discussion(
        self,
        profile: CourseProfile,
        chapter_name: str,
        topic_text: str,
        peer_samples: List[str],
    ) -> Dict[str, Any]:
        """参考相邻讨论样本的字数、段落与口吻，单次生成自然合群的原创讨论文本。"""
        clean_peers = [p.strip() for p in peer_samples if len(p.strip()) >= 15]
        if clean_peers:
            lengths = [len(p) for p in clean_peers]
            med_len = int(statistics.median(lengths))
            target_lo = max(60, int(med_len * 0.80))
            target_hi = max(target_lo + 30, min(320, int(med_len * 1.20)))
            multi_para_ratio = sum(1 for p in clean_peers if "\n" in p) / len(clean_peers)
            para_hint = "1～2 个自然段" if multi_para_ratio >= 0.3 else "单段连贯文字（不分段）"
            chosen_samples = clean_peers[:4]
            peer_block = "\n".join(
                f"样本{i}（{len(s)}字）：{s}" for i, s in enumerate(chosen_samples, 1)
            )
        else:
            med_len = 165
            target_lo, target_hi = 130, 195
            para_hint = "1～2 个自然段"
            peer_block = "（当前暂无相邻同学发言样本，请采用普通高校学生平实自然的课堂讨论口吻）"

        sys_prompt = build_discussion_system_prompt(profile)
        user_prompt = (
            f"课程：《{profile.canonical_name}》（章节：{chapter_name}）\n"
            f"学科背景：{profile.discipline_norms}\n"
            f"讨论题目：{topic_text}\n"
            f"【目标字数区间】：{target_lo}～{target_hi} 字（相邻同学中位约 {med_len} 字）\n"
            f"【段落格式要求】：{para_hint}\n\n"
            f"--- 相邻同学真实发言样本（仅供观察长度、格式与语气，勿抄袭内容）---\n{peer_block}"
        )

        content, _reasoning, cost = self._chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            enable_web_search=False,
        )
        cleaned = self._sanitize_plain_discussion(content)
        return {
            "reply_text": cleaned,
            "char_count": len(cleaned),
            "peer_median_len": med_len,
            "target_range": f"{target_lo}~{target_hi}",
            "latency_sec": round(cost, 2),
        }

    def rewrite_discussion_sensitive_words(
        self,
        *,
        original_text: str,
        banned_words: List[str],
        course_name: str = "",
    ) -> str:
        """调用轻量级 `deepseek-chat` 仅针对平台返回的敏感子串做局部同义替换，并在本地校验清零。"""
        if not self.available:
            raise AIError("自动替换敏感词需要配置 DEEPSEEK_API_KEY")

        clean_banned = [w.strip() for w in banned_words if w and w.strip()]
        if not clean_banned:
            return original_text

        sys_prompt = (
            "你是高校课堂讨论文本合规微调助手。用户提供的讨论回复因包含平台机械词库的敏感子串被拦截。\n"
            "请严格遵守以下微创修改准则：\n"
            "1. 仅对包含【命中敏感子串列表】的局部词语及跨字组合（例如因“一旦被透支”跨字包含“被透”，须将“被透支”整体替换为“受损消耗”）做温和、自然的书面同义替换；\n"
            "2. 修改后的全文中【绝对不能再出现】列表里的任何一个敏感词或连续子串；\n"
            "3. 未命中敏感词的其余句子、段落结构、学生平实口吻与总字数保持不变；\n"
            "4. 严禁使用任何 Markdown 符号（#、*、-、序号等），直接输出修改后的纯文本正文，不要输出任何解释或前后缀。"
        )

        current_text = original_text
        url = f"{self.base_url}/chat/completions"

        # 最多执行 2 次本地预检微调，确保发往平台前本地已知敏感子串 100% 清零
        for local_pass in range(1, 3):
            if self.stop_event.is_set():
                raise AIError("收到中断信号，已取消敏感词改写请求")

            still_in = [w for w in clean_banned if w in current_text]
            if not still_in and current_text != original_text:
                return current_text

            extra_warn = (
                f"\n注意：上一版文本中仍残留子串 {still_in}，请务必彻底替换包含这些子串的词组！"
                if local_pass > 1
                else ""
            )
            user_prompt = (
                f"课程：《{course_name or '当前课程'}》\n"
                f"【命中敏感子串列表（严禁残留）】：{clean_banned}{extra_warn}\n\n"
                f"【待微调原文本】：\n{current_text}"
            )
            payload: Dict[str, Any] = {
                "model": self.profile_model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 700,
            }

            t0 = time.monotonic()
            last_err: Optional[Exception] = None
            data: Optional[Dict[str, Any]] = None
            for attempt in range(1, 4):
                if self.stop_event.is_set():
                    raise AIError("收到中断信号，已取消敏感词改写请求")
                t0 = time.monotonic()
                try:
                    resp = self.session.post(
                        url, headers=self._headers(), json=payload, timeout=35
                    )
                    if resp.status_code == 429 and attempt < 3:
                        wait_s = 2.5 * attempt + random.uniform(0.2, 0.8)
                        warn(f"敏感词改写触发限流 (429)，退避 {wait_s:.1f}s 重试…")
                        self.stop_event.wait(wait_s)
                        continue
                    if resp.status_code != 200:
                        raise AIError(f"敏感词改写 HTTP {resp.status_code}: {resp.text[:240]}")
                    data = resp.json()
                    break
                except (requests.RequestException, ValueError) as exc:
                    last_err = exc
                    if attempt < 3 and not self.stop_event.is_set():
                        self.stop_event.wait(1.5 * attempt)
                        continue
                    raise AIError(f"调用 deepseek-chat 替换敏感词网络异常：{exc}") from exc

            if data is None:
                raise AIError(f"调用 deepseek-chat 替换敏感词失败：{last_err}")

            cost = time.monotonic() - t0
            self._record_usage(data.get("usage") or {})
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            candidate = self._sanitize_plain_discussion(str(msg.get("content") or ""))
            logger.debug(
                "敏感词微调 pass=%d 完成 (%.2fs, 字数 %d->%d)",
                local_pass, cost, len(current_text), len(candidate),
            )
            if candidate:
                current_text = candidate
            if not any(w in current_text for w in clean_banned):
                return current_text

        return current_text

    # ------------------------------------------------------------------
    #  文本清洗与答案解析辅助函数
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_option_answer(text: str, is_multi: bool, valid_keys: List[str]) -> str:
        allowed = {k.upper() for k in valid_keys} if valid_keys else {"A", "B", "C", "D", "E", "F"}
        patterns = [
            (r"【最终答案】\s*[:：]?\s*([A-Fa-f,\s、和与/]+)", 0),
            (
                r"^\s*(?:[#*•\-\d.]+\s*)*(?:【?最终答案】?|(?:本题|正确)?答案|最终结论)[*】]*\s*[:：]\s*([A-Fa-f,\s、和与/]+)",
                re.MULTILINE,
            ),
        ]
        for pat, flags in patterns:
            matches = list(re.finditer(pat, text, flags=flags))
            for m in reversed(matches):
                letters = sorted(
                    {ch.upper() for ch in re.findall(r"[A-Fa-f]", m.group(1)) if ch.upper() in allowed}
                )
                if letters:
                    return "".join(letters) if is_multi else letters[0]

        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if lines and re.fullmatch(
            r"[\s(\[【]*[A-Fa-f](?:[\s,，、和与/]*[A-Fa-f])*[\s)。.】\]]*", lines[-1]
        ):
            letters = sorted(
                {ch.upper() for ch in re.findall(r"[A-Fa-f]", lines[-1]) if ch.upper() in allowed}
            )
            if letters:
                return "".join(letters) if is_multi else letters[0]
        return ""

    @staticmethod
    def _extract_sources(text: str) -> List[SourceRef]:
        seen = set()
        out: List[SourceRef] = []
        normalized = re.sub(r"【参考信源】\s*[:：]?", "\n", text)
        for raw_line in normalized.splitlines():
            for seg in re.split(r"[；;]\s*(?=\S.*https?://)", raw_line):
                urls = _URL_RE.findall(seg)
                for u in urls:
                    u_clean = u.rstrip(".,;:!?`'\"）)】]")
                    if u_clean in seen:
                        continue
                    seen.add(u_clean)
                    title_part = seg.replace(u, "").strip(" -•*|\t:：[]()【】")
                    title = title_part[:80] if title_part else u_clean
                    out.append(SourceRef(title=title, url=u_clean))
        return out

    @staticmethod
    def _extract_section(text: str, header: str) -> str:
        pat = (
            rf"【{re.escape(header)}】\s*[:：]?\s*(.*?)"
            r"(?=\s*【(?:题库参考答案|规范与教材核验|检索依据|推演要点|终审裁决依据|参考信源|最终答案|选项核查|裁决结论)】|\n\s*【|$)"
        )
        m = re.search(pat, text, flags=re.DOTALL)
        if not m:
            return ""
        return " ".join(m.group(1).strip().split())[:320]

    @staticmethod
    def _compact_text(text: str, max_len: int = 240) -> str:
        cleaned = re.sub(r"【最终答案】.*", "", text, flags=re.DOTALL)
        return " ".join(cleaned.strip().split())[:max_len]

    @staticmethod
    def _sanitize_plain_discussion(text: str) -> str:
        t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        t = re.sub(r"^```.*?\n|\n```$", "", t, flags=re.DOTALL).strip()
        t = re.sub(r"\*\*(.*?)\*\*", r"\1", t)
        t = re.sub(r"^#+\s*", "", t, flags=re.MULTILINE)
        t = re.sub(r"^\s*[-*•]\s+", "", t, flags=re.MULTILINE)
        t = t.strip()
        # 仅当整段回复首尾被同一对引号完整包裹（且内部无提前闭合引号）时才剥离外层引号
        if (
            (t.startswith('"') and t.endswith('"') and t.count('"') == 2)
            or (t.startswith("'") and t.endswith("'") and t.count("'") == 2)
            or (t.startswith("“") and t.endswith("”") and "”" not in t[1:-1])
        ):
            t = t[1:-1].strip()
        paras = [p.strip() for p in re.split(r"\n\s*\n|\n", t) if p.strip()]
        return "\n".join(paras)
