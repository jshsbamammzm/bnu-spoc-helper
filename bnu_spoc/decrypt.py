# -*- coding: utf-8 -*-
"""雨课堂 / 北师大 SPOC 课后习题动态 WebFont 双层混合破译模块（v3）：

原理与两级架构说明：
1. 第一级（主力，零误差毫秒级）：`glyf` 矢量轮廓精确查表
   - 北师大 SPOC 下发的 `exam_font_*.ttf` 基于 `Source Han Sans SC VF (v2.004)` 动态子集化并打乱 `cmap`。
   - 将加密字体与本地基准字库统一实例化至 `wght=400` 并做标准二进制坐标舍入后，直接提取 `glyf`
     几何轮廓元组 `(轮廓数, 端点序列, 坐标序列, 标志位)` 计算 SHA-1 精确查表。
   - 无需图像栅格化，彻底免疫 `textbbox` 亚像素取整导致的 1px 偏移（如“则”、“封”）及横竖比形变，
     命中置信度恒为 `1.000`，单章 880+ 字形破译耗时 `< 0.2s`。
2. 第二级（兜底，抗微扰容错）：`±1px` 平移容错位图 IoU + `Top1 - Top2` 区分度判据
   - 若未来平台升级字库小版本或对矢量控制点注入微扰导致第一级未命中，自动按需加载 `48×48` 等比例字模库；
   - 对初筛 Top-10 候选执行 `dx, dy ∈ {-1, 0, +1}` 微平移最大交并比校准，消除 1px 栅格化抖动；
   - 仅当 `Top1_IoU < 0.58`，或 `Top1_IoU < 0.75 且 (Top1_IoU - Top2_IoU) < 0.08`（存在真实形近字混淆风险）
     时才标记低置信度拦截告警，彻底消除高区分度字符的假阳性误拦。
"""

from __future__ import annotations

import hashlib
import html as html_lib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from .logger import get_logger, warn

logger = get_logger("decrypt")

ENCRYPTED_SPAN_RE = re.compile(
    r'<span[^>]*class=["\'][^"\']*xuetangx-com-encrypted-font[^"\']*["\'][^>]*>(.*?)</span>',
    re.DOTALL,
)

# 标准思源黑体可变字体候选下载地址（仅首次运行下载一次并永久缓存在 data/font_cache/）
REFERENCE_FONT_URLS = [
    "https://raw.githubusercontent.com/MuWinds/yuketangHelperBUU/main/SourceHanSansSC-VF.ttf",
    "https://github.com/adobe-fonts/source-han-sans/raw/release/Variable/TTF/SourceHanSansSC-VF.ttf",
    "https://github.com/adobe-fonts/source-han-sans/raw/release/Variable/OTF/SourceHanSansSC-VF.otf",
]

_RENDER_CANVAS = 96
_NORM_SIZE = 48
_TARGET_WEIGHT = 400


def html_to_plain_text(raw_html: str) -> str:
    """纯标准库将富文本 HTML 转为干净明文（保留合理换行/空格，无需 bs4）。"""
    if not raw_html:
        return ""
    txt = re.sub(r"<!--.*?-->", "", raw_html, flags=re.DOTALL)
    txt = re.sub(r"<br\s*/?>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"</p\s*>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = html_lib.unescape(txt)
    lines = [" ".join(line.split()) for line in txt.splitlines()]
    return "\n".join(line for line in lines if line).strip()


class FontDecryptor:
    """基于「一级 glyf 矢量精确查表 + 二级平移容错位图 IoU 兜底」的动态字体破译器。"""

    def __init__(self, cache_dir: Path, bypass_proxy_for_spoc: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bypass_proxy_for_spoc = bypass_proxy_for_spoc
        self._lock = threading.Lock()

        # 按 font_url 缓存: (char_map, iou_scores, margin_scores, ambiguous_set)
        self._url_maps: Dict[
            str, Tuple[Dict[str, str], Dict[str, float], Dict[str, float], set[str]]
        ] = {}
        self.char_map: Dict[str, str] = {}
        self.iou_scores: Dict[str, float] = {}
        self.margin_scores: Dict[str, float] = {}
        self.ambiguous_chars: set[str] = set()

        self._ref_font_path: Optional[Path] = None
        # 第一级：glyf 矢量轮廓 SHA-1 -> 标准汉字
        self._ref_vector_map: Optional[Dict[str, str]] = None
        # 第二级（按需懒加载）：48×48 位图矩阵
        self._ref_chars: Optional[List[str]] = None
        self._ref_flat: Optional[Any] = None  # np.ndarray shape (N, 2304), float32
        self._ref_sums: Optional[Any] = None  # np.ndarray shape (N,), float32

    def load_from_url(self, font_url: str) -> bool:
        """下载加密 `.ttf` 并构建字符还原字典（内置内存与磁盘缓存）。"""
        if not font_url:
            return False
        with self._lock:
            if font_url in self._url_maps:
                (
                    self.char_map,
                    self.iou_scores,
                    self.margin_scores,
                    self.ambiguous_chars,
                ) = self._url_maps[font_url]
                return True

        # 强制校园网/国内直连下载 fe-static-yuketang.yuketang.cn 字体文件
        sess = requests.Session()
        if self.bypass_proxy_for_spoc:
            sess.trust_env = False
            sess.proxies = {"http": "", "https": ""}

        try:
            resp = sess.get(font_url, timeout=15)
            resp.raise_for_status()
            font_bytes = resp.content
        except requests.RequestException as exc:
            warn(f"下载加密字体失败 ({font_url})：{exc}")
            return False

        with self._lock:
            ok_flag = self._build_map_from_bytes(font_bytes, font_url)
            if ok_flag:
                self._url_maps[font_url] = (
                    dict(self.char_map),
                    dict(self.iou_scores),
                    dict(self.margin_scores),
                    set(self.ambiguous_chars),
                )
            return ok_flag

    def decrypt_html(self, raw_html: str) -> Tuple[str, List[Tuple[str, str, float]]]:
        """解密 HTML 中 `<span class="xuetangx-com-encrypted-font">` 包裹的乱码字符。

        返回 `(解密后的 HTML, 真实低置信度歧义字符告警列表 [(原字, 还原字, IoU), ...])`。
        """
        if not raw_html or not self.char_map:
            return raw_html, []

        low_conf: List[Tuple[str, str, float]] = []

        def _repl(match: re.Match) -> str:
            inner = html_lib.unescape(match.group(1))
            out_chars: List[str] = []
            for ch in inner:
                if ch in self.char_map:
                    real_ch = self.char_map[ch]
                    if ch in self.ambiguous_chars:
                        iou = self.iou_scores.get(ch, 0.0)
                        low_conf.append((ch, real_ch, iou))
                    out_chars.append(real_ch)
                else:
                    out_chars.append(ch)
            return "".join(out_chars)

        decrypted = ENCRYPTED_SPAN_RE.sub(_repl, raw_html)
        return decrypted, low_conf

    # ------------------------------------------------------------------
    #  内部：双层混合字形还原（Level 1 glyf 矢量直连 + Level 2 容错 IoU）
    # ------------------------------------------------------------------
    @staticmethod
    def _glyph_vector_sha1(glyf_table: Any, glyph_name: str) -> Optional[str]:
        """提取单个字形的标准化矢量轮廓几何特征并计算 SHA-1。"""
        if not glyph_name or glyph_name not in glyf_table:
            return None
        g = glyf_table[glyph_name]
        if g.numberOfContours > 0:
            payload = (
                g.numberOfContours,
                tuple(g.endPtsOfContours),
                tuple(g.coordinates),
                tuple(g.flags),
            )
        elif g.isComposite():
            coords, end_pts, flags = g.getCoordinates(glyf_table)
            payload = (-1, tuple(end_pts), tuple(coords), tuple(flags))
        else:
            return None
        return hashlib.sha1(repr(payload).encode("ascii")).hexdigest()

    @staticmethod
    def _shifted_iou(bmp_a: Any, bmp_b: Any) -> float:
        """在 dx, dy ∈ {-1, 0, +1} 范围内计算两个 48×48 二值字模的最大平移容错 IoU。"""
        import numpy as np

        h, w = bmp_a.shape
        best = 0.0
        for dy in (-1, 0, 1):
            a_y0, a_y1 = max(0, dy), min(h, h + dy)
            b_y0, b_y1 = max(0, -dy), min(h, h - dy)
            for dx in (-1, 0, 1):
                a_x0, a_x1 = max(0, dx), min(w, w + dx)
                b_x0, b_x1 = max(0, -dx), min(w, w - dx)
                sub_a = bmp_a[a_y0:a_y1, a_x0:a_x1]
                sub_b = bmp_b[b_y0:b_y1, b_x0:b_x1]
                inter = int(np.logical_and(sub_a, sub_b).sum())
                if inter == 0:
                    continue
                # 未重叠边缘的墨迹仍计入并集，保证严格的全局交并比语义
                union = int(bmp_a.sum()) + int(bmp_b.sum()) - inter
                if union > 0:
                    score = inter / union
                    if score > best:
                        best = score
        return best

    def _build_map_from_bytes(self, font_bytes: bytes, font_url: str) -> bool:
        from fontTools.ttLib import TTFont
        from fontTools.varLib import instancer

        t0 = time.monotonic()
        if not self._ensure_reference_vector_map() or not self._ref_vector_map:
            return False

        raw_font = TTFont(io.BytesIO(font_bytes))
        raw_cmap = dict(raw_font.getBestCmap() or {})
        if not raw_cmap:
            warn(f"加密字体 cmap 为空：{font_url}")
            return False

        # 实例化至 wght=400 并通过内存二进制流重读，确保坐标整数化舍入与基准字库 100% 一致
        try:
            inst_mem = instancer.instantiateVariableFont(raw_font, {"wght": _TARGET_WEIGHT})
            buf = io.BytesIO()
            inst_mem.save(buf)
            buf.seek(0)
            inst_font = TTFont(buf)
        except Exception as exc:
            logger.debug("可变字体实例化回退原始字体：%s", exc)
            inst_font = raw_font

        cmap = dict(inst_font.getBestCmap() or {})
        glyf_table = inst_font["glyf"] if "glyf" in inst_font else None

        new_map: Dict[str, str] = {}
        new_scores: Dict[str, float] = {}
        new_margins: Dict[str, float] = {}
        new_ambiguous: set[str] = set()
        missed_codes: List[int] = []

        # ── 第一级：glyf 矢量轮廓 SHA-1 零误差精确匹配 ──
        vec_hits = 0
        for code, gname in cmap.items():
            if code < 0x80:
                continue
            ch = chr(code)
            if glyf_table is not None:
                digest = self._glyph_vector_sha1(glyf_table, gname)
                if digest and digest in self._ref_vector_map:
                    new_map[ch] = self._ref_vector_map[digest]
                    new_scores[ch] = 1.0
                    new_margins[ch] = 1.0
                    vec_hits += 1
                    continue
            missed_codes.append(code)

        # ── 第二级（仅当第一级存在未命中字形时按需启用）：平移容错位图 IoU + 区分度校验 ──
        fallback_hits = 0
        if missed_codes:
            import numpy as np

            logger.info(
                "存在 %d 个字形未命中一级矢量表，自动启用二级平移容错位图 IoU 兜底…",
                len(missed_codes),
            )
            if self._ensure_reference_matrix() and self._ref_flat is not None and self._ref_chars is not None:
                ref_flat = self._ref_flat
                ref_sums = self._ref_sums
                ref_chars = self._ref_chars

                tmp_fd, tmp_path = tempfile.mkstemp(suffix=".ttf")
                os.close(tmp_fd)
                try:
                    inst_font.save(tmp_path)
                    for code in missed_codes:
                        ch = chr(code)
                        bmp = self._render_normalized_bitmap(tmp_path, ch)
                        if bmp is None:
                            continue
                        vec = bmp.reshape(-1).astype(np.float32)
                        vec_sum = float(vec.sum())
                        if vec_sum <= 0:
                            continue

                        inter = ref_flat @ vec
                        union = ref_sums + vec_sum - inter
                        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

                        # 取初筛前 10 候选做 ±1px 微平移最大 IoU 校准
                        top_k = np.argsort(iou)[::-1][:10]
                        refined: List[Tuple[float, str]] = []
                        for cand_idx in top_k:
                            cand_bmp = ref_flat[int(cand_idx)].reshape(_NORM_SIZE, _NORM_SIZE).astype(np.uint8)
                            s_iou = self._shifted_iou(bmp, cand_bmp)
                            refined.append((s_iou, ref_chars[int(cand_idx)]))
                        refined.sort(key=lambda x: x[0], reverse=True)

                        best_iou, best_char = refined[0]
                        second_iou = refined[1][0] if len(refined) > 1 else 0.0
                        margin = best_iou - second_iou

                        if best_iou >= 0.45:
                            new_map[ch] = best_char
                            new_scores[ch] = best_iou
                            new_margins[ch] = margin
                            fallback_hits += 1

                            # 仅在绝对 IoU 极低或与第二候选分差过小时判定为真实歧义告警
                            if best_iou < 0.58 or (best_iou < 0.75 and margin < 0.08):
                                new_ambiguous.add(ch)
                                logger.warning(
                                    "字形二级兜底存在混淆风险：enc=%s -> dec=%s | Top1_IoU=%.3f | Top2=%s(%.3f) | Margin=%.3f",
                                    ch,
                                    best_char,
                                    best_iou,
                                    refined[1][1] if len(refined) > 1 else "?",
                                    second_iou,
                                    margin,
                                )
                            else:
                                logger.debug(
                                    "字形二级兜底高区分度还原：enc=%s -> dec=%s | IoU=%.3f | Margin=+%.3f",
                                    ch,
                                    best_char,
                                    best_iou,
                                    margin,
                                )
                finally:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

        self.char_map = new_map
        self.iou_scores = new_scores
        self.margin_scores = new_margins
        self.ambiguous_chars = new_ambiguous

        elapsed = time.monotonic() - t0
        if new_scores:
            vals = list(new_scores.values())
            logger.info(
                "字体解密字典构建完成（耗时 %.2fs）：共 %d 字形（一级矢量精确命中 %d | 二级位图兜底 %d | 歧义告警 %d）"
                " | 平均置信度=%.3f | 最低置信度=%.3f",
                elapsed,
                len(new_map),
                vec_hits,
                fallback_hits,
                len(new_ambiguous),
                sum(vals) / len(vals),
                min(vals),
            )
        return bool(new_map)

    def _ensure_reference_vector_map(self) -> bool:
        """加载或构建标准思源黑体 (wght=400) CJK 矢量轮廓 SHA-1 索引表。"""
        if self._ref_vector_map is not None:
            return True

        json_cache = self.cache_dir / "source_han_sans_wght400_glyf_sha1_v1.json"
        if json_cache.is_file():
            try:
                self._ref_vector_map = json.loads(json_cache.read_text(encoding="utf-8"))
                logger.debug("已从本地缓存加载一级矢量索引表：%d 个汉字", len(self._ref_vector_map))
                return bool(self._ref_vector_map)
            except Exception as exc:
                logger.warning("读取一级矢量缓存失败，准备重新构建：%s", exc)

        ref_font = self._ensure_reference_font_file()
        if ref_font is None:
            return False

        from fontTools.ttLib import TTFont

        logger.info("首次初始化：正在提取标准思源黑体 glyf 矢量轮廓索引表（约 1.5 秒）…")
        ttf = TTFont(str(ref_font))
        cmap = ttf.getBestCmap() or {}
        glyf_table = ttf["glyf"]

        vec_map: Dict[str, str] = {}
        for cp in range(0x4E00, 0x9FA6):
            gname = cmap.get(cp)
            if not gname:
                continue
            digest = self._glyph_vector_sha1(glyf_table, gname)
            if digest and digest not in vec_map:
                vec_map[digest] = chr(cp)

        if not vec_map:
            warn("构建标准思源黑体矢量轮廓索引表结果为空")
            return False

        json_cache.write_text(json.dumps(vec_map, ensure_ascii=False), encoding="utf-8")
        self._ref_vector_map = vec_map
        logger.info("标准思源黑体一级矢量索引表已缓存至：%s（共 %d 汉字）", json_cache, len(vec_map))
        return True

    def _ensure_reference_matrix(self) -> bool:
        """按需加载二级 48×48 等比例二值字模库（仅在一级矢量表未完全命中时调用）。"""
        import numpy as np

        if self._ref_chars is not None and self._ref_flat is not None:
            return True

        npz_path = self.cache_dir / "source_han_sans_wght400_cjk_v2.npz"
        if npz_path.is_file():
            try:
                data = np.load(npz_path, allow_pickle=False)
                chars_str = str(data["chars_str"])
                bitmaps = data["bitmaps"]  # (N, 288) packed uint8 bits
                unpacked = np.unpackbits(bitmaps, axis=1)[:, : _NORM_SIZE * _NORM_SIZE].astype(np.float32)
                self._ref_chars = list(chars_str)
                self._ref_flat = unpacked
                self._ref_sums = unpacked.sum(axis=1)
                logger.debug("已从本地缓存加载二级位图字模库：%d 个汉字", len(self._ref_chars))
                return True
            except Exception as exc:
                logger.warning("读取字模缓存失败，准备重新生成：%s", exc)

        ref_font = self._ensure_reference_font_file()
        if ref_font is None:
            return False

        logger.info("首次初始化：正在预渲染标准思源黑体二级位图字模库（仅首次耗时约 15 秒）…")
        chars: List[str] = []
        rows: List[Any] = []

        for cp in range(0x4E00, 0x9FA6):
            ch = chr(cp)
            bmp = self._render_normalized_bitmap(str(ref_font), ch)
            if bmp is not None:
                chars.append(ch)
                rows.append(bmp.reshape(-1))

        if not rows:
            warn("思源黑体字模库渲染结果为空")
            return False

        mat = np.stack(rows).astype(np.uint8)
        packed = np.packbits(mat, axis=1)
        np.savez_compressed(
            npz_path,
            chars_str=np.array("".join(chars)),
            bitmaps=packed,
        )

        mat_f32 = mat.astype(np.float32)
        self._ref_chars = chars
        self._ref_flat = mat_f32
        self._ref_sums = mat_f32.sum(axis=1)
        logger.info("标准思源黑体二级位图字模库已缓存至：%s（共 %d 字符）", npz_path, len(chars))
        return True

    def _ensure_reference_font_file(self) -> Optional[Path]:
        if self._ref_font_path and self._ref_font_path.is_file():
            return self._ref_font_path

        inst_path = self.cache_dir / "SourceHanSansSC-wght400.ttf"
        if inst_path.is_file():
            self._ref_font_path = inst_path
            return inst_path

        from fontTools.ttLib import TTFont
        from fontTools.varLib import instancer

        raw_bytes: Optional[bytes] = None
        for trust_env in (True, False):
            sess = requests.Session()
            sess.trust_env = trust_env
            if not trust_env:
                sess.proxies = {"http": "", "https": ""}
            for url in REFERENCE_FONT_URLS:
                try:
                    logger.info("首次运行：正在下载标准思源黑体参考字库 (%s, proxy=%s)…", url.split("/")[-1], trust_env)
                    r = sess.get(url, timeout=90)
                    if r.status_code == 200 and len(r.content) > 1_000_000:
                        raw_bytes = r.content
                        break
                except requests.RequestException as exc:
                    logger.debug("下载参考字体候选源失败 (%s): %s", url, exc)
            if raw_bytes is not None:
                break

        if raw_bytes is None:
            warn("无法下载标准思源黑体参考字库，请检查网络连接或手动将 SourceHanSansSC-VF.ttf 放入 data/font_cache/")
            return None

        vf = TTFont(io.BytesIO(raw_bytes))
        inst = instancer.instantiateVariableFont(vf, {"wght": _TARGET_WEIGHT})
        inst.save(str(inst_path))
        self._ref_font_path = inst_path
        return inst_path

    @staticmethod
    def _render_normalized_bitmap(font_path: str, ch: str) -> Optional[Any]:
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np

        img = Image.new("L", (_RENDER_CANVAS, _RENDER_CANVAS), 255)
        draw = ImageDraw.Draw(img)
        try:
            fnt = ImageFont.truetype(font_path, int(_RENDER_CANVAS * 0.78))
        except Exception:
            return None

        bbox = draw.textbbox((0, 0), ch, font=fnt)
        if not bbox or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return None

        draw.text((-bbox[0] + 4, -bbox[1] + 4), ch, fill=0, font=fnt)
        arr = np.asarray(img) < 128
        ys, xs = np.where(arr)
        if len(xs) == 0 or len(ys) == 0:
            return None

        h, w = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
        sub = (arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] * 255).astype(np.uint8)
        scale = min((_NORM_SIZE - 4) / max(w, 1), (_NORM_SIZE - 4) / max(h, 1))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = Image.fromarray(sub).resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("L", (_NORM_SIZE, _NORM_SIZE), 0)
        canvas.paste(resized, ((_NORM_SIZE - nw) // 2, (_NORM_SIZE - nh) // 2))
        return (np.asarray(canvas) >= 128).astype(np.uint8)
