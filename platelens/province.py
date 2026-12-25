# ============================================
# PlateLens 车牌识别系统 - 省份简称候选重打分
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-11-07
# @File   : platelens/province.py
# ============================================

"""省份简称候选重打分。

CRNN 的贪心 CTC 解码每个时间步只保留 top1，遇到「鄂 / 粤」这类字形相近的
省简称时，正确候选在解码阶段就被丢掉了。本模块不重训模型，只做两件事：

1. 从本地车牌标签统计先验：``P(省份)`` 与 ``P(第二位字母 | 省份)``；
2. 在已知混淆对之间重新打分，且只在 CTC 分差很小时才允许替换，
   避免先验压过模型本身。

先验表缓存到 ``outputs/province_prior.json``，首次使用时按顺序从
``data/rec/labels/train.tsv``、``val.tsv``、``data/external/CBLPRD-330k/plate_labels/lpr.txt``
构建；本地没有任何标签时直接跳过重打分。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from . import config, rules
from .rules import LETTERS, PROVINCES

# 已确认的字形混淆对：只在这些省之间允许替换，避免先验乱改正常结果
CONFUSION_PAIRS = (
    frozenset({"鄂", "粤"}),
    frozenset({"湘", "皖"}),
    frozenset({"苏", "新"}),
)

# 平滑系数与打分权重（数值偏保守，宁可少改也不误改）
_SMOOTH = 0.5
_LAMBDA_PROVINCE = 0.35     # 省份先验权重
_MU_LETTER = 0.80           # 第二位字母条件先验权重
_MAX_CTC_GAP = 0.7          # 仅当 top1 与候选的 CTC 对数概率差 ≤ 该值才允许替换
_MIN_SCORE_GAIN = 0.15      # 重打分后需领先原结果的最小幅度

_LABEL_SOURCES = (
    # 优先用识别训练集：31 省均衡，不会被采集地（例如粤牌偏多）带偏
    config.REC_DIR / "labels" / "train.tsv",
    config.REC_DIR / "labels" / "val.tsv",
    config.DATA_DIR / "external" / "CBLPRD-330k" / "plate_labels" / "lpr.txt",
)


@dataclass(frozen=True)
class Choice:
    """重打分结果。``logprob`` 为采纳候选的 CTC 对数概率，``None`` 表示未替换。"""

    text: str
    logprob: float | None = None


def confusable(a: str, b: str) -> bool:
    """两个省简称是否属于同一已知混淆对。"""
    return any(a in pair and b in pair for pair in CONFUSION_PAIRS)


def load_prior(path: Path | str | None = None) -> dict | None:
    """读取缓存的先验表；缓存不存在时从本地标签构建并写回。"""
    target = Path(path or config.PROVINCE_PRIOR_PATH)
    if target.exists():
        try:
            with open(target, encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError):
            return None
    prior = build_prior()
    if prior is None:
        return None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(prior, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass
    return prior


def _portable_path(path: Path | str) -> str:
    """缓存里记录相对项目根目录的路径，避免把本机绝对路径写进生成物。"""
    try:
        return Path(path).resolve().relative_to(config.ROOT_DIR).as_posix()
    except ValueError:
        return str(path)


def build_prior() -> dict | None:
    """从第一个可用的本地标签文件构建先验表。"""
    source = next((path for path in _LABEL_SOURCES if path.exists()), None)
    if source is None:
        return None
    return build_prior_from(source)


def build_prior_from(path: Path | str) -> dict | None:
    """从「文件名 + 车牌号」逐行的标签文件统计先验。

    同时接受空白分隔的 ``lpr.txt`` 与制表符分隔的 ``train.tsv``。
    """
    province_counts = {code: 0 for code in PROVINCES}
    letter_counts = {code: {letter: 0 for letter in LETTERS} for code in PROVINCES}
    total = 0
    with open(path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 2:
                continue
            text = rules.normalize(parts[-1])
            if len(text) < 2 or text[0] not in PROVINCES or text[1] not in LETTERS:
                continue
            province_counts[text[0]] += 1
            letter_counts[text[0]][text[1]] += 1
            total += 1
    if total == 0:
        return None

    province_total = total + _SMOOTH * len(PROVINCES)
    province_prob = {
        code: (count + _SMOOTH) / province_total for code, count in province_counts.items()
    }
    letter_prob: dict[str, dict[str, float]] = {}
    for code, counts in letter_counts.items():
        base = sum(counts.values()) + _SMOOTH * len(LETTERS)
        letter_prob[code] = {letter: (count + _SMOOTH) / base for letter, count in counts.items()}
    return {
        "source": _portable_path(path),
        "total": total,
        "province": province_prob,
        "letter_given_province": letter_prob,
    }


def resolve(text: str, candidates: list[tuple[str, float]], prior: dict | None) -> Choice:
    """在混淆对之间按先验重打分。

    ``text`` 为规则层规范化后的车牌号，``candidates`` 为解码阶段保留的
    省份候选及其 CTC 对数概率。只有同时满足以下条件才替换：

    1. 候选与原结果属于同一已知混淆对；
    2. 两者 CTC 对数概率差不超过 ``_MAX_CTC_GAP``；
    3. 重打分后至少领先 ``_MIN_SCORE_GAIN``。
    """
    if not prior or len(text) < 2:
        return Choice(text)
    top1 = text[0]
    letter = text[1]
    if top1 not in PROVINCES:
        return Choice(text)

    pool = {code for code, _ in candidates if code in PROVINCES and confusable(top1, code)}
    pool.add(top1)
    if len(pool) < 2:
        return Choice(text)

    logprob = {code: value for code, value in candidates if code in pool}
    if top1 not in logprob:
        return Choice(text)

    def score(code: str) -> float:
        value = logprob[code]
        value += _LAMBDA_PROVINCE * math.log(max(prior["province"].get(code, 0.0), 1e-9))
        letter_prob = prior["letter_given_province"].get(code, {}).get(letter)
        if letter_prob:
            value += _MU_LETTER * math.log(max(letter_prob, 1e-9))
        return value

    best = max(pool, key=score)
    if best == top1:
        return Choice(text)
    if logprob[top1] - logprob[best] > _MAX_CTC_GAP:
        return Choice(text)
    if score(best) - score(top1) < _MIN_SCORE_GAIN:
        return Choice(text)
    return Choice(best + text[1:], logprob[best])
