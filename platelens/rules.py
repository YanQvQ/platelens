# ============================================
# PlateLens 车牌识别系统 - 车牌号规则层：规范化与结构校验
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-11-07
# @File   : platelens/rules.py
# ============================================

"""车牌号规则层：规范化与结构校验。

CRNN 直接输出字符序列，这里只做与「车牌编码规则」有关的确定性处理：

- 去掉车牌里不会出现的分隔符，全角转半角，字母统一大写；
- 按位置约束检查字符：第 1 位必须是省份简称，第 2 位必须是发牌机关字母
  （车牌不使用 I / O），其余位置只能是数字或字母；
- 返回规范化后的文本、对错标记与修正记录。

省份之间的字形混淆（例如「鄂 / 粤」）无法只凭规则区分——两块车牌结构都合法，
需要语言模型或车辆归属先验。规则层只把非法的、可以确定修正的字符改掉，
并把仍然可疑的结果标记为 ``valid=False``，供页面与 API 使用。
"""

from __future__ import annotations

from dataclasses import dataclass, field

PROVINCES = frozenset("京津冀晋蒙辽吉黑沪苏浙皖闽赣鲁豫鄂湘粤桂琼渝川贵云藏陕甘青宁新")
LETTERS = frozenset("ABCDEFGHJKLMNPQRSTUVWXYZ")   # 车牌不用 I / O
DIGITS = frozenset("0123456789")
SERIAL = LETTERS | DIGITS

# 车牌号里不会出现、但 OCR 容易混进来的字符
_SERIAL_FIXES = {"I": "1", "O": "0"}
_SEPARATORS = frozenset(" ·•.、-－_")
_FULLWIDTH = {
    **{chr(0xFF10 + i): str(i) for i in range(10)},
    **{chr(0xFF21 + i): chr(ord("A") + i) for i in range(26)},
    **{chr(0xFF41 + i): chr(ord("A") + i) for i in range(26)},
}


@dataclass
class PlateCheck:
    """一块车牌的规则校验结果。"""

    text: str
    valid: bool
    fixes: list[tuple[int, str, str]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.fixes)


def allowed_at(position: int) -> frozenset[str]:
    """该位置允许出现的字符集合；超出 8 位时返回空集（不再接受字符）。"""
    if position == 0:
        return PROVINCES
    if position == 1:
        return LETTERS
    if position < 8:
        return SERIAL
    return frozenset()


def normalize(text: str) -> str:
    """去掉分隔符、全角转半角、字母大写。"""
    chars = []
    for ch in text or "":
        if ch in _SEPARATORS:
            continue
        ch = _FULLWIDTH.get(ch, ch)
        chars.append(ch.upper())
    return "".join(chars)


def check(text: str) -> PlateCheck:
    """规范化并校验车牌号。

    可确定修正的只有「序号段里的 I / O」（车牌不使用这两个字母）：
    第 3 位起把 I 改成 1、O 改成 0。省份与发牌机关字母不做替换，
    因为替换会凭空改变车辆归属，宁可标记为 ``valid=False``。
    """
    normalized = normalize(text)
    fixes: list[tuple[int, str, str]] = []
    chars = list(normalized)

    for index in range(2, len(chars)):
        fixed = _SERIAL_FIXES.get(chars[index])
        if fixed is not None:
            fixes.append((index, chars[index], fixed))
            chars[index] = fixed

    result = "".join(chars)
    valid = _is_structurally_valid(result)
    return PlateCheck(text=result, valid=valid, fixes=fixes)


def is_valid(text: str) -> bool:
    return _is_structurally_valid(normalize(text))


def _is_structurally_valid(text: str) -> bool:
    """省份简称 + 发牌机关字母 + 5 / 6 位序号（7 位普通牌 / 8 位新能源牌）。"""
    if not 7 <= len(text) <= 8:
        return False
    if text[0] not in PROVINCES or text[1] not in LETTERS:
        return False
    return all(ch in SERIAL for ch in text[2:])
