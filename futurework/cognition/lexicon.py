"""
肯定/否定语义词表（单一来源 Single Source of Truth）。

人机自然交互中有两处需要"肯定/否定"判断，但语义强度完全不同：

1. **极性检测**（融合层点头/摇头仲裁）：子串匹配。用户说"确认执行吧"
   含肯定词即视为肯定极性——这里关心的是"倾向"而非"完整指令"；
2. **授权判定**（安全闸门）：整句匹配。只有当**整句话就是一个授权词**
   时才算明确授权——把"打开确认对话框"误判成授权是安全事故。

两套词表刻意分开维护但放在同一处，避免历史上"改了一处忘了另一处"的
分叉问题（与 SafetyPolicy/inspect_command 的教训同源）。

极性检测（:func:`polarity_of`）的四步模型：

1. **命中边界**：英文极性词按整词匹配（否则 token→ok、know→no、eyes→yes
   都会误命中）；中文单字极性词处在已知的非极性复合词里时不算命中
   （"运行测试"的"行"不是同意，"还是打开吧"的"是"不是肯定）；
2. **否定辖域**：极性词被否定前缀紧邻修饰则极性翻转，且该前缀被辖域
   吸收——"别停"里的"别"是在否定"停"，本身不再是一张独立的反对票；
3. **否定之否定**：固定搭配（"没错""不错"）整体声明为肯定区间；
4. **混合态一律 None**：把歧义当肯定是安全事故的温床，正负证据
   同时存在时交由追问。
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 极性检测词表：子串匹配（融合层点头/摇头仲裁用）
# ---------------------------------------------------------------------------
AFFIRM_WORDS = (
    "是", "对", "好", "可以", "行", "嗯", "确认", "确定", "没错", "同意",
    "批准", "通过", "就这样", "执行吧",
    "yes", "ok", "okay", "confirm", "sure", "approve", "do it", "go ahead",
)
DENY_WORDS = (
    "不", "别", "停", "取消", "撤销", "不要", "算了", "错", "拒绝", "否",
    "no", "nope", "stop", "cancel", "undo", "don't", "never", "reject",
)

# ---------------------------------------------------------------------------
# 授权判定词表：整句匹配（安全闸门用）
# ---------------------------------------------------------------------------
AFFIRM_EXACT = frozenset({
    "是", "对", "好", "好的", "行", "嗯", "确认", "确定", "可以", "没错",
    "同意", "就这样", "执行", "继续", "执行吧", "继续吧",
    "yes", "ok", "okay", "sure", "confirm", "do it", "go ahead", "proceed",
})
DENY_EXACT = frozenset({
    "不", "不是", "不用", "不要", "别", "不行", "算了", "取消", "停", "停下",
    "no", "nope", "don't", "stop", "cancel",
})

# 归一化用的尾部标点（strip 后再做整句比较）
_TRAILING_PUNCT = "。.!！,，?？ "


# 否定之否定的固定搭配：整体是一个肯定区间
# （"没错" = 错的否定 = 对；"not bad"、"不错" 同理）
_AFFIRM_FIXED = ("没错", "不错", "没问题", "not bad", "no problem")

# 否定前缀，匹配时取最长（"不要取消"的否定辖域是"不要"整体）。
# "n't " 覆盖 don't / can't / won't——"don't stop" 是"别停"而不是"停"。
_NEG_PREFIXES = tuple(sorted((
    "不要太", "不太", "不怎么", "不那么", "不是很",
    "不要", "不用", "不必", "不能", "不可", "不会", "不许", "不再", "别再",
    "not ", "n't ", "non-", "un-",
    "不", "没", "别", "无", "勿", "莫",
), key=len, reverse=True))

# 单字极性词的复合词邻居：(左邻字, 右邻字)。任一邻居命中，这个字就
# 不再是极性词——"特别行"里的"别"是"特别"的一部分，既不是反对票，
# 也不是在否定后面的"行"。
_NON_POLARITY_NEIGHBOURS: Dict[str, Tuple[str, str]] = {
    #        左邻                          右邻
    "是": ("还但于就正总反倒非仅只明系如实装", "否"),
    "对": ("面比相绝针校", "应待方话手象偶策着"),
    "好": ("像爱友正刚最良美偏恰只", "处奇观感像"),
    "行": ("运执进流通银平同自另横总爬步", "李程政列业距踪为员人区星"),
    "错": ("交", "误开乱综"),
    "否": ("是", "则"),
    "别": ("特区分差类性级告离派判辨", "名墅处人的"),
}


def _compile(word: str) -> re.Pattern:
    body = re.escape(word)
    if word.isascii():
        # 英文按整词匹配；撇号算词的一部分（don't）
        return re.compile(rf"(?<![a-z']){body}(?![a-z])")
    return re.compile(body)


_PATTERNS: Dict[str, re.Pattern] = {
    word: _compile(word) for word in (*AFFIRM_WORDS, *DENY_WORDS, *_AFFIRM_FIXED)
}


def _find_all(text: str, word: str) -> List[Tuple[int, int]]:
    return [m.span() for m in _PATTERNS[word].finditer(text)]


def _in_compound(word: str, text: str, start: int, end: int) -> bool:
    """单字极性词是否处在非极性复合词里（"运行"的"行"）。"""
    neighbours = _NON_POLARITY_NEIGHBOURS.get(word)
    if neighbours is None:
        return False
    left, right = neighbours
    return (start > 0 and text[start - 1] in left) or (end < len(text) and text[end] in right)


def _neg_prefix(text: str, start: int) -> Optional[str]:
    """极性词前紧邻的否定前缀（取最长）；不在否定辖域内则返回 None。"""
    before = text[:start]
    for prefix in _NEG_PREFIXES:
        if not before.endswith(prefix):
            continue
        # "特别行"：这个"别"是"特别"的一部分，不是否定
        left = _NON_POLARITY_NEIGHBOURS.get(prefix, ("", ""))[0]
        if len(before) > len(prefix) and before[-len(prefix) - 1] in left:
            continue
        return prefix
    return None


def polarity_of(text: str) -> Optional[str]:
    """
    判定语句的语义极性（子串匹配 + 否定辖域翻转）。

    :returns: ``"affirm"`` / ``"deny"``；无法判定时返回 ``None``。

    四步模型（详见模块文档）：

    1. **命中边界**：英文整词匹配；中文单字极性词在复合词里不算命中；
    2. **否定辖域**：被否定前缀修饰的极性词极性翻转，前缀被吸收而不再是
       独立证据——"不好"（肯定词被否定）→否定；"别停"（否定词被否定）
       →肯定；"不好但也没错"里区间外的对冲证据仍参与混合判定；
    3. **否定之否定**："没错""不错"按位置声明为肯定区间；
    4. **同权投票**：翻转后只剩同向命中则取该极性；正负混存按歧义
       保守处理（返回 ``None`` 交由追问）。
    """
    if not text:
        return None
    lowered = text.lower().replace("’", "'")

    # ---- 步骤 1/3：固定搭配声明肯定区间；收集区间外的命中 ----
    claimed = [span for fixed in _AFFIRM_FIXED for span in _find_all(lowered, fixed)]

    def _claimed(start: int, end: int) -> bool:
        return any(cs < end and start < ce for cs, ce in claimed)

    def _collect(words: Tuple[str, ...]) -> List[Tuple[int, int]]:
        return [
            (start, end)
            for word in words
            for start, end in _find_all(lowered, word)
            if not _claimed(start, end) and not _in_compound(word, lowered, start, end)
        ]

    # ---- 步骤 2：否定辖域 —— 翻转极性并吸收前缀 ----
    absorbed: List[Tuple[int, int]] = []
    votes_affirm: List[Tuple[int, int]] = []
    votes_deny: List[Tuple[int, int]] = []

    def _cast(same: List[Tuple[int, int]], flipped: List[Tuple[int, int]], start: int, end: int) -> None:
        prefix = _neg_prefix(lowered, start)
        if prefix is None:
            same.append((start, end))
        else:
            flipped.append((start, end))
            absorbed.append((start - len(prefix), start))

    for start, end in _collect(AFFIRM_WORDS):
        _cast(votes_affirm, votes_deny, start, end)
    for start, end in _collect(DENY_WORDS):
        _cast(votes_deny, votes_affirm, start, end)

    def _absorbed(start: int, end: int) -> bool:
        return any(s < end and start < e for s, e in absorbed)

    # ---- 步骤 4：同权投票 ----
    # 固定搭配的肯定声明与翻转后的命中同权：
    # "没错"单独出现 → 肯定；"不好但也没错" → 两票对冲 → 歧义
    has_affirm = bool(claimed) or any(not _absorbed(*hit) for hit in votes_affirm)
    has_deny = any(not _absorbed(*hit) for hit in votes_deny)
    if has_affirm and has_deny:
        return None          # 混合 → 保守歧义
    if has_affirm:
        return "affirm"
    if has_deny:
        return "deny"
    return None              # 无命中


def is_affirmation(text: str) -> bool:
    """整句授权判定：整句话（去尾部标点、小写后）必须恰为一个授权词。"""
    if not text:
        return False
    return text.strip().lower().rstrip(_TRAILING_PUNCT) in AFFIRM_EXACT


def is_denial(text: str) -> bool:
    """整句拒绝判定，语义同 :func:`is_affirmation`。"""
    if not text:
        return False
    return text.strip().lower().rstrip(_TRAILING_PUNCT) in DENY_EXACT
