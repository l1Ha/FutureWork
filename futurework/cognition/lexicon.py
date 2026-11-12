"""
肯定/否定语义词表（单一来源 Single Source of Truth）。

人机自然交互中有两处需要"肯定/否定"判断，但语义强度完全不同：

1. **极性检测**（融合层点头/摇头仲裁）：子串匹配。用户说"确认执行吧"
   含肯定词即视为肯定极性——这里关心的是"倾向"而非"完整指令"；
2. **授权判定**（安全闸门）：整句匹配。只有当**整句话就是一个授权词**
   时才算明确授权——把"打开确认对话框"误判成授权是安全事故。

两套词表刻意分开维护但放在同一处，避免历史上"改了一处忘了另一处"的
分叉问题（与 SafetyPolicy/inspect_command 的教训同源）。
"""

from __future__ import annotations

from typing import Optional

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
    "no", "stop", "cancel", "undo", "don't", "never", "reject",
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


# 否定之否定的固定搭配：整体摘除后按肯定处理
# （"没错" = 错的否定 = 对；"not bad"、"不错" 同理）
_AFFIRM_FIXED = ("没错", "not bad", "没问题", "不错")

# 否定前缀：紧邻极性词时将其翻转
# （"不好"=否定；"不错"=肯定——翻转必须对称，只做单向会把
#   "不错"误判成否定）
_NEG_PREFIXES = ("不", "没", "别", "无", "non-", "un-", "not ")


def polarity_of(text: str) -> Optional[str]:
    """
    判定语句的语义极性（子串匹配 + 对称否定翻转）。

    :returns: ``"affirm"`` / ``"deny"``；无法判定时返回 ``None``。

    语义模型（三步）：

    1. **否定之否定固定搭配**："没错""不错"按位置声明为肯定区间——
       是"声明"而非"删除"：区间内的其他命中被跳过，但区间外的
       对冲证据（"不好但也没错"）仍参与混合判定；
    2. **对称否定翻转**：极性词命中若被否定前缀（不/没/别/无）紧邻
       修饰则翻转——"不好"（肯定词+否定）→否定；"不错"（否定词+
       否定）→肯定。单向翻转会把"不错"误判成否定；
    3. **剩余统计**：翻转后只剩同向命中则取该极性；正负混存按歧义
       保守处理（返回 ``None`` 交由追问）。

    把歧义当肯定是安全事故的温床，因此混合态一律 ``None``。
    """
    if not text:
        return None
    lowered = text.lower()

    # ---- 步骤 1：否定之否定固定搭配 → 声明肯定区间 ----
    affirm_fixed = False
    claimed: list[tuple[int, int]] = []
    for fixed in _AFFIRM_FIXED:
        start = 0
        while True:
            idx = lowered.find(fixed, start)
            if idx == -1:
                break
            claimed.append((idx, idx + len(fixed)))
            start = idx + len(fixed)
    if claimed:
        affirm_fixed = True

    def _claimed(start: int, end: int) -> bool:
        return any(cs < end and start < ce for cs, ce in claimed)

    # ---- 收集区间外所有命中及其位置 ----
    affirm_hits: list[tuple[int, int]] = []
    deny_hits: list[tuple[int, int]] = []
    for word in AFFIRM_WORDS:
        start = 0
        while True:
            idx = lowered.find(word, start)
            if idx == -1:
                break
            if not _claimed(idx, idx + len(word)):
                affirm_hits.append((idx, idx + len(word)))
            start = idx + len(word)
    for word in DENY_WORDS:
        start = 0
        while True:
            idx = lowered.find(word, start)
            if idx == -1:
                break
            if not _claimed(idx, idx + len(word)):
                deny_hits.append((idx, idx + len(word)))
            start = idx + len(word)

    # ---- 步骤 2：对称否定前缀翻转 ----
    def _negated(start: int) -> bool:
        prefix = lowered[max(0, start - 2) : start]
        return bool(prefix) and any(prefix.endswith(p) for p in _NEG_PREFIXES)

    pure_affirm: list[tuple[int, int]] = []
    pure_deny: list[tuple[int, int]] = []
    for start, end in affirm_hits:
        (pure_affirm if not _negated(start) else pure_deny).append((start, end))
    for start, end in deny_hits:
        (pure_deny if not _negated(start) else pure_affirm).append((start, end))

    # ---- 步骤 3：统计 ----
    # 固定搭配的肯定声明与翻转后的命中同权投票：
    # "没错"单独出现 → 肯定；"不好但也没错" → 两票对冲 → 歧义
    affirm_evidence = bool(pure_affirm) or affirm_fixed
    deny_evidence = bool(pure_deny)
    if affirm_evidence and deny_evidence:
        return None          # 混合 → 保守歧义
    if affirm_evidence:
        return "affirm"
    if deny_evidence:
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
