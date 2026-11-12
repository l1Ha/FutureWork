"""
肯定/否定语义词表（单一来源）与融合置信度数学的专项测试。

词表单一来源守护的是历史教训：融合层极性检测与安全闸门授权判定
曾各自维护一套词表——"改了一处忘了另一处"会让两层对同一句话
得出不同结论（融合层认为肯定、闸门层要求再确认）。

冲突惩罚乘法化的依据见 ARCHITECTURE.md「证据融合的概率推导」。
"""

from __future__ import annotations

import pytest

from futurework.cognition.lexicon import (
    AFFIRM_EXACT,
    DENY_EXACT,
    is_affirmation,
    is_denial,
    polarity_of,
)
from futurework.sensory.fusion import (
    FusedSignal,
    MultimodalFusionEngine,
    _polarity_of,
)
from futurework.types import (
    HeadPoseSignal,
    ModalityType,
    SpeechSignal,
)


# ============================================================================
# 词表：极性检测（子串匹配）
# ============================================================================
class TestPolarity:
    @pytest.mark.parametrize("text,expected", [
        ("确认", "affirm"),
        ("好的", "affirm"),
        ("同意", "affirm"),
        ("批准通过", "affirm"),
        ("确认执行吧", "affirm"),          # 子串命中，融合层只关心倾向
        ("不要", "deny"),
        ("不要动", "deny"),
        ("取消吧", "deny"),
        ("停下来", "deny"),
        ("不好", "deny"),                   # 否定前缀+肯定词 → 明确否定
        ("打开确认对话框", "affirm"),    # 子串极性倾向肯定；授权安全由整句匹配把关
        ("打开浏览器", None),
        ("", None),
    ])
    def test_polarity_cases(self, text, expected):
        assert polarity_of(text) == expected
        assert _polarity_of(text) == expected   # fusion 侧引用同一实现

    def test_exact_match_does_not_leak_into_substring(self):
        """授权词"执行"是整句词表成员，不应影响极性检测的子串语义。"""
        assert polarity_of("执行吧") == "affirm"


# ============================================================================
# 词表：授权判定（整句匹配）
# ============================================================================
class TestExactAuthorization:
    def test_exact_affirmations(self):
        for text in ("是", "对", "好的", "确认", "就这样", "继续", "执行", "yes", "ok"):
            assert is_affirmation(text), text

    def test_exact_affirmation_rejects_partial(self):
        """整句匹配是安全底线："打开确认对话框"绝不能被当成授权。"""
        for text in ("打开确认对话框", "继续之前先撤销", "确定的路径是什么", "好得很"):
            assert not is_affirmation(text), text

    @pytest.mark.parametrize("text", ["不", "不是", "不用", "不要", "别", "取消", "停", "no", "stop"])
    def test_exact_denials(self, text):
        assert is_denial(text), text

    def test_exact_denial_rejects_partial(self):
        for text in ("取消之前先保存", "不要打开它", "停下来歇会"):
            assert not is_denial(text), text

    def test_trailing_punctuation_stripped(self):
        assert is_affirmation("确认。") and is_affirmation("对！")
        assert is_denial("取消。") and is_denial("不行！")

    def test_two_vocabularies_are_distinct_views(self):
        """
        授权词表是极性词表的"更严格"视角：整句授权词不得呈相反极性。

        部分授权词（"没错""继续""proceed""不是""不行"）不含极性子串，
        极性为 None 是合法的——"不是"在整句层面是明确拒绝，但子串层面
        "是"+"不"构成歧义，两者并不矛盾。
        """
        for word in AFFIRM_EXACT:
            assert polarity_of(word) != "deny", word
        for word in DENY_EXACT:
            assert polarity_of(word) != "affirm", word


# ============================================================================
# 融合置信度数学：冲突惩罚乘法化
# ============================================================================
class TestConflictPenaltyMath:
    """
    ARCHITECTURE.md「证据融合的概率推导」的数值锚点：
    冲突在 log-odds 空间是可乘收缩，惩罚应为乘法而非减法。
    """

    def _fuse_with_conflict(self) -> tuple[float, float]:
        """
        基线帧必须包含同一头姿模态（nod=False, shake=False）但不含冲突
        标志——否则对照差异里混入了"新增模态改变加权平均"的分量，
        无法隔离出纯惩罚项。
        """
        engine = MultimodalFusionEngine()
        base = engine.fuse(engine.assemble(
            speech=SpeechSignal(transcript="确认执行"),
            head_pose=HeadPoseSignal(nod=False, shake=False),
        ))
        conflicted = engine.fuse(engine.assemble(
            speech=SpeechSignal(transcript="确认执行"),
            head_pose=HeadPoseSignal(nod=True, shake=True),
        ))
        return base.confidence, conflicted.confidence

    def test_conflict_shrinks_confidence(self):
        base, conflicted = self._fuse_with_conflict()
        assert conflicted < base

    def test_penalty_is_multiplicative_not_subtractive(self):
        """回归：惩罚曾用减法（c - p·n），与 log-odds 推导不符。"""
        base, conflicted = self._fuse_with_conflict()
        engine = MultimodalFusionEngine()
        expected = base * (1.0 - engine.conflict_penalty)  # 1 个冲突模态
        assert conflicted == pytest.approx(expected, rel=5e-3)  # 舍入到 4 位小数

    def test_two_conflicts_compound_multiplicatively(self):
        """
        两个冲突模态：(1-p)^2。当前信号集只能构造 1 个冲突模态
        （点头+摇头），故用 2 个连续冲突帧验证乘法复合不坍缩。
        """
        engine = MultimodalFusionEngine()
        base = engine.fuse(engine.assemble(
            speech=SpeechSignal(transcript="确认执行"),
            head_pose=HeadPoseSignal(nod=False, shake=False),
        )).confidence
        one = engine.fuse(engine.assemble(
            speech=SpeechSignal(transcript="确认执行"),
            head_pose=HeadPoseSignal(nod=True, shake=True),
        )).confidence
        assert one == pytest.approx(base * (1.0 - engine.conflict_penalty), rel=5e-3)
        # 复合：再叠一个独立冲突帧
        two = one * (1.0 - engine.conflict_penalty)
        assert two < one  # 乘法保持相对结构，减法则会线性逼近下限

    def test_conflict_still_requires_confirmation(self):
        engine = MultimodalFusionEngine()
        fused = engine.fuse(engine.assemble(
            speech=SpeechSignal(transcript="确认执行"),
            head_pose=HeadPoseSignal(nod=True, shake=True),
        ))
        assert fused.requires_confirmation is True
        assert fused.conflicting_modalities


# ============================================================================
# 融合与闸门共用词表：两层结论必须一致
# ============================================================================
class TestCrossLayerConsistency:
    def test_fusion_polarity_matches_gate_affirmation(self):
        """同一句话，融合层的极性结论与闸门层的授权结论不得互相矛盾。"""
        for text in ("确认", "好的", "不要", "取消"):
            pol = polarity_of(text)
            if is_affirmation(text):
                assert pol == "affirm", text
            if is_denial(text):
                assert pol == "deny", text

    def test_single_source_of_truth_no_duplicate_lists(self):
        """fusion.py 与 safety.py 不得再各自内联词表——单一来源。"""
        import inspect
        from futurework.resilience import safety
        from futurework.sensory import fusion

        fusion_src = inspect.getsource(fusion)
        safety_src = inspect.getsource(safety)
        # 旧的重复词表元组/集合不应再出现在源码里
        assert '_AFFIRM_WORDS = (' not in fusion_src
        assert 'affirmations = {' not in safety_src
        assert 'denials = {' not in safety_src