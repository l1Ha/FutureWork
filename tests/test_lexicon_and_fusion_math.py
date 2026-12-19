"""
肯定/否定语义词表（单一来源）与融合置信度数学的专项测试。

词表单一来源守护的是历史教训：融合层极性检测与安全闸门授权判定
曾各自维护一套词表——"改了一处忘了另一处"会让两层对同一句话
得出不同结论（融合层认为肯定、闸门层要求再确认）。

融合置信度的独立证人模型见 ARCHITECTURE.md「证据融合的概率推导」。
数值锚点分两类：

* **闭式锚点**——直接由贝叶斯公式算出（两名证人：P = c₁c₂ / (c₁c₂ + (1-c₁)(1-c₂))），
  不经过 logit，用来独立验证实现确实算的是后验；
* **不变量锚点**——校准保持、无关信息不改变信念、证据对称、证据可累加。
"""

from __future__ import annotations

import math

import pytest

from futurework.cognition.intent import _gesture_override
from futurework.cognition.lexicon import (
    AFFIRM_EXACT,
    DENY_EXACT,
    is_affirmation,
    is_denial,
    polarity_of,
)
from futurework.sensory.fusion import (
    MAX_RELIABILITY,
    FusedSignal,
    MultimodalFusionEngine,
    _polarity_of,
    witness_confidence,
    witness_log_odds,
)
from futurework.types import (
    EmotionType,
    FacialSignal,
    GazeSignal,
    GestureType,
    HandGestureSignal,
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
        # 否定之否定
        ("没错", "affirm"),
        ("不错", "affirm"),
        ("没问题", "affirm"),
        ("not bad", "affirm"),
        ("no problem", "affirm"),
        # 对冲并存 → 歧义
        ("不好但也没错", None),
        ("好，不过不行", None),
        ("不太好但可以", None),
        ("不太好但也没错", None),
        # A-not-A 疑问式 → 歧义
        ("对不对", None),
        ("行不行", None),
        ("好不好", None),
    ])
    def test_polarity_cases(self, text, expected):
        assert polarity_of(text) == expected
        assert _polarity_of(text) == expected   # fusion 侧引用同一实现


class TestNegationScope:
    """否定前缀修饰极性词：极性翻转，且前缀被辖域吸收（不再是独立反对票）。"""

    @pytest.mark.parametrize("text", ["别停", "不要取消", "不用撤销", "别取消了", "别不"])
    def test_negated_deny_word_is_affirm(self, text):
        assert polarity_of(text) == "affirm"

    @pytest.mark.parametrize("text", ["don't stop", "don't cancel", "cannot stop"])
    def test_english_negated_deny_word_is_affirm(self, text):
        assert polarity_of(text) == "affirm"

    @pytest.mark.parametrize("text,expected", [
        ("不太好", "deny"),      # 程度副词隔开的否定仍是否定辖域
        ("不太行", "deny"),
        ("not ok", "deny"),
        ("not sure", "deny"),
        ("don't do it", "deny"),  # 旧实现：don't(deny) + do it(affirm) → 误判歧义
    ])
    def test_negated_affirm_word_is_deny(self, text, expected):
        assert polarity_of(text) == expected

    def test_prefix_is_absorbed_not_double_counted(self):
        """
        "别停"：若"别"仍被当作独立反对票，会与翻转后的"停（→肯定）"对冲成歧义。
        旧实现正是如此（返回 None）。
        """
        assert polarity_of("别停") == "affirm"

    def test_longest_prefix_wins(self):
        # "不要取消"的辖域是"不要"整体；只认出"不"会把"要"漏在外面
        assert polarity_of("不要取消") == "affirm"
        # 没有"取消"这类否定词可翻转时，"不要"本身就是否定
        assert polarity_of("不要") == "deny"
        assert polarity_of("不要动") == "deny"


class TestEnglishWordBoundary:
    """英文极性词按整词匹配。旧实现用子串：token→ok、know→no、eyes→yes。"""

    @pytest.mark.parametrize("text", [
        "read the token file", "know", "eyes", "measure", "ensure",
        "cannot", "disapprove",
    ])
    def test_substring_inside_word_is_not_a_hit(self, text):
        assert polarity_of(text) is None

    @pytest.mark.parametrize("text,expected", [
        ("yes.", "affirm"), ("OK", "affirm"), ("okay", "affirm"), ("Sure!", "affirm"),
        ("nope", "deny"), ("stop", "deny"), ("cancel", "deny"),
    ])
    def test_standalone_words_hit(self, text, expected):
        assert polarity_of(text) == expected

    def test_contractions_are_single_words(self):
        # "don't" 里的 "no" 不再是独立命中；"don't" 整体才是否定词
        assert polarity_of("don't") == "deny"
        assert polarity_of("I don't know") == "deny"


class TestCompoundWords:
    """中文单字极性词在非极性复合词里不算命中。"""

    @pytest.mark.parametrize("text,expected", [
        ("特别好", "affirm"),       # 旧实现："别"被当作否定前缀 → 误判 deny
        ("特别行", "affirm"),
        ("运行测试", None),         # "行"不是同意
        ("执行命令", None),
        ("进行部署", None),
        ("还是打开浏览器吧", None),  # "是"不是肯定
        ("就是那个文件", None),
        ("打开对话框", None),
        ("好像没打开", None),        # "好"不是肯定
        ("是否", None),
        ("否则", None),
        ("告别", None),
        ("区别对待", None),
        ("别人说好", "affirm"),
    ])
    def test_compound_hits_are_ignored(self, text, expected):
        assert polarity_of(text) == expected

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

        部分授权词（"继续""proceed"）不含极性词，极性为 None 是合法的。
        """
        for word in AFFIRM_EXACT:
            assert polarity_of(word) != "deny", word
        for word in DENY_EXACT:
            assert polarity_of(word) != "affirm", word


# ============================================================================
# 融合置信度：独立证人模型
# ============================================================================
# 默认语音读数：置信度 1.0 封顶到 0.99，再按默认噪声 0.1 折损 3%
SPEECH = 0.99 * 0.97          # = 0.9603


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _fuse(transcript: str = "确认执行", *, speech_confidence: float = 1.0, pose=None,
          gestures=(), gaze=None, facial=None, noise: float = 0.1) -> FusedSignal:
    engine = MultimodalFusionEngine()
    return engine.fuse(engine.assemble(
        speech=SpeechSignal(transcript=transcript, confidence=speech_confidence) if transcript is not None else None,
        head_pose=pose,
        gestures=list(gestures),
        gaze=gaze,
        facial=facial,
        environment_noise_level=noise,
    ))


class TestWitnessModel:
    """ARCHITECTURE.md「证据融合的概率推导」的数值锚点。"""

    # ---- 性质 1：校准保持 -------------------------------------------
    def test_single_witness_confidence_equals_its_reliability(self):
        assert _fuse().confidence == pytest.approx(SPEECH, abs=1e-4)
        assert witness_confidence([("affirm", 0.73)]) == pytest.approx(0.73)
        assert witness_confidence([]) == 0.0

    def test_deny_reading_is_not_a_low_confidence_reading(self):
        """
        置信度是"基准读数正确"的概率，而不是"用户肯定"的概率。
        后者会让一句 0.96 可靠的"不要"得到 0.04 的置信度。
        """
        assert _fuse("不要").confidence == pytest.approx(SPEECH, abs=1e-4)

    # ---- 性质 2：无关信息不改变信念 ---------------------------------
    def test_neutral_channel_does_not_change_confidence(self):
        """
        加权平均的"关系盲"缺陷：既没点头也没摇头的头姿通道不含任何
        新信息，却会把 0.97 稀释成 0.9658。
        """
        neutral = HeadPoseSignal(nod=False, shake=False)
        assert _fuse(pose=neutral).confidence == pytest.approx(SPEECH, abs=1e-4)

    def test_non_polarity_channels_do_not_change_confidence(self):
        """视线/表情的置信度说明"看得有多准"，与"话有没有听对"无关。"""
        fused = _fuse(
            gaze=GazeSignal(confidence=0.99),
            facial=FacialSignal(primary_emotion=EmotionType.NEUTRAL, attention_score=1.0, confidence=0.99),
        )
        assert fused.confidence == pytest.approx(SPEECH, abs=1e-4)

    def test_low_confidence_speech_is_not_rescued_by_a_confident_gesture(self):
        """
        旧加权平均：0.5 的语音被 0.9 的指向手势"抬高"到 0.61，不再追问。
        手势说明不了话有没有听对——ASR 一半把握时就该问。
        """
        fused = _fuse("把这个移到那里", speech_confidence=0.5,
                      gestures=[HandGestureSignal(gesture=GestureType.POINT, confidence=0.9)])
        assert fused.confidence == pytest.approx(0.5 * 0.97, abs=1e-4)
        assert fused.requires_confirmation is True

    # ---- 性质 3：证据对称 -------------------------------------------
    def test_concurring_witness_raises_confidence(self):
        fused = _fuse(pose=HeadPoseSignal(nod=True))
        # 闭式锚点：两名同向证人 P = c1·c2 / (c1·c2 + (1-c1)·(1-c2))
        closed = SPEECH * 0.95 / (SPEECH * 0.95 + (1 - SPEECH) * 0.05)
        assert fused.confidence == pytest.approx(closed, abs=1e-4)
        assert fused.confidence == pytest.approx(0.9978, abs=1e-4)
        assert ModalityType.HEAD_POSE in fused.agreeing_modalities

    def test_conflicting_witness_lowers_confidence(self):
        fused = _fuse(pose=HeadPoseSignal(shake=True))
        # 闭式锚点：基准对、反驳错 vs 基准错、反驳对
        closed = SPEECH * 0.05 / (SPEECH * 0.05 + (1 - SPEECH) * 0.95)
        assert fused.confidence == pytest.approx(closed, abs=1e-4)
        assert fused.confidence == pytest.approx(0.5601, abs=1e-4)
        assert ModalityType.HEAD_POSE in fused.conflicting_modalities
        assert fused.requires_confirmation is True

    def test_agreement_and_conflict_are_mirrored(self):
        affirm = _fuse("确认执行", pose=HeadPoseSignal(nod=True)).confidence
        deny_agree = _fuse("不要", pose=HeadPoseSignal(shake=True)).confidence
        deny_conflict = _fuse("不要", pose=HeadPoseSignal(nod=True)).confidence
        assert deny_agree == pytest.approx(affirm, abs=2e-4)
        assert deny_conflict == pytest.approx(0.5601, abs=1e-4)

    def test_agreement_and_conflict_are_symmetric_in_log_odds(self):
        """同一名证人的赞同与反驳，使 log-odds 向相反方向移动同样的距离。"""
        base, nod = math.log(SPEECH / (1 - SPEECH)), math.log(0.95 / 0.05)
        agree = _logit(witness_confidence([("affirm", SPEECH), ("affirm", 0.95)]))
        conflict = _logit(witness_confidence([("affirm", SPEECH), ("deny", 0.95)]))
        assert agree - base == pytest.approx(base - conflict, rel=1e-9)
        assert agree - base == pytest.approx(nod, rel=1e-9)

    # ---- 性质 4：证据可累加 -------------------------------------------
    def test_evidence_adds_in_log_odds(self):
        base = _fuse().confidence
        weak = _fuse(pose=HeadPoseSignal(shake=True, confidence=0.6)).confidence
        strong = _fuse(pose=HeadPoseSignal(shake=True, confidence=0.95)).confidence
        # 证据强度之差 = 可靠度 logit 之差（可加性的可检验形式）
        gap_weak = witness_log_odds(base) - witness_log_odds(weak, primary=True)
        gap_strong = witness_log_odds(base) - witness_log_odds(strong, primary=True)
        assert gap_weak == pytest.approx(witness_log_odds(0.6), abs=2e-3)
        assert gap_strong == pytest.approx(witness_log_odds(0.95), abs=2e-3)

    def test_two_conflicting_witnesses(self):
        """两名真实的反驳证人（摇头 + 拇指向下），不是手工相乘。"""
        fused = _fuse(
            pose=HeadPoseSignal(shake=True),
            gestures=[HandGestureSignal(gesture=GestureType.THUMBS_DOWN, confidence=0.9)],
        )
        expected = witness_confidence([("affirm", SPEECH), ("deny", 0.95), ("deny", 0.9)])
        assert fused.confidence == pytest.approx(expected, abs=1e-4)
        assert fused.confidence == pytest.approx(0.1239, abs=1e-4)
        assert set(fused.conflicting_modalities) == {ModalityType.HEAD_POSE, ModalityType.GESTURE}
        # 单调：0 冲突 > 1 冲突 > 2 冲突
        one = _fuse(pose=HeadPoseSignal(shake=True)).confidence
        assert _fuse().confidence > one > fused.confidence

    def test_body_witnesses_alone(self):
        """没有语音时，身体读数自己构成证词：点头 0.95 vs 拇指向下 0.9 → 19/28。"""
        fused = _fuse(None, pose=HeadPoseSignal(nod=True),
                      gestures=[HandGestureSignal(gesture=GestureType.THUMBS_DOWN, confidence=0.9)])
        assert fused.confidence == pytest.approx(19 / 28, abs=1e-4)
        assert fused.conflicting_modalities == [ModalityType.GESTURE]

    # ---- 工程边界 -----------------------------------------------------
    def test_reliability_is_capped(self):
        """自报 1.0 的证人仍可被反驳：logit(1)=∞ 会让任何相反证据消失。"""
        assert witness_confidence([("affirm", 1.0)]) == MAX_RELIABILITY
        opposed = witness_confidence([("affirm", 1.0), ("deny", 0.95)])
        assert opposed == pytest.approx(0.8390, abs=1e-4)
        assert 0.5 < opposed < MAX_RELIABILITY

    def test_sub_chance_witness_carries_no_evidence(self):
        """可靠度低于掷硬币的证人既不支持也不反向支持。"""
        assert witness_confidence([("affirm", 0.9), ("deny", 0.3)]) == pytest.approx(0.9)
        assert witness_confidence([("affirm", 0.9), ("affirm", 0.3)]) == pytest.approx(0.9)
        # 但基准读数低于 0.5 时照实计入
        assert witness_confidence([("affirm", 0.3)]) == pytest.approx(0.3)

    def test_self_contradictory_reading_is_not_a_witness(self):
        """点头+摇头同时出现：后验不变（无极性证据），但离散规则要求停手。"""
        fused = _fuse(pose=HeadPoseSignal(nod=True, shake=True))
        assert fused.confidence == pytest.approx(SPEECH, abs=1e-4)
        assert fused.conflicting_modalities == [ModalityType.HEAD_POSE]
        assert fused.requires_confirmation is True
        assert any("犹豫" in r for r in fused.rationale)

    def test_nod_alone_is_its_own_reading(self):
        """session.nod()：空转写 + 点头。旧加权平均给出 0.2。"""
        fused = _fuse("", pose=HeadPoseSignal(nod=True))
        assert fused.confidence == pytest.approx(0.95, abs=1e-4)

    def test_no_reading_no_confidence(self):
        assert _fuse(None).confidence == 0.0
        # 只有视线/表情：没有读数，置信度为 0（旧实现取检测器可靠度 0.9）
        assert _fuse(None, gaze=GazeSignal(confidence=0.9)).confidence == 0.0

    def test_command_without_polarity_has_no_relation(self):
        """普通指令 + 点头：点头与"打开浏览器"无极性关系，不算协同也不算冲突。"""
        fused = _fuse("打开浏览器", pose=HeadPoseSignal(nod=True))
        assert fused.confidence == pytest.approx(SPEECH, abs=1e-4)
        assert fused.agreeing_modalities == []
        assert fused.conflicting_modalities == []

    def test_noise_degrades_only_the_speech_witness(self):
        fused = _fuse(noise=0.8)
        assert fused.confidence == pytest.approx(0.99 * (1 - 0.24) * (1 - 0.32), abs=1e-4)
        assert fused.requires_confirmation is True
        assert any("噪声" in r for r in fused.rationale)


# ============================================================================
# 手势极性：与语音语义双向判定
# ============================================================================
class TestGesturePolarity:
    def _fuse(self, transcript, gesture):
        return _fuse(transcript, gestures=[HandGestureSignal(gesture=gesture, confidence=0.9)])

    def test_thumbs_up_conflicts_with_deny_speech(self):
        """旧实现只处理"手势赞同"这一侧，"不要"+点赞不报冲突。"""
        fused = self._fuse("不要", GestureType.THUMBS_UP)
        assert fused.conflicting_modalities == [ModalityType.GESTURE]
        assert fused.requires_confirmation is True

    def test_thumbs_up_agrees_with_affirm_speech(self):
        fused = self._fuse("确认执行", GestureType.THUMBS_UP)
        assert fused.agreeing_modalities == [ModalityType.GESTURE]
        assert fused.gesture_hint == "confirm"

    def test_thumbs_down_conflicts_with_affirm_speech(self):
        fused = self._fuse("确认执行", GestureType.THUMBS_DOWN)
        assert fused.conflicting_modalities == [ModalityType.GESTURE]
        assert fused.gesture_hint is None

    def test_deny_gesture_agrees_with_deny_speech(self):
        fused = self._fuse("不要", GestureType.FIST)
        assert fused.agreeing_modalities == [ModalityType.GESTURE]
        assert fused.gesture_hint == "undo"

    def test_stop_gesture_is_not_a_polarity_witness(self):
        fused = self._fuse("确认执行", GestureType.PALM_STOP)
        assert fused.gesture_hint == "stop"
        assert fused.agreeing_modalities == []
        assert fused.conflicting_modalities == []

    def test_conflict_rationale_does_not_forge_a_gesture_override(self):
        """
        认知层曾靠在理由文本里找"握拳"来推断撤销意图。冲突分支的文案
        也含"握拳"，若仍走文本反推，"说是 + 握拳"会被误改成撤销。
        """
        fused = self._fuse("确认执行", GestureType.FIST)
        assert any("握拳" in r for r in fused.rationale)
        assert _gesture_override(fused) is None
        assert _gesture_override(self._fuse("不要", GestureType.FIST)) == "undo"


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
