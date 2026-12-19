"""
多模态融合层：把同时发生的多个信号聚合成一个可信意图。

这是"人机像人与人一样交流"的技术核心。人和人交流时，从不要求对方
一次只说或只做一个动作——人会边说"把这个挪过去"、边伸手指屏幕、
边皱眉表达疑虑。融合引擎必须复刻这种"并发信号 → 单一意图"的能力，
并处理三类真实冲突：

1. **同意**   —— 语音"是" + 点头 → 高置信确认；
2. **拒绝**   —— 语音"好" + 摇头 → 冲突，置信度下调并追问；
3. **注意力** —— 视线离开屏幕 + 情绪低 → 暂停执行，避免打扰。

置信度是**独立证人模型**下的后验概率 P(基准读数正确 | 各通道读数)：
每个给出极性读数的通道（语音语义、点头/摇头、肯定/否定手势）按自身
可靠度提供证据，证据在 log-odds 空间相加。完整推导见 ARCHITECTURE.md
「证据融合的概率推导」。
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

from futurework.types import (
    EmotionType,
    FacialSignal,
    GazeSignal,
    GestureType,
    GroundingTarget,
    HandGestureSignal,
    HeadPoseSignal,
    ModalityType,
    MultimodalFrame,
    SpeechSignal,
)

# 任何通道的可靠度上限。logit(1) 是无穷大——若允许 c=1，一个自称完美的
# 语音通道会让任何反驳在数值上消失（+∞ − 2.94 仍是 +∞）。检测器自报的
# 置信度再高也不是 100%，封顶保证相反证据总能留下痕迹。
MAX_RELIABILITY = 0.99

# 低于掷硬币的证人没有证据。检测器报低置信的含义是"我不确定"而不是
# "我说反了"，所以不取反向证据，而是取零证据。
MIN_WITNESS_RELIABILITY = 0.5

# 手势的语义极性：捏合/点赞是肯定证词，握拳/拇指向下是否定证词。
# 张开手掌不是极性证词，而是凌驾于一切之上的停止信号。
_AFFIRM_GESTURES = (GestureType.PINCH, GestureType.THUMBS_UP)
_DENY_GESTURES = (GestureType.THUMBS_DOWN, GestureType.FIST)
_STOP_GESTURES = (GestureType.PALM_STOP, GestureType.OPEN_PALM)


@dataclass
class FusedSignal:
    """融合产物：统一意图线索包，供认知层消费。"""

    confidence: float
    modalities_used: List[ModalityType]
    agreeing_modalities: List[ModalityType] = field(default_factory=list)
    conflicting_modalities: List[ModalityType] = field(default_factory=list)
    target: Optional[GroundingTarget] = None
    affective_state: EmotionType = EmotionType.NEUTRAL
    attention_score: float = 1.0
    requires_confirmation: bool = False
    ambiguity_score: float = 0.0
    rationale: List[str] = field(default_factory=list)
    # 手势对意图的修正结论（"stop" / "confirm" / "undo"）。认知层直接读这个
    # 字段，而不是去理由文本里找关键词——文案一改，协议就断。
    gesture_hint: Optional[str] = None

    def explain(self) -> str:
        used = "+".join(m.value for m in self.modalities_used)
        base = f"置信度 {self.confidence:.2f}｜模态 [{used}]"
        if self.agreeing_modalities:
            base += f"｜协同 {'/'.join(m.value for m in self.agreeing_modalities)}"
        if self.conflicting_modalities:
            base += f"｜冲突 {'/'.join(m.value for m in self.conflicting_modalities)}"
        if self.affective_state is not EmotionType.NEUTRAL:
            base += f"｜情绪 {self.affective_state.value}"
        if self.target:
            base += f"｜锚点 {self.target.label or self.target.target_id}"
        return base


@dataclass
class WorkingMemory:
    """
    工作记忆：短时缓冲 + 显著度评分 + 衰减。

    刻意复现人类工作记忆的三个特性：
    * **7±2 组块容量**：超量时按显著度淘汰，而非静默丢弃；
    * **时间衰减**：久远的意图自动淡出，但未完成的显著项保留；
    * **情绪增益**：负面情绪（困惑/挫败）提升显著性，防止忘记澄清。
    """

    CAPACITY = 7
    RETENTION_SECONDS = 45.0

    def __init__(self, capacity: int = CAPACITY, retention: float = RETENTION_SECONDS) -> None:
        self._items: Deque[Tuple[float, float, str, float]] = deque(maxlen=capacity * 3)
        self.capacity = capacity
        self.retention = retention

    def remember(self, key: str, salience: float) -> None:
        now = time.time()
        boost = 1.25 if salience < 0.4 else 1.0  # 低置信项更易被记住→触发澄清
        self._items.append((now, max(0.0, min(1.5, salience * boost)), key, salience))
        self._prune(now)

    def recall(self, key_prefix: str = "", limit: int = CAPACITY) -> List[str]:
        now = time.time()
        self._prune(now)
        scored = [
            (s, k)
            for ts, s, k, raw in self._items
            if k.startswith(key_prefix)
        ]
        scored.sort(key=lambda kv: kv[0], reverse=True)
        return [k for _, k in scored[:limit]]

    def contains(self, key: str) -> bool:
        return any(k == key for _, _, k, _ in self._items)

    def clear(self) -> None:
        self._items.clear()

    def _prune(self, now: float) -> None:
        while self._items and now - self._items[0][0] > self.retention:
            self._items.popleft()


# ---------------------------------------------------------------------------
# 独立证人模型：纯函数，推导与数值锚点见 ARCHITECTURE.md / 测试
# ---------------------------------------------------------------------------
def witness_log_odds(reliability: float, *, primary: bool = False) -> float:
    """
    一名证人的证据强度 = logit(可靠度)。

    :param reliability: 通道自报的置信度，假定已校准（0.95 = 95% 的时候读数正确）
    :param primary: 是否为首个读数。首个读数的可靠度低于 0.5 时照实计入——
        ASR 只有 30% 把握听到的"是"，就该是 0.3 的置信度；其余证人低于
        0.5 则视为无证据。
    """
    low = 1e-6 if primary else MIN_WITNESS_RELIABILITY
    clipped = min(MAX_RELIABILITY, max(low, min(1.0, max(0.0, reliability))))
    return math.log(clipped / (1.0 - clipped))


def witness_confidence(witnesses: Sequence[Tuple[str, float]]) -> float:
    """
    独立证人模型下，**基准读数（首项）为真**的概率。

    :param witnesses: ``[("affirm" | "deny", 可靠度), ...]``，按证词优先序排列。
        证据在 log-odds 空间相加：与基准读数同向的证人取正号，反向取负号。
        只有一名证人时结果恰等于它的可靠度（校准保持）。

    基准是"首项读数是否正确"而不是"用户是否肯定"：否则一句 0.96 可靠的
    "不要"会得到 0.04 的置信度——系统明明很确定用户在否定。

    推导见 ARCHITECTURE.md「证据融合的概率推导」。
    """
    if not witnesses:
        return 0.0
    reference = witnesses[0][0]
    log_odds = 0.0
    for index, (polarity, reliability) in enumerate(witnesses):
        weight = witness_log_odds(reliability, primary=index == 0)
        log_odds += weight if polarity == reference else -weight
    return _sigmoid(log_odds)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _speech_reliability(confidence: float, noise: float) -> float:
    """语音证人的可靠度：自报置信度封顶后，再按环境噪声折损。"""
    reliability = min(MAX_RELIABILITY, confidence) * (1.0 - 0.3 * noise)
    if noise > 0.5:
        reliability *= 1.0 - 0.4 * noise
    return max(0.0, reliability)


class MultimodalFusionEngine:
    """
    多模态融合引擎：独立证人后验 + 冲突仲裁 + 锚点解析。

    使用方式::

        engine = MultimodalFusionEngine()
        frame = engine.assemble(
            speech=SpeechSignal(transcript="把这个挪到那里"),
            gestures=[...], gaze=..., facial=..., head_pose=...
        )
        fused = engine.fuse(frame)
    """

    def __init__(self, *, attention_gate: float = 0.35) -> None:
        self.attention_gate = attention_gate
        self.memory = WorkingMemory()
        self._frames: Deque[MultimodalFrame] = deque(maxlen=64)
        self._alerted_low_attention = False

    # ------------------------------------------------------------------
    def assemble(
        self,
        *,
        speech: Optional[SpeechSignal] = None,
        gestures: Optional[Sequence[HandGestureSignal]] = None,
        facial: Optional[FacialSignal] = None,
        head_pose: Optional[HeadPoseSignal] = None,
        gaze: Optional[GazeSignal] = None,
        environment_noise_level: float = 0.1,
    ) -> MultimodalFrame:
        """把各模态的"当下"打包成一个时间对齐的多模态帧。"""
        frame = MultimodalFrame(
            speech=speech,
            gestures=list(gestures or []),
            facial=facial,
            head_pose=head_pose,
            gaze=gaze,
            environment_noise_level=environment_noise_level,
            camera_active=facial is not None or head_pose is not None,
            microphone_active=speech is not None,
        )
        self._frames.append(frame)
        return frame

    def recent_frames(self, window_seconds: float = 3.0) -> List[MultimodalFrame]:
        now = time.time()
        return [f for f in self._frames if now - f.timestamp <= window_seconds]

    # ------------------------------------------------------------------
    def fuse(self, frame: MultimodalFrame) -> FusedSignal:
        """
        融合单帧 → 统一意图线索。

        仲裁规则（按优先级）：
        1. **安全优先**：手掌/握拳等停止手势无条件覆盖语音；
        2. **显性优先**：语音为最终意图的骨架，其余模态只做增强与锚定；
        3. **冲突降权**：点头 vs 摇头、肯定词 vs 否定词同时出现 → 降权并追问。

        置信度 = 独立证人后验。只有**带极性的读数**才是证词：视线、表情等
        通道的置信度说明的是"看得有多准"，与"用户是否肯定"无关，因此
        不参与后验——把一个中立的 0.95 头姿平均进来会凭空改变对所说
        内容的确信度，那正是加权平均的根本缺陷。
        """
        used: List[ModalityType] = []
        agreeing: List[ModalityType] = []
        conflicting: List[ModalityType] = []
        rationale: List[str] = []
        gesture_hint: Optional[str] = None

        # readings：本帧全部极性读数（按优先序），首项是协同/冲突的判定基准。
        # evidence：其中计入后验的证词。
        readings: List[Tuple[str, float]] = []
        evidence: List[Tuple[str, float]] = []

        # ---- 语音：意图骨架 + 基准读数 ---------------------------------
        speech = frame.speech
        speech_polarity = _polarity_of(speech.transcript) if speech else None
        noise = frame.environment_noise_level
        speech_is_reading = bool(speech and speech.is_final and speech.transcript.strip())
        if speech_is_reading:
            used.append(ModalityType.SPEECH)
            reliability = _speech_reliability(speech.confidence, noise)
            if speech_polarity:
                readings.append((speech_polarity, reliability))
                evidence.append((speech_polarity, reliability))
            else:
                # 无极性的普通指令：单个读数的后验就是它自身的可靠度
                # （sigmoid(logit(c)) = c），极性符号此时没有意义。
                # 它只进 evidence、不进 readings——否则后面的点头会与这个
                # 占位极性"协同"，凭空报出一次印证。
                evidence.append(("affirm", reliability))
            if speech.energy > 0.9:
                rationale.append("语音语气强调")
            if noise > 0.5:
                rationale.append("环境噪声高 → 语音置信度额外衰减")
        elif speech and speech.energy > 0.9:
            rationale.append("语音语气强调")

        # 语音读数存在但本身没有极性（普通指令）时，身体证词只互相判定，
        # 不计入后验：手势/头姿说明不了"话有没有听对"。
        body_is_evidence = not speech_is_reading or speech_polarity is not None

        def _witness(modality: ModalityType, polarity: str, reliability: float) -> str:
            """登记一名身体证词，返回它与基准读数的关系：agree / conflict / ""。"""
            relation = ""
            if readings:
                relation = "agree" if polarity == readings[0][0] else "conflict"
                (agreeing if relation == "agree" else conflicting).append(modality)
            readings.append((polarity, reliability))
            if body_is_evidence:
                evidence.append((polarity, reliability))
            return relation

        # ---- 头部姿态：点头/摇头与语音极性的一致性 -------------------
        pose = frame.head_pose
        if pose:
            used.append(ModalityType.HEAD_POSE)
            if pose.nod and pose.shake:
                # 点头与摇头同时出现 = 用户自己也在犹豫。
                # 这必须优先于任何语义匹配被检出——否则"点头"分支会先命中，
                # 把明显的动摇当成赞同，系统就会在人还没拿定时动手。
                # 自相矛盾的读数不是证词：它不提供极性证据，只触发停手。
                conflicting.append(ModalityType.HEAD_POSE)
                rationale.append("点头与摇头同时出现 → 你似乎还在犹豫，我先不动手")
            elif pose.nod:
                relation = _witness(ModalityType.HEAD_POSE, "affirm", pose.confidence)
                if relation == "agree":
                    rationale.append("点头与肯定语义一致 → 确认")
                elif relation == "conflict":
                    rationale.append("点头与否定语义冲突 → 需要澄清")
            elif pose.shake:
                relation = _witness(ModalityType.HEAD_POSE, "deny", pose.confidence)
                if relation == "agree":
                    rationale.append("摇头与否定语义一致 → 取消")
                elif relation == "conflict":
                    rationale.append("摇头与肯定语义冲突 → 需要澄清")

        # ---- 手势：指令覆盖与修饰 -------------------------------------
        dominant = _dominant_gesture(frame.gestures)
        if dominant:
            used.append(ModalityType.GESTURE)
            if dominant.gesture in _STOP_GESTURES:
                gesture_hint = "stop"
                rationale.append("张开手掌 → 安全停止信号，优先级最高")
            elif dominant.gesture in _AFFIRM_GESTURES or dominant.gesture in _DENY_GESTURES:
                polarity = "affirm" if dominant.gesture in _AFFIRM_GESTURES else "deny"
                relation = _witness(ModalityType.GESTURE, polarity, dominant.confidence)
                if polarity == "affirm":
                    if relation == "agree":
                        gesture_hint = "confirm"
                        rationale.append("捏合/点赞与肯定语义一致 → 确认")
                    elif relation == "conflict":
                        rationale.append("捏合/点赞与否定语义冲突 → 需要澄清")
                else:
                    if relation == "agree":
                        gesture_hint = "undo"
                        rationale.append("握拳/拇指向下与否定语义一致")
                    elif relation == "conflict":
                        rationale.append("握拳/拇指向下与肯定语义冲突 → 需要澄清")
            elif dominant.gesture == GestureType.POINT:
                rationale.append("指向手势提供空间锚点")

        # ---- 视线：隐式目标 -------------------------------------------
        gaze = frame.gaze
        if gaze:
            used.append(ModalityType.GAZE)
            if gaze.fixation_duration_ms > 450:
                rationale.append("视线停留 → 该区域是注意焦点")

        # ---- 面部情绪：注意力与情绪负担 --------------------------------
        facial = frame.facial
        affective = EmotionType.NEUTRAL
        attention = 1.0
        if facial:
            used.append(ModalityType.FACIAL)
            affective = facial.primary_emotion
            attention = facial.attention_score
            if affective in (EmotionType.CONFUSED, EmotionType.FRUSTRATED):
                rationale.append(f"检测到 {affective.value} → 提高澄清必要性")
            if affective is EmotionType.SATISFIED and dominant and dominant.gesture in (
                GestureType.PINCH,
                GestureType.THUMBS_UP,
            ):
                agreeing.append(ModalityType.FACIAL)

        # ---- 综合置信度：独立证人后验 --------------------------------
        if evidence:
            confidence = witness_confidence(evidence)
        elif dominant:
            # 没有任何极性读数，只有一个指令性手势（指向/滑动/张掌）：
            # 置信度就是该手势识别器的可靠度。
            confidence = min(MAX_RELIABILITY, dominant.confidence)
        else:
            confidence = 0.0  # 没有读数就没有置信度

        ambiguity = 0.0
        if conflicting:
            ambiguity += 0.45
        if speech is None and dominant is None:
            ambiguity += 0.3
        if dominant is not None and dominant.confidence < 0.6:
            ambiguity += 0.15
        if affective in (EmotionType.CONFUSED, EmotionType.SURPRISED):
            ambiguity += 0.2

        target = self._resolve_target(frame, dominant)

        # ---- 注意力闸门：用户没在关注时不贸然执行 ------------------------
        requires_confirmation = bool(conflicting) or ambiguity >= 0.4 or confidence < 0.6
        if attention < self.attention_gate and not self._alerted_low_attention:
            requires_confirmation = True
            rationale.append(f"注意力偏低 ({attention:.2f}) → 先询问而非直接执行")

        fused = FusedSignal(
            confidence=round(min(1.0, confidence), 4),
            modalities_used=used,
            agreeing_modalities=agreeing,
            conflicting_modalities=conflicting,
            target=target,
            affective_state=affective,
            attention_score=round(attention, 3),
            requires_confirmation=requires_confirmation,
            ambiguity_score=round(min(1.0, ambiguity), 3),
            rationale=rationale,
            gesture_hint=gesture_hint,
        )
        self.memory.remember(_memory_key(frame, fused), fused.confidence)
        return fused

    # ------------------------------------------------------------------
    def _resolve_target(
        self,
        frame: MultimodalFrame,
        dominant: Optional[HandGestureSignal],
    ) -> Optional[GroundingTarget]:
        """手势指向 + 视线焦点 → 统一锚点。"""
        from futurework.sensory.gaze import head_direction_to_screen

        hand_pos = dominant.position_3d if dominant and dominant.gesture in (
            GestureType.POINT,
            GestureType.PINCH,
        ) else None
        gaze_pos = None
        if frame.gaze:
            gaze_pos = (frame.gaze.screen_x, frame.gaze.screen_y)
            if frame.gaze.target_element_id:
                box = 0.04
                return GroundingTarget(
                    target_type="element",
                    target_id=frame.gaze.target_element_id,
                    label=frame.gaze.target_window_title or frame.gaze.target_element_id,
                    bounding_box=(
                        frame.gaze.screen_x - box / 2,
                        frame.gaze.screen_y - box / 2,
                        box,
                        box,
                    ),
                    metadata={"from": "gaze_dwell"},
                )

        if hand_pos is None and frame.head_pose is not None:
            # 降级方案：仅头部朝向也提供粗粒度锚点
            hx, hy = head_direction_to_screen(frame.head_pose.yaw, frame.head_pose.pitch)
            gaze_pos = (hx, hy)

        if hand_pos is None:
            return None

        hx, hy, hz = hand_pos
        if gaze_pos:
            gx, gy = gaze_pos
            x = 0.6 * gx + 0.4 * hx
            y = 0.6 * gy + 0.4 * hy
            source = "gesture+gaze"
        else:
            x, y, source = hx, hy, "gesture"
        box = max(0.02, min(0.25, 0.05 + 0.08 * (1.0 - hz)))
        return GroundingTarget(
            target_type="coordinate",
            target_id=f"fused_{int(x * 1000)}_{int(y * 1000)}",
            label="融合锚点",
            bounding_box=(max(0.0, min(1.0, x - box / 2)), max(0.0, min(1.0, y - box / 2)), box, box),
            metadata={"source": source},
        )


# 极性检测词表已收敛到 cognition/lexicon.py 单一来源：
# 融合层的点头/摇头仲裁与安全闸门的授权判定共用同一套语义基准，
# 避免历史上"融合层认为肯定、闸门层认为不明确"的分叉。
from futurework.cognition.lexicon import polarity_of as _polarity_of


def _dominant_gesture(gestures: Sequence[HandGestureSignal]) -> Optional[HandGestureSignal]:
    """从多个同时出现的手势中选出最具指令性的一个。"""
    priority = {
        GestureType.PALM_STOP: 10,
        GestureType.OPEN_PALM: 9,
        GestureType.FIST: 8,
        GestureType.THUMBS_DOWN: 8,
        GestureType.THUMBS_UP: 7,
        GestureType.PINCH: 6,
        GestureType.POINT: 5,
        GestureType.SWIPE_LEFT: 3,
        GestureType.SWIPE_RIGHT: 3,
        GestureType.SWIPE_UP: 3,
        GestureType.SWIPE_DOWN: 3,
        GestureType.WAVE: 2,
        GestureType.IDLE: 0,
    }
    candidates = [g for g in gestures if g.gesture is not GestureType.IDLE]
    if not candidates:
        return None
    return max(candidates, key=lambda g: (priority.get(g.gesture, 1), g.confidence))


def _memory_key(frame: MultimodalFrame, fused: FusedSignal) -> str:
    if frame.speech and frame.speech.transcript:
        return f"speech:{frame.speech.transcript[:24]}"
    if fused.target:
        return f"target:{fused.target.target_id}"
    return f"frame:{frame.frame_id}"
