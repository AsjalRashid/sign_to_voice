"""Smooth and filter live predictions from sign recognition models.

Sits between a classifier and the application, turning a stream of per-prediction
probabilities that may flicker into stable decisions. Each prediction passes
through three stages:

1. Confidence filtering: the top probability must reach ``conf_threshold`` and
   lead the runner-up by at least ``min_margin``. Otherwise the prediction is an
   abstention.
2. Majority voting: a label is stable only while it holds at least
   ``ceil(vote_ratio * window_size)`` votes. Abstentions occupy window slots.
3. Emission control: a stable label is emitted when it differs from the last
   emitted label, or when ``repeat_after_s`` has elapsed. Losing all stable
   labels releases the last one so it can be emitted again. ``cooldown_s`` sets
   the minimum time between emissions.

The window size counts predictions, not camera frames. Use a separate smoother
instance for each model.

Typical usage:

    smoother = PredictionSmoother.for_static(class_names)
    result = smoother.update(probabilities)
    if result.emitted:
        handle_label(result.label)
"""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class SmoothedOutput:
    """Represent the result of one prediction-smoothing update.

    Instances are immutable after creation.

    Attributes:
        label (str | None): Current stable label, or ``None`` when no label has
            enough votes.
        confidence (float): Mean confidence of the votes supporting ``label``, or
            ``0.0`` when there is no stable label.
        votes (int): Number of window votes supporting ``label``, or ``0`` when
            there is no stable label.
        window_size (int): Configured length of the voting window.
        emitted (bool): Whether this update triggered a new event for ``label``.
        raw_label (str | None): Top label of this prediction before filtering, or
            ``None`` for a skipped update.
        raw_confidence (float): Top probability of this prediction, or ``0.0`` for
            a skipped update.
    """

    label: Optional[str]
    confidence: float
    votes: int
    window_size: int
    emitted: bool
    raw_label: Optional[str]
    raw_confidence: float


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert raw model scores into probabilities.

    Args:
        logits (np.ndarray): Array of class scores. It is flattened to one dimension.

    Returns:
        np.ndarray: One-dimensional ``float64`` array of probabilities.

    Examples:
        >>> softmax(np.array([1.0, 2.0, 3.0])).round(2)
        array([0.09, 0.24, 0.67])
    """

    logits = np.asarray(logits, dtype=np.float64).ravel()
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


class PredictionSmoother:
    """Convert noisy model predictions into stable label events.

    Applies confidence filtering and sliding-window majority voting, then controls
    when a stable label is emitted. Instances keep state between updates.

    Attributes:
        labels (tuple[str, ...]): Class names in model output order.
        window_size (int): Number of recent predictions that vote.
        conf_threshold (float): Minimum top probability for a label vote.
        vote_ratio (float): Fraction of the window required for a stable label.
        min_margin (float): Minimum gap between the top two probabilities.
        cooldown_s (float): Minimum number of seconds between emissions.
        repeat_after_s (float | None): Interval for re-emitting a held label, or
            ``None`` to disable timed repeats.
    """

    def __init__(
        self,
        labels: Sequence[str],
        window_size: int = 8,
        conf_threshold: float = 0.80,
        vote_ratio: float = 0.6,
        min_margin: float = 0.0,
        cooldown_s: float = 0.0,
        repeat_after_s: Optional[float] = None,
    ):
        """Initialize the smoother with an empty voting window.

        Args:
            labels (Sequence[str]): Class names in model output order.
            window_size (int): Number of recent predictions that vote. Must be at least 1.
            conf_threshold (float): Minimum top probability for a label vote
            vote_ratio (float): Fraction of the window required for a stable label so that at most one label can qualify.
            min_margin (float): Minimum gap between the top two probabilities. ``0`` disables the check.
            cooldown_s (float): Minimum number of seconds between emissions.
            repeat_after_s (float | None): Seconds after which a held label is emitted again. ``None`` disables timed repeats.

        Raises:
            ValueError: If ``labels`` is empty or a numeric setting is out of range.
        """

        if not labels:
            raise ValueError("labels must not be empty.")
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be in [0, 1].")
        if not 0.5 < vote_ratio <= 1.0:
            raise ValueError("vote_ratio must be in (0.5, 1.0].")
        if min_margin < 0.0:
            raise ValueError("min_margin must be >= 0.")
        if cooldown_s < 0.0:
            raise ValueError("cooldown_s must be >= 0.")
        if repeat_after_s is not None and repeat_after_s <= 0.0:
            raise ValueError("repeat_after_s must be > 0 or None.")

        self.labels = tuple(labels)
        self.window_size = window_size
        self.conf_threshold = conf_threshold
        self.vote_ratio = vote_ratio
        self.min_margin = min_margin
        self.cooldown_s = cooldown_s
        self.repeat_after_s = repeat_after_s

        # Votes needed inside the window for a label to be stable.
        # Rounding up ensures the configured fraction is always met.
        self._required = math.ceil(vote_ratio * window_size)

        self._votes: deque[tuple[Optional[str], float]] = deque(maxlen=window_size)
        self._last_emitted: Optional[str] = None
        self._last_emit_time = -math.inf

    @classmethod
    def for_static(cls, labels: Sequence[str], **overrides) -> "PredictionSmoother":
        """Create a smoother with default settings for the static handshape model.

        Uses a window of 10, confidence threshold of 0.80,
        vote ratio of 0.6, and no cooldown.
        Timed repeats are disabled.

        Args:
            labels (Sequence[str]): Class names in model output order.
            **overrides (object): Constructor arguments that replace preset values.

        Returns:
            PredictionSmoother: Configured smoother instance.

        Raises:
            ValueError: If ``labels`` or a resulting setting is invalid.
        """

        settings = dict(
            window_size=10, conf_threshold=0.80, vote_ratio=0.6,
            cooldown_s=0.0, repeat_after_s=None,
        )
        settings.update(overrides)
        return cls(labels, **settings)

    @classmethod
    def for_dynamic(cls, labels: Sequence[str], **overrides) -> "PredictionSmoother":
        """Create a smoother with default settings for the dynamic sign model.

        Uses a window of 5, confidence threshold of 0.70,
        vote ratio of 0.6, and a 1-second cooldown.
        Timed repeats are disabled.

        Args:
            labels (Sequence[str]): Class names in model output order.
            **overrides (object): Constructor arguments that replace preset values.

        Returns:
            PredictionSmoother: Configured smoother instance.

        Raises:
            ValueError: If ``labels`` or a resulting setting is invalid.
        """

        settings = dict(
            window_size=5, conf_threshold=0.70, vote_ratio=0.6,
            cooldown_s=1.0, repeat_after_s=None,
        )
        settings.update(overrides)
        return cls(labels, **settings)
    
    def update(
        self,
        probs: Sequence[float],
        timestamp: Optional[float] = None,
    ) -> SmoothedOutput:
        """Add one prediction to the voting window.

        A prediction that fails the confidence or margin check is recorded as an
        abstention.

        Args:
            probs (Sequence[float]): One probability per label, with softmax already
                applied.
            timestamp (float | None): Time in seconds from a monotonic clock. ``None``
                uses ``time.perf_counter()``. Use the same clock for every call.

        Returns:
            SmoothedOutput: Stable label state after this prediction.

        Raises:
            ValueError: If the number of probabilities does not match ``labels``, or
                any value is NaN or infinite.
        """

        probs = np.asarray(probs, dtype=np.float64).ravel()

        if probs.shape[0] != len(self.labels):
            raise ValueError(
                f"Expected {len(self.labels)} probabilities, got {probs.shape[0]}."
            )
        if not np.isfinite(probs).all():
            raise ValueError("Probabilities contain NaN or infinity.")

        order = np.argsort(probs)[::-1]
        top = int(order[0])
        confidence = float(probs[top])
        runner_up = float(probs[order[1]]) if len(order) > 1 else 0.0

        raw_label = self.labels[top]
        accepted = (
            confidence >= self.conf_threshold
            and (confidence - runner_up) >= self.min_margin
        )

        return self._vote(
            label=raw_label if accepted else None,
            confidence=confidence,
            raw_label=raw_label,
            now=self._now(timestamp),
        )

    def update_logits(
        self,
        logits: Sequence[float],
        timestamp: Optional[float] = None,
    ) -> SmoothedOutput:
        """Apply softmax to raw model outputs and add the prediction.

        Args:
            logits (Sequence[float]): One raw score per label.
            timestamp (float | None): Time in seconds, as described in ``update()``.

        Returns:
            SmoothedOutput: Stable label state after this prediction.

        Raises:
            ValueError: If the resulting probabilities are rejected by ``update()``.
        """

        return self.update(softmax(logits), timestamp)

    def skip(self, timestamp: Optional[float] = None) -> SmoothedOutput:
        """Record an abstention when there is nothing to classify.

        Repeated skips remove support for the stable label until it is released.

        Args:
            timestamp (float | None): Time in seconds, as described in ``update()``.

        Returns:
            SmoothedOutput: Stable label state after the abstention. ``emitted`` can be
            ``True`` if an emission delayed by the cooldown becomes due.
        """

        return self._vote(
            label=None, confidence=0.0, raw_label=None,
            now=self._now(timestamp),
        )

    def reset(self) -> None:
        """Clear the voting window and emission history."""

        self._votes.clear()
        self._last_emitted = None
        self._last_emit_time = -math.inf

    @staticmethod
    def _now(timestamp: Optional[float]) -> float:
        """Return ``timestamp``, or the performance counter if it is ``None``."""

        return time.perf_counter() if timestamp is None else float(timestamp)

    def _vote(
        self,
        label: Optional[str],
        confidence: float,
        raw_label: Optional[str],
        now: float,
    ) -> SmoothedOutput:
        """Record a vote, find the stable label, and decide whether to emit it.

        Args:
            label (str | None): Accepted label, or ``None`` for an abstention.
            confidence (float): Top probability of the prediction.
            raw_label (str | None): Top label before filtering.
            now (float): Current time in seconds.

        Returns:
            SmoothedOutput: Updated label state.
        """

        # Abstentions are stored too, so uncertain input can release a label.
        self._votes.append((label, confidence))

        # Majority vote over accepted (non-abstaining) predictions.
        counts = Counter(l for l, _ in self._votes if l is not None)
        stable: Optional[str] = None
        stable_conf = 0.0
        stable_votes = 0

        if counts:
            winner, n = counts.most_common(1)[0]
            if n >= self._required:
                stable = winner
                stable_votes = n
                stable_conf = float(np.mean(
                    [c for l, c in self._votes if l == winner]
                ))

        # Decide whether this update should trigger an action.
        emitted = False

        if stable is None:
            # Released: the same label may be emitted again next time.
            self._last_emitted = None
        else:
            is_new = stable != self._last_emitted
            repeat_due = (
                self.repeat_after_s is not None
                and not is_new
                and (now - self._last_emit_time) >= self.repeat_after_s
            )
            cooled = (now - self._last_emit_time) >= self.cooldown_s

            if (is_new or repeat_due) and cooled:
                emitted = True
                self._last_emitted = stable
                self._last_emit_time = now

        return SmoothedOutput(
            label=stable,
            confidence=stable_conf,
            votes=stable_votes,
            window_size=self.window_size,
            emitted=emitted,
            raw_label=raw_label,
            raw_confidence=confidence,
        )