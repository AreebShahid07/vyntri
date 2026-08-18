"""Deterministic accuracy-target / time-budget escalation scheduler (v0.6).

Ports the V3 Phase 7 escalation ladder (research: ``vyntri/refinement/
scheduler.py``) to the public stack. Master spec §29 (target accuracy),
§30 (time budget), §56, §59 (``propose`` / ``observe`` / ``stop``), §68
(performance accounting).

The ladder, cheapest first (each rung validated on the validation split
only -- the final test set is never touched):

- ``ridge``               analytic ridge on raw frozen features (cheapest).
- ``fk``                  the full *configured* analytic pipeline (FK +
                          shrinkage + ridge). Skipped from the ladder when
                          ``whitening="none"`` (it would duplicate ``ridge``).
- ``refine_last_layer``   limited, budget-aware gradient refinement
                          (head-only fine-tuning, V3 Stage 9 protocol).

Rules (deterministic and explainable):

- stop as soon as a stage reaches ``target_accuracy``;
- ``max_time_s`` budgets the ladder only (V3 41.1): it starts when the
  ladder starts, i.e. after feature extraction (which is cached and reported
  separately). The first stage always runs so a fitted model is always
  produced; remaining stages are skipped with reason ``budget_exhausted``;
- selection is validation-only (V3 41.2). The selected analytic
  configuration is refit on train + validation before being returned; the
  gradient refinement artifact is time-budgeted training output and is not
  re-run.

Every decision is recorded in :class:`ScheduleResult` (per-stage accuracy,
cost, elapsed, whether the target was reached, and the reason for each
choice).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from ..exceptions import ConfigurationError

#: Human-readable description of what each rung adds (expected gain).
_STAGE_DESCRIPTIONS = {
    "ridge": "cheapest baseline: analytic ridge on raw frozen features",
    "fk": "configured analytic pipeline (FK or SLCE projection + shrinkage + ridge)",
    "refine_last_layer": "limited gradient refinement: head-only fine-tuning",
}


def build_ladder(whitening: str) -> List[str]:
    """The deterministic escalation ladder for a configured whitening.

    ``whitening="none"`` drops the ``fk`` rung (it would be a duplicate of
    ``ridge``). Everything else escalates ridge -> fk -> refine_last_layer.
    """
    stages = ["ridge"]
    if whitening != "none":
        stages.append("fk")
    stages.append("refine_last_layer")
    return stages


@dataclass
class StageResult:
    """One rung of the escalation ladder: what ran, what it scored, why."""

    name: str
    accuracy: Optional[float] = None
    fit_s: float = 0.0
    total_elapsed_s: float = 0.0
    reached_target: bool = False
    skipped: str = ""  # "" | "budget_exhausted"
    expected_gain: str = ""
    decision: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "accuracy": self.accuracy,
            "fit_s": round(self.fit_s, 4),
            "total_elapsed_s": round(self.total_elapsed_s, 4),
            "reached_target": self.reached_target,
            "skipped": self.skipped,
            "expected_gain": self.expected_gain,
            "decision": self.decision,
        }


@dataclass
class ScheduleResult:
    """Outcome of an escalation run: every decision, plus the selection.

    ``best_accuracy`` is the *selection* accuracy: validation accuracy of
    the train-fitted model for the best stage. If the analytic winner was
    refit on train + validation (V3 41.2), ``refit_val_acc`` reports the
    refit model's accuracy on the validation split for transparency -- it is
    never used for selection.
    """

    stages: List[StageResult] = field(default_factory=list)
    best_name: str = ""
    best_accuracy: float = -1.0
    target_accuracy: Optional[float] = None
    max_time_s: Optional[float] = None
    seed: int = 42
    total_s: float = 0.0
    target_reached: bool = False
    refit_on_train_val: bool = True
    refit_s: float = 0.0
    refit_val_acc: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "best_name": self.best_name,
            "best_accuracy": self.best_accuracy,
            "target_accuracy": self.target_accuracy,
            "max_time_s": self.max_time_s,
            "seed": self.seed,
            "total_s": round(self.total_s, 4),
            "target_reached": self.target_reached,
            # V3 41.1: the budget covers the adaptation ladder only.
            "budget_scope": "adaptation_ladder_only",
            "refit_on_train_val": self.refit_on_train_val,
            "refit_s": round(self.refit_s, 4),
            "refit_val_acc": self.refit_val_acc,
            "stages": [s.to_dict() for s in self.stages],
        }


class EscalationScheduler:
    """Run the cheap-methods-first ladder until target or budget is hit.

    Pure decision-maker (Master spec §59): :meth:`propose` asks for the next
    stage, :meth:`observe` records its outcome, :meth:`stop` reports whether
    the run should end. The caller (``Vyntri.fit``) executes stages and feeds
    back ``(accuracy, fit_s)``. Every decision is recorded in
    :meth:`finish`'s :class:`ScheduleResult`.

    Parameters
    ----------
    target_accuracy:
        Stop as soon as a stage's validation accuracy reaches this value.
        Must be in ``(0, 1]``.
    max_time_s:
        Wall-clock budget for the ladder (V3 41.1: adaptation only, starts
        when the ladder starts). The first stage always runs so a fitted
        model is always produced; remaining stages are skipped with reason
        ``budget_exhausted``. Must be ``> 0``.
    seed:
        Recorded for provenance; the ladder itself is deterministic.
    ladder:
        Stage names in escalation order (default: :func:`build_ladder`).
    clock:
        Injectable time source (defaults to ``time.perf_counter``); used by
        tests to make budget decisions deterministic.
    """

    def __init__(
        self,
        target_accuracy: Optional[float] = None,
        max_time_s: Optional[float] = None,
        seed: int = 42,
        ladder: Optional[List[str]] = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if target_accuracy is not None and not (0.0 < target_accuracy <= 1.0):
            raise ConfigurationError(
                f"target_accuracy must be in (0, 1], got {target_accuracy}."
            )
        if max_time_s is not None and max_time_s <= 0:
            raise ConfigurationError(
                f"max_time_s must be > 0, got {max_time_s}."
            )
        self.target_accuracy = target_accuracy
        self.max_time_s = max_time_s
        self.seed = seed
        self.ladder = list(ladder) if ladder is not None else build_ladder("fk")
        self._clock = clock
        self._t_start = clock()
        self._index = 0
        self._stages: List[StageResult] = []
        self._target_reached = False
        self._best_acc = -1.0
        self._best_name = ""

    # ------------------------------------------------------------------
    def elapsed(self) -> float:
        return self._clock() - self._t_start

    def remaining_time(self) -> Optional[float]:
        """Remaining budget in seconds, or ``None`` when unbounded."""
        if self.max_time_s is None:
            return None
        return max(0.0, self.max_time_s - self.elapsed())

    # ------------------------------------------------------------------
    def propose(self) -> Optional[str]:
        """Next stage name, or ``None`` when the run should stop.

        Stops when the target was reached or the ladder is exhausted. If the
        budget expired, records every remaining stage as skipped
        (``budget_exhausted``) and returns ``None``. The first stage always
        runs regardless of the budget, so the caller can always produce a
        fitted model.
        """
        if self._target_reached or self._index >= len(self.ladder):
            return None
        elapsed = self.elapsed()
        if self.max_time_s is not None and self._index > 0 and elapsed >= self.max_time_s:
            for name in self.ladder[self._index:]:
                self._stages.append(
                    StageResult(
                        name=name,
                        total_elapsed_s=elapsed,
                        skipped="budget_exhausted",
                        expected_gain=_STAGE_DESCRIPTIONS.get(name, ""),
                        decision=(
                            f"Budget ({self.max_time_s}s) exhausted before this "
                            "stage; skipped deterministically."
                        ),
                    )
                )
            self._index = len(self.ladder)
            return None
        name = self.ladder[self._index]
        self._index += 1
        return name

    def observe(self, stage: str, accuracy: Optional[float], fit_s: float) -> None:
        """Record the outcome of ``stage`` and update the selection."""
        elapsed = self.elapsed()
        reached = (
            accuracy is not None
            and self.target_accuracy is not None
            and accuracy >= self.target_accuracy
        )
        if reached:
            decision = "Target reached; stop escalating."
        else:
            decision = "Target not reached; escalate to the next stage."
        if accuracy is not None and accuracy > self._best_acc:
            self._best_acc = accuracy
            self._best_name = stage
        self._stages.append(
            StageResult(
                name=stage,
                accuracy=accuracy,
                fit_s=fit_s,
                total_elapsed_s=elapsed,
                reached_target=reached,
                expected_gain=_STAGE_DESCRIPTIONS.get(stage, ""),
                decision=decision,
            )
        )
        if reached:
            self._target_reached = True

    def stop(self) -> bool:
        """Whether the run should end (target reached or ladder exhausted)."""
        return self._target_reached or self._index >= len(self.ladder)

    # ------------------------------------------------------------------
    def finish(self, total_s: float) -> ScheduleResult:
        """The full decision log and the validation-only selection."""
        return ScheduleResult(
            stages=list(self._stages),
            best_name=self._best_name,
            best_accuracy=self._best_acc,
            target_accuracy=self.target_accuracy,
            max_time_s=self.max_time_s,
            seed=self.seed,
            total_s=total_s,
            target_reached=self._target_reached,
        )
