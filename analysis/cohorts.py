"""The paper's three cohorts, each with 200 questions from three benchmarks."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from revision_risk import crossed_risks, normalize, resample

DATA = Path(__file__).resolve().parents[1] / "data"
TASKS = ("ARC-Challenge", "CommonsenseQA", "OpenBookQA")


@dataclass(frozen=True)
class Cohort:
    file: str
    name: str
    anchor: int
    horizon: int
    # First task's bootstrap seed and the step between tasks, as used in the paper.
    seed: int
    seed_step: int
    sensitivity_seed: int

    @cached_property
    def data(self) -> dict:
        with np.load(DATA / self.file) as file:
            return dict(file)

    @cached_property
    def rules(self) -> dict:
        """Scores under each rule, shaped (tasks, questions, depths, choices)."""
        total = self.data["sum"]
        return {
            "sum": normalize(total, self.data["token_length"], 0),
            "token": normalize(total, self.data["token_length"]),
            "byte": normalize(total, self.data["byte_length"]),
            "character": normalize(total, self.data["character_length"]),
        }

    @cached_property
    def samples(self) -> list:
        """The 2,000 resamples per task behind the paper's original intervals."""
        n = self.data["gold"].shape[1]
        return [resample(n, self.seed + self.seed_step * t) for t in range(len(TASKS))]

    @cached_property
    def sensitivity_samples(self) -> list:
        """The 20,000 resamples per task behind Table 5 and the checks in Section 3.5."""
        n = self.data["gold"].shape[1]
        return [resample(n, self.sensitivity_seed + t, 20_000) for t in range(len(TASKS))]

    def risks(self, rules, samples=None, fraction=0.5):
        """Crossed risks per task, shaped (tasks, answer rules, selection rules, draws).

        Rules are names such as "byte", or arrays of scores.
        """
        rules = [self.rules[rule] if isinstance(rule, str) else rule for rule in rules]
        return np.array([
            crossed_risks([rule[t] for rule in rules], self.anchor, self.horizon, fraction, sample)
            for t, sample in enumerate(samples or self.samples)])


HUGINN = Cohort("huginn.npz", "Huginn, earlier questions", 16, 128, 2026090681, 2, 2026092801)
OURO = Cohort("ouro.npz", "Ouro, earlier questions", 2, 4, 2026090691, 1, 2026092801)
OURO_NEW = Cohort("ouro-new-questions.npz", "Ouro, new questions", 2, 4, 2026090711, 1, 2026092901)
COHORTS = {"huginn": HUGINN, "ouro": OURO, "ouro-new-questions": OURO_NEW}

# The question in the README figure: number 62 of the new CommonsenseQA questions (MIT license).
EXAMPLE = (1, 62)
QUESTION = "If you're attending school and are falling asleep\nyou're likely experiencing what?"
CHOICES = ("boredom", "malaria", "graduate", "inspiration", "detention")
