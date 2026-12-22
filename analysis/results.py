"""The numbers in Section 3 of the paper, recomputed from the stored scores.

The paper calls the answer rule the readout and the selection rule the margin. Risks and
their differences are [estimate, low, high] in percent or percentage points.
"""
from __future__ import annotations

import numpy as np

from revision_risk import interval, margin, normalize, release, revised, risk

from .cohorts import HUGINN, OURO_NEW, TASKS

EXPONENTS = np.round(np.linspace(0, 1, 11), 1)
FRACTIONS = np.round(np.linspace(0.05, 0.95, 19), 2)

# Observation windows (anchor, horizon) compared in Section 3.5.
HUGINN_WINDOWS = [(2, 4)] + [
    (anchor, horizon) for horizon in (32, 64, 128) for anchor in (2, 8, 16, 32, 64)
    if anchor < horizon]
OURO_WINDOWS = [(1, 2), (1, 3), (2, 3), (1, 4), (2, 4), (3, 4)]

# Exit signals in the order of Table 7. A model stops when a +1 signal is high or a -1 signal
# is low, so the sign puts the questions it would stop on first.
EXIT_SIGNALS = {
    "exit_kl": ("KL between steps", -1),
    "exit_latent_change": ("latent change", -1),
    "exit_minp_kl": ("min-p KL", -1),
    "exit_cosine_distance": ("latent cosine distance", -1),
    "exit_argmax_run": ("argmax stability", 1),
    "exit_entropy_change": ("entropy change", -1),
    "exit_gate_cumulative": ("gate, cumulative", 1),
    "exit_gate_instantaneous": ("gate, instantaneous", 1),
    "exit_gate_prompt_mean": ("gate, prompt mean", 1),
    "exit_hidden_displacement": ("hidden-state displacement", -1),
}
# Huginn stops at these values by default in its released code.
DEFAULT_THRESHOLDS = {
    "exit_kl": 1e-3, "exit_latent_change": 0.03, "exit_minp_kl": 1e-5,
    "exit_cosine_distance": 1e-3, "exit_argmax_run": 5, "exit_entropy_change": 1e-3}


def compute(cohort) -> dict:
    """Every result below for one cohort."""
    found = {
        "table 4": table_4(cohort),
        "table 5": table_5(cohort),
        "table 6": table_6(cohort),
        "table 7": table_7(cohort),
        "figure 1": label_agreement(cohort),
        "figure 2": {unit: exponent_grid(cohort, unit) for unit in ("token", "byte")},
        "figure 3": release_sweep(cohort),
        "both directions": both_directions(cohort),
        "returned": returned(cohort),
        "windows": windows(cohort),
        "fixed winners": fixed_winners(cohort),
        "random selection": random_selection(cohort),
    }
    if cohort is HUGINN:
        found["default thresholds"] = default_thresholds(cohort)
    if cohort is OURO_NEW:
        found["rescaling"] = rescaling(cohort)
    return found


def table_4(cohort) -> dict:
    """Risk with the byte mean and the token mean in either role."""
    risks = cohort.risks(["byte", "token"]).mean(axis=0)
    byte, token, crossed = risks[0, 0], risks[1, 1], risks[0, 1]
    return {
        "matched, byte": interval(byte),
        "matched, token": interval(token),
        "crossed": interval(crossed),
        "complete procedure": interval(byte - token),
        "margin leg": interval(crossed - byte),
        "readout leg": interval(crossed - token),
    }


def table_5(cohort) -> dict:
    """The margin leg of Table 4 for each task, with 20,000 draws."""
    risks = cohort.risks(["byte", "token"], samples=cohort.sensitivity_samples)
    return {task: interval(r[0, 1] - r[0, 0]) for task, r in zip(TASKS, risks)}


def table_6(cohort) -> dict:
    """Risk for each pair of rules."""
    names = ["sum", "token", "byte", "character"]
    risks = cohort.risks(names).mean(axis=0)
    table = {}
    for first, second in (("byte", "token"), ("sum", "character"), ("sum", "token")):
        v, w = names.index(first), names.index(second)
        matched = np.maximum(risks[v, v], risks[w, w])
        crossed = np.minimum(risks[v, w], risks[w, v])
        table[f"{first}/{second}"] = {
            "r(v, v)": interval(risks[v, v]),
            "r(w, w)": interval(risks[w, w]),
            "r(v, w)": interval(risks[v, w]),
            "r(w, v)": interval(risks[w, v]),
            "crossed - matched": interval(crossed - matched),
        }
    return table


def table_7(cohort) -> dict:
    """Risk when the model's own exit signal releases questions, with byte-mean answers."""
    signals = {"matched": margin(cohort.rules["byte"], cohort.anchor),
               "crossed": margin(cohort.rules["token"], cohort.anchor)}
    for key, (_, sign) in EXIT_SIGNALS.items():
        if key in cohort.data:
            signals[key] = sign * cohort.data[key][..., cohort.anchor - 1].astype(float)
    risks = {key: byte_answer_risk(cohort, signal) for key, signal in signals.items()}
    return {
        name: {
            "risk": interval(risks[key]),
            "minus matched": interval(risks[key] - risks["matched"]),
            "minus token crossed": interval(risks[key] - risks["crossed"]),
        }
        for key, (name, _) in EXIT_SIGNALS.items() if key in risks}


def default_thresholds(cohort) -> dict:
    """Section 3.3: how many questions of each task meet Huginn's thresholds at the anchor.

    Where a threshold is met in every task, this also gives the risk with byte-mean answers,
    next to the risk when byte margins release as many questions.
    """
    byte = cohort.rules["byte"]
    changed, lead = revised(byte, cohort.anchor, cohort.horizon), margin(byte, cohort.anchor)
    table = {}
    for key, threshold in DEFAULT_THRESHOLDS.items():
        name, sign = EXIT_SIGNALS[key]
        value = cohort.data[key][..., cohort.anchor - 1]
        met = value >= threshold if sign > 0 else value < threshold
        table[name] = row = {"released": met.sum(axis=1).tolist()}
        if met.any(axis=1).all():
            row["risk"] = 100 * float(np.mean([c[m].mean() for c, m in zip(changed, met)]))
            row["matched risk"] = 100 * float(np.mean([
                risk(c, release(s, m.mean())) for c, s, m in zip(changed, lead, met)]))
    return table


def main_comparison(cohort) -> dict:
    """The README figure. Keys name what gives the answers, then what picks the questions."""
    crossed, random = table_6(cohort)["byte/token"], random_selection(cohort)
    return {
        ("byte score", "byte score"): crossed["r(v, v)"],
        ("token score", "token score"): crossed["r(w, w)"],
        ("byte score", "token score"): crossed["r(v, w)"],
        ("token score", "byte score"): crossed["r(w, v)"],
        ("byte score", "chance"): random["byte"],
        ("token score", "chance"): random["token"],
    }


def random_selection(cohort) -> dict:
    """Risk to expect when the early questions are chosen at random: the rate in all of them."""
    found = {}
    for rule in ("byte", "token"):
        changed = revised(cohort.rules[rule], cohort.anchor, cohort.horizon)
        found[rule] = interval(np.mean(
            [c[sample].mean(axis=-1) for c, sample in zip(changed, cohort.samples)], axis=0))
    return found


def byte_answer_risk(cohort, signal, fraction=0.5):
    """Task-averaged risk when any signal releases questions and byte means give answers."""
    changed = revised(cohort.rules["byte"], cohort.anchor, cohort.horizon)
    return np.mean([risk(c[sample], release(s[sample], fraction))
                    for c, s, sample in zip(changed, signal, cohort.samples)], axis=0)


def label_agreement(cohort) -> dict:
    """Figure 1a: whether byte means and sums mark the same questions as revised."""
    byte, total = (revised(cohort.rules[rule], cohort.anchor, cohort.horizon).ravel()
                   for rule in ("byte", "sum"))
    both, neither = np.sum(byte & total), np.sum(~byte & ~total)
    byte_only, sum_only = np.sum(byte & ~total), np.sum(~byte & total)
    split = byte_only + sum_only
    chance = byte.mean() * total.mean() + (1 - byte.mean()) * (1 - total.mean())
    return {
        "both": int(both), "byte only": int(byte_only),
        "sum only": int(sum_only), "neither": int(neither),
        "kappa": float(1 - split / byte.size / (1 - chance)),
        "positive agreement": float(2 * both / (2 * both + split)),
        "negative agreement": float(2 * neither / (2 * neither + split)),
    }


def exponent_grid(cohort, unit: str) -> dict:
    """Figure 2: exponent alpha for the answers (rows) and beta for the margins (columns)."""
    total, length = cohort.data["sum"], cohort.data[f"{unit}_length"]
    risks = cohort.risks([normalize(total, length, e) for e in EXPONENTS]).mean(axis=0)
    distance = np.round(np.abs(EXPONENTS[:, None] - EXPONENTS), 1)
    diagonal = risks[distance == 0].mean(axis=0)
    return {
        "risk": (100 * risks[..., 0]).tolist(),
        "far minus diagonal": interval(risks[distance >= 0.5].mean(axis=0) - diagonal),
    }


def release_sweep(cohort) -> dict:
    """Figure 3b: the margin leg at each release fraction."""
    leg = []
    for fraction in FRACTIONS:
        risks = cohort.risks(["byte", "token"], fraction=fraction).mean(axis=0)
        leg.append(100 * float(risks[0, 1, 0] - risks[0, 0, 0]))
    return {"margin leg": leg}


def both_directions(cohort) -> dict:
    """Crossed minus matched, averaged over byte-mean and token-mean answers.

    Hybrid accuracy keeps the early answer for released questions and the last answer for
    the others.
    """
    risks = cohort.risks(["byte", "token"]).mean(axis=0)
    gold, accuracy = cohort.data["gold"], []
    for t, sample in enumerate(cohort.samples):
        weights = [release(margin(cohort.rules[rule][t], cohort.anchor)[sample])
                   for rule in ("byte", "token")]
        for rule, (own, other) in (("byte", weights), ("token", weights[::-1])):
            correct = cohort.rules[rule][t].argmax(axis=-1) == gold[t][:, None]
            early = correct[:, cohort.anchor - 1][sample].astype(float)
            late = correct[:, cohort.horizon - 1][sample]
            accuracy.append(((other - own) * (early - late)).mean(axis=-1))
    return {
        "revision risk": interval((risks[0, 1] - risks[0, 0] + risks[1, 0] - risks[1, 1]) / 2),
        "hybrid accuracy": interval(np.mean(accuracy, axis=0)),
    }


def returned(cohort) -> dict:
    """Section 3.5: revisions over all 600 questions, and how many are undone by the end."""
    counts = {}
    for rule in ("byte", "token"):
        scores = cohort.rules[rule]
        ever = revised(scores, cohort.anchor, cohort.horizon)
        at_end = revised(scores, cohort.anchor, cohort.horizon, final_only=True)
        counts[rule] = {"revised": int(ever.sum()), "undone": int((ever & ~at_end).sum())}
    return counts


def windows(cohort) -> dict:
    """Section 3.5: the margin leg for other observation windows, with 20,000 draws.

    "any time" counts every change after the anchor. "final depth" compares the anchor with
    the horizon alone.
    """
    byte, token = cohort.rules["byte"], cohort.rules["token"]
    samples, table = cohort.sensitivity_samples, {}
    pairs = HUGINN_WINDOWS if cohort.horizon == 128 else OURO_WINDOWS
    for anchor in sorted({anchor for anchor, _ in pairs}):
        by_byte, by_token = ([release(margin(rule[t], anchor)[sample])
                              for t, sample in enumerate(samples)] for rule in (byte, token))
        for horizon in [last for first, last in pairs if first == anchor]:
            table[f"{anchor}-{horizon}"] = row = {}
            for outcome, final_only in (("any time", False), ("final depth", True)):
                changed = revised(byte, anchor, horizon, final_only)
                legs = []
                for t, sample in enumerate(samples):
                    drawn = changed[t][sample]
                    legs.append(risk(drawn, by_token[t]) - risk(drawn, by_byte[t]))
                row[outcome] = interval(np.mean(legs, axis=0))
    return table


def fixed_winners(cohort) -> dict:
    """Section 3.6: answers at the anchor that no exponent between 0 and 1 can change.

    If the sum and the token mean pick the same choice, so does every exponent in between.
    The two-point test also asks that no other choice ties with it, which "strict" counts.
    """
    winner = {rule: scores[:, :, cohort.anchor - 1].argmax(axis=-1)
              for rule, scores in cohort.rules.items()}
    fixed = winner["sum"] == winner["token"]
    strict = fixed & (margin(cohort.rules["sum"], cohort.anchor) > 0) & (
        margin(cohort.rules["token"], cohort.anchor) > 0)
    differs = winner["character"] != winner["token"]
    length = cohort.data["token_length"]
    longest = length.max(axis=-1, keepdims=True)
    return {
        "fixed": int(fixed.sum()),
        "fixed, but character mean differs": int((fixed & differs).sum()),
        "strict": int(strict.sum()),
        "strict, but character mean differs": int((strict & differs).sum()),
        "equal token counts": int(((length == longest) | (length == 0)).all(axis=-1).sum()),
    }


def rescaling(cohort) -> dict:
    """Section 3.4 and Figure 3a: which part of the length change lowers the risk.

    Going from token means to byte means divides each score by bytes per token. Q applies
    the question's average ratio, C the choice's own deviation from it, and QC both.
    """
    token = cohort.data["token_length"]
    present = token > 0
    ratio = np.where(present, cohort.data["byte_length"] / np.where(present, token, 1), 1.0)
    # Geometric mean over the question's choices. Absent choices add log(1) = 0.
    question = np.exp(np.log(ratio).sum(axis=-1) / present.sum(axis=-1))[..., None, None]
    choice = ratio[..., None, :] / question
    base = cohort.rules["token"]
    margins = {name: margin(scores, cohort.anchor) for name, scores in {
        "base": base, "Q": base / question, "C": base / choice,
        "QC": cohort.rules["byte"]}.items()}
    risks = {name: byte_answer_risk(cohort, m) for name, m in margins.items()}
    base_risk = risks["base"]
    return {
        "risk": {name: 100 * float(value[0]) for name, value in risks.items()},
        "Q - base": interval(risks["Q"] - base_risk),
        "C - base": interval(risks["C"] - base_risk),
        "QC - base": interval(risks["QC"] - base_risk),
        "interaction": interval(risks["QC"] - risks["C"] - risks["Q"] + base_risk),
        "sweep": {name: [100 * float(byte_answer_risk(cohort, m, f)[0]) for f in FRACTIONS]
                  for name, m in margins.items()},
    }
