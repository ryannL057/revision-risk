"""Revision risk: how often answers given early would change at a later depth.

    python revision_risk.py data/ouro-new-questions.npz --anchor 2

Score arrays have shape (questions, depths, choices). Higher is better, and -inf marks a
choice that a question does not have. A depth is a pass of a looped model or an exit layer,
counted from 1. To release a question is to answer it early.
"""
from __future__ import annotations

import argparse

import numpy as np


def normalize(total, length, exponent=1.0):
    """Divide each summed log-likelihood by length ** exponent.

    An exponent of 0 keeps the sum. An exponent of 1 gives the mean per token or per byte.
    A length of 0 marks a choice that the question does not have.
    """
    total = np.asarray(total, dtype=float)                  # questions x depths x choices
    length = np.asarray(length, dtype=float)[..., None, :]  # questions x 1 x choices
    if (length < 0).any():
        raise ValueError("lengths cannot be negative")
    absent = length == 0
    return np.where(absent, -np.inf, total / np.where(absent, 1, length) ** exponent)


def check(scores, *depths):
    """Reject depths outside the stored range, NaN scores and questions without choices."""
    stored = scores.shape[-2]
    for depth in depths:
        if not 1 <= depth <= stored:
            raise ValueError(f"depths count from 1 to {stored}, got {depth}")
    # The best score is NaN if any score is, and -inf if there are no choices.
    if not np.isfinite(scores.max(axis=-1)).all():
        raise ValueError("the scores contain NaN or a question without choices")


def margin(scores, depth):
    """Lead of the best choice over the second best at one depth."""
    scores = np.asarray(scores, dtype=float)
    check(scores, depth)
    ranked = np.sort(scores[..., depth - 1, :], axis=-1)  # questions x choices
    return ranked[..., -1] - ranked[..., -2]


def revised(scores, anchor, horizon=None, final_only=False):
    """Whether the answer at the anchor changes at any later depth up to the horizon.

    An answer that changes and then changes back counts as revised. Set final_only to
    compare the anchor with the horizon alone.
    """
    scores = np.asarray(scores, dtype=float)
    horizon = scores.shape[-2] if horizon is None else horizon
    check(scores, anchor, horizon)
    if anchor >= horizon:
        raise ValueError(f"the horizon {horizon} must come after the anchor {anchor}")
    answers = scores.argmax(axis=-1)  # questions x depths
    early = answers[..., anchor - 1, None]
    later = answers[..., horizon - 1 if final_only else anchor:horizon]
    return (later != early).any(axis=-1)


def release(signal, fraction=0.5):
    """Weights that release a fraction of the questions, highest signal first.

    Negate a signal that is low when the model should stop. Questions tied at the cut-off
    share the remaining places equally.
    """
    signal = np.asarray(signal, dtype=float)
    if np.isnan(signal).any():
        raise ValueError("the signal contains NaN")
    if not 0 < fraction <= 1:
        raise ValueError(f"the fraction must be above 0 and at most 1, got {fraction}")
    n = signal.shape[-1]
    places = round(fraction * n)
    if places == 0:
        raise ValueError(f"a fraction of {fraction} releases none of the {n} questions")
    cutoff = np.partition(signal, n - places, axis=-1)[..., n - places, None]
    above, tied = signal > cutoff, signal == cutoff
    share = (places - above.sum(axis=-1)) / tied.sum(axis=-1)
    return above + tied * share[..., None]


def risk(changed, weights):
    """Share of the released questions whose answer changed."""
    return (weights * changed).sum(axis=-1) / weights.sum(axis=-1)


def crossed_risks(rules, anchor, horizon=None, fraction=0.5, sample=slice(None),
                  final_only=False):
    """Revision risk for every pair of answer rule and selection rule.

    `rules` lists one score array per scoring rule. Entry [i, j] of the result reads answers
    with rule i and releases the questions that have the largest margins under rule j.
    `final_only` is passed on to `revised`.

    Pass question indices from `resample` as `sample` to get one risk per draw in each entry:

        risks = crossed_risks(rules, anchor, sample=resample(n, seed=0))
        interval(risks[0, 1] - risks[0, 0])  # estimate, low, high in percentage points
    """
    changed = [revised(scores, anchor, horizon, final_only)[sample] for scores in rules]
    released = [release(margin(scores, anchor)[sample], fraction) for scores in rules]
    return np.array([[risk(c, r) for r in released] for c in changed])


def resample(n, seed, draws=2000):
    """Question indices for a bootstrap. Row 0 is the original sample."""
    rng = np.random.default_rng(seed)
    return np.vstack([np.arange(n), rng.integers(0, n, size=(draws, n))])


def interval(values, level=0.95):
    """Estimate from row 0 with a percentile interval from the other rows, in percent."""
    tail = (1 - level) / 2
    low, high = np.quantile(values[1:], [tail, 1 - tail])
    return [100 * float(values[0]), 100 * float(low), 100 * float(high)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print the revision risk for every pair of answer rule and selection rule.")
    parser.add_argument("scores", help="a file from data/, or any .npz file with the fields "
                                       "sum, token_length and byte_length")
    parser.add_argument("--anchor", type=int, required=True, help="depth of the early answer")
    parser.add_argument("--horizon", type=int, help="last depth to check (default: all stored)")
    parser.add_argument("--release", type=float, default=0.5,
                        help="fraction of questions answered early (default: 0.5)")
    args = parser.parse_args()

    with np.load(args.scores) as file:
        total, token, byte = file["sum"], file["token_length"], file["byte_length"]
    if total.ndim == 3:
        total, token, byte = total[None], token[None], byte[None]
    names = ["sum", "token score", "byte score"]
    try:
        rules = [normalize(total, token, 0), normalize(total, token), normalize(total, byte)]
        table = np.mean([crossed_risks(task, args.anchor, args.horizon, args.release)
                         for task in zip(*rules)], axis=0)
    except ValueError as error:
        parser.error(str(error))
    # For questions picked at random, expect the rate in all questions.
    at_random = [revised(scores, args.anchor, args.horizon).mean() for scores in rules]

    tasks, n, depths, _ = total.shape
    early = release(margin(rules[0][0], args.anchor), args.release).sum()
    average, questions = "", f"the {n} questions"
    if tasks > 1:
        average, questions = f", averaged over {tasks} tasks,", f"each task's {n} questions"
    print(f"Revision risk (%){average} when {early:.0f} of {questions} are\n"
          f"answered at depth {args.anchor} and checked through depth {args.horizon or depths}\n")
    print(f"{'answers':14}questions picked by\n{'from':14}"
          + "".join(f"{name:>13}" for name in [*names, "chance"]))
    for name, row, base in zip(names, table, at_random):
        print(f"{name:14}" + "".join(f"{100 * value:13.2f}" for value in [*row, base]))


if __name__ == "__main__":
    main()
