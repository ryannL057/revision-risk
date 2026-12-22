"""Lay the recomputed numbers out like the tables in the paper."""
from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal

from . import results
from .cohorts import COHORTS, TASKS


def number(value: float) -> str:
    """Two decimals, with exact halves going to the even digit as in the paper's tables."""
    rounded = Decimal(repr(round(value, 9))).quantize(Decimal("0.01"), ROUND_HALF_EVEN)
    return str(rounded + 0)  # adding 0 turns -0.00 into 0.00


def spread(values) -> str:
    estimate, low, high = map(number, values)
    return f"{estimate} [{low}, {high}]"


def main_comparison() -> str:
    """The numbers of the README figure for every cohort."""
    def line(answers, questions, cells):
        return f"{answers:13}{questions:11}" + "".join(f"{cell:>19}" for cell in cells)

    names = [cohort.name.split(", ") for cohort in COHORTS.values()]
    columns = [results.main_comparison(cohort) for cohort in COHORTS.values()]
    lines = ["Revision risk (%) when half of the questions are answered early", "",
             line("answers", "questions", [f"{model}," for model, _ in names]),
             line("from", "picked by", [questions for _, questions in names])]
    for i, pair in enumerate(columns[0]):
        lines += [""] if i % 2 == 0 else []
        lines.append(line(*pair, [number(column[pair][0]) for column in columns]))
    return "\n".join(lines)


def table(header: list, rows: list, text_columns: int = 1) -> str:
    """A Markdown table with the numbers aligned right."""
    header = [name if name.startswith("r(") else name[0].upper() + name[1:] for name in header]
    rule = ["---"] * text_columns + ["---:"] * (len(header) - text_columns)
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [header, rule, *rows])


def markdown(found: dict) -> str:
    """Tables 4 to 7 and the numbers quoted in the text of Section 3."""
    names = [cohort.name for cohort in COHORTS.values()]
    each = [(cohort.name, found[key]) for key, cohort in COHORTS.items()]
    parts = ["# Recomputed results", (
        "Risks are percentages of the released questions. Differences are percentage points. "
        "Brackets hold 95% bootstrap intervals. These are the paper's words: the readout gives "
        "the answers, the margin picks the questions, and the byte mean and token mean are the "
        "README's byte score and token score.")]

    risks = ["matched, byte", "matched, token", "crossed"]
    legs = ["complete procedure", "margin leg", "readout leg"]
    parts += ["## Table 4. Risk at 50% release", table(
        ["Cohort", *risks, *legs],
        [[name, *(number(r["table 4"][k][0]) for k in risks),
          *(spread(r["table 4"][k]) for k in legs)] for name, r in each])]
    parts += ["## Table 5. Margin leg by task", table(
        ["Task", *names],
        [[task, *(spread(r["table 5"][task]) for _, r in each)] for task in TASKS])]
    cells = ["r(v, v)", "r(w, w)", "r(v, w)", "r(w, v)"]
    parts += ["## Table 6. Risk for each pair of rules", table(
        ["Cohort", "Pair (v, w)", *cells, "Crossed - matched"],
        [[name, pair, *(number(row[c][0]) for c in cells),
          spread(row["crossed - matched"])]
         for name, r in each for pair, row in r["table 6"].items()], text_columns=2)]
    parts += ["## Table 7. The models' exit signals", table(
        ["Cohort", "Exit signal", "Risk", "Minus matched", "Minus token crossed"],
        [[name, signal, number(row["risk"][0]), spread(row["minus matched"]),
          spread(row["minus token crossed"])]
         for name, r in each for signal, row in r["table 7"].items()], text_columns=2)]

    counts = ["both", "byte only", "sum only", "neither"]
    parts += ["## Section 3.1. Questions revised under the byte mean and the sum", table(
        ["Cohort", *counts, "kappa", "positive agreement", "negative agreement"],
        [[name, *(r["figure 1"][k] for k in counts), *(f"{r['figure 1'][k]:.3f}" for k in (
            "kappa", "positive agreement", "negative agreement"))] for name, r in each])]
    parts += ["## Section 3.2. Both answer rules, and exponents 0.5 or more apart (far)", table(
        ["Cohort", "Crossed - matched, mean of both answer rules",
         "Token exponents, far - equal", "Byte exponents, far - equal"],
        [[name, spread(r["both directions"]["revision risk"]),
          *(spread(r["figure 2"][unit]["far minus diagonal"]) for unit in ("token", "byte"))]
         for name, r in each])]
    parts += ["## Section 3.3. Huginn's default thresholds at step 16", table(
        ["Exit signal", *(f"{task}, released of 200" for task in TASKS), "Risk",
         "Risk when byte margins release as many"],
        [[signal, *row["released"], *(number(row[k]) if k in row else "" for k in (
            "risk", "matched risk"))]
         for signal, row in found["huginn"]["default thresholds"].items()])]
    rescaling = found["ouro-new-questions"]["rescaling"]
    parts += ["## Section 3.4. Rescaling the selection margin (Ouro, new questions)", table(
        ["Quantity", "Value"],
        [[f"{k} risk", number(v)] for k, v in rescaling["risk"].items()]
        + [[k, spread(v)] for k, v in rescaling.items() if k not in ("risk", "sweep")])]
    parts += ["## Section 3.5. Release fraction, undone revisions and accuracy", table(
        ["Cohort", "Margin leg over release fractions", "Undone / revised, byte mean",
         "Undone / revised, token mean", "Hybrid accuracy, crossed - matched"],
        [[name, " to ".join(number(f(r["figure 3"]["margin leg"])) for f in (min, max)),
          *(f"{r['returned'][rule]['undone']} / {r['returned'][rule]['revised']}"
            for rule in ("byte", "token")), spread(r["both directions"]["hybrid accuracy"])]
         for name, r in each]),
        "The paper does not report the accuracy difference for the new questions."]
    parts += ["## Section 3.5. Margin leg in other observation windows", table(
        ["Cohort", "Anchor-horizon", "Revised at any time", "Revised at the final depth"],
        [[name, window, spread(row["any time"]), spread(row["final depth"])]
         for name, r in each for window, row in r["windows"].items()], text_columns=2)]
    fixed = list(each[0][1]["fixed winners"])
    parts += ["## Section 3.6. Answers that no token exponent changes, of 600 questions", table(
        ["Cohort", *fixed], [[name, *r["fixed winners"].values()] for name, r in each])]
    parts += ["## Baseline. Early questions chosen at random (not in the paper)", table(
        ["Cohort", "Byte-mean answers", "Token-mean answers"],
        [[name, *(spread(r["random selection"][rule]) for rule in ("byte", "token"))]
         for name, r in each])]
    return "\n\n".join(parts) + "\n"
