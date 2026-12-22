"""Cases small enough to check by hand, the paper's main comparison and the READMEs."""
import contextlib
import dataclasses
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis import report, results
from analysis.cohorts import CHOICES, COHORTS, EXAMPLE, OURO_NEW
from reproduce import compare
from revision_risk import crossed_risks, interval, margin, normalize, release, resample, revised

ROOT = Path(__file__).resolve().parents[1]


def scores_for(*answers):
    """One question whose best choice at each depth is given, out of three."""
    return np.eye(3)[list(answers)][None]


def test_normalize_can_change_the_winner():
    total, length = np.array([[[-6.0, -4.0, -np.inf]]]), np.array([[3, 1, 0]])
    assert normalize(total, length, 0).tolist() == [[[-6, -4, -np.inf]]]
    assert normalize(total, length).tolist() == [[[-2, -4, -np.inf]]]
    with pytest.raises(ValueError):
        normalize(total, -length)


def test_margin_is_the_lead_of_the_best_choice():
    assert margin([[[1, 5, 3], [9, 2, 2]]], depth=1).tolist() == [2]


def test_a_change_that_is_undone_still_counts():
    scores = scores_for(0, 1, 0)
    assert revised(scores, anchor=1).tolist() == [True]
    assert revised(scores, anchor=1, final_only=True).tolist() == [False]


def test_changes_outside_the_window_do_not_count():
    assert revised(scores_for(1, 0, 0, 2), anchor=2, horizon=3).tolist() == [False]


@pytest.mark.parametrize("anchor, horizon", [(0, 2), (2, 2), (1, 4)])
def test_the_window_must_fit_the_stored_depths(anchor, horizon):
    with pytest.raises(ValueError):
        revised(scores_for(0, 1, 2), anchor, horizon)


def test_depths_count_from_one():
    with pytest.raises(ValueError):
        margin(scores_for(0, 1, 2), depth=0)


def test_nan_and_questions_without_choices_are_rejected():
    for bad in (np.nan, [-np.inf] * 3):
        scores = scores_for(0, 1, 2)
        scores[0, 1] = bad
        with pytest.raises(ValueError):
            revised(scores, anchor=1)
        with pytest.raises(ValueError):
            margin(scores, depth=2)
    with pytest.raises(ValueError):
        release([3, np.nan, 1, 0])


def test_tied_questions_share_the_remaining_places():
    np.testing.assert_allclose(release([4, 2, 2, 2, 0, 0]), [1, 2 / 3, 2 / 3, 2 / 3, 0, 0])
    np.testing.assert_allclose(release([[3, 1], [1, 1]]), [[1, 0], [0.5, 0.5]])


@pytest.mark.parametrize("fraction", [-0.5, 0, 0.1, 1.1, np.nan])
def test_release_needs_a_fraction_that_picks_some_questions(fraction):
    with pytest.raises(ValueError):
        release([4, 2, 2, 2], fraction)


def test_crossed_risks_by_hand():
    # Four questions, two depths, two choices. Under each rule the two questions with a large
    # lead keep their answer and the other two change it. The rules disagree on which is which.
    keep, change = [[5.0, 0.0], [5.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]
    first, second = np.array([keep, keep, change, change]), np.array([change, change, keep, keep])
    assert crossed_risks([first, second], anchor=1).tolist() == [[0, 1], [1, 0]]
    # At a third depth every answer is back, so nothing counts if only the last depth does.
    longer = [np.concatenate([rule, rule[:, :1]], axis=1) for rule in (first, second)]
    assert crossed_risks(longer, anchor=1).tolist() == [[0, 1], [1, 0]]
    assert crossed_risks(longer, anchor=1, final_only=True).tolist() == [[0, 0], [0, 0]]
    drawn = crossed_risks([first, second], anchor=1, sample=resample(4, seed=0, draws=10))
    assert drawn.shape == (2, 2, 11) and drawn[..., 0].tolist() == [[0, 1], [1, 0]]


def test_bootstrap_keeps_the_original_sample_first():
    sample = resample(5, seed=0, draws=10)
    assert sample.shape == (11, 5) and sample[0].tolist() == [0, 1, 2, 3, 4]
    assert interval(np.array([0.9, 0.1, 0.1, 0.1])) == [90, 10, 10]


@pytest.mark.parametrize("key", COHORTS)
def test_main_comparison_matches_the_paper(key):
    paper = json.loads((ROOT / "paper" / "results.json").read_text())[key]
    for name, table in (("table 4", results.table_4), ("figure 1", results.label_agreement)):
        found = table(COHORTS[key])
        for entry, value in paper[name].items():
            np.testing.assert_allclose(found[entry], value, atol=0.005, rtol=0, err_msg=entry)


def test_comparison_with_the_paper_counts_every_mismatch():
    paper = {"grid": [[1.0, 2.0], [3.0, 4.0]], "count": 5}
    assert list(compare({"grid": [[1.004, 2.0], [3.0, 4.0]], "count": 5}, paper)) == [
        ("grid", 4, 0), ("count", 1, 0)]
    assert list(compare({"grid": [[1.0, 2.1], [np.nan, 4.0]], "count": 5}, paper)) == [
        ("grid", 4, 2), ("count", 1, 0)]
    with pytest.raises(ValueError):
        list(compare({"grid": [1.0, 2.0], "count": 5}, paper))


def command_line(*arguments):
    command = [sys.executable, "revision_risk.py", *map(str, arguments)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)


def test_command_line_prints_every_pair_of_rules():
    printed = command_line("data/ouro-new-questions.npz", "--anchor", 2).stdout
    assert "100 of each task's 200 questions" in printed
    assert re.search(r"byte score +20\.83 +25\.67 +13\.67 +28\.33", printed)


def test_command_line_on_a_single_task(tmp_path):
    length = np.ones((3, 2), int)
    np.savez(tmp_path / "scores.npz", sum=-np.ones((3, 2, 2)), token_length=length,
             byte_length=length)
    assert "2 of the 3 questions" in command_line(tmp_path / "scores.npz", "--anchor", 1).stdout
    refused = command_line(tmp_path / "scores.npz", "--anchor", 1, "--release", 1.1)
    assert refused.returncode == 2 and "at most 1, got 1.1" in refused.stderr


def test_errata():
    """The numbers in paper/errata.md."""
    huginn, ouro, ouro_new = (results.fixed_winners(cohort) for cohort in COHORTS.values())
    total = {key: huginn[key] + ouro[key] + ouro_new[key] for key in huginn}
    assert total == {"fixed": 910, "fixed, but character mean differs": 267, "strict": 907,
                     "strict, but character mean differs": 266, "equal token counts": 332}
    stability = results.default_thresholds(COHORTS["huginn"])["argmax stability"]
    assert sum(stability["released"]) == 334
    assert stability["risk"] == pytest.approx(13.11, abs=0.005)
    assert stability["matched risk"] == pytest.approx(3.32, abs=0.005)
    questions = [slice(None)] * 3
    for cohort in COHORTS.values():  # Table 6, with byte lengths in place of character lengths
        for other in ("sum", "token"):
            np.testing.assert_array_equal(cohort.risks([other, "byte"], questions),
                                          cohort.risks([other, "character"], questions))


def test_readme_table():
    assert report.main_comparison() in (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("file", ["README.md", "data/README.md"])
def test_readme_examples(file, monkeypatch):
    """The comment at the end of each Python example is what it prints."""
    monkeypatch.chdir(ROOT)
    readme = (ROOT / file).read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)((?:# [^\n]*\n)+)```", readme, re.DOTALL)
    assert len(examples) == readme.count("```python") > 0
    namespace = {}
    for code, comment in examples:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(code, namespace)
        assert printed.getvalue() == re.sub("^# ", "", comment, flags=re.MULTILINE)


def test_readme_on_a_clear_lead():
    """It cuts the risk at least in half when one score picks the questions and answers them."""
    for cohort in COHORTS.values():
        found = results.main_comparison(cohort)
        for score in ("byte score", "token score"):
            assert found[score, score][0] <= found[score, "chance"][0] / 2


def test_readme_question():
    """What the README says about the question in its figure."""
    task, question = EXAMPLE
    answers, picked = {}, {}
    for rule in ("byte", "token"):
        scores = OURO_NEW.rules[rule][task]
        answers[rule] = [CHOICES[best] for best in scores[question].argmax(axis=-1)]
        picked[rule] = release(margin(scores, 2))[question]
    assert answers["byte"] == ["inspiration", "inspiration", "boredom", "boredom"]
    assert answers["token"] == ["boredom"] * 4
    assert picked == {"byte": 0, "token": 1}


def test_readme_on_accuracy():
    cost = results.both_directions(OURO_NEW)["hybrid accuracy"]
    np.testing.assert_allclose(cost, [-1.33, -2.33, 0], atol=0.005)


def test_readme_on_the_leading_space():
    """How far the risks in the table move when the byte lengths leave out the space."""
    moves = []
    for cohort in COHORTS.values():
        shorter = dataclasses.replace(cohort)
        shorter.__dict__["data"] = {
            **cohort.data, "byte_length": np.maximum(cohort.data["byte_length"] - 1, 0)}
        before, after = results.main_comparison(cohort), results.main_comparison(shorter)
        moves += [abs(after[pair][0] - before[pair][0]) for pair in before]
    assert max(moves) == pytest.approx(2.83, abs=0.005)
