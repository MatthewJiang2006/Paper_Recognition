"""Check grading behaviors that protect the blinded comparison."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_subjective_grading import GROUPS, Trial, parse, resolve


def test_model_latex_escape_recovery_preserves_the_draft():
    response = {"finish_reason": "stop", "text": r'{"text":"x=1 \quad y=2","flag":false}'}
    assert parse(response, lambda value: "text" in value) == {"text": r"x=1 \quad y=2", "flag": False}
    assert parse({**response, "finish_reason": "length"}, lambda value: True) is None


def test_recovers_single_fenced_object_when_model_adds_a_preamble():
    response = {"finish_reason": "stop", "text": '根据卷面证据。\n\n```json\n{"key": "value"}\n```'}
    assert parse(response, lambda value: True) == {"key": "value"}


def test_samples_stay_disjoint_and_prepare_does_not_request_holdout_scores(tmp_path, monkeypatch):
    trial = Trial("17", tmp_path / "run")
    ids = list(map(str, range(1, 151)))
    membership = []

    def workbook(selected=None, ids_only=False):
        if ids_only:
            return dict.fromkeys(ids)
        membership.append(set(selected))
        return {sid: int(sid) % 16 for sid in selected}

    source = tmp_path / "scan.jpg"
    source.touch()
    monkeypatch.setattr(trial, "workbook", workbook)
    monkeypatch.setattr(trial, "source", lambda sid: source)
    samples = trial.prepare()

    assert {name: len(group) for name, group in samples.items()} == GROUPS
    assert len(set().union(*map(set, samples.values()))) == sum(GROUPS.values())
    assert len(membership) == 1
    assert not set(samples["holdout"]) & membership[0]
    assert not set(samples["tune"]) & membership[0]
    assert trial.prepare() == samples
    assert len(membership) == 1


def test_resolving_an_unclear_item_keeps_its_uncertainty_and_possible_points():
    first = {"state": "yes", "reason": "原卷给出关系式", "quote": "x=1", "band": 1}
    independent = {"state": "unclear", "reason": "分子含糊", "quote": "x=?", "band": 2}
    reread = {"state": "unclear", "reason": "分子可能是 1 或 7", "quote": "x=?", "band": 2}
    result = resolve(first, independent, reread, 2, "corroborated")

    assert result["points"] == 2
    assert result["possible_points"] == [0, 2]
    assert result["method"] == "沿用整图证据的暂定分"
    assert "1 或 7" in result["unclear"]


def test_scoring_new_cards_uses_frozen_weights_without_reading_the_workbook(tmp_path, monkeypatch):
    trial = Trial("17", tmp_path / "new", workbook_path=tmp_path / "absent.xlsx")
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    scan = trial.source("9")
    scan.parent.mkdir()
    scan.touch()
    points = {key: data[1] for key, data in trial.criteria.items()}
    (frozen / "rubric.json").write_text(json.dumps({"config": trial.config, "version": 1, "points": points}),
                                        encoding="utf-8")
    (frozen / "policy.json").write_text('{"chosen":"corroborated"}', encoding="utf-8")
    rendered = []

    def grade(ids, group, weights):
        assert ids == ["9"] and group == "scored" and weights == points
        return {"9": {"risk": []}}

    monkeypatch.setattr(trial, "grade", grade)
    monkeypatch.setattr(trial, "render", lambda rows, scores, summary, group: rendered.append((scores, group)))
    trial.score(["9"], frozen)

    assert rendered == [(None, "scored")]
