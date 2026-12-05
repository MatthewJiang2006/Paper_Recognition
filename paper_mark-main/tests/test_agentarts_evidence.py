import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from agentarts_grading.evidence_nodes import RULES, fixed_evidence, score_points


def answer(*lines):
    return {"state": "answered", "coverage": True, "location": "合成答题框",
            "lines": [{"location": f"第{i}行", "text": line}
                      for i, line in enumerate(lines, 1)], "crossed_out": [], "doubts": []}


def blank():
    return dict(answer(), state="blank", location="上一问末行至可见答题框底边")


def decisions(question, evidence, awards):
    result = []
    for rule in RULES[str(question)]:
        if evidence[rule["part"]]["state"] != "answered":
            continue
        score, refs = awards.get(rule["id"], (0, []))
        result.append(dict(rule_id=rule["id"], score=score, evidence_ids=refs,
                           reason="人工定稿回归"))
    return result


class EvidenceRegression(unittest.TestCase):
    def setUp(self):
        self.q17 = fixed_evidence(17, {
            "1": answer("PAOB 面积关系得 PA=PB=2", "m²+n²=8, m+2n=6",
                        "(4,2), (2/5,14/5)"),
            "2": answer("两圆相减得到 mx+ny=4", "F=(0,4/3)", "最大距离=5"),
        })
        self.awards = {"1.1": (2, ["1:1"]), "1.2": (2, ["1:2"]),
                       "1.3": (2, ["1:3"]), "2.1": (2, ["2:1"])}

    def test_q17_mixed_answers_and_wrong_maximum(self):
        result = score_points(17, self.q17, decisions(17, self.q17, self.awards))
        self.assertEqual(result["part_scores"], {"1": 6, "2": 2})
        self.assertEqual(result["total_score"], 8)
        self.assertEqual(result["blind_evidence"]["1"]["lines"][-1]["text"],
                         "(4,2), (2/5,14/5)")

    def test_q17_code_scores_coordinates_and_suppresses_double_credit(self):
        rows = decisions(17, self.q17, self.awards | {"1.5": (4, ["1:3"])})
        model_rows = [row for row in rows if row["rule_id"] not in ("1.3", "1.4")]
        result = score_points(17, self.q17, model_rows, coordinate_policy=True)
        self.assertEqual(result["part_scores"], {"1": 6, "2": 2})
        points = {row["rule_id"]: row["score"] for row in result["point_scores"]}
        self.assertEqual({key: points[key] for key in ("1.3", "1.4", "1.5")},
                         {"1.3": 2, "1.4": 0, "1.5": 0})

    def test_q17_wrong_fixed_point_does_not_erase_independent_chord_score(self):
        awards = self.awards | {"2.2": (2, ["2:2"]), "2.3": (2, ["2:2", "2:3"]),
                                "2.4": (1, ["2:3"])}
        rows = [row for row in decisions(17, self.q17, awards)
                if row["rule_id"] not in ("1.3", "1.4")]
        result = score_points(17, self.q17, rows, coordinate_policy=True)
        self.assertEqual(result["part_scores"], {"1": 6, "2": 2})

    def test_q17_terminal_upper_bound_inherits_wrong_auxiliary_distance(self):
        original = dict(self.q17)
        original["2"] = fixed_evidence(17, {
            "1": answer("(4,2), (2/5,14/5)"),
            "2": answer("mx+ny=4", "AB 过定点 (0,4/3)", "d′=8√2/3", "dmax=d′+r"),
        })["2"]
        awards = self.awards | {"2.3": (2, ["2:4"])}
        rows = [row for row in decisions(17, original, awards)
                if row["rule_id"] not in ("1.3", "1.4")]
        result = score_points(17, original, rows, coordinate_policy=True, trace_fixed_point=True)
        self.assertEqual(result["part_scores"], {"1": 6, "2": 2})

    def test_q17_rejects_extra_coordinate_and_wrong_fixed_point_credit(self):
        for rule, award, error in (
            ("1.4", (1, ["1:3"]), "Q17_COORDINATE_CHECK_FAILED"),
            ("2.2", (2, ["2:2"]), "Q17_FIXED_POINT_CHECK_FAILED"),
        ):
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, error):
                score_points(17, self.q17, decisions(17, self.q17, self.awards | {rule: award}))

    def test_blank_only_scores_zero_from_code(self):
        evidence = fixed_evidence(18, {
            "1": answer("F is the midpoint of AE"), "2i": answer("sin=2√13/13"),
            "2ii": blank(),
        })
        rows = decisions(18, evidence, {"2i.3": (1, ["2i:1"])})
        result = score_points(18, evidence, rows)
        self.assertEqual(result["part_scores"]["2ii"], 0)
        with self.assertRaisesRegex(ValueError, "INVALID_OR_DUPLICATE_POINT"):
            score_points(18, evidence, rows + [{"rule_id": "2ii.2", "score": 2,
                                        "evidence_ids": ["2ii:1"], "reason": "参考解有方程"}])

    def test_cross_part_missing_or_empty_evidence_rejected(self):
        for refs in (["2:1"], ["1:99"], []):
            with self.subTest(refs=refs), self.assertRaisesRegex(ValueError, "INVALID_POINT_EVIDENCE_ID"):
                score_points(17, self.q17, decisions(17, self.q17, {"1.1": (2, refs)}))

    def test_uncovered_crop_cannot_be_blank(self):
        for row in (dict(blank(), coverage=False), dict(blank(), state="unreadable")):
            with self.assertRaisesRegex(ValueError, "UNREADABLE_OR_UNCOVERED"):
                fixed_evidence(18, {"1": blank(), "2i": blank(), "2ii": row})

    def test_scoring_cannot_supply_or_replace_observations(self):
        rows = decisions(17, self.q17, self.awards)
        invented = dict(rows[0], observed="模型补写的字")
        with self.assertRaisesRegex(ValueError, "INVALID_POINT_SCHEMA"):
            score_points(17, self.q17, [invented] + rows[1:])
        with self.assertRaisesRegex(ValueError, "EVIDENCE_REVIEW_REQUIRED"):
            score_points(17, self.q17, {"review": True})

    def test_invalid_scores_dependencies_and_duplicate_points(self):
        for awards, error in (
            ({"1.1": (True, ["1:1"])}, "INVALID_POINT_SCORE"),
            ({"1.1": (3, ["1:1"])}, "INVALID_POINT_SCORE"),
            ({"2.4": (1, ["2:1"])}, "POINT_DEPENDENCY_UNMET"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                score_points(17, self.q17, decisions(17, self.q17, awards))
        rows = decisions(17, self.q17, self.awards)
        with self.assertRaisesRegex(ValueError, "INVALID_OR_DUPLICATE_POINT"):
            score_points(17, self.q17, rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "MISSING_POINT_DECISION"):
            score_points(17, self.q17, rows[:-1])


if __name__ == "__main__":
    unittest.main()
