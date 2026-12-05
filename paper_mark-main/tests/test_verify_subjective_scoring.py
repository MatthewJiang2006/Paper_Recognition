import pytest

from verify_subjective_scoring import calculate, coordinates, invalid_area_equations


def test_q17_rejects_incorrect_area_relation_only_if_cited():
    incorrect = r"\sqrt{m^2+n^2} \cdot 2\sqrt{r^2-m^2-n^2} = 4"
    correct = r"2\sqrt{m^2+n^2-4}=4"

    assert invalid_area_equations(incorrect, incorrect) == [incorrect]
    assert not invalid_area_equations(incorrect, correct)
    assert not invalid_area_equations(correct, correct)
    assert not invalid_area_equations(incorrect.replace("= 4", "?= 4"), incorrect)


def test_q17_recognizes_distinct_labeled_coordinates():
    found = coordinates(r"P(2,2) 或 P(\frac{2}{5},\frac{14}{5})，重复 P(2,2)")

    assert len(found) == 2
    assert coordinates("Q(2,2)\nP(2,3)\nP(2,2)（划掉）") == []


def test_arithmetic_keeps_unrecognized_input_out_of_verifier():
    with pytest.raises(ValueError):
        calculate("sqrt(m+1,n)", {"m": 2, "n": 3})
