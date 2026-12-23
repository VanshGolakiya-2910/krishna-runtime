"""The answer-quality sets are themselves correct, and the graders accept right answers only."""
from __future__ import annotations

import pytest

from devtools import eval_answers as ea


def test_ids_are_unique_and_both_splits_are_populated():
    items = [i for s in ea.SUITES for i in ea.load(s)]
    assert len({i["id"] for i in items}) == len(items)
    for s in ea.SUITES:
        dev, test = len(ea.load(s, "dev")), len(ea.load(s, "test"))
        assert min(dev, test) >= 6, (s, dev, test)


@pytest.mark.parametrize("item", ea.load("math"), ids=lambda i: i["id"])
def test_math_answers_recompute(item):
    assert eval(item["check"]) == pytest.approx(item["answer"], abs=0.005)
    assert ea.grade_math(item, f"so we get 7 * 3\nAnswer: {item['answer']}")
    assert not ea.grade_math(item, f"Answer: {item['answer'] + 1}")


@pytest.mark.parametrize("item", ea.load("code"), ids=lambda i: i["id"])
def test_code_reference_solutions_pass_their_tests(item):
    exec(ea.test_program(item, item["solution"]), {})


@pytest.mark.parametrize("item", ea.load("facts"), ids=lambda i: i["id"])
def test_facts_grader(item):
    assert ea.grade_facts(item, ". ".join(g[0] for g in item["expect"]))
    assert not ea.grade_facts(item, "Purple elephants.")


def test_fact_words_must_stand_alone():
    assert not ea._has("we know 1200 people", "no") and not ea._has("we know 1200 people", "120")
    assert ea._has("no, it isn't.", "no") and ea._has("upgrade to 4.0.", "4.0")
    assert not ea._has("14.0 kg", "4.0")
