from vtf.core.task import Answer, Task
from vtf.scoring.normalize import extract_answer, match_label, parse_number
from vtf.scoring.score import score


def make(atype, value, tol=0.0, choices=None, rng=None, distractors=None):
    return Task(id="t", family="charts", subtype="bar", capability="x", template="bar.x",
                difficulty="easy", seed=0, item_index=0, dials={}, image="i.png",
                questions=["q?"], answer=Answer(atype, value, tol, choices, rng or [0, 100]),
                distractors=distractors or {})


def test_extract_answer():
    assert extract_answer("Reasoning...\nANSWER: 42") == "42"
    assert extract_answer("answer = Apples.") == "Apples"
    assert extract_answer("ANSWER: first\nmore\nANSWER: second") == "second"
    assert extract_answer("7") == "7"
    assert extract_answer("A long ramble without any marker at all, going on and on and on") is None


def test_parse_number():
    assert parse_number("1,200") == 1200
    assert parse_number("about 15.5%") == 15.5
    assert parse_number("fifteen") == 15
    assert parse_number("no number") is None


def test_match_label():
    choices = ["Apples", "X-12", "Mar", "Bananas"]
    assert match_label("apples", choices) == "Apples"
    assert match_label("The bar for X-12", choices) == "X-12"
    assert match_label("March", choices) == "Mar"
    assert match_label("Apples and Bananas", choices) is None


def test_number_tolerance():
    t = make("number", 50, tol=5)
    assert score(t, "ANSWER: 54").correct
    assert not score(t, "ANSWER: 56").correct
    assert score(t, "ANSWER: 56").error_type == "imprecise"


def test_unanswerable():
    t = make("none", None)
    assert score(t, "ANSWER: NONE").correct
    r = score(t, "ANSWER: 30")
    assert not r.correct and r.error_type == "hallucination"
    t2 = make("number", 10, tol=1)
    assert score(t2, "ANSWER: none").error_type == "false_refusal"


def test_error_taxonomy():
    t = make("count", 3, rng=[0, 10])
    assert score(t, "ANSWER: 4").error_type == "off_by_one"
    t = make("label", "Apples", choices=["Apples", "Pears"], distractors={"second_highest": "Pears"})
    assert score(t, "ANSWER: Pears").error_type == "second_highest"
    assert score(t, "ANSWER: Mangoes").error_type == "invalid_label"
    assert score(t, "I am not sure, it could be many things honestly, hard to tell").error_type == "format_error"
