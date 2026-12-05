"""The verifiers must catch corrupted tasks (otherwise 'all checks pass' means nothing)."""

import copy

import pytest

from vtf.core.family import Context, get_family
from vtf.pipeline import generate_item, item_for

FAMILIES = ["charts", "geometry", "counting", "counterfactual"]


def corrupt(task):
    t = copy.deepcopy(task)
    a = t.answer
    if a.type == "count":
        a.value = a.value + 1
    elif a.type == "number":
        a.value = a.value + 10 * max(a.tolerance, 1) + 0.2 * (a.range[1] if a.range else 100)
    elif a.type == "label":
        a.value = next(c for c in a.choices if c != a.value)
    elif a.type == "yesno":
        a.value = "no" if a.value == "yes" else "yes"
    elif a.type == "none":
        return None
    return t


@pytest.mark.parametrize("family", FAMILIES)
def test_verifier_passes_good_and_catches_corrupted(tmp_path, family):
    fam = get_family(family, {})
    ctx = Context(tmp_path)
    caught = total = 0
    for i in range(12):
        for t in generate_item(fam, item_for(family, i, 7), ctx):
            assert all(c.passed for c in fam.verify(t, ctx)), (t.id, [c for c in fam.verify(t, ctx) if not c.passed])
            bad = corrupt(t)
            if bad is None:
                continue
            total += 1
            caught += not all(c.passed for c in fam.verify(bad, ctx))
    assert total > 0 and caught == total, f"{family}: caught {caught}/{total}"


def test_svg_measurements_match_data(tmp_path):
    from vtf.verify.svg_chart import chart_values

    fam = get_family("charts", {})
    ctx = Context(tmp_path)
    for i in range(18):
        t = generate_item(fam, item_for("charts", i, 3), ctx)[0]
        data = t.meta["data"]
        m = chart_values(data, t.subtype, tmp_path / t.svg)
        if t.subtype in ("bar", "pie"):
            tol = 1.0 if t.subtype == "pie" else 0.01 * data["axis_max"]
            for k, v in data["values"].items():
                assert abs(m["values"][k] - v) <= tol, (t.id, k, m["values"][k], v)
        else:
            for s, vals in data["series"].items():
                assert all(abs(a - b) <= 0.01 * data["axis_max"] for a, b in zip(m["series"][s], vals))
