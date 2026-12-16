import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common as c  # noqa: E402
from verifier import run_pipeline  # noqa: E402


def test_extract_number():
    assert c.extract_number("so 3 + 4 = 7.\nFinal answer: 7") == 7
    assert c.extract_number("Final answer: $1,200.50 dollars") == 1200.5
    assert c.extract_number("Final answer: -5") == -5
    assert c.extract_number("It is 12 then 15, so 15") == 15      # no marker: last number
    assert c.extract_number("Final answer: 3\nFinal answer: 9") == 9  # last marker wins
    assert c.extract_number("no digits here") is None
    assert c.number_is_correct(40.0, "40") and not c.number_is_correct(None, "40")


def test_extract_choice():
    assert c.extract_choice("Final answer: B") == "B"
    assert c.extract_choice("Final answer: (C) shoes") == "C"
    assert c.extract_choice("Final answer: A library") == "A"
    assert c.extract_choice("I think the answer is D") == "D"
    assert c.extract_choice("Final answer: none of them") is None
    assert c.extract_choice("Final answer: E", labels="ABCD") is None


def test_parse_verdict():
    assert c.parse_verdict("checks ok\nVERDICT: VALID") == (False, True)
    assert c.parse_verdict("wrong sum\nVERDICT: INVALID the total is 9") == (True, True)
    assert c.parse_verdict("verdict: **invalid**") == (True, True)
    assert c.parse_verdict("no verdict line") == (False, False)
    assert c.parse_verdict("VERDICT: VALID ... later ... VERDICT: INVALID") == (True, True)


def test_sign_test():
    assert c.sign_test_p(0, 0) == 1.0
    assert c.sign_test_p(5, 5) == 1.0
    assert abs(c.sign_test_p(10, 0) - 2 / 1024) < 1e-12
    assert c.sign_test_p(0, 10) == c.sign_test_p(10, 0)


def test_compare():
    r = c.compare([True, False, False, True], [True, True, False, False])
    assert r["fixed"] == 1 and r["broken"] == 1
    assert r["base_accuracy"] == 0.5 and r["verifier_accuracy"] == 0.5
    assert r["change_points"] == 0.0
    r = c.compare([False, False, True, True], [True, True, True, True])
    assert r["change_points"] == 50.0 and r["change_relative_percent"] == 100.0 and r["fixed"] == 2


def fake_llm(prompts):
    """Stands in for a model: question 'Q2' gets a wrong draft that the checker flags and the revision fixes."""
    out = []
    for p in prompts:
        if "The checker found a problem" in p:
            out.append("Redo it. Final answer: 10")
        elif "Check the proposed solution" in p:
            out.append("VERDICT: INVALID the sum is wrong" if "Problem: Q2" in p else "VERDICT: VALID")
        elif "list its key conditions" in p:
            out.append("1. a quantity\n2. the question")
        else:
            out.append("Final answer: 99" if "Problem: Q2" in p else "Final answer: 5")
    return out


def test_pipeline_revises_only_flagged_items():
    items = [dict(task="arithmetic", question="Q1", choices=None, gold="5"),
             dict(task="arithmetic", question="Q2", choices=None, gold="10")]
    recs = run_pipeline(fake_llm, items)
    assert [r["flagged"] for r in recs] == [False, True]
    assert recs[0]["final"] == recs[0]["draft"]            # unflagged: answer untouched
    assert c.extract_number(recs[1]["draft"]) == 99
    assert c.extract_number(recs[1]["final"]) == 10
    assert [r["llm_calls"] for r in recs] == [3, 4]


def test_pipeline_with_no_flags_makes_no_revision_call():
    calls = []

    def llm(prompts):
        calls.append(len(prompts))
        return ["VERDICT: VALID" if "Check the proposed" in p else "Final answer: 1" for p in prompts]

    run_pipeline(llm, [dict(task="arithmetic", question="Q1", choices=None, gold="1")])
    assert len(calls) == 3


def test_sample_data_is_well_formed():
    root = Path(__file__).resolve().parent.parent / "data"
    ar = c.read_jsonl(root / "sample_arithmetic.jsonl")
    cs = c.read_jsonl(root / "sample_commonsense.jsonl")
    assert len(ar) == 12 and len(cs) == 12
    assert all(float(r["answer"]) == int(float(r["answer"])) for r in ar)
    assert all(r["answer"] in r["choices"] and len(r["choices"]) == 5 for r in cs)
