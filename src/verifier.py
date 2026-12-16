"""Key Condition Verification, inference time only (no training).

For every question:
  1. draft      the model answers (this is also the baseline answer)
  2. conditions the model lists the key conditions of the question
  3. verdict    the model checks the draft against each condition
  4. revise     only if the verdict is INVALID, the model solves again

`llm_batch` is any function that maps a list of prompts to a list of replies, so the logic can be tested
without a model.
"""
from common import parse_verdict
from prompts import conditions_prompt, revise_prompt, solve_prompt, verify_prompt


def run_pipeline(llm_batch, items):
    drafts = llm_batch([solve_prompt(i) for i in items])
    conds = llm_batch([conditions_prompt(i) for i in items])
    verdicts = llm_batch([verify_prompt(i, c, d) for i, c, d in zip(items, conds, drafts)])
    parsed = [parse_verdict(v) for v in verdicts]

    flagged = [k for k, (is_flagged, _) in enumerate(parsed) if is_flagged]
    revised = llm_batch([revise_prompt(items[k], conds[k], drafts[k], verdicts[k]) for k in flagged]) if flagged else []
    finals = list(drafts)
    for k, text in zip(flagged, revised):
        finals[k] = text

    return [{"draft": d, "conditions": c, "verdict": v, "flagged": f, "verdict_parsed": ok,
             "final": fin, "llm_calls": 3 + int(f)}
            for d, c, v, (f, ok), fin in zip(drafts, conds, verdicts, parsed, finals)]
