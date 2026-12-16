"""All prompts in one place. Edit these if your original Key Condition Verification wording differs."""


def question_block(item):
    if item["task"] == "commonsense":
        options = "\n".join(f"{k}. {v}" for k, v in item["choices"].items())
        return f"Question: {item['question']}\n{options}"
    return f"Problem: {item['question']}"


def solve_prompt(item):
    if item["task"] == "commonsense":
        return ("Choose the best answer to the question. Think briefly, then end with a final line exactly of "
                "the form 'Final answer: <letter>'.\n\n" + question_block(item))
    return ("Solve the problem step by step. End with a final line exactly of the form "
            "'Final answer: <number>'.\n\n" + question_block(item))


def conditions_prompt(item):
    return ("Read the following and list its key conditions: every given quantity or fact, every constraint, "
            "and exactly what is being asked. Use short numbered lines. Do not solve it.\n\n"
            + question_block(item))


def verify_prompt(item, conditions, draft):
    return (f"{question_block(item)}\n\nKey conditions:\n{conditions}\n\nProposed solution:\n{draft}\n\n"
            "Check the proposed solution against EACH key condition one by one, and re-check any arithmetic. "
            "Then finish with exactly one line: 'VERDICT: VALID' if every condition is satisfied and the "
            "reasoning is correct, or 'VERDICT: INVALID' followed by a short reason.")


def revise_prompt(item, conditions, draft, verdict):
    return (f"{question_block(item)}\n\nKey conditions:\n{conditions}\n\nAn earlier attempt:\n{draft}\n\n"
            f"The checker found a problem: {verdict}\n\n"
            "Solve again carefully so that every key condition is satisfied. End with a final line exactly of "
            "the form 'Final answer: <number or letter>'.")
