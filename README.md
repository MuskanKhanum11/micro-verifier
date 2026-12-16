# Micro-Verifier: A Lightweight Framework for LLM Self-Correction

Inference-time self-correction with **Key Condition Verification**. No retraining, no extra data: the model lists the key conditions of a question, checks its own draft answer against each one, and re-solves only if the check fails.

```
question
   |
   v
 1. draft answer  (this is also the baseline answer)
   |
 2. list the key conditions of the question
   |
 3. check the draft against each condition  --> VERDICT: VALID   --> keep the draft
   |                                        \-> VERDICT: INVALID --> 4. solve again, keep the new answer
   v
final answer
```

## Quick start (Colab, a few minutes)
1. Open Google Colab, **Runtime > Change runtime type > GPU**.
2. Follow `notebooks/colab_quickstart.ipynb`, or run:
   ```
   !pip install -r requirements.txt
   !pytest -q
   !bash run_all.sh configs/smoke.json
   !cat results/summary.md
   ```

The smoke test uses a 0.5B model and 24 bundled questions. **Its numbers only prove the code runs. They are not research results.**

## Full run
`configs/full.json` uses the whole GSM8K test set (arithmetic reasoning) and the CommonsenseQA validation set. Change `model` first if you want a different model:
```
bash run_all.sh configs/full.json
```

## How results are measured
- **Baseline:** the same model's first answer (zero-shot, step by step, greedy decoding).
- **With verifier:** the final answer after steps 2 to 4. Both are measured on the same questions.
- **Fixed / Broken:** questions that were wrong and became right / right and became wrong. Verification can hurt, especially with small models, so both are reported.
- **Sign-test p:** how likely this balance of fixed and broken is by chance.
- The summary gives **percentage points and relative percent**. Say which one you mean when you report a gain.
- **Cost:** about 3 to 4 model calls per question instead of 1 (printed in the table).

## Results
FILL IN: after the full run, paste the table from `results/summary.md` here, with the model, GPU, date and run time.

## Limitations
- The model checks its own answer, so it can miss its own mistakes or wrongly reject a correct answer.
- Small models are weak verifiers. Report the number of broken answers honestly.
- One seed and greedy decoding. Larger models and other datasets may behave differently.
- The prompts in `src/prompts.py` are one way to implement Key Condition Verification. Results depend on the wording.
- Answer extraction expects a final line like `Final answer: 42` or `Final answer: B`. Answers without it can be counted wrong, which affects both methods equally.

## Repository layout
```
src/        verifier.py (the method), prompts.py, common.py (tested logic), run_eval.py, summarise.py
configs/    smoke.json (tiny test) and full.json (full datasets)
data/       24 bundled sample questions for the smoke test
results/    outputs that back every reported number
tests/      logic tests (pytest, no GPU needed)
notebooks/  Colab quick start
docs/       evidence checklist
```

## Tests
`pytest -q` checks answer extraction, verdict parsing, the statistics and the pipeline logic (with a fake model). It needs no GPU.

## Licences
GSM8K (MIT) and CommonsenseQA are loaded from the Hugging Face Hub under their own terms. Check the licence of the model you use.
