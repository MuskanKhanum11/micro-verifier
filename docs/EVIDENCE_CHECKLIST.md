# Evidence checklist (complete before making the repo public)

Anyone who opens this repo, such as an admissions reader, will check your CV against it. Tick each box:

- [ ] Every number on the CV appears in `results/summary.md`, produced by running this code (or by your original code, whose logs you have kept)
- [ ] The CV states the model, the datasets, the splits and the number of questions (for example, GSM8K test, n = 1,319)
- [ ] The CV says whether each gain is in percentage points or relative percent (the table shows both)
- [ ] The baseline is stated (here: the same model, zero-shot step by step, greedy)
- [ ] You report "fixed" and "broken" counts and the sign-test p-value, not only the total
- [ ] The extra cost is stated (about 3 to 4 model calls per question instead of 1)
- [ ] Your method matches the code. If your original Key Condition Verification differs from `src/prompts.py`, edit the prompts or describe the difference honestly
- [ ] Limitations are written honestly
- [ ] No API keys, tokens or private data (`grep -rIn -i -E "api_key|secret|token|password" .`)
- [ ] Dataset and model licences are respected

If you cannot back a number with a result file, soften or remove it on the CV.
