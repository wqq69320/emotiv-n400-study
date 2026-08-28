# Frozen-LM Surprisal Analysis

This repository treats the language-model analysis as a versioned, post-hoc exploratory
extension. It does not replace or overwrite the observed ERP and classifier results.

## Scoring contract

For each of the 120 main trials, the scorer reconstructs the exact context displayed before
the target and the exact displayed target eojeol. It computes:

```text
-sum log P(target token | context and preceding target tokens)
```

Natural-log units are the primary measure. The final Korean case particle is part of the
displayed eojeol and therefore part of the score. The analysis retains particle form, target
character count, and tokenizer token count as controls rather than pretending that a
retokenized stem/particle difference is an independent probability.

The configured model is `Qwen/Qwen3-1.7B-Base` at immutable revision
`ea980cb0a6c2ae4b936e82123acc929f1cec04c1`. This model fits the 16 GB study Mac. The same CLI
can score a larger frozen base model later, but that result must use a new output version.

## Analysis contract

- Outcome: movement-QC eligible, target-locked N400 mean amplitude.
- Population unit: participant, not EEG trial.
- Primary estimate: participant-specific surprisal slope with item fixed effects and controls.
- Small-sample inference: exact two-sided sign-flip test across six participant slopes.
- Incremental prediction: five-fold held-out-item Ridge regression, base versus base + surprisal.
- Incremental null: surprisal shuffled across items within each condition, using the same
  shuffled stimulus mapping for all participants.

## Run

```bash
cd emotiv-n400-study
.venv/bin/python -m pip install -e '.[analysis,llm,dev]'
./scripts/run_surprisal_analysis.command
```

Use `./scripts/run_surprisal_analysis.command --overwrite` only when intentionally rebuilding
the same `surprisal-v001` version. Both stages otherwise refuse to overwrite existing output.
