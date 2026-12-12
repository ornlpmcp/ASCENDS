# 4. When accuracy lies

**Idea:** Imbalanced classes · **Dataset:** `examples/` (failure sample) · **Time:** about 10 minutes · **Level:** Next

## Question

Only 3.4% of these machines fail. Is a 97%-accurate model any good?

Before you start, write down what you expect. You will compare it with what you find.

## Background

When one class is rare, a model that always predicts the common class looks accurate. ASCENDS shows that model as the baseline. F1 combines precision (how many predicted failures were real) and recall (how many real failures were caught), so it only rises when the rare class is found.

## Steps in the GUI

Open ASCENDS, go to **Missions**, and click **Start mission** on this card. The mission panel above each page keeps the checklist.

1. In Train, train a Random forest classifier.
2. Compare its accuracy with the baseline row (always predict 'ok').
3. Open 'What do these numbers mean?' and read F1. Look at the confusion matrix: how many failures were missed?
4. Try Gradient boosting and compare F1, not accuracy.

## The same with the CLI

```bash
uv run ascends train --csv examples/machine_failure.csv --target Failure --task c --model rf --out runs/failure_rf
uv run ascends compare --csv examples/machine_failure.csv --target Failure --task c
```

## Discuss

- The baseline is 96.6% accurate. What does it never do?
- In the confusion matrix, which mistake is more expensive for a factory: a missed failure, or a false alarm?
- Which number would you report to a plant manager, and why?

## What to look for

<details><summary>Open after you have tried it</summary>

The baseline scores 96.6% accuracy by never predicting a failure; a random forest reaches about 98%, which sounds like a small step. F1 (each class counting equally) tells the real story: about 0.49 for the baseline, 0.85 for the random forest, and 0.91 for gradient boosting with seed 42. The confusion matrix shows how many failures each one still misses.

</details>

## Going further

Add a Power column (Torque × Speed) to a copy of the CSV and see whether F1 improves.
