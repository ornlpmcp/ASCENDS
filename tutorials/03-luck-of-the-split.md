# 3. Is it the model or the luck of the split?

**Idea:** Variance of a test score · **Dataset:** `examples/` (regression sample) · **Time:** about 10 minutes · **Level:** Start here

## Question

If you split the same data differently, how much does the test score move?

Before you start, write down what you expect. You will compare it with what you find.

## Background

A test score is measured on one random handful of rows. Another handful gives another number. Cross-validation (CV) repeats the split several times on the training rows and reports the average and spread (±), which tells you how much of a difference is just luck.

## Steps in the GUI

Open ASCENDS, go to **Missions**, and click **Start mission** on this card. The mission panel above each page keeps the checklist.

1. In Train, tick Resample each run and train a Random forest five times.
2. Write down the five test R² values and the cross-validation spread (±).
3. Untick Resample each run before comparing models.

## The same with the CLI

```bash
for s in 0 1 2 3 4; do uv run ascends train --csv examples/concrete.csv --target Strength --task r --model rf --random-state $s --out runs/concrete_rf_$s; done
```

## Discuss

- How wide was the spread of the five test R² values? How does it compare with the CV ±?
- Two models differ by 0.01 in test R². Is one better?
- Why is a fixed seed useful when comparing models, and when is it misleading?

## What to look for

<details><summary>Open after you have tried it</summary>

The test R² moves by a few hundredths from split to split, about as much as the CV spread suggests. Two models closer than that are tied, not ranked. That is why ASCENDS fixes the seed when you compare.

</details>

## Going further

Run the same experiment on iris.csv. Why is the spread larger with 138 rows?
