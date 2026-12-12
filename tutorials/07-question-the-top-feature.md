# 7. Question the top feature

**Idea:** Interpretation · **Dataset:** `examples/` (fatigue sample) · **Time:** about 12 minutes · **Level:** Next

## Question

The model says which inputs matter most. Does that match metallurgy, or the way the data was collected?

Before you start, write down what you expect. You will compare it with what you find.

## Background

Feature importance (here, SHAP values) shows which inputs the model relied on and in which direction. It describes the model, not the physics. Correlated inputs, placeholder values, and the way the data was collected can all push an input to the top.

## Steps in the GUI

Open ASCENDS, go to **Missions**, and click **Start mission** on this card. The mission panel above each page keeps the checklist.

1. Train a Random forest on the fatigue data.
2. In Understand, compute 'Which inputs drive it, and which way?'.
3. For the top three inputs, read the direction. Then open About this data in Explore and read the note on placeholder values.

## The same with the CLI

```bash
uv run ascends train --csv examples/fatigue.csv --target Fatigue --task r --model rf --out runs/fatigue_rf
uv run ascends shap runs/fatigue_rf --csv examples/fatigue.csv
```

## Discuss

- Do the directions of the top three inputs agree with what you know about steel?
- 389 of 437 steels were not carburized and carry CT = 30. What could the model be learning from CT?
- How would you test whether chromium itself matters, rather than the steel grades that contain it?

## What to look for

<details><summary>Open after you have tried it</summary>

Chromium and tempering temperature usually lead, then normalizing and carburizing temperature. Check each direction against metallurgy. Carburizing inputs (CT, DT, QmT) can rank high partly because 389 of 437 steels were not carburized and carry placeholder values: the model may be learning 'carburized or not' rather than a temperature effect. Chromium may also stand in for steel grade. Importance shows what the model uses, not what causes fatigue strength.

</details>

## Going further

Remove the carburized steels (CT > 30) and repeat. Which inputs move?
