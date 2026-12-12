# 8. Plan the next three experiments

**Idea:** Exploit or explore · **Dataset:** `examples/` (fatigue sample) · **Time:** about 10 minutes · **Level:** Next

## Question

With budget for three more steels, which should you test, and why?

Before you start, write down what you expect. You will compare it with what you find.

## Background

A model with uncertainty can suggest experiments two ways: test where it predicts the best result (exploit) or where it is least sure (explore). Choosing both, a little at a time, is the core of sequential experimental design and Bayesian optimization.

## Steps in the GUI

Open ASCENDS, go to **Missions**, and click **Start mission** on this card. The mission panel above each page keeps the checklist.

1. In Plan next, click Try the fatigue example.
2. Compare the Exploit, Explore, and Balance picks.
3. Check the chart: where do the picks sit in prediction versus uncertainty?
4. Write one sentence on which three you would test and what you would learn from each.

## The same with the CLI

```bash
uv run ascends train --csv examples/fatigue.csv --target Fatigue --task r --model gp --out runs/fatigue_gp
uv run ascends predict runs/fatigue_gp --csv examples/fatigue_inputs_sample50.csv --out runs/fatigue_gp/plan --uncertainty --goal max
```

## Discuss

- Which candidates appear in more than one ranking? Why?
- Are any of the picks outside the training range? Would you still test them?
- After testing three steels, what would you do with the results?

## What to look for

<details><summary>Open after you have tried it</summary>

Exploit picks are safe bets that confirm the model; Explore picks are where it knows least and will learn most; Balance mixes both. A good plan often tests one or two strong candidates plus one uncertain one, then retrains.

</details>

## Going further

Generate 300 candidates with NT restricted to 900–930 °C and compare the picks.
