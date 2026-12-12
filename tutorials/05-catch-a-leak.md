# 5. Catch a leak

**Idea:** Target leakage · **Dataset:** `examples/` (energy sample) · **Time:** about 8 minutes · **Level:** Next

## Question

What happens when an input is really a second answer?

Before you start, write down what you expect. You will compare it with what you find.

## Background

Leakage happens when an input contains information you would not have at prediction time, often because it is measured together with the target or computed from it. Leaky models score well in testing and fail in use.

## Steps in the GUI

Open ASCENDS, go to **Missions**, and click **Start mission** on this card. The mission panel above each page keeps the checklist.

1. In Train, train Linear regression on HeatingLoad with the default inputs. Note the test R².
2. In Explore, toggle CoolingLoad on as an input (the data card left it out).
3. Train Linear regression again and compare.
4. Train a Random forest with CoolingLoad in, then look at Understand: which input does it rely on?

## The same with the CLI

```bash
# The CLI uses every column except the target, so CoolingLoad is an input here:
# this is the leaky model. The GUI mission starts without it.
uv run ascends train --csv examples/energy_efficiency.csv --target HeatingLoad --task r --model linear --out runs/energy_linear
```

## Discuss

- Why did the linear model improve but the random forest did not?
- The random forest put almost all its weight on CoolingLoad. Is that a problem even when the score did not change?
- Name an input in your own lab data that could leak the answer.

## What to look for

<details><summary>Open after you have tried it</summary>

With CoolingLoad in, the linear model jumps (about 0.91 to 0.96 test R²), and the random forest puts almost all of its weight on CoolingLoad, even though its score does not improve. Heating and cooling load come out of the same simulation; you would not know one before you know the other. Ask of every input: would I have this before the experiment?

</details>

## Going further

The CLI uses every column except the target. Make a copy of the CSV without CoolingLoad and compare.
