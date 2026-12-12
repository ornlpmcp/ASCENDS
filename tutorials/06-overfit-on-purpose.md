# 6. Overfit on purpose

**Idea:** Overfitting · **Dataset:** `examples/` (regression sample) · **Time:** about 15 minutes · **Level:** Advanced

## Question

Can you make a model that memorises the training rows and fails on new ones?

Before you start, write down what you expect. You will compare it with what you find.

## Background

Overfitting is learning the noise in the training rows instead of the pattern. The training loss keeps falling, but the error on rows the model has not seen (validation loss) stops improving and rises again. The neural-network ensemble in Advanced mode plots both curves while it trains.

## Steps in the GUI

Open ASCENDS, go to **Missions**, and click **Start mission** on this card. The mission panel above each page keeps the checklist.

1. In Train, turn on Advanced mode and choose Neural network ensemble.
2. Set width 256, 3 hidden layers, 1000 epochs, 3 networks. Train (about a minute on a laptop CPU).
3. Watch the validation loss in the chart: at which epoch is it lowest, and what does it do after that?
4. Compare train and test R², then train again with the epochs set near that lowest point.

## The same with the CLI

```bash
uv run ascends train --csv examples/concrete.csv --target Strength --task r --model nn --out runs/concrete_nn
```

## Discuss

- At which epoch was the validation loss lowest? What happened after it?
- Train R² is about 0.99 and test R² about 0.90. Which one would you report?
- Why does averaging several networks make overfitting less severe?

## What to look for

<details><summary>Open after you have tried it</summary>

Training loss keeps falling for all 1000 epochs, but validation loss bottoms out after a few hundred and then creeps back up: from there on the networks fit noise. Train R² stays well above test R² (about 0.99 versus 0.90). Stopping near the lowest validation loss gives a similar test score in a fraction of the time; averaging several networks is itself a guard against overfitting.

</details>

## Going further

Set the ensemble to 2 networks and the width to 512. Does the gap between train and test grow?
