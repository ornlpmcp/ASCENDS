# 1. One input or all of them?

**Idea:** Model capacity and inputs · **Dataset:** `examples/` (regression sample) · **Time:** about 10 minutes · **Level:** Start here

## Question

How much of concrete strength can cement alone explain, and what do the other inputs and a flexible model add?

Before you start, write down what you expect. You will compare it with what you find.

## Background

A model can only use what its inputs tell it, and only in the shapes it can draw. A linear model draws flat surfaces; a random forest can bend. This mission separates the two effects: more information versus more flexibility.

## Steps in the GUI

Open ASCENDS, go to **Missions**, and click **Start mission** on this card. The mission panel above each page keeps the checklist.

1. In Explore, click Toggle input until Cement is the only input.
2. In Train, choose Linear regression and train. Note the test R².
3. Back in Explore, click Auto all except target.
4. Train Linear regression again, then Random forest. Note both test R² values.

## The same with the CLI

```bash
uv run ascends train --csv examples/concrete.csv --target Strength --task r --model linear --out runs/concrete_linear
uv run ascends train --csv examples/concrete.csv --target Strength --task r --model rf --out runs/concrete_rf
uv run ascends compare --csv examples/concrete.csv --target Strength --task r
```

## Discuss

- Which gain was bigger: adding inputs, or switching to a random forest?
- Cement alone explains about a quarter of the variation. What is the other three quarters made of?
- Would you trust the random forest to predict a mix with twice the usual cement? Why not?

## What to look for

<details><summary>Open after you have tried it</summary>

Cement alone explains roughly a quarter of the variation. All inputs help a linear model a lot, and the random forest helps again because strength grows with Age along a curve. Two separate gains: more information (inputs) and more flexibility (model).

</details>

## Going further

Add a water/cement ratio column to a copy of the CSV and retrain the linear model.
