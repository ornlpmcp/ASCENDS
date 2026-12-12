# 9. Should this input be used at all?

**Idea:** Questioning inputs · **Dataset:** `examples/` (boston sample) · **Time:** about 12 minutes · **Level:** Next

## Question

Column b in Boston housing is computed from the share of Black residents. What changes if you drop it?

Before you start, write down what you expect. You will compare it with what you find.

## Background

Every input carries assumptions about how the data was made. In the Boston housing data, the column b was constructed from the share of Black residents in each town. It was used for decades in teaching; scikit-learn removed the dataset in version 1.2 because of it.

## Steps in the GUI

Open ASCENDS, go to **Missions**, and click **Start mission** on this card. The mission panel above each page keeps the checklist.

1. Read About this data in Explore.
2. Train a Random forest with every input. Note the test R² and where b ranks in Understand.
3. In Explore, toggle b off as an input and train again.

## The same with the CLI

```bash
uv run ascends train --csv examples/BostonHousing.csv --target medv --task r --model rf --out runs/boston_rf
```

## Discuss

- The score barely changed without b. Does that settle whether to use it?
- Who could be harmed if a model like this were used to set prices or allocate services?
- In engineering data, which inputs could stand in for something you do not want the model to use (an operator, a batch, a supplier)?

## What to look for

<details><summary>Open after you have tried it</summary>

Dropping b changes the score very little, because other inputs carry most of the information. The question is not only whether an input helps the score but whether you can justify what it encodes. The same applies to engineering data: an input that is really an operator, a batch, or a measurement artefact.

</details>

## Going further

Read the data card for medv: why might a cap at 50 distort a model?
