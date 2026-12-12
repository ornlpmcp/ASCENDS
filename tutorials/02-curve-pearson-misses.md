# 2. Find the curve Pearson misses

**Idea:** Correlation measures · **Dataset:** `examples/` (regression sample) · **Time:** about 8 minutes · **Level:** Start here

## Question

Pearson only sees straight lines. Which concrete input does it underrate?

Before you start, write down what you expect. You will compare it with what you find.

## Background

Pearson correlation measures how well a straight line fits. Spearman measures any steadily rising or falling trend. Mutual information (MI) and distance correlation (dCor) detect any dependence at all, including curves and thresholds. When they disagree, the relationship is probably not a straight line.

## Steps in the GUI

Open ASCENDS, go to **Missions**, and click **Start mission** on this card. The mission panel above each page keeps the checklist.

1. In Explore, run the correlation with every metric (Pearson, Spearman, MI, dCor).
2. Compare where Age ranks under Pearson and under MI or dCor.
3. In 'See one input against Strength', pick Age.

## The same with the CLI

```bash
uv run ascends correlation --csv examples/concrete.csv --target Strength --task r --metrics pearson,spearman,mi,dcor --view wide
```

## Discuss

- Age is third under Pearson and first under Spearman and dCor. What shape of curve explains that?
- Water ranks first under MI. What does a negative Pearson score plus a high MI score tell you?
- If you could only look at one ranking before choosing inputs, which would you pick, and why?

## What to look for

<details><summary>Open after you have tried it</summary>

Strength climbs fast in the first weeks and then levels off. Pearson, which fits a straight line, ranks Age lower than mutual information or distance correlation, which catch any dependence. When the rankings disagree, look at the scatter before deciding.

</details>

## Going further

Repeat on airfoil_noise.csv: where does Frequency rank under each measure?
