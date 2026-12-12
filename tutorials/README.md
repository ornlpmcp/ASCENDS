# Tutorials

Lab walkthroughs that match the in-app **Missions** (open ASCENDS and click *Missions*). Each takes 10–15 minutes and teaches one idea. They are written for a lab course: students can follow them alone, and each ends with questions to discuss.

Work in the GUI (`uv run ascends gui`, or the bundle launcher) or use the CLI commands shown in each walkthrough. Every dataset has a data card next to its CSV in `examples/` with its source, license, and column units.

| # | Walkthrough | Idea | Dataset | Level |
|---|---|---|---|---|
| 1 | [One input or all of them?](01-one-input-or-all.md) | Model capacity and inputs | regression | Start here |
| 2 | [Find the curve Pearson misses](02-curve-pearson-misses.md) | Correlation measures | regression | Start here |
| 3 | [Is it the model or the luck of the split?](03-luck-of-the-split.md) | Variance of a test score | regression | Start here |
| 4 | [When accuracy lies](04-accuracy-lies.md) | Imbalanced classes | failure | Next |
| 5 | [Catch a leak](05-catch-a-leak.md) | Target leakage | energy | Next |
| 6 | [Overfit on purpose](06-overfit-on-purpose.md) | Overfitting | regression | Advanced |
| 7 | [Question the top feature](07-question-the-top-feature.md) | Interpretation | fatigue | Next |
| 8 | [Plan the next three experiments](08-plan-the-next-three.md) | Exploit or explore | fatigue | Next |
| 9 | [Should this input be used at all?](09-should-this-input-be-used.md) | Questioning inputs | boston | Next |

The numbers quoted in “What to look for” were measured with seed 42 and ASCENDS defaults; small differences on other machines are expected.
