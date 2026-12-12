"""Guided missions (P4-05): short tasks that teach one idea each.

A mission opens its dataset and then follows the learner through Explore,
Train, Understand, and Plan next with a checklist. The ``look_for`` text is
hidden until the learner asks for it, so they predict first. The same
missions are written up as lab walkthroughs in ``tutorials/``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class Mission:
    id: str
    title: str
    dataset: str  # data-card kind
    concept: str
    minutes: int
    question: str
    steps: tuple[str, ...]
    look_for: str
    level: str = "Start here"
    tutorial: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


MISSIONS: tuple[Mission, ...] = (
    Mission(
        id="one-vs-all",
        title="One input or all of them?",
        dataset="regression",
        concept="Model capacity and inputs",
        minutes=10,
        question="How much of concrete strength can cement alone explain, and what do the other inputs and a flexible model add?",
        steps=(
            "In Explore, click Toggle input until Cement is the only input.",
            "In Train, choose Linear regression and train. Note the test R².",
            "Back in Explore, click Auto all except target.",
            "Train Linear regression again, then Random forest. Note both test R² values.",
        ),
        look_for="Cement alone explains roughly a quarter of the variation. All inputs help a linear model a lot, and the random forest helps again because strength grows with Age along a curve. Two separate gains: more information (inputs) and more flexibility (model).",
        tutorial="01-one-input-or-all.md",
        tags=("inputs", "linear vs. trees"),
    ),
    Mission(
        id="curve-pearson-misses",
        title="Find the curve Pearson misses",
        dataset="regression",
        concept="Correlation measures",
        minutes=8,
        question="Pearson only sees straight lines. Which concrete input does it underrate?",
        steps=(
            "In Explore, run the correlation with every metric (Pearson, Spearman, MI, dCor).",
            "Compare where Age ranks under Pearson and under MI or dCor.",
            "In 'See one input against Strength', pick Age.",
        ),
        look_for="Strength climbs fast in the first weeks and then levels off. Pearson, which fits a straight line, ranks Age lower than mutual information or distance correlation, which catch any dependence. When the rankings disagree, look at the scatter before deciding.",
        tutorial="02-curve-pearson-misses.md",
        tags=("correlation", "non-linear"),
    ),
    Mission(
        id="luck-of-the-split",
        title="Is it the model or the luck of the split?",
        dataset="regression",
        concept="Variance of a test score",
        minutes=10,
        question="If you split the same data differently, how much does the test score move?",
        steps=(
            "In Train, tick Resample each run and train a Random forest five times.",
            "Write down the five test R² values and the cross-validation spread (±).",
            "Untick Resample each run before comparing models.",
        ),
        look_for="The test R² moves by a few hundredths from split to split, about as much as the CV spread suggests. Two models closer than that are tied, not ranked. That is why ASCENDS fixes the seed when you compare.",
        tutorial="03-luck-of-the-split.md",
        tags=("test set", "cross-validation"),
    ),
    Mission(
        id="accuracy-lies",
        title="When accuracy lies",
        dataset="failure",
        concept="Imbalanced classes",
        minutes=10,
        question="Only 3.4% of these machines fail. Is a 97%-accurate model any good?",
        steps=(
            "In Train, train a Random forest classifier.",
            "Compare its accuracy with the baseline row (always predict 'ok').",
            "Open 'What do these numbers mean?' and read F1. Look at the confusion matrix: how many failures were missed?",
            "Try Gradient boosting and compare F1, not accuracy.",
        ),
        look_for="The baseline scores 96.6% accuracy by never predicting a failure; a random forest reaches about 98%, which sounds like a small step. F1 (each class counting equally) tells the real story: about 0.49 for the baseline, 0.85 for the random forest, and 0.91 for gradient boosting with seed 42. The confusion matrix shows how many failures each one still misses.",
        level="Next",
        tutorial="04-accuracy-lies.md",
        tags=("classification", "F1", "baseline"),
    ),
    Mission(
        id="catch-a-leak",
        title="Catch a leak",
        dataset="energy",
        concept="Target leakage",
        minutes=8,
        question="What happens when an input is really a second answer?",
        steps=(
            "In Train, train Linear regression on HeatingLoad with the default inputs. Note the test R².",
            "In Explore, toggle CoolingLoad on as an input (the data card left it out).",
            "Train Linear regression again and compare.",
            "Train a Random forest with CoolingLoad in, then look at Understand: which input does it rely on?",
        ),
        look_for="With CoolingLoad in, the linear model jumps (about 0.91 to 0.96 test R²), and the random forest puts almost all of its weight on CoolingLoad, even though its score does not improve. Heating and cooling load come out of the same simulation; you would not know one before you know the other. Ask of every input: would I have this before the experiment?",
        level="Next",
        tutorial="05-catch-a-leak.md",
        tags=("leakage", "inputs"),
    ),
    Mission(
        id="overfit-on-purpose",
        title="Overfit on purpose",
        dataset="regression",
        concept="Overfitting",
        minutes=15,
        question="Can you make a model that memorises the training rows and fails on new ones?",
        steps=(
            "In Train, turn on Advanced mode and choose Neural network ensemble.",
            "Set width 256, 3 hidden layers, 1000 epochs, 3 networks. Train (about a minute on a laptop CPU).",
            "Watch the validation loss in the chart: at which epoch is it lowest, and what does it do after that?",
            "Compare train and test R², then train again with the epochs set near that lowest point.",
        ),
        look_for="Training loss keeps falling for all 1000 epochs, but validation loss bottoms out after a few hundred and then creeps back up: from there on the networks fit noise. Train R² stays well above test R² (about 0.99 versus 0.90). Stopping near the lowest validation loss gives a similar test score in a fraction of the time; averaging several networks is itself a guard against overfitting.",
        level="Advanced",
        tutorial="06-overfit-on-purpose.md",
        tags=("overfitting", "neural network"),
    ),
    Mission(
        id="question-top-feature",
        title="Question the top feature",
        dataset="fatigue",
        concept="Interpretation",
        minutes=12,
        question="The model says which inputs matter most. Does that match metallurgy, or the way the data was collected?",
        steps=(
            "Train a Random forest on the fatigue data.",
            "In Understand, compute 'Which inputs drive it, and which way?'.",
            "For the top three inputs, read the direction. Then open About this data in Explore and read the note on placeholder values.",
        ),
        look_for="Chromium and tempering temperature usually lead, then normalizing and carburizing temperature. Check each direction against metallurgy. Carburizing inputs (CT, DT, QmT) can rank high partly because 389 of 437 steels were not carburized and carry placeholder values: the model may be learning 'carburized or not' rather than a temperature effect. Chromium may also stand in for steel grade. Importance shows what the model uses, not what causes fatigue strength.",
        level="Next",
        tutorial="07-question-the-top-feature.md",
        tags=("SHAP", "interpretation"),
    ),
    Mission(
        id="plan-three",
        title="Plan the next three experiments",
        dataset="fatigue",
        concept="Exploit or explore",
        minutes=10,
        question="With budget for three more steels, which should you test, and why?",
        steps=(
            "In Plan next, click Try the fatigue example.",
            "Compare the Exploit, Explore, and Balance picks.",
            "Check the chart: where do the picks sit in prediction versus uncertainty?",
            "Write one sentence on which three you would test and what you would learn from each.",
        ),
        look_for="Exploit picks are safe bets that confirm the model; Explore picks are where it knows least and will learn most; Balance mixes both. A good plan often tests one or two strong candidates plus one uncertain one, then retrains.",
        level="Next",
        tutorial="08-plan-the-next-three.md",
        tags=("uncertainty", "design of experiments"),
    ),
    Mission(
        id="question-the-inputs",
        title="Should this input be used at all?",
        dataset="boston",
        concept="Questioning inputs",
        minutes=12,
        question="Column b in Boston housing is computed from the share of Black residents. What changes if you drop it?",
        steps=(
            "Read About this data in Explore.",
            "Train a Random forest with every input. Note the test R² and where b ranks in Understand.",
            "In Explore, toggle b off as an input and train again.",
        ),
        look_for="Dropping b changes the score very little, because other inputs carry most of the information. The question is not only whether an input helps the score but whether you can justify what it encodes. The same applies to engineering data: an input that is really an operator, a batch, or a measurement artefact.",
        level="Next",
        tutorial="09-should-this-input-be-used.md",
        tags=("ethics", "inputs"),
    ),
)

_BY_ID = {m.id: m for m in MISSIONS}


def get_mission(mission_id: Optional[str]) -> Optional[Mission]:
    return _BY_ID.get(mission_id or "")


def missions_for_display() -> list[dict[str, Any]]:
    return [asdict(m) for m in MISSIONS]
