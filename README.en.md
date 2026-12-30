# Intrusion detection: four ways to combine models

[Version française](README.md)

**Cascade, voting, stacking or boosting: with the same models, which one misses the fewest attacks? Boosting cuts missed attacks by 19% compared with the best single model, at the cost of 36 more false alarms over 310,731 normal flows.**

![The base models and the four architectures compared](figures/architectures.png)

*The notebook, report and figures are in French.*

## The problem

An intrusion detection system can fail in two ways: miss an attack, or raise an alarm for nothing. The first usually costs more. This project compares four ensemble methods on both errors, using the same models, data and decision rule.

## Approach

1. **Data**: CICIDS2017, 2,496,544 network flows after cleaning, nine classes (normal traffic and eight attack families).
2. **Three model families**: K-Means (unsupervised), random forest (supervised) and CNN-LSTM (deep learning).
3. **A simple idea that pays off**: a flow's distance to the groups of normal traffic found by K-Means becomes a feature for the forest. This cuts its errors by 17%.
4. **Four ensembles** compared on 374,482 test flows that were never used for tuning.

## Results

| Method | Missed attacks | False alarms | Detection F1 | Macro F1, 9 classes |
|---|---|---|---|---|
| Baseline: forest + K-Means | 112 | **108** | **0.9983** | 0.883 |
| Cascade | 112 | **108** | **0.9983** | 0.878 |
| Weighted vote | 112 | 114 | 0.9982 | 0.883 |
| Stacking | 100 | 125 | 0.9982 | 0.888 |
| **Boosting (selected)** | **91** | 144 | 0.9982 | **0.899** |

*Full training on 1,747,580 flows. Source: [project report](rapport/rapport.pdf).*

All four methods share the same detection F1 to within 0.0001. They differ in the **type** of error, which drove the choice: boosting makes the second model relearn the flows the first one got wrong.

## Limitations

- Boosting's lead in macro F1 comes mostly from a single Infiltration flow, so it is not statistically established.
- The Bot family remains poorly recognized (F1 between 0.78 and 0.81).
- The split is random, so scores would be lower on another network.
- 59 test flows (0.016%) have a twin in the training set. The report states there are none; this check was made after it was submitted.

## The code in this repository

The code is a **rewrite based on the report**, shorter and tested. Among other things, the tests confirm that the boosting formulas reproduce the published values (α₁ = 4.65, and 33% of the final weight for the second model).

The notebook was run on a sample of 150,000 training flows, without a GPU. **Its figures therefore differ from the table above**, which comes from the full training run. On this sample, boosting's advantage is not reproduced: it misses 278 attacks, against 201 for the baseline. The CNN-LSTM, which carries a third of its decision, needs more data. The notebook compares both settings.

A few network details missing from the report, such as filter size, were chosen during the rewrite.

## Run it

1. Download `MachineLearningCSV.zip` from the [official CICIDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html) and extract it into `donnees_brutes/`.
2. Run:

```bash
pip install -r requirements.txt
python preparer_donnees.py donnees_brutes
jupyter notebook ids_quatre_ensembles.ipynb
python -m pytest tests          # does not need the data
```

For the full training run, set `N_ENTRAINEMENT = None` in the notebook (GPU recommended).

## Contents

| Item | Purpose |
|---|---|
| `ids_quatre_ensembles.ipynb` | Full experiment, with outputs on the sample |
| `ids_ensemble.py` | Base models, four ensembles, decision rule |
| `preparer_donnees.py` | Data cleaning, splitting and scaling |
| `tests/` | 8 tests on formulas and edge cases |
| `rapport/rapport.pdf` | Full project report |
| `figures/` | Diagram, plus charts from the report and the sample run |

## Context

Team project (four students), course CYB6063, Université du Québec en Outaouais, fall 2026. I took part in every stage: each team member worked on the whole project in order to master the full workflow.

**Skills:** Python, PyTorch, scikit-learn, CNN-LSTM, boosting (SAMME), stacking, K-Means, imbalanced classes, unit testing, cybersecurity.
