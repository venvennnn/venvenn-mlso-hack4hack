# ML Super Over: Team Venvenn (Hack4Hack)

Predicts the outcome of each death-overs delivery (7 classes, macro-F1).

| Folder | Submission | Notebook |
|---|---|---|
| [`V21`](V21) | `SuperOver-V21.csv` | `V21/SuperOver-V21.ipynb` |
| [`V14`](V14) | `SuperOver-V14.csv` (public score 0.4633) | `V14/SuperOver-V14.ipynb` |

## Reproduce a submission
1. Copy `train.csv`, `test.csv`, `players.csv`, `venues.csv` and `teams.csv` into the version's folder. They are not included here.
2. Open that folder's notebook.
   - **Option A** rebuilds the exact CSV from saved probabilities in under a minute.
   - **Option B** retrains the models from the included intermediate files, or from scratch.

## Method
- **V14**: a Bayesian model of player skill, yearly change, field settings, innings form and the earlier balls visible in each test row, blended with a multinomial base model. Labels are chosen to maximise expected macro-F1.
- **V21**: 75% V14 and 25% of a LightGBM model and a neural net trained on all four seasons.

Only the supplied competition data is used.
