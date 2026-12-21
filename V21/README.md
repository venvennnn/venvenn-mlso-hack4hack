# ML Super Over: V21 (Team Venvenn)
Open `SuperOver-V21.ipynb`.

- **Option A** rebuilds the submitted CSV from saved probabilities in under a minute.
- **Option B** retrains the models with the scripts in `src/`.

Add the five competition CSV files to this folder first. They are not included here.

V21 = 75% V14 + 25% of a LightGBM model and a neural net (`src/v21.py`).
Tested on Linux, Python 3.13, 2 CPU cores: retraining from the included `v10probs.pkl` rebuilds the CSV exactly.
