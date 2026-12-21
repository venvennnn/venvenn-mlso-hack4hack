# ML Super Over: Team Venvenn (Hack4Hack)

Predicts the outcome of each death-overs delivery (7 classes, macro-F1).

## Reproduce the submission from the raw competition files
Python 3.13, CPU only, about 8 GB of memory.

```bash
git clone https://github.com/venvennnn/venvenn-mlso-hack4hack
cd venvenn-mlso-hack4hack
pip install -r requirements.txt
# copy train.csv, test.csv, players.csv, venues.csv and teams.csv into data/
python run.py --data data --out output
```

This trains every model from scratch and uses nothing from `saved/`. It takes roughly 30 to 45 minutes on 2 CPU cores and writes:

- `output/SuperOver-V21.csv`: V14 blended with LightGBM and a neural net
- `output/SuperOver-V14.csv`: Bayesian blend (public score 0.4633)

**Quick check (under a minute):** `python run.py --data data --out output --quick` rebuilds the files exactly from the saved final probabilities.

`run.py` compares each file with our reference copy and says whether they are identical. A different CPU or library version can change a small number of rows when training from scratch.

**About V21:** the first copy we trained used newer library versions for one step. It differs from the raw-data version on 177 of 30,000 rows. `--quick` also rebuilds that copy as `SuperOver-V21-first.csv`.

## Method
1. **Base models** (`src/v10.py`): multinomial models of the match situation with batter, bowler and batter-by-spin effects, updated with the earlier balls visible in each test row's `this_over`.
2. **Bayesian player models** (`src/bay*.py`, `src/f26.py`): one joint model of player skill, yearly change, field settings, innings form and the visible 2026 balls. Three versions are averaged.
3. **V14** (`src/v14.py`): the Bayesian models supply the match situation, and the base model supplies part of the batter and bowler information. Blend weights are learned on 2024 and 2025. Labels are chosen to maximise expected macro-F1, then two rules apply to close calls.
4. **V21** (`src/v21.py`): 75% V14 and 25% of a LightGBM model and a neural net trained on all four seasons.

Only the supplied competition data is used. No outside data and no hand labels.
