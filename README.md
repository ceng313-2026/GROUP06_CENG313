# GROUP06_CENG313 — Pokémon TCG AI Battle Challenge (Playground)

**Group ID:** 06

| Member | Student ID |
|---|---|
| Enes İnançlı | 23118080051 |
| Berat Orkun Elibol | 23118080778 |
| Bengi Kayra Özdemir | 21118080409 |

**Kaggle competition:** <https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground>

**Assignment 1 at submission:** μ = **419.9** (13 Nov 2026, 22:29 TRT; started at 600.0, leaderboard #1 ≈ 1,589). Submission 1: heuristic baseline + sample deck, screenshot in `submissions/assignment1_score.png`. The same submission showed **347.6** on 20 December 2026. Ladder ratings change as new games are played.

**Assignment 2 on Kaggle (20 December 2026).** Kaggle marked the tactical policy with the revised deck as **Complete** and displayed **600.0** [in the submission screenshot](submissions/assignment2_score.jpg). This is the starting rating. It can change as matches are played, so the initial score alone does not establish an improvement over Assignment 1.

## The problem in one paragraph

This is a *simulation* competition. We submit an agent that plays the Pokémon Trading Card Game in the official `cabt`
simulator; Kaggle makes it play best-of-three matches against other teams' agents and keeps a skill rating
N(μ, σ²) per submission (start μ₀ = 600, final ranking by a Bradley–Terry tournament). Offline we measure the win rate (with Wilson 95 % CIs)
against reference agents and a local Bradley–Terry rating.

## Repository layout

```
GROUP06_CENG313/
├── README.md
├── requirements.txt
├── .gitignore                      (excludes data/ and build/)
├── assignment1_eda_baseline.ipynb  EDA + baseline
├── assignment2_solution.ipynb      agent comparison and packaging
├── src/
│   ├── __init__.py
│   ├── data.py      card CSV loading & cleaning, engine tables, game simulation → tables
│   ├── models.py    agents (random / first / heuristic / tactical / search), evaluation, Bradley–Terry, win-probability model
│   └── utils.py     plotting, Wilson CI, Kaggle submission bundle
├── data/            competition data — NOT committed
└── submissions/     Kaggle score screenshots
```

## Getting the data

The competition data must not be committed (and card data must not be shared publicly — keep this repo private).

**Option A — Kaggle CLI** (needs `~/.kaggle/kaggle.json` and the competition rules accepted):

```bash
kaggle competitions download -c the-pokemon-company-ptcg-ai-battle-challenge-playground -p data
cd data && unzip the-pokemon-company-ptcg-ai-battle-challenge-playground.zip && cd ..
```

**Option B — website:** competition page → *Data* → *Download All*, then unzip the archive into `data/`.

After unzipping, `data/` contains `EN_Card_Data_R2_full.csv`, `sample_submission/.../deck.csv` and the simulator source.
The code finds the files recursively, so the nested folder names do not matter.

## Running the notebooks

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps kaggle-environments==1.33.3
jupyter notebook assignment1_eda_baseline.ipynb
```

`kaggle-environments` is installed with `--no-deps` on purpose: its full dependency list (JAX, OpenSpiel, transformers …)
is only needed for other games and does not install cleanly on Windows. The `cabt` simulator only needs `jsonschema` and
`requests`, which are in `requirements.txt`. The simulator ships compiled engines for Windows, macOS and Linux.

Run the notebook from the repository root (*Kernel → Restart & Run All*); it takes about 10 minutes because it plays
several thousand simulated games. Lower the `N_*_GAMES` constants in the first code cell for a quick run.

The notebook writes the Kaggle bundle to `build/submission.tar.gz` (git-ignored). Upload it on the competition page under
*Submit Agent*.

## Assignment 2

Use Python 3.11.9 or newer with the dependencies above. Run `jupyter notebook assignment2_solution.ipynb` with the competition files in `data/`.
Check that the first output says `Kaggle competition downloads`. Missing files trigger a demo run under
`build/pilot/`. The demo deck differs from the competition deck.

1. Train the Assignment 1 value model on 360 self-play games, excluding draws. Keep entire games together in the split.
2. Compare the original policy, tactical policy, changed deck, learned search and tactical policy with the changed deck.
   Each plays 40 development matches against the original agent. The challenger with the most wins advances.
3. Run 100 fresh best-of-three matches per configuration, alternating seats. The test results do not change the selection.
4. Extract the selected archive and play a smoke-test match. Only the competition run writes
   `build/assignment2/submission.tar.gz`. Keep the archive, simulator, and competition files out of Git.

The search policy estimates the attack and immediate counterattack after each legal Basic Energy attachment.
It uses fitted logistic regression slopes and a tactical score. It does not simulate hidden cards or use
the full SDK search tree. To reduce memory use, lower `WORKERS` from 5 to 1. To check the code, run
`python -m unittest discover -s tests -v`.

### Results on 20 December 2026

The [executed notebook](assignment2_solution.ipynb) reports validation AUC 0.806 across 72 held-out games.
The tactical agent with the revised deck won 24/40 development matches and 47/100 fresh matches.
The learned search won 55/100 fresh matches. All five 95% Wilson intervals included 50%.
The packaged agent is the development winner. CABT shuffles independently, so later runs may select a different agent.

### Supporting analyses

Both notebooks use aggregate counts from the saved 20 December run. Open them in Jupyter and run all cells independently of CABT. Rerunning the main experiment does not overwrite these counts.

- [Opening hands](analyses/opening.ipynb) uses [deck counts](analyses/deck_counts.csv) to check exact probabilities against 30,000 simulated hands per deck. The revised deck lowered the redraw risk by 11.22 percentage points.
- [Win-rate differences](analyses/comparison.ipynb) uses [held-out match counts](analyses/test_matches.csv) to compare four alternatives with Baseline. All four 95% Newcombe intervals include zero.

## Notes

* The simulator seeds itself from hardware entropy, so simulated numbers change slightly between runs; we always report
  confidence intervals.
* If GitHub does not render the notebook, open it on nbviewer: `https://nbviewer.org/github/ceng313-2026/GROUP06_CENG313/blob/main/assignment1_eda_baseline.ipynb` (works once the repository is visible to the viewer)
