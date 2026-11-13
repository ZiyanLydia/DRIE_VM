# Learning to Measure: Virtual Metrology with Coverage Guarantees under Decision-Dependent Feedback in Plasma Etching

Submitted to L4DC 2027 conference. 

## Data

The public Bosch DRIE dataset: Sayyed et al., "A Multi-Model Dataset for Bosch Plasma-Etching", Zenodo, 2025, doi:[10.5281/zenodo.17122442](https://doi.org/10.5281/zenodo.17122442). The dataset is not in this repository.

## Layout

| path | content |
|---|---|
| `prep/` | from the raw dataset to the features |
| `online/data.py`, `online/features.py`, `online/functional.py` | feature engineering |
| `online/model.py` | the two-stage Bayesian model |
| `online/coverage.py` | the coverage layer |
| `online/policy.py`, `online/rlenv.py`, `online/sim.py` | the sampling policies, the RL environment and the synthetic generator fitted to the training lots |
| `online/session.py`, `online/replay.py` | the sequential process: cold start, delays, measuring decisions, escapes and scores |

## Setup

Python 3.12:

```
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
ln -s <folder of the downloaded dataset> data/raw
.venv/bin/python prep/build_data.py --lots all --out data/features
```

## Reproducing the paper

Table 1, Table 2 and Figure 2 are rebuilt from the included run folders, without rerunning anything:

```
.venv/bin/python experiments/paper_results.py
```

Each run folder comes from one command. Results are never overwritten: every run takes a new `--tag`.

```
python experiments/train_rl.py --tag rl_<tag>_tol0.15_p2_fn4 --steps 2000000 --lots 7 --price 2 --s0 0.2 --fn-penalty 4 \
    --tol 0.15 --delay random --pi-min 0.1 --gamma 0.1 --source fitted --n-envs 4 --ckpt 100000
python experiments/rl_convergence.py --runs rl_<tag>_tol0.15_p0.5_fn4 rl_<tag>_tol0.15_p2_fn0 rl_<tag>_tol0.15_p2_fn4 \
    --out rl_convergence_<tag>_tol0.15 --jobs 3
python experiments/final_testing.py --tag <final tag>_rl --no-prediction --only-rl --tol 0.15 \
    --rl rl_<tag>_tol0.15_p0.5_fn4:ckpt/ppo_1900000_steps.zip rl_<tag>_tol0.15_p2_fn0:ckpt/ppo_2000000_steps.zip rl_<tag>_tol0.15_p2_fn4:ckpt/ppo_1900000_steps.zip
```

## License

MIT (`LICENSE`).
