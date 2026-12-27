# Blocked

Nothing is missing from the results: all five systems were trained and tested on the laptop's GPU. Only the Kaggle part of the spec is open.

## Kaggle is not set up

Checked on 2026-12-26: no `kaggle.json` or token in the home folder, and no Kaggle variables in the environment. Nothing has been sent to Kaggle. The launcher in `kaggle/` is written but has **never been run**, so expect to fix small things on the first try.

Steps for the owner:

1. Log in to kaggle.com and verify the phone number (Settings). Kaggle needs this for GPU and internet access in notebooks.
2. In Settings, under API, create a token. Save it in the `.kaggle` folder in your home folder, as Kaggle's page describes. Don't put it in this repo.
3. Check it: `.venv\Scripts\python -m kaggle kernels list --mine`
4. Smoke test: `.venv\Scripts\python kaggle/push.py smoke "python -m queryrl.smoke --out outputs/smoke"`
5. Watch it: `.venv\Scripts\python -m kaggle kernels status <user>/queryrl-smoke`
6. Fetch the output: `.venv\Scripts\python -m kaggle kernels output <user>/queryrl-smoke -p outputs/kaggle-smoke`

`kaggle/push.py` sends the last commit and `data/processed` as a private dataset, and starts a private script on the T4 x2 machine. It takes one list of commands per GPU.
