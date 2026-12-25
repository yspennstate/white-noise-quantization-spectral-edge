# Code and samples


Code and samples for the numerical illustration in the paper of this title by Yitzchak Shmalo. No step of the
proofs in the paper relies on computer calculation.

- `model.py` builds the random matrices M on CP^1, CP^2 and products of CP^1, exactly in law.
- `run_top.py` draws samples of the top eigenvalues of M; `runs.sh` lists the runs.
- `samples.npz` holds the largest eigenvalue of every sample behind the figures and the numbers in the text, one array per run.
- `summaries.py` prints, for each model and size, the number of samples, the median minus the median of the limit
  law, the standard deviation and the skewness.

    python3 summaries.py

A run stops at a sample count or a time limit, so a repeated run on another machine can give a different number of
samples; with the same seed the samples it shares with `samples.npz` come from the same random stream. Python 3 with
NumPy and SciPy.
