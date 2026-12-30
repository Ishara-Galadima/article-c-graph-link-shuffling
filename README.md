# Data and code for "Explaining the gain of graph networks in insider threat detection via record-preserving link shuffling"

- `protocols/`: the plan of the exploration, the rules of the new test (set 3), the hashes of rules, code and scores, the run log and the result as printed.
- `paper/`: the two figures of the letter, and the code of Figure 1 (`figc.py`).
- `revision/`: code of this study. `common.py` loads the data and shuffles links; `embed.py` trains the graph network; `cells.py` computes every signal; `evalc.py` holds the measures and the bootstrap; `gen3.py` creates set 3; `eval3.py` checks the eight criteria. `results/` and `set3_results/` hold the results.
- `test1/`: rules, code, hashes and results of the earlier fixed test (set 1).
- `set2_lists/`, `set3_lists/`: the simulated insiders and harmless changes, by account and day (`SEALED_` is the name used while they were closed).
- `earlier_code/`: loading, variation and graph network code that this study reuses.

Seeds: 42 for training, 2026 for shuffled links, 1 for the bootstrap; those of the generator are in its files.

Limits. The CERT releases are not included; get them from https://doi.org/10.1184/R1/12841247.v1. The activity files and scores of sets 2 and 3 are too large for this package. The activity files of set 1 were not kept. Paths in the experiment code are those of the machine that ran it and must be changed. Training is not fully repeatable: a second training chose 84% to 87% of the same daily reviews on average. An AI assistant wrote and ran the code and held the lists.

- `positive_control/`: planted groups that only their links reveal, and the shuffle applied to a reduced local version of ATHITD (29 December 2026, exploratory). LOCK.txt holds the hash of the first version of the plan; a dated note at its end records one addition.
- `wikipedia_test/`: the control on real public data (30 December 2026). `PLAN.md` was locked before any score met a label (`LOCK.txt`); `prep.py`, `tgn.py` and `evalw.py` are the code, `RESULT.txt` and `results.json` the results. The data are not included; get them from http://snap.stanford.edu/jodie/wikipedia.csv (SHA-256 in the plan).
