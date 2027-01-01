# Data and code for "Explaining the gain of graph networks in insider threat detection via record-preserving link shuffling"

- `protocols/`: the plan of the exploration, the rules of the new test (set 3), the hashes of rules, code and scores, the run log and the result as printed.
- `paper/`: the figures of the article (`figures_2027-01-01/`), and the code, data and figures of an earlier version.
- `revision/`: code of this study. `common.py` loads the data and shuffles links; `embed.py` trains the graph network; `cells.py` computes every signal; `evalc.py` holds the measures and the bootstrap; `gen3.py` creates set 3; `eval3.py` checks the eight criteria. `results/` and `set3_results/` hold the results.
- `test1/`: rules, code, hashes and results of the earlier fixed test (set 1).
- `set2_lists/`, `set3_lists/`: the simulated insiders and harmless changes, by account and day (`SEALED_` is the name used while they were closed).
- `earlier_code/`: loading, variation and graph network code that this study reuses.

Seeds: 42 for training, 2026 for shuffled links, 1 for the bootstrap; those of the generator are in its files.

Limits. The CERT releases are not included; get them from https://doi.org/10.1184/R1/12841247.v1. The activity files and scores of sets 2 and 3 are too large for this package. The activity files of set 1 were not kept. Paths in the experiment code are those of the machine that ran it and must be changed. Training is not fully repeatable: a second training chose 84% to 87% of the same daily reviews on average. An AI assistant wrote and ran the code and held the lists.

- `positive_control/`: planted groups that only their links reveal, and the shuffle applied to a reduced local version of ATHITD (29 December 2026, exploratory). LOCK.txt holds the hash of the first version of the plan; a dated note at its end records one addition.
- `wikipedia_test/`: the control on real public data (30 December 2026). `PLAN.md` was locked before any score met a label (`LOCK.txt`); `prep.py`, `tgn.py` and `evalw.py` are the code, `RESULT.txt` and `results.json` the results. The data are not included; get them from http://snap.stanford.edu/jodie/wikipedia.csv (SHA-256 in the plan).
- `case_analysis/`: results by type of misuse, and the records of single simulated insiders before and after the shuffle (30 December 2026, exploratory, made after the results of sets 2 and 3 were known).
- `repeat_training/`: four further trainings of the recurrent graph network on sets 3 and 2 (31 December 2026). `PLAN.md` was locked before any run (`LOCK.sha256`) and the evaluation ran once (`RESULT.txt`).
- `email_test/`: the control on real email with constructed account misuse (1 January 2027). `PLAN.md` was locked before the scores met the labels (`LOCK.txt`, `SCORES_LOCK.txt`) and the evaluation ran once (`RESULT.txt`, `results.json`). The main measure, the AUC, stayed undecided. The data are not included; get email-Eu-core-temporal from https://snap.stanford.edu/data/.
