# Article C: repeated training
Written 31 December 2026, before any of these runs. Requested by the author to answer one weakness: each network on simulated data was trained once.

## Data
Set 3 (384 main insiders) and set 2 (320). Both lists of insiders were opened on earlier days, so this is NOT a new blinded test. It asks only whether the published comparison depends on one training run.

## Runs
Four new trainings, s = 1, 2, 3, 4, for each set, each of the eight cohorts, and each of two versions (real links, shuffled links): 128 networks.
In training s, the seed s sets the start weights and dropout of the network and the start weights and order of the autoencoder. The shuffle is drawn anew with seed 2026+s. Real and shuffled links share s.
The logistic regression has no random part. All settings, inputs and code are those of the article (90 epochs). The handmade descriptors keep the real links in both versions, as in criterion 2 of set 3.
fast.py computes the network only for nodes with a link in the window. Without dropout it gives the same values as the archived code (largest difference 3e-7).

## Measure and rule
Share of malicious days on a daily list of 20 users, all three signals (P+A+V), mean over insiders: real minus shuffled.
PRIMARY: set 3, mean over the four new trainings. 99% interval from a bootstrap with three parts: cohorts, employees within cohorts, and trainings. Links are "irrelevant" if the interval lies inside -5 to +5 points, "useful" if its lower limit is above 0, otherwise "undecided".
SECONDARY: the same for set 2; the four single differences, their standard deviation and the standard deviation of the quality between trainings; the original training beside the new ones; the differences by type of misuse (described only).
All results are reported, whatever they show. If the primary result is not "irrelevant", the main claim of the article changes. No run is repeated or left out because of its result; a run that stops for a technical reason is started again with the same seed.

## Conduct
An AI assistant (Claude) writes the plan, runs the training and evaluates. The results are evaluated once, after all 128 networks are scored.

## Check before the runs
run.py with the saved seed-42 networks of set 3, cohort 1, gives exactly the saved scores of the article (largest difference 0). A first version of run.py scaled the learned values on the wrong rows; this check found it, and it was corrected before any new network was trained.
