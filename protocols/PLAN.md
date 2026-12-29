# Article C revision: experiment plan
Written 28 December 2026, before any of the runs below. It answers the review plan supplied by the author.

## Data
- Set 2 (cohorts of ../../ro2_published/run1, opened on 26 December): all new cells here are EXPLORATORY.
- CERT r4.2 and r5.2 with 25% added variation: exploratory.
- Set 1 (the RO1 locked test): its activity files were not kept, so new cells cannot be computed. Its saved results stay as published. The test missed one criterion and is NOT repeated.
- Set 3: new insiders, for the new questions only. Its criteria are written in PROTOCOL_SET3.md and locked by SHA-256 before the insiders are created.

## Experiments
E1 graph parts: 64 learned values; 24 link descriptors; 10 scaled values (five counts and five deviations from the employee's first 150 days); nine link-only descriptors (number of computers, new computers, share of activity on new computers); all 98; learned values from a rewired graph with real descriptors; everything from a rewired graph.
   Rewired: computers are shuffled among the links of the same day and period. Degrees and counts stay; who uses which computer becomes random.
E2 missing cells: Counts + history, Counts + colleagues, Graph + colleagues, Graph without recurrent state, and that graph + history. Each with P and P+A.
E3 signals: P, A, V, P+A, P+V, A+V, P+A+V for Counts, Graph and Full; daily rank correlations; other fusion rules (weighted, maximum, product of ranks, logistic stacking on the calibration days); the constant 0.5/600; rank/n against (rank-1)/n.
E4 workload: precision and recall at 20 reviews, malicious days, insiders reached, false reviews a day, employees reviewed per insider reached, role-change reviews, days to first review.
E5 baselines at the same budget: isolation forest, local outlier factor, personal deviation, colleague deviation, gradient-boosted trees and random forest, small neural network, and the two published methods already scored on set 2 (ISFL-AE, BRITD).
E6 leakage: timeline table from the code; labels removed (A+V), labels shuffled, one or two confirmed incidents instead of three; colleague median without the employee.
E7 sensitivity: attack type; minimum role group 3, 5, 10; variation through set 3 (10% and 50%). Prevalence and five labels are not run.
E9 other classifiers (from E5) and a second graph seed.
E10 statistics: 99% intervals from a two-level bootstrap (cohorts, then employees within cohort).
Not done: E11 and E12 (need real data and analysts).

## Reporting
Every result is reported whatever it shows. The wording about graph structure follows E1.
