# Set 3: rules fixed before its insiders exist
Written 28 December 2026 after seeing cohorts 1 to 4 of set 2 under the new experiments (PLAN.md). Those results suggested the questions; set 3 tests them on new insiders.
This is a new test of new questions. It is not a repeat of the RO1 test, which missed a criterion and stays reported as not passed.

## Data
gen3.py: CERT r6.2 normal activity; eight cohorts; six insider types (the four of sets 1 and 2, after-hours copying, slow small leak), 8 of each per cohort = 384 main insiders;
80 slow-increase insiders; 256 harmless changes, 64 of them role changes; three confirmed incidents per cohort. Daily variation 10% in cohorts 1-4 and 50% in cohorts 5-8.
Employees changed in set 1 or set 2 cannot be chosen; employees changed in still earlier tests can.

## Criteria (each stands alone; there is no overall pass). 20 reviews a day. 99% intervals from a two-level bootstrap (cohorts, then employees).
P classifier, A autoencoder, V deviation. Average precision (AP) is the mean over cohorts; share is the mean share of an insider's malicious days found.
1. The 64 learned values add to the descriptors and scaled counts: AP, P+A+V, lower limit above 0.
2. The network trained on shuffled links is equivalent to the one trained on real links, with real descriptors in both: share, P+A+V, interval inside -5 to +5 points.
3. Link information as a whole adds (real against everything shuffled): share, P+A+V, lower limit above 0.
4. The autoencoder adds to the classifier on the graph representation: AP, lower limit above 0.
5. The deviation adds to P+A on the graph representation: AP, lower limit above 0.
6. Correcting the deviation for colleagues changes little: share, P+A+V against P+A+own deviation, interval inside -1 to +1 point.
7. The deviation saves reviews of role changes: P+A+V against P+A, upper limit below 0.
8. Three confirmed incidents add to a score without labels: share, P+A+V against A+V, lower limit above 0.

## Conduct
One run. The list number is random and not shown. Scores are locked by SHA-256 before the list is opened. Everything is reported whatever it shows.
An AI assistant (Claude) creates the list, runs the scoring and opens the list. The test is NOT independently blinded.
