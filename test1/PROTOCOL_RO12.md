# RO1 and RO2 confirmation test: protocol (fixed before the insiders are created)

Purpose: test once, on new simulated insiders, the RO1 scoring and the RO2 update rule chosen on development data (../ro12_improve/DEV_RULES.md and the attempts files there).

## Data
- Normal activity of CERT r6.2 with 25% added daily variation, eight cohorts, the same generator as the two Q18 tests.
- Main group: 320 insiders, 80 of each existing type. Harmless changed employees: 320, of whom 80 have a role change.
- Added group: 80 slow-poisoning insiders. They follow the existing types, but first raise their own activity in a straight line over up to 40 active days before the first malicious day, to the upper quartile of what they later add. These days are not labelled malicious and are left out of the main ranking measures.
- Employees changed in any earlier test are excluded. Three confirmed incidents per cohort (days 150-174) are given to the scoring, as before.
- The added group was designed after seeing how update rules behave on development data. It represents one threat, not a measured frequency.

## Methods, all fixed in method.py
- RO1 score: probe + reconstruction + peer-adjusted deviation on the Full representation, each as a daily surprise value.
- RO1 comparators: Graph with the same probe and reconstruction but no history or peers; Graph with the probe only (Parent in the thesis); Counts with the same probe and reconstruction.
- RO2 score: probe + reconstruction + deviation from the personal reference. Only the update rule differs: New (follows a shift only when it is consistent from day to day, by at most one standard deviation in all), Frozen, EMA 0.1 (thesis rate), EMA 0.02 (the strongest EMA in development) and SABM (the earlier gate, applied to the same reference).

## Pass rules
RO1 passes if both hold:
1. average precision is higher than each of the three comparators, with the 99% bootstrap interval above zero (employees resampled within cohort, 1,000 times);
2. ROC-AUC is not lower than any of the three.

RO2 passes if all hold, at 20 reviews a day and p < 0.01 (paired sign-flip test by employee):
1. main group: larger mean share of malicious days than both EMA rules;
2. role changes: fewer reviews than Frozen, and mean share in the main group no more than 2 points worse than Frozen (99% interval);
3. slow-poisoning group: larger mean share than both EMA rules.

## Reported whatever they show
- SABM and Frozen on every measure. In development Frozen was better than New against slow poisoning, and this is expected again.
- History alone and Graph with the peer-adjusted deviation. In development both came level with Full, so RO1 cannot claim that every block adds to the others.
- Results by insider type.

## Conduct
- One run. A failed part is reported as failed and is not retested on another list.
- Claude creates the list, runs the scoring and opens the list, at the candidate's request (no outside person is available). The test is NOT independently blinded. The list number is random and is not displayed; scores are locked by SHA-256 before the list is opened, by one script.
- Q18 and its two tests are not changed by this test.
- A separate RO2 comparison is prepared on the candidate's computer (cap and delayed updating, r4.2 and r5.2). It is another development attempt and must be reported beside this one.
- No existing thesis text or result is replaced without the candidate's approval.
