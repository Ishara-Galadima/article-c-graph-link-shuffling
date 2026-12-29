# MSGL and ATHITD as baselines for Article C
Written 29 December 2026, before any score below was read. Requested by the author. EXPLORATORY: the insider list of set 2 has been open since 26 December.

**Data.** Set 2, eight cohorts, evaluation days from 200, the same employees and days as every other row of Tables 3 and 4.
**Methods.** The reduced local versions of MSGL (72 values) and ATHITD (48 values) used in the authors' earlier work (survey_empirical/methods.py), network code unchanged. They are not the authors' systems.
**Inputs.** 14 calendar days up to and including the scored day: five counts in working hours, five outside them, number of computers. MSGL also gets the role from the directory of an earlier month; ATHITD the links between employees and computers. Scaled on days 0-149.
**Training.** Without labels, on days 0-149 of the same cohort. Main setting: the archived one (5 epochs, Adam 0.0025, 30% masking), seed 42. Sensitivity: 20 epochs, since the graph network of the paper was trained for 90 passes. Both are reported.
**Score.** (1) P: the same logistic probe on the same three confirmed incidents, days 150-174, as every representation. (2) P + A + V: the same autoencoder and deviation added, so that the baselines get the same help as the graph representation.
**Comparison.** Graph minus baseline, for P and for P + A + V: share of malicious days at 20 reviews and AP, 99% interval from the two-level bootstrap already used. No correction for multiple comparisons.
**Reporting.** Everything is reported whatever it shows. If a baseline does better, the text says so. No setting is changed after a score is read.
Changed before any score was read: one training now saves its signals after 5 and after 20 epochs, to save time.
Changed before any score was read: the 20-epoch check runs on cohorts 1 to 4 only, because of computing time (about 77 seconds per epoch).
