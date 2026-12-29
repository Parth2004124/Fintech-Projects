# Data source and licence

**Dataset:** Statlog (German Credit Data), UCI Machine Learning Repository, donated by
Prof. Dr. Hans Hofmann (Universität Hamburg), 1994. 1,000 loan applicants, 700 rated
good and 300 rated bad, 20 attributes.
UCI page: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

**Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0), as stated by
UCI: https://creativecommons.org/licenses/by/4.0/ . Redistribution and use, including
in a public repository, are allowed with attribution and an indication of changes.
Suggested citation: Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77

**Copy used here:** `german_credit.csv` comes from the `scorecardpy` package on PyPI
(version 0.1.9.7, MIT licence, file `scorecardpy/data/germancredit.csv`), which ships
the UCI data with the A11/A12-style codes replaced by the text labels from the UCI
documentation. It was used because the build environment could not reach the UCI
site directly. The category counts match those in the UCI documentation (for
example, checking account status 274 / 269 / 63 / 394).

**Changes made to the original:** the coded values (A11, A12, ...) are replaced by
text labels (done by scorecardpy, not here), and the code in this repository leaves
out two columns, `personal_status_and_sex` and `foreign_worker`, when modelling. No
rows or values were altered.

The scorecardpy copy is used under its MIT licence (Copyright (c) 2018 Shichen Xie),
whose full text is kept beside the data in `LICENSE-scorecardpy.txt`.

SHA-256: `2c0bae00275c028fc853a1ea72cc7a68002c3f6876c41300c5c948711540c8c6`
(checked every time the data is loaded).

**Known problem with the labels.** UCI itself says the Statlog data "suffers from severe
errors in the coding information". Grömping (2019) published
corrected codes as the *South German Credit* dataset (UCI id 522, same 1,000
rows, CC BY 4.0). The models here only need the categories to be consistent, which
they are, so the accuracy figures stand. What cannot be trusted is the *meaning* of
some category labels, so the bins in this repository are not read as economic findings.

Grömping, U. (2019). *South German Credit Data: Correcting a Widely Used Data Set.*
Reports in Mathematics, Physics and Chemistry, Report 4/2019, Beuth University of
Applied Sciences Berlin.
