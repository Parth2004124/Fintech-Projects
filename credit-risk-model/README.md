# Credit risk model: a WoE logistic scorecard, checked against gradient boosting

A probability-of-default model for consumer loans, built the way a bank's retail
credit team would build an application scorecard: weight-of-evidence (WoE) binning,
an interpretable logistic regression, points scaling, and a cost-based approval
cut-off. A gradient-boosted tree model is trained on the same data as a challenger,
to test whether the simpler model gives up meaningful accuracy.

The short answer on this dataset: it does not. Both models rank borrowers about
equally well (test AUC 0.79), and the gap between them is far smaller than the
uncertainty that 300 test loans leave.

![ROC curves](reports/figures/roc.png)

## The question

Given what a lender knows at application (account balances, loan duration and
purpose, repayment history, employment, housing and so on), how well can we
estimate the chance that a loan goes bad, and where should the approve/reject line
sit when a bad loan costs more than a lost good customer?

## Data

**UCI Statlog (German Credit Data)**: 1,000 granted loans, 300 of them rated bad
(30%), 20 applicant attributes. Licensed CC BY 4.0. Full provenance, checksum and
citation are in [`data/SOURCE.md`](data/SOURCE.md).

Two things about this dataset shape how the results should be read:

- **It is small.** A 70/30 split leaves 300 test loans and 90 bads, so every test
  metric below carries a bootstrap 95% interval, and the model comparison is also
  repeated with nested cross-validation over all 1,000 rows.
- **Some category labels are known to be wrong.** UCI notes that the Statlog
  version "suffers from severe errors in the coding information"; Grömping (2019)
  published corrected codes as *South German Credit*. The categories are internally
  consistent, so the accuracy figures are unaffected, but the meaning attached to
  some bins should not be trusted. One visible symptom: the bin labelled "critical
  account / other credits existing" has the *lowest* bad rate in credit history,
  which is the opposite of what the label implies.

Two columns are excluded from every model: `personal_status_and_sex` (it encodes
sex, which a fair-lending review would remove) and `foreign_worker` (a nationality
proxy, and 96% one value). Age is kept, with a note under Limitations.

## Method

1. **Split.** Stratified 70/30 train/test split, seed 42. The test set is touched
   only for the final evaluation. The dataset has no application dates, so an
   out-of-time test is not possible; see Limitations.
2. **WoE binning** ([`creditrisk/woe.py`](creditrisk/woe.py), written from scratch).
   Numeric features start from up to 10 quantile bins; bins under 5% of rows are
   merged into the neighbour with the closest bad rate, then adjacent bins are
   merged until the bad rate moves in one direction only. Categories are ordered by
   bad rate and small ones merged the same way. WoE = ln(share of goods / share of
   bads), with 0.5 smoothing so empty cells stay finite; unseen categories score 0.
3. **Feature selection.** Keep features with information value (IV) of at least
   0.02, drop any whose WoE column correlates above 0.7 with a stronger feature,
   and drop any feature whose coefficient turns positive in the joint model (a sign
   flip means its points would run against its own bins). Twelve of 18 features
   survive; all six exclusions were for IV below 0.02.
4. **Scorecard.** L2-regularised logistic regression of bad on the WoE columns. The
   regularisation strength and the IV threshold are tuned by 5-fold CV AUC on the
   training rows (chosen: C = 0.1, IV ≥ 0.02). Scores use the common convention (Siddiqi, 2017) of
   600 points at 50:1 good:bad odds and 20 points to double the odds; this scale is
   a convention and is not comparable to bureau scores.
5. **Challenger.** scikit-learn `HistGradientBoostingClassifier` with native
   categorical handling, tuned over learning rate, depth and number of trees by the
   same 5-fold CV (chosen: learning rate 0.03, depth 2, 300 trees).
6. **Evaluation.** AUC, Gini (2·AUC − 1), KS, Brier score, calibration slope and
   intercept, each with a percentile bootstrap interval (2,000 resamples); a paired
   bootstrap for the AUC difference; nested 5-fold CV repeated 3 times on all rows,
   with tuning inside each outer fold; and the population stability index (PSI) of
   the score between training and test rows.
7. **Cut-off.** UCI's documented cost matrix says approving a bad customer costs 5
   and rejecting a good one costs 1. The reject threshold is chosen to minimise
   expected cost on *out-of-fold* training predictions, then applied unchanged to
   the test set.

## Results

### Discrimination on the hold-out set (300 loans, 90 bad)

| Model | AUC (95% CI) | Gini | KS (95% CI) | Brier |
|---|---|---|---|---|
| WoE scorecard | 0.794 (0.738 to 0.846) | 0.588 | 0.468 (0.376 to 0.583) | 0.162 |
| Gradient boosting | 0.795 (0.739 to 0.846) | 0.590 | 0.489 (0.395 to 0.605) | 0.160 |

The paired bootstrap puts the AUC difference (boosting minus scorecard) at +0.001,
with a 95% interval of −0.020 to +0.022. Nested repeated CV over all 1,000 rows
tells the same story with less dependence on one split: mean AUC 0.776 (SD 0.029)
for the scorecard and 0.783 (SD 0.032) for boosting, with boosting ahead in 9 of
15 folds. If boosting has an edge here, it is under one AUC point, and the data
cannot confirm it. For a lender, that is an argument for the scorecard, whose
every point can be explained to a borrower, an auditor or a regulator.

![KS chart](reports/figures/ks_scorecard.png)

A KS of 0.47 means that at the best-separating threshold (PD 0.34), 76% of good
loans fall below it against 29% of bad loans.

### Calibration

Both models' average predicted default rate matches the observed 30% on the test
set (29.7% for the scorecard). The scorecard's calibration slope is 1.22, above the
ideal of 1, which says its predictions are somewhat *too cautious*: compressed
toward the average rather than too extreme. The most likely cause is the fairly
strong regularisation chosen by CV; with 300 test loans the slope itself is also
uncertain. The five-band chart below shows the pattern; each band holds about 60
loans, so single points move a lot.

![Calibration](reports/figures/calibration.png)

### What drives the score

![Information value](reports/figures/information_value.png)

Checking-account status is by far the strongest single feature (IV 0.63), followed
by loan duration, credit history and savings (each about 0.22 to 0.26). Because of
the label problem described above, the safest bins to read are those of the numeric
features, which the coding errors do not touch. There the points behave as expected:
longer loans and younger borrowers score lower. The full points table is in
[`reports/scorecard_points.csv`](reports/scorecard_points.csv). An extract:

| Feature | Bin | Bad rate (train) | Points |
|---|---|---|---|
| Loan duration (months) | under 9 | 9.1% | 71 |
| | 9 to 11 | 20.6% | 52 |
| | 12 to 17 | 25.0% | 48 |
| | 18 to 35 | 33.8% | 39 |
| | 36 and over | 45.4% | 29 |
| Age (years) | under 26 | 40.3% | 39 |
| | 36 and over | 25.4% | 44 |

Test-set scores run from 449 to 606. Score stability between training and test
rows is good (PSI 0.056, below the usual 0.1 alert level), though that mainly
confirms the split was random.

![Score distribution](reports/figures/score_distribution.png)

### Choosing a cut-off

![Cut-off cost](reports/figures/cutoff_cost.png)

With bad loans five times as costly as lost good ones, the cost-minimising rule on
training data is to reject applicants with predicted PD of 0.20 or more. On the
test set this rule:

- approves 41% of applicants;
- brings the bad rate among approved loans down to 11.4%, from 30% if everyone
  were approved;
- rejects 84% of the loans that went bad;
- cuts expected cost from 1.50 to 0.57 per applicant.

For a perfectly calibrated model the textbook threshold under this cost matrix is
1/6 ≈ 0.17. The data-driven 0.20 lies close to it, which is some reassurance about
calibration in the region that matters. The low approval rate follows from the
dataset's 30% bad rate and the 5:1 costs, and would not carry over to a real book.

### On class imbalance

With 30% bads the imbalance is mild, so no resampling or class weights are used.
Both would distort the predicted probabilities, which matter for pricing and
provisioning. The asymmetry that does matter, unequal costs of the two errors, is
handled where it belongs: in the choice of cut-off.

## How this relates to Indian lending

The data is German and decades old, so nothing here describes Indian borrowers.
The method is what carries over. On 27 April 2026 the Reserve Bank of India issued
final directions on expected credit loss (ECL) provisioning, applying from 1 April
2027 to commercial banks other than small finance, payments and local area banks
([KPMG summary](https://kpmg.com/in/en/insights/2026/05/expected-credit-loss.html)).
ECL needs probability-of-default estimates by segment, which makes calibrated,
explainable PD models like this one more central to Indian bank credit teams. A
real Indian application would draw on bureau data (such as credit-bureau scores
and repayment histories), bank statement and income information, and would need
an out-of-time validation and a rebased PD for the target portfolio.

## Limitations

- **Small sample.** 1,000 loans is enough to show the method but not to settle
  close comparisons; the intervals above are wide.
- **No out-of-time test.** There are no dates, so the model cannot be checked on
  later applications, which is the test that matters most in practice.
- **Label errors** in the Statlog coding (see Data). Bin labels should not be read
  as findings until the work is repeated on the corrected South German Credit data.
- **Unrepresentative bad rate.** 30% is far above typical retail books, so
  predicted PDs would need re-anchoring to the target portfolio before any use.
- **Selection bias.** Outcomes exist only for loans that were granted; a model for
  a full applicant population would need reject inference.
- **Age is a feature.** It adds modest information (IV 0.06). Whether it may be
  used, and how, depends on the lender's jurisdiction and fair-lending policy.

## Run it

Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python -m creditrisk          # full run, about 2 minutes; writes reports/
python -m pytest              # 20 tests
```

`python -m creditrisk --quick --out reports-quick` runs small grids for a fast
smoke test. Every run reproduces the same figures for the same library versions;
the versions used are recorded in `reports/results.json`.

## Layout

```
creditrisk/
  data.py        loading, checksum, excluded columns
  woe.py         WoE binning and information value
  scorecard.py   WoE logistic scorecard with points scaling
  gbm.py         gradient-boosted challenger
  metrics.py     AUC, Gini, KS, calibration, PSI, bootstrap intervals
  plots.py       charts
  pipeline.py    end-to-end run (python -m creditrisk)
tests/           unit tests and a smoke test of the pipeline
reports/         results.json, CSV tables and figures from the last full run
data/            the dataset and SOURCE.md
```

## Next steps

- Repeat on the corrected **South German Credit** data (UCI id 522) so bin labels
  can be interpreted.
- Add the **Default of Credit Card Clients** dataset (UCI id 350, 30,000 Taiwanese
  card holders, CC BY 4.0), large enough for tighter intervals and with six months
  of repayment history per borrower.

## References

- Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine
  Learning Repository. https://doi.org/10.24432/C5NC77
- Grömping, U. (2019). *South German Credit Data: Correcting a Widely Used Data
  Set.* Report 4/2019, Reports in Mathematics, Physics and Chemistry, Beuth
  University of Applied Sciences Berlin.
- Siddiqi, N. (2017). *Intelligent Credit Scoring: Building and Implementing Better
  Credit Risk Scorecards* (2nd ed.). Wiley.
