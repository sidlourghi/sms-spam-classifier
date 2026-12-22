# SMS spam classifier

Classifies English SMS messages as **spam** or **ham** (a real message) with TF-IDF
and classical machine learning. No language models, embeddings or paid services.

## Problem

Blocking a real message is worse than letting a spam message through. The target is
therefore **the highest spam recall with precision of at least 0.98**, chosen on
validation data. Accuracy is not used: 91% of messages are ham, so predicting
"ham" every time already scores 91% and catches nothing.

## Results

Test set: 733 messages, 67 of them spam, evaluated after the model and threshold
were fixed.

| Model | Precision | Recall | F1 | PR-AUC | False positive rate | TP / FP / FN / TN |
|---|---|---|---|---|---|---|
| Majority class | undefined | 0.000 | 0.000 | 0.091 | 0.000 | 0 / 0 / 67 / 666 |
| Keyword rule | 0.872 | 0.612 | 0.719 | 0.590 | 0.009 | 41 / 6 / 26 / 660 |
| **Linear SVM, character n-grams** | **1.000** | **0.896** | **0.945** | **0.995** | **0.000** | **60 / 0 / 7 / 666** |

The test set is small. The 95% Wilson intervals are **0.80 to 0.95 for recall** and
**0.94 to 1.00 for precision**: zero false positives here does not mean there will
be none elsewhere.

![Test confusion matrix](reports/figures/test_confusion.png)

## Data

[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection),
CC BY 4.0: 5,574 messages (4,827 ham, 747 spam). Source, licence and citation are
in [DATA.md](DATA.md).

| | Total | Ham | Spam |
|---|---|---|---|
| Raw | 5,574 | 4,827 | 747 |
| After removing 690 duplicates and near-duplicates | 4,884 | 4,435 | 449 |
| Train (70%) | 3,418 | 3,104 | 314 |
| Validation (15%) | 733 | 665 | 68 |
| Test (15%) | 733 | 666 | 67 |

Duplicates are removed **before** splitting, so that copies of one advert cannot
sit in both training and test data.

![Message length by class](reports/figures/length_by_class.png)

## Method

1. **Cleaning:** decode HTML entities, repair Windows-1252 punctuation, remove the
   corpus placeholders (`<#>` and similar), which occur only in ham.
2. **Pipelines:** cleaning, TF-IDF, feature scaling and model are one scikit-learn
   pipeline, so nothing is learnt from held-out data.
3. **Comparison:** Naive Bayes, logistic regression and linear SVM, each with word,
   character or combined n-grams, with and without six simple features.
4. **Tuning:** stratified 5-fold cross-validation on the training set, by PR-AUC.
   The logistic regression search was widened after validation results had been
   seen; the three finalists did not change.
5. **Selection:** model and threshold on validation data.

### Cross-validation (training set, mean ± standard deviation of PR-AUC)

| Text features | Naive Bayes | Logistic regression | Linear SVM |
|---|---|---|---|
| Words | 0.956 ± 0.015 | 0.960 ± 0.012 | 0.963 ± 0.010 |
| Characters | 0.969 ± 0.013 | 0.976 ± 0.012 | 0.978 ± 0.012 |
| Both | 0.970 ± 0.013 | 0.975 ± 0.013 | 0.976 ± 0.011 |

The simple features (length, digit count, URL, phone number, currency symbol,
capital-letter ratio) helped the word models a little and gave little or no gain
with character n-grams, so the final model does without them. All 18 setups are in
[cv_results.csv](reports/cv_results.csv).

### Model choice (validation set)

| Finalist | Precision | Recall | PR-AUC | Caught, out-of-fold (of 314 train spam) |
|---|---|---|---|---|
| Naive Bayes | 1.000 | 0.882 | 0.946 | 272 |
| Logistic regression | 1.000 | 0.882 | 0.952 | 274 |
| Linear SVM | 0.984 | 0.912 | 0.955 | 286 |

The last column uses each model's validation threshold. Validation scores are
optimistic, because they were used to choose the thresholds and the model.

**A judgement call to be open about.** A simplicity rule fixed beforehand (take the
simplest model within 2 spam messages and 0.01 PR-AUC of the best) picked Naive
Bayes. I overrode it in favour of the linear SVM: it had the highest validation
recall, and the out-of-fold check showed the 2-message allowance was too generous.
This was decided after seeing validation results and before opening the test set.

![Validation precision-recall](reports/figures/validation_pr_curves.png)

## What the model learned

Strongest signals towards **spam**: digit and currency patterns (` 0`, `50`, `08`,
`£`), specific phone numbers, and words such as *ringtone*, *mobile*,
*service* and *unsubscribe*. Towards **ham**: first-person writing (*i*, *me*, *my*,
*i'll*), ellipses and emoticons. Full lists are in
[analysis_results.json](reports/analysis_results.json).

Part of this is style: most ham was written by students in Singapore, and most spam
is UK advertising.

## Errors

Causes were assigned by hand. The second column is the 5-fold out-of-fold check on
training data, at the final threshold.

| Error | Test | Training check |
|---|---|---|
| Spam: advert or notice with no premium number or price | 5 | 10 |
| Spam: written like a personal message | 1 | 8 |
| Spam: label looks doubtful (joke, comment, complaint) | 0 | 8 |
| Spam: cut-off fragment | 1 | 2 |
| Ham: invitation sent by a free-SMS website | 0 | 2 |
| Ham: short message just over the threshold | 0 | 1 |

## Evasion

Test spam caught (of 67) after disguising either a list of trigger words such as
*free*, *win* and *claim*, or every word of three letters or more. Phone numbers
and prices are never altered.

| Disguise | Unaltered | Trigger words | Every word |
|---|---|---|---|
| `fr33` | 60 | 59 | 56 |
| `F R E E` | 60 | 55 | 33 |
| `F.R.E.E` | 60 | 53 | 27 |

Character n-grams cope with swapped characters much better than with split words.
These are three simple tricks, not a test against a real attacker.

![Effect of disguising words](reports/figures/evasion.png)

## Limitations

- **Old data.** The corpus dates from 2011 or earlier. Modern scams (links,
  parcel and bank messages, two-factor code theft) are largely absent.
- **English only.** It was not tested on Arabic, French, Arabizi or the mixed
  language common in **Algerian SMS**, and should not be expected to work there.
- **Source and class are mixed up**, so scores probably overstate real performance.
- **Related campaigns remain across splits.** All 12 test spam messages with a
  similar training message (similarity 0.6 or more) were caught, against 48 of
  the other 55.
- **Small validation and test sets.** One message moves recall by about 1.5 points.
- **The score is not a probability.**
- **Memorised details.** The model leans on specific old phone numbers.

See the [model card](MODEL_CARD.md).

## How to run

Python 3.12. On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, skip it and write
`.venv\Scripts\python -m` in front of each command below (for example
`.venv\Scripts\python -m pip install ...`, `.venv\Scripts\python -m streamlit run ...`).

On Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then, on either system, in this order:

```bash
pip install -r requirements.txt -e .
python -m smsspam.download     # fetch and verify the data
python -m smsspam.prepare      # check, deduplicate, split
python -m smsspam.train        # cross-validate, choose, save the model
python -m smsspam.evaluate     # test set metrics
python -m smsspam.analyse      # words, errors, evasion
python -m smsspam.predict "You have won a prize, call now"
streamlit run src/smsspam/app.py
pytest
```

The full dataset and the model file are not stored in the repository; the commands
rebuild them. A few example messages from the corpus appear in `reports/errors_*.csv`
and the notebook, under CC BY 4.0. Rerunning `evaluate` repeats the same frozen evaluation; do not use it to
make choices. The saved model is a pickle file, so only load one you built.

## Layout

```
src/smsspam/   code: data, features, pipelines, training, evaluation, app
tests/         pytest tests (they need no downloaded data)
notebooks/     exploration only
models/        saved model (created by train)
reports/       results and figures
```
