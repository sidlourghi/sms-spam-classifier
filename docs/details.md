# Details

Everything behind the short [README](../README.md): data, method, all results, errors and
limits. The [model card](../MODEL_CARD.md) is a one-page summary of the models.

- [Results (English)](#results-english)
- [Data (English)](#data-english)
- [Method](#method)
- [What the model learned](#what-the-model-learned)
- [Errors](#errors)
- [Evasion](#evasion)
- [French, Arabic and Darija](#french-arabic-and-darija)
- [The app](#the-app)
- [Limitations](#limitations)
- [Test on newer messages](new_data_test.md)
- [Retraining on newer messages](retraining.md)
- [Rebuild everything](#rebuild-everything)

## Results (English)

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

![Test confusion matrix](../reports/figures/test_confusion.png)

## Data (English)

[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection),
CC BY 4.0: 5,574 messages (4,827 ham, 747 spam). Source, licence and citation are
in [DATA.md](../DATA.md).

| | Total | Ham | Spam |
|---|---|---|---|
| Raw | 5,574 | 4,827 | 747 |
| After removing 690 duplicates and near-duplicates | 4,884 | 4,435 | 449 |
| Train (70%) | 3,418 | 3,104 | 314 |
| Validation (15%) | 733 | 665 | 68 |
| Test (15%) | 733 | 666 | 67 |

Duplicates are removed **before** splitting, so that copies of one advert cannot
sit in both training and test data.

![Message length by class](../reports/figures/length_by_class.png)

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

All 18 setups are in [cv_results.csv](../reports/cv_results.csv). The target itself,
recall at precision of at least 0.98, was also measured in each fold. For the
character models:

| | Naive Bayes | Logistic regression | Linear SVM |
|---|---|---|---|
| Recall at precision ≥ 0.98 | 0.895 ± 0.030 | 0.930 ± 0.013 | 0.927 ± 0.022 |

This was not used for tuning: a fold holds about 63 spam messages, so one false
positive can move it a lot.

### Do simple features help?

They helped the word models a little, but not the character models. PR-AUC of the
final model's setup with each feature added:

| Added feature | PR-AUC |
|---|---|
| None (final model) | 0.978 ± 0.012 |
| Message length | 0.979 ± 0.012 |
| Capital-letter ratio | 0.978 ± 0.011 |
| Currency symbol | 0.976 ± 0.011 |
| Phone number | 0.976 ± 0.013 |
| URL | 0.976 ± 0.011 |
| Digit count | 0.971 ± 0.015 |
| All six | 0.973 ± 0.016 |

Every difference is within about one standard deviation, so the final model does
without them. Character n-grams already see digits, `£` and `www`.

### Model choice (validation set)

| Finalist | Precision | Recall | PR-AUC |
|---|---|---|---|
| Naive Bayes | 1.000 | 0.882 | 0.946 |
| Logistic regression | 1.000 | 0.882 | 0.952 |
| Linear SVM | 0.984 | 0.912 | 0.955 |

These scores are optimistic, because they were used to choose the thresholds and
the model. With only 68 spam messages they are also noisy, so each finalist was
checked on the 314 training spam as well, scoring every message with a model that
was not trained on it:

| Finalist | Caught at the validation threshold | Caught at its own best threshold |
|---|---|---|
| Naive Bayes | 272 (precision 0.982) | 274 (precision 0.982) |
| Logistic regression | 274 (precision 0.989) | 293 (precision 0.983) |
| Linear SVM | 286 (precision 0.990) | 293 (precision 0.987) |

The model settings were tuned on the same training data, so this check is slightly
optimistic too.

**Why not Naive Bayes?** A simplicity rule fixed beforehand (take the simplest model
within 2 spam messages and 0.01 PR-AUC of the best) picked it. I overrode the rule:
the larger check showed that the 2-message allowance was too generous. This was
decided after seeing validation results and before opening the test set.

**Why not logistic regression?** This is a close call. The two rank messages almost
equally well, and logistic regression would also give probabilities. The SVM won on
the stated criterion, validation recall at precision ≥ 0.98, by 2 messages, and its
validation threshold carried over better to the larger check (286 against 274). On
another split the order could change.

![Validation precision-recall](../reports/figures/validation_pr_curves.png)

## What the model learned

Strongest signals towards **spam**: digit and currency patterns (` 0`, `50`, `08`,
`£`), specific phone numbers, and words such as *ringtone*, *mobile*,
*service* and *unsubscribe*. Towards **ham**: first-person writing (*i*, *me*, *my*,
*i'll*), ellipses and emoticons. Full lists are in
[analysis_results.json](../reports/analysis_results.json).

![Words that push hardest towards spam and ham](../reports/figures/top_words.png)

The chart shows the average contribution of each word to the score, over the
training messages that contain it. Single spam words weigh more than single ham
words: ham is recognised by many small signals.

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

### Rejoining split words

The app now puts split words back together before the English model reads a message: three
or more single letters with the same separator between them (`F.R.E.E`, `F R E E`). The
model and its threshold are unchanged. The rule was designed after the table above, so it
is measured on the **68 validation spam messages**, not on the test set:

| Disguise, every word | Spam caught before | With the rule |
|---|---|---|
| None | 62 | 62 |
| `F R E E` | 31 | 61 |
| `F.R.E.E` | 23 | 62 |
| `fr33` (not a split) | 57 | 57 |
| `FR.EE` (not covered) | 52 | 52 |
| `F.R E.E` (not covered) | 23 | 28 |

The last two rows were added to show the limits of the rule: undoing a disguise that it was
written for proves little by itself.

The rule alters 9 of 3,418 training and 1 of 733 validation messages, and changes no result.
It alters **none of the 733 test messages**, so the test results above also hold with it.
Numbers: [`rejoin_results.json`](../reports/rejoin_results.json). French and Arabic do not
use the rule.

![Effect of disguising words](../reports/figures/evasion.png)

## French, Arabic and Darija

Each language has its own model and threshold, chosen on its own validation data.
The precision target is the same.

| Test set | Messages (spam) | Method | Precision | Recall | PR-AUC | TP / FP / FN / TN |
|---|---|---|---|---|---|---|
| Arabic | 3,989 (349) | Digit-or-link rule | 0.972 | 0.983 | 0.957 | 343 / 10 / 6 / 3,630 |
| Arabic | | **Linear SVM** | **0.986** | **0.994** | **0.999** | **347 / 5 / 2 / 3,635** |
| French | 945 (74) | Digit-or-link rule | 0.258 | 0.757 | 0.214 | 56 / 161 / 18 / 710 |
| French | | **Logistic regression** | **0.958** | **0.932** | **0.972** | **69 / 3 / 5 / 868** |
| Darija | none | | not measured | not measured | | |

95% intervals: Arabic recall 0.98 to 1.00 and precision 0.97 to 0.99; French recall
0.85 to 0.97 and precision 0.89 to 0.99. **French missed the 0.98 precision target on
the test set.** It was not adjusted afterwards.

### These scores are not real-inbox performance

They measure how well a model separates **two collections of messages**. In both
languages the ham is almost all personal chat, and the spam is almost all written
by companies or by people imitating them:

- **Arabic:** a digit appears in 95% of the raw spam and 0.3% of the ham, and a link
  in 53% and 0%. A rule with no learning at all scores almost as well as the model.
- **French:** the ham is personal texts from 2011, the spam is reported scams.

So the models hardly ever saw a *genuine* message from a bank, a courier or a login
page. I tested this weakness directly ([French](../reports/fr/service_check.json),
[Arabic](../reports/ar/service_check.json)):

| Genuine-style notices | Wrongly marked as spam |
|---|---|
| French, 10 invented examples | **8** |
| Arabic, 10 invented examples | 1 |
| Arabic, the 5 real operator notices found in the training ham | 3 |

These are small checks of behaviour, not accuracy figures. The app shows the
warning next to every French or Arabic result.

### What was done about it

Before training, digits, links, punctuation and anonymisation marks were removed
from what these models see; Arabic also loses Latin letters. Only words are left.
Out-of-fold spam caught on the training data, at precision of at least 0.98:

| Model input | Arabic (of 1,626) | French (of 346) |
|---|---|---|
| Raw text | 1,620 | 335 |
| Words only (used) | 1,599 | 309 |

The raw text scores higher, but partly by using formatting that identifies the
source. The lower figure is the more honest one, and it is still optimistic.

### Choices

- Candidates: the same three models, on character n-grams only. The winner is the one
  with the highest validation recall at precision of at least 0.98, fixed in code
  before any score was seen. For French this was close: logistic regression caught
  69 of 74, the SVM 68 and Naive Bayes 66.
- Near-duplicates: similarity of 0.65 or more, after reading pairs in each language.
- Similar campaigns remain across splits. All 162 Arabic and 21 French test spam with
  a similar training message (0.5 or more) were caught, against 185 of 187 and 48 of
  53 of the others.
- Language detection: Arabic script goes to the Arabic model. A small Naive Bayes
  model separates English from French; on validation data it sent 728 of 733 English,
  919 of 945 French and all 3,988 Arabic messages to the right model.

### Darija

I found **no public labelled set of Darija SMS**, so nothing here was trained or
tested on it. If you select Darija, the app uses the Arabic or the French model
depending on the script, and says that this is untested. Darija is not detected
automatically: in Arabic script it is treated as Arabic, and in Latin letters
(Arabizi) as English or French.

To train a real Darija model, put your own messages in `data/raw/darija/darija.csv`
with the columns `text,label` (`ham` or `spam`), then run `prepare`, `train` and
`evaluate` with `--language darija`. The app then uses that model. Your file and its
reports are ignored by Git, because the error report quotes messages in full. Include genuine bank,
delivery and code messages as ham. Collect them with consent and remove names and numbers:
[collecting messages](collecting_messages.md) explains how.

## The app

### Checking a file of messages

In the app, open **Upload a file**:

- `.txt` with one message per line, or `.csv` separated by commas, semicolons or
  tabs. For a CSV you can choose the message column.
- UTF-8, UTF-16 and the Windows encoding for Arabic and French are recognised.
- Up to 50,000 messages. Each is marked *spam*, *ham*, *unsure* (too
  close to call), *unreadable* (no word the model can read) or *empty*, and the results can be filtered and downloaded as CSV.
- Select a row to see which words influenced its result.
- Files are processed on your computer and are not saved. In the online version they are sent
  to the server, and the app does not save them there either.

### The "unsure" result

A message whose score is very close to the threshold is marked *unsure*, with the side it
leans towards. The range is the 2% of validation messages nearest the threshold. The
models and the test results above do not change: those still count every message as spam
or not spam.

| Model | Validation: unsure | Validation: mistakes marked unsure | Training, out of fold: mistakes marked unsure |
|---|---|---|---|
| English | 15 of 733 | 1 of 7 | 14 of 31 |
| Arabic | 80 of 3,988 | 8 of 12 | 61 of 72 |
| French | 19 of 945 | 4 of 5 | 24 of 40 |

So *unsure* finds many mistakes, not all: a model can also be confidently wrong, especially
the English one here. The numbers come from
[`unsure_results.json`](../reports/unsure_results.json); the range was chosen on the validation
messages, so those columns are not an independent test.

### The chance of spam

For English, the app turns the score into a chance (Platt scaling: a logistic regression with
the score as its only input, fitted on out-of-fold training scores). The model and threshold
are unchanged. On the 733 validation messages:

| Chance shown | Messages | Average chance | Really spam |
|---|---|---|---|
| Below 10% | 658 | 1% | 5 (1%) |
| 10% to 50% | 11 | 18% | 1 (9%) |
| 50% to 90% | 7 | 73% | 5 (71%) |
| 90% or more | 57 | 98% | 57 (100%) |

**These figures hold only for messages like the training data.** On newer ones the chance is
far [too confident](new_data_test.md#results).

The mean squared error (Brier score) is 0.010, against 0.084 when always answering with the
average share of spam. Few messages fall in the middle groups, so those rows are rough.

- A message is spam from a chance of **59%**, not 50%, because the threshold was chosen for
  high precision.
- The app never shows less than 1% or more than 99%: the data cannot support more certainty.
- French and Arabic keep the raw score. They mark many genuine notices as spam, and a
  confident percentage would hide that. A personal copy that learnt from votes also shows
  the raw score, because its chances were never checked.

Numbers: [`calibration_results.json`](../reports/calibration_results.json).

### Voting, and learning from votes

This works only when you run the app yourself; the online version has no votes.

Under each result, vote 👍 *Right* or 👎 *Wrong*. The app saves the message to
`data/own/labelled.csv` and learns from it straight away:

- It refits a **personal copy** of that language's model on the training data plus all
  your votes. The tested model is never changed, so the results in this README describe
  only that model, not your copy.
- One vote counts as much as one training message, and the threshold stays the same. In
  a trial on training messages that each model got wrong, single votes corrected 16 of 16.
- After each vote, the app shows how the copy does on the validation messages compared
  with the tested model. If wrong votes make it worse, you will see it there.
- Untick **Use what the app learnt from my votes** to go back to the tested model.
  Voting again on a message replaces the earlier vote.
- **My votes** lists every vote. You can change or delete them there, and see how many you
  have in each language. The app then learns again from what is left.

Learning needs the prepared training data (`prepare`). Votes stay on your computer and Git
ignores them. The command line always uses the tested models.

`labelled.csv` has the `text,label` columns needed to train a Darija model (see above); copy
only the Darija messages. Vote on ordinary messages that were right as well as on
mistakes: a set made only of mistakes would not represent real messages.

## Limitations

The points below, and the word, error and evasion analyses above, are about the
English model. Those of the other languages are above.

- **Old data.** The corpus dates from 2011 or earlier. Modern scams (links,
  parcel and bank messages, two-factor code theft) are largely absent. On newer messages the
  model caught only about [55% of the spam](new_data_test.md#results) and marked 40% to 83% of
  the messages from banks, shops and other services.
- **Not Algerian.** No model here was tested on **Algerian SMS**. The Arabic data is
  Egyptian, the French data comes from France and public scam reports, and mixed
  Arabic, French and Darija messages were not tested.
- **Source and class are mixed up**, so scores probably overstate real performance.
- **Related campaigns remain across splits.** All 12 test spam messages with a
  similar training message (similarity 0.6 or more) were caught, against 48 of
  the other 55.
- **Small validation and test sets.** One message moves recall by about 1.5 points.
- **The chance of spam is an estimate** for messages like the training data, where 9% are
  spam. French and Arabic only have a raw score.
- **Memorised details.** The model leans on specific old phone numbers.

### What I would do next

Each of these changes the model, so each needs **new test data**: the current test
set has been used.

- Recognise split words with uneven gaps, such as `F.R E.E`.
- Collect and label recent Algerian messages, with consent, including genuine
  service messages, and retrain. This matters most for French, Arabic and Darija.

## Rebuild everything

The repository contains the tested models, so you do not need this to run the app. You need it to
check the results, or to let the app learn from votes. After the installation described in the
[README](../README.md#how-to-run), in this order:

```bash
python -m smsspam.download     # fetch and verify the data
python -m smsspam.prepare      # check, deduplicate, split
python -m smsspam.train        # cross-validate, choose, save the model
python -m smsspam.evaluate     # test set metrics
python -m smsspam.analyse      # words, errors, evasion

# the same three steps for French and Arabic, then language detection
python -m smsspam.prepare --language fr
python -m smsspam.train --language fr
python -m smsspam.evaluate --language fr
python -m smsspam.prepare --language ar
python -m smsspam.train --language ar
python -m smsspam.evaluate --language ar
python -m smsspam.service_check   # genuine notices marked as spam
python -m smsspam.router          # language detection, needed by the app
python -m smsspam.unsure          # how close to the threshold counts as unsure
python -m smsspam.calibrate       # chance of spam, English
python -m smsspam.rejoin_check    # effect of rejoining split words
python -m smsspam.external        # test on newer messages
python -m smsspam.retrain         # retraining experiment; changes no model
```

Rerunning `evaluate` repeats the same frozen evaluation; do not use it to make choices. The
datasets are not stored in the repository. A few example messages from them appear in the
`errors_*.csv` and `service_check.json` reports and in the notebook, under CC BY 4.0.

The saved models are pickle files. Loading one can run code, so only load a file that you built
or that comes from this repository.
