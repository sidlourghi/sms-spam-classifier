# Model card: SMS spam classifier

The first part describes the English model. The French and Arabic models are at the end.

## Model

- Linear SVM on TF-IDF of character 2-4-grams (within words), C = 1, no class weights.
- Output: a signed score. A message is spam if the score is at least -0.129. The app shows it as a
  chance of spam (59% at the threshold); on validation its mean squared error is 0.010.
- Before the model reads a message, split words such as `F.R.E.E` are rejoined. This changes none
  of the test messages.
- Built with scikit-learn 1.10.0; runs on CPU.

## Intended use

A learning and portfolio project that shows careful evaluation of a text
classifier. **Not** meant to filter anyone's real messages.

Out of scope: Algerian or other code-switched SMS (Darija is an untested option),
email, chat apps, and any decision that blocks a message without a way to recover it.

## Data

UCI SMS Spam Collection (CC BY 4.0), deduplicated to 4,884 messages, split
70/15/15 with seed 42. See [DATA.md](DATA.md).

## Performance on the test set (67 spam, 666 ham)

| Precision | Recall | F1 | PR-AUC | False positive rate |
|---|---|---|---|---|
| 1.000 (95% CI 0.94-1.00) | 0.896 (95% CI 0.80-0.95) | 0.945 | 0.995 | 0.000 |

Validation figures (precision 0.984, recall 0.912, PR-AUC 0.955) were used to make
choices and are therefore optimistic. The gap in PR-AUC between validation and
test shows how much these small sets vary.

## Performance on newer messages

The finished model, on messages from other collections ([plan and results](docs/new_data_test.md)):

| English messages | Marked as spam |
|---|---|
| Spam in one inbox, 2022 to 2026 | 55% of 282 (95% CI 49-61%) |
| Scams from SMS gateways, 2022 to 2023 | 56% of 406 (95% CI 52-61%) |
| Personal messages, Nigeria, about 2014 | 4% of 981 (95% CI 3-6%) |
| Bank, operator and service messages, Nigeria, about 2014 \* | 40% of 371 (95% CI 35-45%) |
| Shop, operator and service messages, Lithuania \* | 83% of 132 (95% CI 75-88%) |

\* Labelled as ham, but some are adverts: upper limits for false alarms.

The chance of spam is too high on such messages: in one collection, only 33% of the messages given 90%
or more were spam.

Retraining on these messages was tried and [not adopted](docs/retraining.md): on sources left out of its
training, the retrained model caught less spam (42% and 22%) than this one (55% and 57% of the same
messages, which are slightly fewer than in the table).

## Choice of model

Overrides a pre-set simplicity rule that picked Naive Bayes; see the
[details](docs/details.md#model-choice-validation-set).

## Weaknesses

- **Does not carry over to recent messages:** see above.
- Misses spam that has no phone number or price, or reads like a personal message.
- Often marks genuine bank notices as spam, largely because of the numbers in them.
- Splitting words (`F.R.E.E`) across a whole message cut spam caught from 60 to 27 of 67 on the
  test set. Rejoining them brings it from 23 back to 62 of 68 on validation spam. Uneven splits
  (`F.R E.E`) still work against the model: 28 of 68.
- Learns writing style along with spam, because ham and spam come from different places.
- Data is old and contains specific numbers that the model has memorised.

## Ethics and privacy

The corpus contains real messages from volunteers and public sources. The app
runs locally and stores only the messages you vote on, on your computer. The online version has
no votes and saves no message. A false positive can hide an important message, so filtered
messages should always remain recoverable.

## French and Arabic models

| | French | Arabic |
|---|---|---|
| Model | Logistic regression, alpha = 0.1 | Linear SVM, C = 3 |
| Input | Unaccented words, character 2-4-grams | Normalised Arabic words, character 3-5-grams |
| Spam if the score is at least | 0.309 (probability scale, not calibrated) | -0.287 (margin) |
| Training messages (spam) | 4,408 (346) | 18,610 (1,626) |
| Test precision | 0.958 (95% CI 0.89-0.99) | 0.986 (95% CI 0.97-0.99) |
| Test recall | 0.932 (95% CI 0.85-0.97) | 0.994 (95% CI 0.98-1.00) |

- **Main weakness:** the training ham has almost no genuine bank, delivery or code
  messages. The French model marked 8 of 10 invented genuine notices as spam, and the
  Arabic model 1 of 10, plus 3 of the 5 real ones in its training data. The test
  scores do not show this, because the test data has the same gap.
- French precision on the test set is below the 0.98 target.
- French spam here means reported scams, hardly any ordinary advertising.
- The Arabic data is Egyptian. Neither model was tested on Algerian messages.
- **Darija:** no model and no measurement. The app falls back to the Arabic or French
  model and says so.
