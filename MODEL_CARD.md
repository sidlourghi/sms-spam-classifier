# Model card: SMS spam classifier

## Model

- Linear SVM on TF-IDF of character 2-4-grams (within words), C = 1, no class weights.
- Output: a signed score. A message is spam if the score is at least -0.129.
- Built with scikit-learn 1.10.0; runs on CPU.

## Intended use

A learning and portfolio project that shows careful evaluation of a text
classifier. **Not** meant to filter anyone's real messages.

Out of scope: languages other than English, Algerian or other code-switched SMS,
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

## Choice of model

Overrides a pre-set simplicity rule that picked Naive Bayes; see the README.

## Weaknesses

- Misses spam that has no phone number or price, or reads like a personal message.
- Splitting words (`F.R.E.E`) across a whole message cuts spam caught from 60 to 27 of 67.
- Learns writing style along with spam, because ham and spam come from different places.
- Data is old and contains specific numbers that the model has memorised.

## Ethics and privacy

The corpus contains real messages from volunteers and public sources. The app runs
locally and does not store the text you paste. A false positive can hide an
important message, so filtered messages should always remain recoverable.
