# SMS spam classifier

Classifies English, French and Arabic SMS messages as **spam** or **ham** (a real
message) with TF-IDF and classical machine learning. No language models, embeddings or
paid services.

| One message, with the reasons and a vote | A whole file, in three languages |
|---|---|
| ![The app marks a message as spam and lists the words that mattered](docs/app_message.png) | ![The app reviews a file of eight messages, with one marked unsure](docs/app_file.png) |

The messages in these screenshots are invented.

## Problem

Blocking a real message is worse than letting a spam message through. The target is
therefore **the highest spam recall with precision of at least 0.98**, chosen on
validation data. Accuracy is not used: 91% of messages are ham, so predicting
"ham" every time already scores 91% and catches nothing.

## Results

English test set: 733 messages, 67 of them spam, scored after the model and threshold
were fixed.

| Model | Precision | Recall | PR-AUC | Spam caught | False alarms |
|---|---|---|---|---|---|
| Always "ham" | undefined | 0.000 | 0.091 | 0 of 67 | 0 of 666 |
| Keyword rule | 0.872 | 0.612 | 0.590 | 41 of 67 | 6 of 666 |
| **Linear SVM, character n-grams** | **1.000** | **0.896** | **0.995** | **60 of 67** | **0 of 666** |

The test set is small: the 95% intervals are 0.80 to 0.95 for recall and 0.94 to 1.00
for precision.

### On newer messages

The data above dates from 2011 or earlier, so the finished model was tested again, without any
change, on messages from other collections. The plan was committed before they were downloaded.

| Messages | Marked as spam | 95% interval |
|---|---|---|
| Spam received by one person, 2022 to 2026 | 155 of 282 = **55%** | 49% to 61% |
| Scams sent through SMS gateways, 2022 to 2023 | 229 of 406 = **56%** | 52% to 61% |
| Personal messages, Nigeria, about 2014 | 40 of 981 = **4%** | 3% to 6% |
| Bank, operator and service messages, Nigeria, about 2014 \* | 149 of 371 = **40%** | 35% to 45% |
| Shop, operator and service messages, Lithuania \* | 109 of 132 = **83%** | 75% to 88% |

\* Not spam according to their authors, but some are adverts, so these are upper limits for false alarms.

**The model does not carry over well to newer spam.** It learnt the prizes and premium numbers of
2011, and misses almost half of the later casino, parcel and account scams. It still recognises
personal messages, but it cannot tell spam from messages sent by banks and shops: the numbers in a
bank notice look like spam to it.
[Plan, results and what went wrong](docs/new_data_test.md).

### Does retraining on newer messages fix it?

**No, and a random split would have hidden it.** I prepared 2,110 newer messages for training and
validation, and measured the result in two ways:

![Share of messages marked as spam by the current model, and by the retrained one when a source was and was not in its training data](reports/figures/seen_and_unseen.png)

- With a random split (green), the retrained model looks excellent: 86% and 87% of newer spam caught.
- On sources left out of its training (blue), it catches 42% and 22%, **less than before**.

Much of what the model learnt was specific to its sources. The likely reason: almost every newer source
holds only spam or only genuine messages, so recognising the source is enough. The rule for adopting it was
fixed in advance, it failed, and the app keeps the first model. The current model's figures differ slightly
from the table above, because messages with marks left by their source were dropped.
[Plan and full results](docs/retraining.md).

### French and Arabic

They were added later, each with its own data, model and threshold:

| Test set | Precision | Recall | Note |
|---|---|---|---|
| Arabic, 3,989 messages | 0.986 | 0.994 | A digit-or-link rule scores almost as well |
| French, 945 messages | 0.958 | 0.932 | Missed the 0.98 precision target |
| Darija | not measured | not measured | No public labelled data was found |

## How it works

1. **Clean** the text and remove duplicates **before** splitting 70/15/15, so that copies of
   one advert cannot be in both training and test data.
2. **Compare** Naive Bayes, logistic regression and linear SVM, on words and on character
   n-grams, with 5-fold cross-validation on the training set.
3. **Choose** the model and threshold on the validation set, then use the test set once.
4. **Explain** each result: the model is linear, so its score is a sum of word contributions.

The SVM beat logistic regression by only 2 validation messages. The
[details](docs/details.md#model-choice-validation-set) explain this close choice.

## Main limits

- **Old data.** The English model catches only about 55% of newer spam and flags many genuine
  service messages, as shown above.
- **Source and class are mixed up.** Ham and spam come from different places, so part of
  what the models learn is style. The French score has the same problem, and the Arabic test data has
  almost no genuine bank or delivery notices, so both scores are probably too high.
- **Genuine notices.** The French model marked 8 of 10 invented bank, delivery and code
  notices as spam.
- **Disguised words.** `F.R.E.E` in every word cut spam caught from 60 to 27 of 67. The app now
  rejoins such words; on validation spam this brings it back from 23 to 62 of 68. Other
  disguises still work.
- **Not Algerian.** Nothing here was tested on Algerian messages.

## How to run

Python 3.12. The tested models are included.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows (PowerShell)
source .venv/bin/activate           # Linux

pip install -r requirements.txt
streamlit run src/smsspam/app.py
```

If PowerShell blocks the activation script, skip it and write `.venv\Scripts\python -m` in front
of the last two commands.

```bash
python -m smsspam.predict "You have won a prize, call now"
python -m smsspam.check_file my_messages.csv     # test the models on your own labelled file
pytest
```

[Rebuild everything](docs/details.md#rebuild-everything) lists the commands that download the
data and reproduce every number.

## Read more

- [Details](docs/details.md): method, all results, errors, evasion, the app, limitations
- [Model card](MODEL_CARD.md) and [data sources](DATA.md)
- [Test on newer messages](docs/new_data_test.md) and [retraining on them](docs/retraining.md)
- [Collecting messages](docs/collecting_messages.md): how to build an Algerian test set

```
src/smsspam/   code: data, features, pipelines, training, evaluation, app
online/        the online version of the app, without votes
tests/         pytest tests (they need no downloaded data)
notebooks/     exploration only
models/        the tested models
reports/       results and figures
docs/          details, guides and screenshots
```

## Licence

The code is under the [MIT licence](LICENSE). It does not cover the datasets or the messages
quoted from them in `reports/` and the notebook: those are CC BY 4.0, by the authors
credited in [DATA.md](DATA.md).
