# Retraining on newer messages

The plan below was written and committed **before** any model was trained on these messages.

## Question

The English model learnt from messages of 2011 or earlier. It caught only about 55% of newer spam and
marked 40% to 83% of service messages as spam ([test on newer messages](new_data_test.md)). Does
adding newer messages to its training data fix this?

## The risk

Almost every new source holds a single class: the gateway messages are all scams, the Nigerian and
Lithuanian ones are all ham. With an ordinary random split, a model could learn to recognise the
*source* and still get a very good score. So **a source is never used to judge a model that was trained
on it**.

## Data

The messages of the last test, in English only. Three things are added to its preparation:

1. Repeats are now removed across the two collections, not only inside each.
2. Messages with marks left by their source are dropped: "[email protected]", `***` and `XXXX`. In training
   they would give away the source.
3. Each source is split 85/15 into training and validation (seed 42). Adverts of known companies are not
   used for training, because they are neither clearly spam nor ham.

No label is changed. The old `train.csv`, `val.csv` and `test.csv` stay as they are.

There are four **origins**: the inbox (Philippines), the gateway scams, the Nigerian messages, and the
messages collected by the authors of the compilation (Lithuania).

## Models compared

| Name | Training data | Recipe |
|---|---|---|
| `current` | old | linear SVM, character n-grams of 2 to 4, C = 1 |
| `newer` | old + newer | the same |
| `newer_digits` | old + newer | the same, with every digit read as `0` |

The second variant is tried because numbers caused half of the push towards spam in genuine bank
notices. Nothing else is tuned.

## How they are judged

For each origin in turn, the model is trained on the old training data and the three *other* origins.
Its threshold is chosen as before (highest recall with precision of at least 0.98) on the old validation
data and the validation part of those three origins. Then it scores the origin left out. `current`
scores the same messages.

## Rule for adopting a new model, fixed now

All of these must hold:

1. On both spam origins, more spam is caught than with `current`.
2. On both kinds of service messages (Nigeria and Lithuania), no more are wrongly marked than with
   `current`, and fewer over the two together.
3. At most 5% of the personal messages are wrongly marked.
4. On the **old** validation messages, the final model has a precision of at least 0.98 and catches at
   least 60 of the 68 spam messages (`current`: 62).

If both variants pass, `newer` is chosen, because it is simpler, unless `newer_digits` is better by more
than 0.02 in *mean recall on the two spam origins minus mean false alarm rate on the two kinds of service
messages*.

If none passes, `current` stays in the app and this page says so.

The final model is then trained in the same way on the old data and all four origins.

## What these results can and cannot show

They were used to choose, so they are **development results**, not a final test. After the choice, with
the model finished:

- It is scored once on the old test set. That set was already used once, for `current`, so this second use is
  stated wherever the result appears.
- A final test needs messages that no model has seen.
