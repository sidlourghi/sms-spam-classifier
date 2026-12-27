# Retraining on newer messages

**Result: not adopted.** With an ordinary random split, the retrained model looks excellent: it catches
86% and 87% of newer spam. On sources that it did not see in training, it catches 42% and 22%, less than
the current model. Much of what it learnt was specific to those sources. See [Results](#results).

The plan was written and committed **before** any model was trained on these messages. The Git history
shows this order.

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

## Results

After preparation there are 2,110 messages: 657 spam and 1,453 ham. Share marked as spam, each time by
a model that never saw that origin:

| Origin left out | `current` | `newer` | `newer_digits` |
|---|---|---|---|
| **Spam:** inbox (282) | **55%** | 42% | 49% |
| **Spam:** gateways (375) | **57%** | 22% | 19% |
| **Ham:** people, Nigeria (955) | **4%** | 5% | 8% |
| **Ham:** services, Nigeria (355) | 39% | **38%** | 41% |
| **Ham:** services, Lithuania (132) | 83% | 94% | **77%** |

The counts for `current` differ slightly from the [last test](new_data_test.md#results), because messages
with marks left by their source were dropped. The 11 government announcements of the inbox are too few to conclude anything (4, 4 and 2 marked).

| Rule | `newer` | `newer_digits` |
|---|---|---|
| 1. More spam caught on both spam origins | no | no |
| 2. Fewer service messages wrongly marked | no | no |
| 3. At most 5% of personal messages wrongly marked | no (5.2%) | no (7.6%) |
| 4. At least 60 of 68 old validation spam caught | no (50) | no (44) |

Both variants fail every rule, so **the app keeps the current model**. The retrained models were not
scored on the old test set, because there was nothing left to confirm.

### What an ordinary split would have said

This part was **not planned**. It was added after the result, to explain it, and changes nothing. The same
messages were divided into four *random* parts instead of four origins, with the same recipe and the same
way of choosing the threshold.

![Share of messages marked as spam by the current model, and by the retrained one when a source was and was not in its training data](../reports/figures/seen_and_unseen.png)

| Messages | Source seen in training | Source not seen |
|---|---|---|
| Spam: inbox | 86% | 42% |
| Spam: gateways | 87% | 22% |
| Ham: people, Nigeria | 0.5% | 5% |
| Ham: services, Nigeria | 2% | 38% |
| Ham: services, Lithuania | 2% | 94% |

The first column is what a random split would report. It holds only for more messages from the same
sources. The two columns differ in one more way: leaving out an origin also leaves less to learn from. For
example, without the gateways 282 of the 657 newer spam messages remain, while a random part removes only a
quarter of each source. So the gap has two causes, a source never seen and less spam or ham, and this
experiment does not separate them.

### Is it only the threshold?

Partly. The new threshold is stricter, so less spam is caught. The AUC does not depend on a threshold: it
is the chance that a random spam message scores higher than a random genuine one (0.5 is guessing). Here
both the spam and the ham come from origins that `newer` did not see:

| Spam | Ham | `current` | `newer` |
|---|---|---|---|
| inbox | people, Nigeria | 0.94 | 0.96 |
| inbox | services, Nigeria | 0.62 | 0.75 |
| inbox | services, Lithuania | 0.27 | 0.14 |
| gateways | people, Nigeria | 0.95 | 0.94 |
| gateways | services, Nigeria | 0.64 | 0.65 |
| gateways | services, Lithuania | 0.26 | 0.47 |

Two pairs improve clearly, one gets clearly worse and three hardly change. Separating spam from service
messages stays poor, and another threshold would not fix that.

### Likely reasons

These are explanations that fit the data. They were not tested one by one.

- **Each new source holds one class.** Whatever is typical of the source looks typical of the class.
- **Links.** Every Lithuanian genuine message has one, and so do 75% of the gateway scams. Without the
  Lithuanian messages in training, a link means spam.
- **The sources define spam differently.** Adverts of operators are labelled ham in the Nigerian set, and
  spam in the old data.

## What follows from it

- More data is not enough. The model needs **spam and genuine messages from the same phones**, and several
  such phones, so that one can always be left out for the test.
- The [guide for collecting messages](collecting_messages.md) now asks for this.
- The French ham and spam come from different sources too, so the French score is a "source seen" score. It
  is probably too high.

All figures are in [`retraining_results.json`](../reports/retraining_results.json). Rebuild them with
`python -m smsspam.retrain`.
