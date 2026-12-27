# Test on newer messages

**Result: the English model catches about 55% of newer spam, against 90% on its own test set. It
wrongly marks 4% of personal messages, but 40% to 83% of messages from banks, shops and other
services.** See [Results](#results).

The plan was written and committed **before** any of these messages was downloaded or scored. The
section [Changes after reading the data](#changes-after-reading-the-data) was added after the
download, and also before the first score. The Git history shows this order.

## Question

The English model was trained on messages from 2011 or earlier. Does it still work on messages
from the 2020s, and on people other than those in its own data?

## What is tested

Everything is finished before the test, and nothing changes after it:

- the English model `models/final.joblib` and its threshold (-0.129)
- the rule that rejoins split words (`rejoin.py`)
- the chance of spam (`calibrate.py`)

For comparison: the keyword rule, and the rule "spam if it has a digit or a link".

## Data

Both sets state the licence CC BY 4.0.

**1. One person's inbox, 2022 to 2026.** [Spam and marketing SMS](https://github.com/scottleechua/data/tree/ad50c348c53f738645f78ee8baa8be5082a1de91/spam-and-marketing-sms),
Scott Lee Chua, Philippines, 8,895 messages, all received on one phone. The training data does not
have this advantage: its spam and ham come from different places.

The weak point is the ham. The author removed the text of personal messages, codes and notices, so
only government announcements are left. They are one narrow kind of ham, repeat often, and may be few
after the preparation below.

| Its category | Used as |
|---|---|
| `spam` | spam |
| `gov` (public announcements) | ham |
| `ads` (known businesses) | reported separately: not clearly spam or ham |
| `notifs`, `OTP` | not used: the text was removed by the author |

**2. A compilation.** [Dataset for smishing message classification](https://doi.org/10.5281/zenodo.25485809),
Liutkevičius, Janavičiūtė, Morkevicius, 25,852 messages.

| Its source | Used as |
|---|---|
| SMS_Gateway | spam (scams) |
| ExAIS_SMS (Nigeria) | ham |
| Collected by the authors | ham |
| UCI_collection, SMS_Phishing | not used: the first is this project's training data and the second is largely a copy of it |

The page of the ExAIS_SMS set itself states no licence. Its messages are therefore only counted,
never quoted.

## Preparation

1. Repeats are removed as in the rest of the project (similarity of 0.75 or more).
2. Messages similar to any of the 5,574 UCI messages are removed.
3. Messages are grouped as *English*, *Filipino* or *other* by their common short words
   (`external.language_group`). The model is only meant for English. The other groups are
   reported, not hidden. *Other* also holds short English messages without any of these words.
   On scam reports with a known language, the rule accepts 95% of the English ones and at most 2%
   of the Spanish, French, Dutch, German, Italian, Portuguese and Indonesian ones.
4. About 30 random messages of each source and group are read, to check that the sources are what
   they claim to be, and whether masked numbers or placeholders occur in one class only.

Reading the files to write the loading code may show that a detail here must change. Any such
change is committed, with its reason, before the first score.

## What is reported

- For each source and class: the share marked as spam, with its 95% Wilson interval. For spam
  this is the recall; for ham it is the false alarm rate.
- The same for the two rules.
- Spam caught when words are disguised, with and without rejoining, on at most 1,000 messages per
  source (seed 42).
- The chance of spam against what happened, in four groups, for each of the two collections. A
  single source of the compilation holds only spam or only ham, so it cannot show this.

The model is given the English messages directly. The app first detects the language and may send
some of them to the French model; that step is not measured here.

**Not** reported as a headline: precision, because the share of spam in these sets was decided by
their authors and is far from a real inbox. For the same reason the chance of spam is not expected
to match exactly.

## Expectation

The recall will be clearly lower than the 0.896 of the test set: scams now rely on links and
urgent notices rather than prizes and premium numbers. Genuine notices will cause more false
alarms than personal messages.

## Afterwards

The result is published whatever it is. The model, threshold, rule and chances are not changed
because of it. An improvement would need training on modern messages and another new test set.

## Changes after reading the data

The files were read to write the loading code, without giving any message to a model. What was found,
and what changed:

1. **The Nigerian ham has two kinds, now reported separately.** `exais_people` was sent from phone
   numbers. `exais_services` was sent under a name or a short number: bank notices, but also operator
   adverts that its authors labelled as ham. A flagged advert there is hardly a mistake, so the
   false alarm rate of that source is an upper limit.
2. **The Nigerian messages are not from the 2020s.** The years they mention are mostly 2014. They
   test other people and another country, not newer messages.
3. **The compilation authors' own ham is `authors_services`:** Lithuanian shops, operators and public
   services in English, apparently translated. It also contains adverts, and almost every message has
   a link.
4. **Few distinct messages are left.** One campaign was often sent hundreds of times: 12,927 scams
   come down to 543, of which 406 are English.
5. **Only 11 distinct English announcements are left in the inbox**, and several of them warn about
   scams. No false alarm rate can be concluded from 11 messages.
6. **Some scams are altered by their source.** Web addresses that look like e-mail addresses were
   replaced by "[email protected]", and some words are masked, such as "p***word". They are left as
   they are.
7. Two rows of the inbox have an extra field and ten or so private notices were not redacted. They are
   not used.

| Source | Label | Messages | Distinct and new | English |
|---|---|---|---|---|
| `inbox_spam` | spam | 829 | 495 | 282 |
| `gateway` | spam | 12,927 | 543 | 406 |
| `inbox_gov` | ham | 148 | 48 | 11 |
| `exais_people` | ham | 1,833 | 1,426 | 981 |
| `exais_services` | ham, with adverts | 1,056 | 454 | 371 |
| `authors_services` | ham, with adverts | 367 | 136 | 132 |
| `inbox_ads` | adverts, neither | 1,018 | 642 | 547 |

## Results

Scored once, on 26 December 2026. English messages, with the finished model:

| Messages | Marked as spam | Share | 95% interval |
|---|---|---|---|
| **Spam** in one inbox, 2022 to 2026 | 155 of 282 | **55%** | 49% to 61% |
| **Scams** from SMS gateways, 2022 to 2023 | 229 of 406 | **56%** | 52% to 61% |
| **Ham:** people, Nigeria, about 2014 | 40 of 981 | **4%** | 3% to 6% |
| **Ham:** banks, operators and services, Nigeria, about 2014 \* | 149 of 371 | **40%** | 35% to 45% |
| **Ham:** shops, operators and services, Lithuania \* | 109 of 132 | **83%** | 75% to 88% |
| Ham: government announcements in the inbox | 4 of 11 | 36% | 15% to 65% |
| Adverts of known companies in the inbox | 332 of 547 | 61% | 57% to 65% |

\* These include adverts that their authors labelled as ham, so the rates are upper limits for genuine
notices. The Lithuanian messages are also apparently translated, and nearly all contain a link.

All labels were used as supplied. Some of the gateway "scams" read like ordinary shop adverts, so that
figure is approximate too.

On its own test set the model caught 60 of 67 spam messages (90%) and marked 0 of 666 ham messages.
Both parts of the expectation were right: fewer scams caught, and more false alarms on notices than on
personal messages. The size of the drop is the important result.

**Compared with the two rules** (share marked as spam):

| Messages | Model | Keyword rule | Digit or link |
|---|---|---|---|
| Spam in the inbox | 55% | 41% | 95% |
| Scams from gateways | 56% | 12% | 100% |
| Ham: people, Nigeria | 4% | 3% | 45% |
| Ham: services, Nigeria | 40% | 11% | 84% |
| Ham: services, Lithuania | 83% | 25% | 100% |

The model still tells spam from **personal** messages: about 55% against 4%. It does not reliably tell spam
from **service** messages, of which it marks 40% and 83%. No method is good here. The
keyword rule raises fewer false alarms but misses most gateway scams, and the digit-or-link rule marks
nearly everything that is not personal.

**Split words.** Rejoining also works on messages it was not designed on. With `F.R.E.E` in every word,
spam caught goes from 1 back to 147 of 282 in the inbox, and from 3 to 207 of 406 for the scams. It adds
no false alarm. Uneven gaps still defeat it (3 of 282 and 2 of 406).

**The chance of spam is far too confident here.** In the compilation, 266 messages were given a chance
of 90% or more, and only 89 of them (33%) were spam. Its error (Brier score) is 0.187, worse than always
answering with the average (0.169). In the inbox nearly every message is spam, so that comparison
means little.

**Other languages.** Of 172 spam messages in Filipino, 20 (12%) were caught. The model should not be used
on them. All results are in [`external_results.json`](../reports/external_results.json).

### A second look

This part was **not planned**. It was added after the first score, to understand it, and changes nothing.

*What the app would answer, with English selected.* The app says "unsure" when the score is near the
threshold. On its own
validation messages that is 2% of them. Here it is far more often:

| Messages | Spam | Unsure | Ham |
|---|---|---|---|
| Spam in the inbox (282) | 61 | 182 | 39 |
| Scams from gateways (406) | 68 | 309 | 29 |
| Ham: people, Nigeria (981) | 14 | 100 | 867 |
| Ham: services, Nigeria (371) | 65 | 185 | 121 |

So most newer spam is not called safe: the app wrongly says "ham" for 14% and 7% of it. A sudden rise
in "unsure" answers is also a sign that the messages no longer look like the training data.

*What it recognises.* It does better with prize words such as *free*, *bonus* or *claim*, which were common
in the adverts of 2011. In the inbox it caught 124 of 183 spam messages with such a word (68%) and 31 of 99
without (31%). Few gateway scams contain one: it caught 17 of those 20, and 212 of the 386 others (55%).

*What it confuses.* It marked 28 of 35 Nigerian account notices ("debited", "balance") as spam. Words with
digits, such as amounts and account numbers, made up half of the push towards spam in them. With those words
removed, 6 of the 35 were marked. In the training data, such numbers were mostly a sign of spam.

## What follows from it

- The test set score (recall 0.896) describes messages like the training data. It should not be read as
  performance on today's messages.
- The app now says this under every English result.
- The model was not changed. Doing better needs training on recent spam **and** recent genuine notices, and
  then new messages for the test: these have been used.
- Retraining on these messages was tried afterwards. [It did not work](retraining.md).
