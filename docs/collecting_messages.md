# Collecting messages for an Algerian test set

No public set of labelled Algerian or Darija SMS was found, so nobody can say how well this app
works on them. About **100 spam and 300 normal messages** would give a first honest answer.

## What this number of messages can show

If the app caught 90 of 100 spam messages, the 95% interval would be 83% to 95%. If it wrongly
marked 9 of 300 normal messages, the interval would be 2% to 6%. That is enough to say "it works"
or "it does not", but not to compare two similar models.

Use the messages **as a test only**. Do not vote on them in the app before testing: it would learn
from them, and a test on messages already seen proves nothing. Training a real Darija model needs
many more: with 400 messages, only about 15 spam would be left for its test set.

## 1. Ask first

Use your own messages, and those of people who agree. The *sender* of a personal message has not
agreed to anything, so prefer automatic messages, and remove everything that identifies someone.
If this is for a university project, ask your supervisor which rules apply.

A text you can send, in French or Arabic:

> Bonjour, je prépare un projet universitaire sur la détection des SMS indésirables. Peux-tu me
> transmettre quelques SMS reçus (publicités, arnaques, banque, livraison, opérateur) ? Je
> supprimerai les noms, les numéros et les codes. Les messages serviront seulement à tester le
> programme et ne seront pas publiés. Tu peux refuser, ou me demander plus tard de les supprimer.

> مرحبا، أحضّر مشروعا جامعيا حول كشف الرسائل القصيرة المزعجة. هل يمكنك أن ترسل لي بعض الرسائل
> التي وصلتك (إعلانات، احتيال، بنك، توصيل، متعامل الهاتف)؟ سأحذف الأسماء والأرقام والرموز.
> ستُستعمل الرسائل لاختبار البرنامج فقط ولن تُنشر. يمكنك الرفض، أو أن تطلب مني حذفها لاحقا.

## 2. What to collect

| Kind | Label | About |
|---|---|---|
| Adverts that nobody asked for, scams, fake prizes, fake parcels | `spam` | 100 |
| Real bank, delivery, code, appointment and operator notices | `ham` | 150 |
| Personal messages | `ham` | 150 |

- The **real notices matter most**. The training data has almost none, and the French model marked
  8 of 10 invented ones as spam.
- Take all messages of a period, not only the interesting ones. A set of difficult messages does
  not represent a real inbox.
- Take them from several people, operators and months.
- Take spam **and** genuine messages **from the same phones**. If all spam comes from one place and all
  genuine messages from another, a model can score well just by recognising the place. This probably
  happened here: [spam caught in one inbox fell from 86% to 42%](retraining.md) when that inbox was not in
  the training data.
- If you may train a model on them later, note which phone each message came from in a third column,
  `phone` (1, 2, 3...). Then a whole phone can be left out for the test.
- Keep each message once, even if it was received many times.
- Keep the spelling, the mix of languages and the script exactly as they are.

Decide the label by one rule and write it down. The rule used here: **spam is a message that the
person did not ask for and that sells, or tries to deceive**. An operator's advert is spam; an
operator's balance notice is not.

## 3. Remove personal details

Replace them with something of the same form, so that the message still looks real:

| Detail | Replace with |
|---|---|
| Names | another common name |
| Phone, account and card numbers | other digits, same length |
| Codes | other digits, same length |
| Personal links and addresses | an invented one of the same kind |

Leave the numbers and links of spam senders as they are: they do not belong to a victim.

## 4. Save the file

A CSV file, saved as UTF-8, with the columns `text` and `label`:

```csv
text,label
"Votre colis est arrivé, passez le retirer avant 17h.",ham
"مبروك! ربحت هاتف، اتصل الآن",spam
```

Save it in `data/own/`, for example `data/own/algerian.csv`. Git ignores everything in `data/`, so
the messages are never published. The two messages above are invented.

## 5. Test

```bash
python -m smsspam.check_file data/own/algerian.csv                      # language detected
python -m smsspam.check_file data/own/algerian.csv --language darija    # everything as Darija
```

This prints the share of spam caught and the share of normal messages wrongly marked, each with
its 95% interval. It teaches the models nothing. Write down the first result, whatever it is. If
you later change a model because of it, you need new messages to test the change.
