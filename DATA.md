# Data sources

English comes first; [Arabic](#arabic) and [French](#french) follow.

## English

**SMS Spam Collection** (v.1), UCI Machine Learning Repository, dataset 228.

- Page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- DOI: https://doi.org/10.24432/C5CC84
- Download: `python -m smsspam.download` (no account needed; SHA-256 is checked)

## Licence

The UCI page states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
reuse is allowed with appropriate credit. The bundled `readme` adds that Tiago A.
Almeida and José María Gómez Hidalgo hold the copyright, provides the corpus with
no warranty, and asks users to cite the paper below. Licence checked on 2026-12-22.

The full datasets are not stored in this repository. A few example messages appear in
the `errors_*.csv` and `service_check.json` reports and in the exploration notebook.

## Citation

> Almeida, T.A., Gómez Hidalgo, J.M., Yamakami, A. (2011). Contributions to the
> study of SMS spam filtering: new collection and results. *Proceedings of the 2011
> ACM Symposium on Document Engineering (DocEng '11)*.
> https://doi.org/10.1145/2034691.2034742

## Duplicate removal

Three passes run before the split; the first occurrence is kept.

1. Identical text.
2. Identical after ignoring case, punctuation, spacing and digit values.
3. Cosine similarity of character 3–5-gram counts of at least **0.75**.

The threshold was chosen by reading sampled pairs from the whole dataset, by class,
before any model was built. Spam pairs were still copies of one campaign template
down to about 0.70. Ham pairs were mostly small edits of one message down to about
0.75; below that, short messages with different meanings appeared ("I'll meet you
in the library" / "in the lobby"). The cost: a few distinct ham messages are
removed, and some reworded spam campaigns remain in more than one split. The second
effect is measured in `reports/data_report.json`
(`train_neighbours_of_held_out`).

## Where the messages come from

Figures are those given in the bundled `readme`.

| Source | Class | Messages |
|---|---|---|
| Grumbletext (UK forum of spam complaints) | spam | 425 |
| SMS Spam Corpus v.0.1 Big | spam | 322 |
| NUS SMS Corpus (mostly Singaporean students) | ham | 3,375 |
| Caroline Tagg's PhD thesis | ham | 450 |
| SMS Spam Corpus v.0.1 Big | ham | 1,002 |

Class and origin are linked: most ham is Singaporean, and the spam is largely
UK-oriented. A model can learn the difference in writing style as well as the
difference between spam and ham.

## Arabic

**Arabic SMS Spam Dataset for Machine Learning, Deep Learning, and Cybersecurity
Research**, version 1.0.0, Zenodo. Page: https://zenodo.org/records/24934692.
Licence: CC BY 4.0.

> Saad, M.A., Aborizka, M.A., Kamel, M., Dahroug, A. (2026). *Arabic SMS Spam Dataset for
> Machine Learning, Deep Learning, and Cybersecurity Research*. Zenodo.
> https://doi.org/10.5281/zenodo.24934692

28,429 messages (25,105 ham, 3,324 spam), described as collected in Egypt from 2020 to
2023. One message without Arabic words and 1,841 near-duplicates were removed, leaving
26,587 (24,264 ham, 2,323 spam).

**What I measured differs from the description.** The dataset's README says that it covers
service, bank and login messages. In the file, the ham is almost entirely personal:

| Raw messages containing | Ham | Spam |
|---|---|---|
| a digit | 0.3% | 95.2% |
| a link | 0.0% | 53.0% |
| a Latin letter | 0.0% | 71.7% |

## French

No single French set with both classes was found, so two were combined.

**Ham: 88milSMS**, on ORTOLANG. Page: https://hdl.handle.net/11403/comere/cmr-88milsms.
Licence: CC BY 4.0. 88,522 messages given by volunteers around Montpellier in 2011.

> Panckhurst R., Détrie C., Lopez C., Moïse C., Roche M., Verine B. (2016). 88milSMS. A
> corpus of authentic text messages in French. In Chanier T. (ed) *Banque de corpus
> CoMeRe*. Ortolang: Nancy.

**Spam: Fishing for Smishing (IMC 2025)**. Page:
https://github.com/reportsmishing/Smishing-Dataset-IMC25. Licence: CC BY 4.0. Scam texts
reported by the public; only the French rows are used.

> Agarwal, S., Papasavva, A., Suarez-Tangil, G., Vasek, M. (2025). Fishing for Smishing:
> Understanding SMS Phishing Infrastructure and Strategies by Mining Public User Reports.
> *Proceedings of the 2025 ACM Internet Measurement Conference*.
> https://doi.org/10.1145/3730567.3764431

- At most 20 ham messages per donor were drawn at random (seed 42): a few donors wrote
  thousands.
- Replies and warnings from reporting services were dropped, by keyword.
- Of the 7,372 messages left (6,220 ham, 1,152 spam), 43 had no words after cleaning and
  1,031 were duplicates, leaving 6,298 (5,804 ham, 494 spam).
- A few remaining rows are not clearly scams, such as election polls.

The classes differ in year, author and purpose as well as in being spam.

## Duplicates in Arabic and French

The same three passes, on the cleaned text that the model sees, with a threshold of
**0.65**. In sampled spam pairs from 0.65 to 0.75, most were one template reworded;
below 0.65 many were different messages.

## Newer English messages

The models in the app never learnt from these. They were used for
[the test on newer messages](docs/new_data_test.md), which describes them, and then for
[a retraining experiment](docs/retraining.md) whose models were not adopted.

**Spam and marketing SMS**, by Scott Lee Chua. Page:
https://github.com/scottleechua/data/tree/main/spam-and-marketing-sms (version of 20 August 2026).
Licence: CC BY 4.0. 8,895 messages received by one person in the Philippines since 2022. The author
removed the text of private messages.

**Dataset for smishing message classification**, Zenodo. Page: https://zenodo.org/records/25485809.
Licence: CC BY 4.0. 25,852 messages compiled from several sets.

> Liutkevičius, A., Janavičiūtė, A., Morkevicius, N. (2026). *Dataset for smishing message
> classification*. Zenodo. https://doi.org/10.5281/zenodo.25485809

Three of its sources were used: scams from SMS gateways (Nahapetyan et al., *On SMS Phishing Tactics and
Infrastructure*, IEEE Symposium on Security and Privacy, 2024), the ExAIS_SMS set from Nigeria (Onashoga
et al., 2015, https://doi.org/10.1080/19393555.2015.1078017), and messages of the authors themselves. The
[page of ExAIS_SMS](https://github.com/AbayomiAlli/SMS-Spam-Dataset) states no licence, so its messages
are only counted here and never quoted.

## Datasets not used

- Machine translations of the English set: they are not real French or Arabic messages.
- Generated Darija messages: synthetic, and legitimate messages only.
- Algerian YouTube and forum comments: not SMS, and with no spam labels.
