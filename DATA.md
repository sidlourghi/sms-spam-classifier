# Data source

**SMS Spam Collection** (v.1), UCI Machine Learning Repository, dataset 228.

- Page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- DOI: https://doi.org/10.24432/C5CC84
- Download: `python -m smsspam.download` (no account needed; SHA-256 is checked)

## Licence

The UCI page states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
reuse is allowed with appropriate credit. The bundled `readme` adds that Tiago A.
Almeida and José María Gómez Hidalgo hold the copyright, provides the corpus with
no warranty, and asks users to cite the paper below. Licence checked on 2026-12-22.

The full dataset is not stored in this repository. A few example messages appear in
`reports/errors_*.csv` and the exploration notebook.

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
