<div align="center">

# Report Evaluation Metrics

**Section extraction and BLEU / ROUGE / BERTScore / CIDEr scoring for generated text reports**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)&nbsp;
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

---

## Overview

Scoring generated reports against references usually means the same chores every time: pull the FINDINGS and IMPRESSION sections out of free text, strip de-identification placeholders, line up predictions and references by ID, and run a handful of metric libraries that each want their input in a different shape.

**report-evaluation-metrics** wraps those steps in one small package with a two-command CLI: `extract` splits a report column into section columns, and `evaluate` scores every prediction–reference pair and prints the mean and standard deviation of each metric.

## Features

<table width="100%">
<thead>
<tr>
<th align="center">Metric</th>
<th width="10000">Columns</th>
<th>Backend</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><strong>BLEU</strong></td>
<td><code>BLEU-1</code> … <code>BLEU-4</code> (sentence-level, smoothing method 1)</td>
<td><a href="https://www.nltk.org/">NLTK</a></td>
</tr>
<tr>
<td align="center"><strong>ROUGE</strong></td>
<td><code>ROUGE-1</code>, <code>ROUGE-2</code>, <code>ROUGE-L</code> (F1, Porter stemming)</td>
<td><a href="https://github.com/google-research/google-research/tree/master/rouge">rouge-score</a></td>
</tr>
<tr>
<td align="center"><strong>BERTScore</strong></td>
<td><code>BERTScore-P</code>, <code>BERTScore-R</code>, <code>BERTScore-F1</code> (batched)</td>
<td><a href="https://github.com/Tiiiger/bert_score">bert-score</a></td>
</tr>
<tr>
<td align="center"><strong>CIDEr</strong></td>
<td><code>CIDEr</code> (IDF over the evaluated reference set)</td>
<td><a href="https://github.com/salaniz/pycocoevalcap">pycocoevalcap</a></td>
</tr>
</tbody>
</table>

- Section extraction handles either section order, stop headers such as `Note:`, and placeholder tokens such as `___`.
- Several CSV columns can be joined into one text per side (e.g. `findings impression`).
- Pairs with an empty side are skipped; heavy backends are imported only when their metric is requested.

## Repository layout

```
report-evaluation-metrics/
├── report_metrics/
│   ├── sections.py      # section extraction and text cleaning
│   ├── metrics.py       # BLEU, ROUGE, BERTScore, CIDEr and the evaluate() driver
│   ├── cli.py           # `extract` and `evaluate` commands
│   └── __main__.py      # enables `python -m report_metrics`
├── tests/               # unit tests for extraction and metrics
└── requirements.txt     # core dependencies
```

## Getting started

### Installation

```bash
pip install -r requirements.txt          # pandas, nltk, rouge-score
pip install bert-score pycocoevalcap     # only for BERTScore / CIDEr
python -m unittest discover -s tests
```

BERTScore downloads its model (`roberta-large` for English) on first use; pass `--device cuda:0` to run it on a GPU.

### Extracting sections

```bash
python -m report_metrics extract \
    --input reports.csv --text-col report \
    --output reports_sections.csv
```

The output keeps every input column and adds `findings` and `impression`. Use `--sections`, `--stop-headers` and `--placeholders` for other report formats.

### Scoring

```bash
python -m report_metrics evaluate \
    --pred generated_sections.csv --ref reference_sections.csv \
    --id-col study_id \
    --pred-cols findings impression --ref-cols findings impression \
    --metrics bleu rouge bertscore cider \
    --output scores.csv --summary summary.csv
```

`scores.csv` holds one row per matched ID with the reference, the prediction and every score; `summary.csv` holds the mean and standard deviation per metric, which are also printed.

### Python API

```python
from report_metrics import extract_sections, evaluate, summarize

extract_sections("FINDINGS: Lungs clear. IMPRESSION: No acute process.")
# {'findings': 'Lungs clear.', 'impression': 'No acute process.'}

scores = evaluate(references, predictions, ids=study_ids, metrics=["bleu", "rouge"])
print(summarize(scores))
```

## Acknowledgment

Metric implementations come from [NLTK](https://www.nltk.org/), [rouge-score](https://github.com/google-research/google-research/tree/master/rouge), [bert-score](https://github.com/Tiiiger/bert_score) and [pycocoevalcap](https://github.com/salaniz/pycocoevalcap); this package only prepares their inputs and collects their outputs.

## License

Released under the [MIT License](LICENSE). The metric backends are installed separately under their own licenses.
