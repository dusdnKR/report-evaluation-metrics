"""Reference-based text-generation metrics for paired reports.

Every scorer takes two equally long sequences of strings (references and
predictions) and returns one row per pair. Heavy dependencies are imported
lazily, so only the metrics you request need to be installed.
"""

from __future__ import annotations

from typing import Optional, Sequence

import pandas as pd

AVAILABLE_METRICS = ("bleu", "rouge", "bertscore", "cider")


def _tokenize(text: str, lowercase: bool) -> list[str]:
    return (text.lower() if lowercase else text).split()


def bleu_scores(references: Sequence[str], predictions: Sequence[str], lowercase: bool = False) -> pd.DataFrame:
    """Sentence-level BLEU-1..4 with NLTK smoothing method 1."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    smoothing = SmoothingFunction().method1
    weights = {
        "BLEU-1": (1.0, 0.0, 0.0, 0.0),
        "BLEU-2": (1 / 2, 1 / 2, 0.0, 0.0),
        "BLEU-3": (1 / 3, 1 / 3, 1 / 3, 0.0),
        "BLEU-4": (1 / 4, 1 / 4, 1 / 4, 1 / 4),
    }
    rows = []
    for ref, pred in zip(references, predictions):
        ref_tokens, pred_tokens = _tokenize(ref, lowercase), _tokenize(pred, lowercase)
        rows.append({
            name: sentence_bleu([ref_tokens], pred_tokens, weights=w, smoothing_function=smoothing)
            for name, w in weights.items()
        })
    return pd.DataFrame(rows, columns=list(weights))


def rouge_scores(references: Sequence[str], predictions: Sequence[str]) -> pd.DataFrame:
    """ROUGE-1, ROUGE-2 and ROUGE-L F1 with Porter stemming."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows = []
    for ref, pred in zip(references, predictions):
        s = scorer.score(ref, pred)
        rows.append({
            "ROUGE-1": s["rouge1"].fmeasure,
            "ROUGE-2": s["rouge2"].fmeasure,
            "ROUGE-L": s["rougeL"].fmeasure,
        })
    return pd.DataFrame(rows, columns=["ROUGE-1", "ROUGE-2", "ROUGE-L"])


def bertscore_scores(
    references: Sequence[str],
    predictions: Sequence[str],
    model_type: Optional[str] = None,
    lang: str = "en",
    rescale_with_baseline: bool = False,
    batch_size: int = 32,
    device: Optional[str] = None,
) -> pd.DataFrame:
    """BERTScore precision / recall / F1, computed in batches."""
    from bert_score import BERTScorer

    scorer = BERTScorer(
        model_type=model_type,
        lang=lang,
        rescale_with_baseline=rescale_with_baseline,
        batch_size=batch_size,
        device=device,
    )
    precision, recall, f1 = scorer.score(list(predictions), list(references))
    return pd.DataFrame({
        "BERTScore-P": precision.tolist(),
        "BERTScore-R": recall.tolist(),
        "BERTScore-F1": f1.tolist(),
    })


def cider_scores(references: Sequence[str], predictions: Sequence[str], lowercase: bool = False) -> pd.DataFrame:
    """Per-pair CIDEr (pycocoevalcap). IDF weights come from the whole set of references."""
    from pycocoevalcap.cider.cider import Cider

    gts = {i: [" ".join(_tokenize(r, lowercase))] for i, r in enumerate(references)}
    res = {i: [" ".join(_tokenize(p, lowercase))] for i, p in enumerate(predictions)}
    _, per_pair = Cider().compute_score(gts, res)
    return pd.DataFrame({"CIDEr": list(per_pair)})


def evaluate(
    references: Sequence[str],
    predictions: Sequence[str],
    ids: Optional[Sequence] = None,
    metrics: Sequence[str] = ("bleu", "rouge"),
    lowercase: bool = False,
    **bertscore_kwargs,
) -> pd.DataFrame:
    """Score every (reference, prediction) pair with the requested metrics.

    Pairs where either side is empty are dropped. Returns one row per kept pair
    with ``id``, ``reference``, ``prediction`` and one column per score.
    """
    unknown = set(metrics) - set(AVAILABLE_METRICS)
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}; choose from {AVAILABLE_METRICS}")
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have the same length")
    ids = list(range(len(references))) if ids is None else list(ids)

    kept = [
        (i, str(r).strip(), str(p).strip())
        for i, r, p in zip(ids, references, predictions)
        if str(r).strip() and str(p).strip()
    ]
    table = pd.DataFrame(kept, columns=["id", "reference", "prediction"])
    if table.empty:
        return table

    refs, preds = table["reference"].tolist(), table["prediction"].tolist()
    parts = [table]
    if "bleu" in metrics:
        parts.append(bleu_scores(refs, preds, lowercase))
    if "rouge" in metrics:
        parts.append(rouge_scores(refs, preds))
    if "bertscore" in metrics:
        parts.append(bertscore_scores(refs, preds, **bertscore_kwargs))
    if "cider" in metrics:
        parts.append(cider_scores(refs, preds, lowercase))
    return pd.concat(parts, axis=1)


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of every score column."""
    score_cols = [c for c in scores.columns if c not in ("id", "reference", "prediction")]
    return scores[score_cols].agg(["mean", "std"]).T
