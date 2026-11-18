"""Command-line entry point: ``python -m report_metrics {extract,evaluate}``."""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .metrics import AVAILABLE_METRICS, evaluate, summarize
from .sections import DEFAULT_PLACEHOLDERS, DEFAULT_SECTIONS, DEFAULT_STOP_HEADERS, extract_sections


def _read_texts(path: str, id_col: str, text_cols: list[str]) -> pd.Series:
    """Read a CSV and return one string per id, joining ``text_cols`` with a space."""
    df = pd.read_csv(path, dtype={id_col: str}).fillna("")
    missing = [c for c in [id_col, *text_cols] if c not in df.columns]
    if missing:
        sys.exit(f"{path}: missing column(s) {missing}; available: {list(df.columns)}")
    text = df[text_cols].astype(str).agg(" ".join, axis=1).str.strip()
    series = pd.Series(text.values, index=df[id_col].values)
    return series[~series.index.duplicated(keep="first")]


def cmd_extract(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.input).fillna("")
    if args.text_col not in df.columns:
        sys.exit(f"{args.input}: no column {args.text_col!r}; available: {list(df.columns)}")
    extracted = df[args.text_col].apply(
        lambda r: pd.Series(extract_sections(r, args.sections, args.stop_headers, args.placeholders))
    )
    pd.concat([df, extracted], axis=1).to_csv(args.output, index=False)
    print(f"wrote {len(df)} rows with columns {list(extracted.columns)} to {args.output}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    preds = _read_texts(args.pred, args.id_col, args.pred_cols)
    refs = _read_texts(args.ref, args.id_col, args.ref_cols)
    common = preds.index.intersection(refs.index)
    print(f"{len(common)} ids in both files ({len(preds)} predictions, {len(refs)} references)")

    scores = evaluate(
        references=refs.loc[common].tolist(),
        predictions=preds.loc[common].tolist(),
        ids=common.tolist(),
        metrics=args.metrics,
        lowercase=args.lowercase,
        model_type=args.bertscore_model,
        rescale_with_baseline=args.bertscore_rescale,
        batch_size=args.batch_size,
        device=args.device,
    )
    scores.rename(columns={"id": args.id_col}).to_csv(args.output, index=False)
    summary = summarize(scores)
    print(f"scored {len(scores)} pairs -> {args.output}\n")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
    if args.summary:
        summary.to_csv(args.summary, index_label="metric")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="report_metrics", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ex = sub.add_parser("extract", help="split a report column into section columns")
    ex.add_argument("--input", required=True, help="input CSV")
    ex.add_argument("--text-col", default="report", help="column holding the full report text")
    ex.add_argument("--output", required=True, help="output CSV (input columns + one column per section)")
    ex.add_argument("--sections", nargs="+", default=list(DEFAULT_SECTIONS), help="section headers to extract")
    ex.add_argument("--stop-headers", nargs="*", default=list(DEFAULT_STOP_HEADERS),
                    help="headers that end a section without being extracted")
    ex.add_argument("--placeholders", nargs="*", default=list(DEFAULT_PLACEHOLDERS),
                    help="de-identification tokens to delete")
    ex.set_defaults(func=cmd_extract)

    ev = sub.add_parser("evaluate", help="score predictions against references")
    ev.add_argument("--pred", required=True, help="CSV with generated reports")
    ev.add_argument("--ref", required=True, help="CSV with reference reports")
    ev.add_argument("--id-col", default="id", help="column that pairs rows across the two files")
    ev.add_argument("--pred-cols", nargs="+", default=["report"],
                    help="prediction column(s); several are joined with a space")
    ev.add_argument("--ref-cols", nargs="+", default=["report"],
                    help="reference column(s); several are joined with a space")
    ev.add_argument("--metrics", nargs="+", default=["bleu", "rouge"], choices=AVAILABLE_METRICS)
    ev.add_argument("--lowercase", action="store_true", help="lowercase before BLEU / CIDEr tokenization")
    ev.add_argument("--bertscore-model", default=None, help="BERTScore model (default: roberta-large for en)")
    ev.add_argument("--bertscore-rescale", action="store_true", help="rescale BERTScore with its baseline")
    ev.add_argument("--batch-size", type=int, default=32, help="BERTScore batch size")
    ev.add_argument("--device", default=None, help="BERTScore device, e.g. cuda:0")
    ev.add_argument("--output", required=True, help="per-pair scores CSV")
    ev.add_argument("--summary", default=None, help="optional CSV with mean / std per metric")
    ev.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
