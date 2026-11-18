import importlib.util
import unittest

from report_metrics import evaluate, extract_sections, summarize


def has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


class TestSections(unittest.TestCase):
    def test_findings_then_impression(self):
        report = "FINDINGS: Heart size is ___ normal.\n  Lungs clear. IMPRESSION: No acute process. Note: see prior."
        self.assertEqual(
            extract_sections(report),
            {"findings": "Heart size is normal. Lungs clear.", "impression": "No acute process."},
        )

    def test_impression_first(self):
        report = "IMPRESSION: Stable. FINDINGS: Small effusion."
        self.assertEqual(extract_sections(report), {"findings": "Small effusion.", "impression": "Stable."})

    def test_missing_and_non_string(self):
        self.assertEqual(extract_sections("FINDINGS: x"), {"findings": "x", "impression": ""})
        self.assertEqual(extract_sections(None), {"findings": "", "impression": ""})


@unittest.skipUnless(has("nltk") and has("rouge_score"), "nltk and rouge-score required")
class TestMetrics(unittest.TestCase):
    def test_identical_pair_scores_one(self):
        text = "no acute cardiopulmonary process is seen today"
        scores = evaluate([text], [text], metrics=["bleu", "rouge"])
        for col in ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L"]:
            self.assertAlmostEqual(scores.loc[0, col], 1.0, places=6)

    def test_empty_pairs_dropped_and_summary(self):
        scores = evaluate(["a b c", "", "d e f"], ["a b c", "x", ""], ids=["s1", "s2", "s3"])
        self.assertEqual(scores["id"].tolist(), ["s1"])
        self.assertIn("mean", summarize(scores).columns)

    def test_unknown_metric(self):
        with self.assertRaises(ValueError):
            evaluate(["a"], ["a"], metrics=["meteor"])


@unittest.skipUnless(has("pycocoevalcap"), "pycocoevalcap required")
class TestCider(unittest.TestCase):
    def test_cider_shape(self):
        refs = ["heart size normal", "small left effusion", "no pneumothorax"]
        scores = evaluate(refs, refs, metrics=["cider"])
        self.assertEqual(len(scores), 3)
        self.assertTrue((scores["CIDEr"] > 0).all())


if __name__ == "__main__":
    unittest.main()
