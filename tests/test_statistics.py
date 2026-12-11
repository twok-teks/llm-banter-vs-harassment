import unittest
import numpy as np
from sklearn.metrics import f1_score
from banter_eval.data import LABELS
from banter_eval.statistics import bootstrap, mcnemar, scores


class StatisticsTests(unittest.TestCase):
    def test_manual_confusion_and_metrics(self):
        m = np.array([[3, 1, 0], [1, 2, 1], [0, 1, 1]])
        s = scores(m)
        self.assertEqual(0.6, s[0])
        self.assertAlmostEqual(0.25, s[2])
        self.assertAlmostEqual(0.25, s[3])
        self.assertAlmostEqual(0.5, s[5])
        self.assertAlmostEqual(0.8, s[7])
        self.assertAlmostEqual(5 / 8, s[8])
        y, p = [], []
        for (i, j), n in np.ndenumerate(m):
            y.extend([i] * n)
            p.extend([j] * n)
        self.assertAlmostEqual(f1_score(y, p, average="macro"), s[1])

    def test_cluster_interval_and_paired_null(self):
        def record(i, f, c):
            return dict(
                example_id=i,
                family=f,
                reference=LABELS[0],
                prediction={"label": LABELS[c]},
            )

        data = [
            record(i, "one" if i < 10 else "two", 0 if i < 10 else 1) for i in range(20)
        ]
        ci = bootstrap(data, 1000, 42)
        self.assertEqual(
            (0.5, 0.0, 1.0), tuple(ci["accuracy"][k] for k in ("value", "lo95", "hi95"))
        )
        self.assertEqual(ci, bootstrap(data, 1000, 42))
        null = bootstrap(data, 1000, 42, data)["accuracy"]
        self.assertEqual(
            (0.0, 0.0, 0.0), tuple(null[k] for k in ("value", "lo95", "hi95"))
        )
        with self.assertRaises(ValueError):
            bootstrap(data, 30, 1, list(reversed(data)))
        self.assertIsNone(bootstrap(data[:2], 10, 1)["accuracy"]["lo95"])
        self.assertIsNone(ci["harassment_as_banter_rate"]["value"])

    def test_exact_mcnemar_and_dependence_guard(self):
        a = [False] * 6
        b = [True] * 6
        self.assertAlmostEqual(
            2 / 64, mcnemar(a, b, list(range(6)))["exact_two_sided_p"]
        )
        self.assertIsNone(mcnemar(a, b, ["shared"] * 6)["exact_two_sided_p"])
        self.assertEqual(1.0, mcnemar(b, b, list(range(6)))["exact_two_sided_p"])
