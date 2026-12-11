import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from banter_eval.data import build, U
from banter_eval.io import file_hash, read, rows
from banter_eval.providers import (
    MODELS,
    Cloud,
    Simple,
    TransientError,
    reservation,
    retry,
)
from banter_eval.runner import plan, run
from banter_eval.evaluate import evaluate


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cases = build()
        self.cfg = dict(
            id="fixture",
            split="dev",
            seed=12,
            max_groups=2,
            models=["mock"],
            prompts=["P2"],
            conditions=["none", "short", "full"],
            bootstrap=30,
            batch_size=1,
        )

    def test_retry_exhaustion_and_recovery(self):
        delays = []
        calls = []

        def fails():
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError
            if len(calls) == 2:
                raise TransientError
            return 17

        self.assertEqual(17, retry(fails, pause=delays.append))
        self.assertEqual([1, 2], delays)
        with self.assertRaises(TimeoutError):
            retry(
                lambda: (_ for _ in ()).throw(TimeoutError()),
                attempts=2,
                pause=lambda _: None,
            )

    def test_manifest_mock_duplicate_and_resume(self):
        info = run(self.cases, self.cfg, root=self.root)
        path = Path(info["run"])
        self.assertLess(info["unique_requests"], info["observations"])
        records = rows(path / "predictions.jsonl")
        self.assertEqual({U}, {r["prediction"]["label"] for r in records})
        manifest = read(path / "manifest.json")
        self.assertEqual(
            file_hash(path / "predictions.jsonl"), manifest["prediction_hash"]
        )
        self.assertEqual("complete", manifest["status"])
        self.assertTrue(
            all(
                r["prompt_hash"] and r["request_id"] and r["response_id"]
                for r in records
            )
        )

        def fail_factory(*args):
            raise AssertionError("cache miss")

        resumed = run(self.cases, self.cfg, root=self.root, factory=fail_factory)
        self.assertEqual(info, resumed)
        self.assertEqual(records, rows(path / "predictions.jsonl"))

    def test_interrupted_checkpoint(self):
        client = Simple(MODELS["mock"])
        calls = []

        def stop(batch):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return client.batch(batch)

        with self.assertRaises(KeyboardInterrupt):
            run(
                self.cases,
                self.cfg,
                root=self.root,
                factory=lambda *_: type("P", (), {"batch": staticmethod(stop)})(),
            )
        done = []

        def count(batch):
            done.extend(batch)
            return client.batch(batch)

        result = run(
            self.cases,
            self.cfg,
            root=self.root,
            factory=lambda *_: type("P", (), {"batch": staticmethod(count)})(),
        )
        self.assertEqual(result["unique_requests"] - 1, len(done))

    def test_malformed_response_and_result_export(self):
        class Invalid:
            def batch(self, msg):
                return [dict(raw="broken", response_id="fixture") for _ in msg]

        info = run(self.cases, self.cfg, root=self.root, factory=lambda *_: Invalid())
        self.assertEqual("incomplete", info["status"])
        self.assertFalse(
            any(
                "prediction" in r for r in rows(Path(info["run"]) / "predictions.jsonl")
            )
        )
        result = run(self.cases, self.cfg, root=self.root)
        folder = Path(result["run"])
        analysis = Path(evaluate(folder, self.cases))
        self.assertEqual(0, read(analysis / "analysis.json")["n_failed"])
        self.assertEqual(
            "provisional", read(analysis / "analysis.json")["reference_set"]
        )
        for f in [
            "metrics.csv",
            "errors.jsonl",
            "behavior.csv",
            "figures/confusion.pdf",
            "context_deltas.csv",
        ]:
            self.assertTrue((analysis / f).exists())
        with (folder / "predictions.jsonl").open("a") as stream:
            stream.write(" ")
        with self.assertRaises(ValueError):
            evaluate(folder, self.cases)

    def test_paid_dry_run_and_budget(self):
        cfg = dict(self.cfg, models=["api"])
        info = run(self.cases, cfg, root=self.root, dry=True)
        self.assertGreater(info["cloud_usd_upper_bound_one_attempt"], 0)
        self.assertFalse(list(self.root.iterdir()))
        for cap in [None, 0, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                run(self.cases, cfg, root=self.root, cap=cap)

        class PaidFixture:
            def __init__(self, auth):
                self.auth = auth

            def batch(self, msg):
                self.auth(msg[0])
                return Simple(MODELS["mock"]).batch(msg)

        requests, _ = plan(self.cases, cfg)
        first = next(iter(requests.values()))[1]
        cap = reservation(MODELS["api"], first)[1] * 1.01
        r = run(
            self.cases,
            cfg,
            root=self.root,
            cap=cap,
            factory=lambda m, a: PaidFixture(a),
        )
        self.assertEqual("incomplete", r["status"])
        manifest = read(Path(r["run"]) / "manifest.json")
        self.assertGreater(manifest["reserved_usd"], 0)
        self.assertLessEqual(manifest["reserved_usd"], cap)
        again = run(
            self.cases,
            cfg,
            root=self.root,
            cap=cap,
            factory=lambda m, a: PaidFixture(a),
        )
        self.assertEqual(r, again)
        changed = copy.deepcopy(self.cases)
        changed[0]["venue"] = "changed"
        with self.assertRaises(ValueError):
            run(changed, cfg, root=self.root, cap=1)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-only"})
    @patch("banter_eval.providers.urlopen", side_effect=TimeoutError)
    @patch(
        "banter_eval.providers.retry",
        side_effect=lambda call: retry(call, pause=lambda _: None),
    )
    def test_transport_timeout_charges_each_attempt(self, _, transport):
        cfg = MODELS["api"]
        authorized = []
        client = Cloud(cfg, authorized.append)
        with self.assertRaises(TimeoutError):
            client.batch([[{"role": "user", "content": "{}"}]])
        self.assertEqual(3, len(authorized))
        self.assertEqual(cfg["timeout_s"], transport.call_args.kwargs["timeout"])
