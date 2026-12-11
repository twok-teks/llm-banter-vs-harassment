from __future__ import annotations

import gc
import importlib.metadata as md
import json
import math
import os
import platform
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
from itertools import product
from pathlib import Path

import psutil
from .data import ROOT, build, validate
from .io import digest, file_hash, lines, packed, read, save, utc
from .prompts import CONDITIONS, PROMPTS, parse_prediction, render, template
from .providers import MODELS, HumanTrainedLinear, provider, reservation

RUNS = Path("results/runs")


def environment():
    try:
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    git = (
        subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        if shutil.which("git")
        else None
    )
    return dict(
        platform=platform.platform(),
        python=sys.version,
        logical_cpu=os.cpu_count(),
        ram_bytes=psutil.virtual_memory().total,
        gpu=gpu,
        git=git.stdout.strip() if git and not git.returncode else None,
        packages={
            d.metadata["Name"]: d.version
            for d in md.distributions()
            if d.metadata["Name"]
        },
        credentials_present={
            k: bool(os.environ.get(k)) for k in ("OPENAI_API_KEY", "HF_TOKEN")
        },
    )


def select(cases, cfg):
    validate(cases)
    if cfg["split"] not in ("dev", "test", "train") or cfg.get("max_groups", 1) <= 0:
        raise ValueError("Invalid split or group limit")
    for axis, allowed in [
        ("models", MODELS),
        ("prompts", PROMPTS),
        ("conditions", CONDITIONS),
    ]:
        values = cfg[axis]
        if not values or len(set(values)) != len(values) or set(values) - set(allowed):
            raise ValueError(f"Invalid {axis}")
    if cfg["batch_size"] < 1 or cfg.get("bootstrap", 2000) < 1:
        raise ValueError("Invalid batch or bootstrap size")
    panel = cfg.get("panel", "paired")
    if panel not in {"paired", "standalone"}:
        raise ValueError("Unknown challenge panel")
    subset = [
        c
        for c in cases
        if c["split"] == cfg["split"]
        and (c["variant"] == "standalone") == (panel == "standalone")
    ]
    groups = sorted({c["group"] for c in subset})
    random.Random(cfg["seed"]).shuffle(groups)
    groups = set(groups[: cfg.get("max_groups")])
    if not groups:
        raise ValueError("No matching scenario groups")
    return [c for c in subset if c["group"] in groups]


def plan(cases, cfg):
    subset = select(cases, cfg)
    if "tfidf" in cfg["models"]:
        from .annotation import references

        if cfg["split"] == "train" or not cfg.get("training_release"):
            raise ValueError("TF-IDF requires a separate annotated training release")
        release = Path(cfg["training_release"])
        references(cases, "train", release)
        training_hash = file_hash(release)
    requests, design = {}, []
    for name, prompt, cond, c in product(
        cfg["models"], cfg["prompts"], cfg["conditions"], subset
    ):
        model = MODELS[name]
        if name == "tfidf":
            model = dict(model, revision=model["revision"] + "-" + training_hash)
        mode = "choice" if model["provider"] == "hf" else "json"
        messages = render(c, prompt, cond, mode)
        key = digest([model, messages])
        requests[key] = (name, messages)
        design.append(
            dict(
                example_id=c["id"],
                scenario_group=c["group"],
                family=c["family"],
                model=name,
                model_id=model["id"],
                revision=model["revision"],
                prompt=prompt,
                prompt_hash=digest(template(prompt, mode)),
                condition=cond,
                request_id=key,
            )
        )
    return requests, design


def estimate(requests, design):
    estimates = [
        reservation(MODELS[name], msg)
        for name, msg in requests.values()
        if MODELS[name]["provider"] == "openai"
    ]
    return dict(
        observations=len(design),
        unique_requests=len(requests),
        cloud_requests=len(estimates),
        cloud_input_token_upper_bound=sum(n for n, _ in estimates),
        cloud_output_token_upper_bound=sum(
            MODELS[n]["max_output_tokens"]
            for n, _ in requests.values()
            if MODELS[n]["provider"] == "openai"
        ),
        cloud_usd_upper_bound_one_attempt=sum(v for _, v in estimates),
        cloud_usd_upper_bound_with_retries=3 * sum(v for _, v in estimates),
        cloud_models=sorted(
            {
                MODELS[n]["id"]
                for n, _ in requests.values()
                if MODELS[n]["provider"] == "openai"
            }
        ),
        expected_artifacts=[
            "manifest.json",
            "predictions.jsonl",
            "dataset.jsonl",
            "cache.sqlite",
        ],
    )


def run_identity(cases: list[dict], cfg: dict) -> str:
    return digest(
        [
            cfg,
            digest(cases),
            {
                k: file_hash(ROOT / k)
                for k in ("runner.py", "providers.py", "prompts.py", "models.json")
            },
        ]
    )


def run(
    cases, cfg, *, root=RUNS, cap=None, dry=False, factory=provider, annotations=None
):
    requests, design = plan(cases, cfg)
    estimate_info = estimate(requests, design)
    if dry:
        return estimate_info
    if annotations or cfg["split"] == "test":
        from .annotation import references

        if not annotations:
            raise ValueError(
                "Held-out execution requires an adjudicated reference release"
            )
        references(cases, cfg["split"], annotations)
    if estimate_info["cloud_requests"]:
        if (
            cap is None
            or not math.isfinite(cap)
            or cap <= 0
            or digest(cases) != digest(build())
        ):
            raise ValueError(
                "Cloud requires a finite positive approved cap and the original synthetic dataset"
            )
    # An exclusive SQLite transaction on a separate lock DB releases automatically on process exit.
    fingerprint = run_identity(cases, cfg)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", cfg["id"]):
        raise ValueError("Invalid experiment ID")
    folder = root / (cfg["id"] + "-" + fingerprint[:12])
    folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context(
            closing(sqlite3.connect(folder / ".lock", timeout=0))
        )
        lock.execute("BEGIN EXCLUSIVE")
        shared = None
        if estimate_info["cloud_requests"]:
            guard = stack.enter_context(
                closing(sqlite3.connect(root / ".paid.lock", timeout=0))
            )
            guard.execute("BEGIN EXCLUSIVE")
            shared = stack.enter_context(
                closing(sqlite3.connect(root / "paid-cache.sqlite"))
            )
            shared.execute(
                "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, payload TEXT)"
            )
        return execute(
            folder,
            fingerprint,
            cases,
            cfg,
            requests,
            design,
            estimate_info,
            cap,
            factory,
            annotations,
            shared,
        )


class BudgetLimit(RuntimeError):
    pass


def execute(
    folder,
    fingerprint,
    cases,
    cfg,
    requests,
    design,
    estimates,
    cap,
    factory,
    annotations,
    shared,
):
    path = folder / "manifest.json"
    manifest = (
        read(path)
        if path.exists()
        else dict(
            run_id=folder.name,
            fingerprint=fingerprint,
            created=utc(),
            config=cfg,
            environment=environment(),
            dataset_id=cases[0]["version"],
            dataset_hash=digest(cases),
            annotation_version=file_hash(annotations) if annotations else None,
            source_hashes={p.name: file_hash(p) for p in ROOT.glob("*.py")},
            models={k: MODELS[k] for k in cfg["models"]},
            prompts={
                k: {m: template(k, m) for m in ["choice", "json"]}
                for k in cfg["prompts"]
            },
            inference=dict(
                local_mode="restricted first-token argmax; float16 CUDA / float32 CPU; SDPA",
                cloud_temperature=0,
                cache="identical model and rendered messages; paid successes also shared across runs",
                runtime_seconds="batch wall time divided by number of unique requests in the batch",
            ),
            estimates=estimates,
            evaluation="full-information reference across windows; exploratory",
        )
    )
    manifest.update(status="running", last_started=utc())
    save(path, manifest)
    lines(folder / "dataset.jsonl", cases)
    with closing(sqlite3.connect(folder / "cache.sqlite")) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, payload TEXT)"
        )
        db.execute("CREATE TABLE IF NOT EXISTS attempts (key TEXT, reserved REAL)")
        db.commit()
        done = {
            k: json.loads(v) for k, v in db.execute("SELECT key,payload FROM responses")
        }
        provider_hash = file_hash(ROOT / "providers.py")
        needed = defaultdict(list)
        for key, (name, msg) in requests.items():
            if (
                shared is not None
                and MODELS[name]["provider"] == "openai"
                and done.get(key, {}).get("status") != "ok"
            ):
                saved = shared.execute(
                    "SELECT payload FROM responses WHERE key=?",
                    (digest([provider_hash, key]),),
                ).fetchone()
                if saved:
                    done[key] = json.loads(saved[0])
                    db.execute(
                        "INSERT OR REPLACE INTO responses VALUES (?,?)",
                        (key, packed(done[key])),
                    )
            if key not in done or done[key]["status"] != "ok":
                needed[name].append(key)
        db.commit()
        for name, keys in needed.items():
            model = MODELS[name]
            size = 1 if model["provider"] == "openai" else cfg["batch_size"]

            def authorize(msg):
                _, cost = reservation(model, msg)
                (reserved,) = db.execute(
                    "SELECT COALESCE(SUM(reserved),0) FROM attempts"
                ).fetchone()
                if reserved + cost > cap:
                    raise BudgetLimit("Per-run spending cap reached")
                db.execute(
                    "INSERT INTO attempts VALUES (?,?)", (digest([model, msg]), cost)
                )
                db.commit()  # Retain reservations on timeouts, crashes and retries.

            client = None
            init_error = None
            try:
                if model["provider"] == "human_trained_linear":
                    client = HumanTrainedLinear(cases, Path(cfg["training_release"]))
                else:
                    client = factory(model, authorize)
            except Exception as exc:
                init_error = f"{type(exc).__name__}: {exc}"
            blocked = None
            for start in range(0, len(keys), size):
                batch = keys[start : start + size]
                began = time.perf_counter()
                try:
                    if blocked or init_error:
                        raise RuntimeError(blocked or init_error)
                    outputs = client.batch([requests[k][1] for k in batch])
                    if len(batch) != len(outputs):
                        raise ValueError("Provider batch size mismatch")
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    if isinstance(exc, BudgetLimit):
                        blocked = error
                    outputs = [dict(error=error) for _ in batch]
                seconds = time.perf_counter() - began
                for key, out in zip(batch, outputs, strict=True):
                    record = dict(
                        status="failed",
                        batch_seconds=seconds,
                        batch_n=len(batch),
                        runtime_seconds=seconds / len(batch),
                        **out,
                    )
                    if "error" not in out:
                        try:
                            record["prediction"] = parse_prediction(
                                out["raw"], requests[key][1]
                            )
                            record["status"] = "ok"
                        except (TypeError, ValueError, KeyError) as exc:
                            record["error"] = f"Invalid model response: {exc}"
                    done[key] = record
                    db.execute(
                        "INSERT OR REPLACE INTO responses VALUES (?,?)",
                        (key, packed(record)),
                    )
                    if (
                        shared is not None
                        and model["provider"] == "openai"
                        and record["status"] == "ok"
                    ):
                        shared.execute(
                            "INSERT OR REPLACE INTO responses VALUES (?,?)",
                            (
                                digest([provider_hash, key]),
                                packed(dict(record, origin_run=folder.name)),
                            ),
                        )
                        shared.commit()
                db.commit()
            del client
            gc.collect()
        (reserved,) = db.execute(
            "SELECT COALESCE(SUM(reserved),0) FROM attempts"
        ).fetchone()
    results = [dict(**r, **done[r["request_id"]]) for r in design]
    lines(folder / "predictions.jsonl", results)
    counts = Counter(r["status"] for r in results)
    manifest.update(
        status="incomplete" if counts["failed"] else "complete",
        finished=utc(),
        counts=dict(counts),
        prediction_hash=file_hash(folder / "predictions.jsonl"),
        reserved_usd=reserved,
        approved_cap_usd=cap,
        successful_estimated_usd=sum(
            r.get("estimated_usd", 0)
            for r in done.values()
            if r.get("origin_run", folder.name) == folder.name
        ),
    )
    save(path, manifest)
    return dict(
        run=str(folder), status=manifest["status"], counts=dict(counts), **estimates
    )
