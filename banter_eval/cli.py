from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import annotation
from .data import DATA, validate, write_data
from .io import digest, read, rows
from .runner import RUNS, environment, run, run_identity


def parser():
    p = argparse.ArgumentParser(
        description="Controlled evaluation of conversational moderation"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ["env", "build", "inspect", "audit", "cad-lr", "toxicity", "ready"]:
        sub.add_parser(name)
    fetch = sub.add_parser(
        "fetch", help="Download and checksum an approved public release"
    )
    fetch.add_argument("source", choices=["cad", "convabuse", "hatecheck"])
    weights = sub.add_parser(
        "fetch-model", help="Download pinned public weights for later offline inference"
    )
    weights.add_argument("model", choices=["tinyllama", "phi3", "toxicbert"])
    for name in ("run", "evaluate"):
        s = sub.add_parser(name)
        s.add_argument("--config", type=Path, default=Path("configs/dev.json"))
        s.add_argument(
            "--annotations",
            type=Path,
            help="Complete imported human reference release for this split",
        )
        if name == "run":
            s.add_argument("--dry-run", action="store_true")
            s.add_argument(
                "--approved-usd",
                type=float,
                help="Explicit per-run maximum spend, across resumptions and retries",
            )
        else:
            s.add_argument(
                "--run",
                type=Path,
                help="Exact run directory; defaults to the config-matched run",
            )
    for name in ("export", "import", "adjudicate"):
        s = sub.add_parser(name)
        s.add_argument("--split", choices=["train", "dev", "test"], default="dev")
        if name in ("export", "import"):
            s.add_argument("--annotator", required=True)
        if name == "import":
            s.add_argument("file", type=Path)
        if name == "adjudicate":
            s.add_argument(
                "files",
                nargs="+",
                type=Path,
                help="Versioned judgment JSONL paths returned by import",
            )
            s.add_argument("--decisions", type=Path)
    return p


def main():
    args = parser().parse_args()
    if args.cmd == "env":
        output = environment()
    elif args.cmd == "build":
        output = write_data()
    elif args.cmd == "fetch":
        from .sources import fetch

        output = str(fetch(args.source))
    elif args.cmd == "fetch-model":
        from huggingface_hub import snapshot_download
        from .providers import MODELS

        model = MODELS[args.model]
        output = snapshot_download(
            model["id"],
            revision=model["revision"],
            token=False,
            cache_dir="data/raw/hf-cache",
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.model",
                "*.jinja",
                "vocab.txt",
            ],
        )
    elif args.cmd == "audit":
        from .sources import audit

        output = audit()
    elif args.cmd == "cad-lr":
        from .baselines import native_lr

        output = native_lr()
    else:
        if not DATA.exists():
            write_data()
        cases = rows(DATA)
        validate(cases)
        if args.cmd == "inspect":
            output = dict(read(DATA.with_suffix(".json")), verified_hash=digest(cases))
        elif args.cmd == "toxicity":
            from .baselines import toxicity

            output = toxicity(cases)
        elif args.cmd == "export":
            output = str(annotation.export(cases, args.split, args.annotator))
        elif args.cmd == "import":
            output = annotation.ingest(cases, args.split, args.annotator, args.file)
        elif args.cmd == "adjudicate":
            output = annotation.adjudicate(
                cases, args.split, args.files, args.decisions
            )
        elif args.cmd == "ready":
            from .evaluate import evaluate

            output = []
            for name in ("smoke", "dev", "standalone"):
                info = run(cases, read(Path("configs") / (name + ".json")))
                info["analysis"] = evaluate(Path(info["run"]), cases)
                output.append(info)
        elif args.cmd == "run":
            cfg = read(args.config)
            output = run(
                cases,
                cfg,
                cap=args.approved_usd,
                dry=args.dry_run,
                annotations=args.annotations,
            )
        else:
            from .evaluate import evaluate

            if args.run:
                folder = args.run
                snapshot = folder / "dataset.jsonl"
                if snapshot.exists():
                    cases = rows(snapshot)
            else:
                cfg = read(args.config)
                folder = RUNS / (cfg["id"] + "-" + run_identity(cases, cfg)[:12])
                if not (folder / "manifest.json").is_file():
                    raise ValueError(
                        "Run this configuration first or specify an existing --run directory"
                    )
            output = evaluate(folder, cases, args.annotations)
    print(json.dumps(output, ensure_ascii=True, indent=2, default=str))
    if (
        isinstance(output, dict)
        and output.get("status") == "incomplete"
        and args.cmd == "run"
    ):
        raise SystemExit(2)
    if args.cmd == "ready" and any(i["status"] != "complete" for i in output):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
