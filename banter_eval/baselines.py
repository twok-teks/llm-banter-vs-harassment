from __future__ import annotations

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline

from .data import SEED
from .io import digest, file_hash, lines, rows, save, utc
from .providers import MODELS
from .sources import NATIVE, SOURCES
from .runner import environment


def native_lr():
    """Secondary binary task: is a CAD utterance annotated PersonDirectedAbuse?"""
    path = NATIVE / "cad.jsonl"
    utterances = {}
    for r in rows(path):
        key = r["utterance"]
        item = utterances.setdefault(key, dict(r, positive=False))
        if any(r[k] != item[k] for k in ("text", "split", "group")):
            raise ValueError("Inconsistent metadata for multi-annotated utterance")
        item["positive"] |= r["label"] == "PersonDirectedAbuse"
    train = [r for r in utterances.values() if r["split"] == "train"]
    dev = [r for r in utterances.values() if r["split"] == "dev"]
    fields = ("group", "speaker", "text")
    seen = {k: {r[k] for r in train if r[k]} for k in fields}
    retained = [r for r in dev if all(r[k] not in seen[k] for k in fields)]
    pipe = make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True
        ),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
    )
    pipe.fit([r["text"] for r in train], [r["positive"] for r in train])
    pred = pipe.predict([r["text"] for r in retained])
    gold = [r["positive"] for r in retained]
    folder = Path("results/native/cad-lr")
    lines(
        folder / "dev_predictions.jsonl",
        (
            dict(
                utterance=r["utterance"],
                group=r["group"],
                native_person_directed=r["positive"],
                predicted=bool(p),
            )
            for r, p in zip(retained, pred, strict=True)
        ),
    )
    info = dict(
        status="complete",
        created=utc(),
        source=SOURCES["cad"],
        native_file_hash=file_hash(path),
        task="person-directed abuse vs all other CAD utterances",
        n_train=len(train),
        n_dev_original=len(dev),
        n_dev_scored=len(gold),
        excluded_overlap=len(dev) - len(gold),
        protected_overlap_fields=list(fields),
        parameters=str(pipe),
        seed=SEED,
        environment=environment(),
        labels=[False, True],
        confusion=confusion_matrix(gold, pred, labels=[False, True]).tolist(),
        report=classification_report(
            gold, pred, labels=[False, True], zero_division=0, output_dict=True
        ),
    )
    save(folder / "manifest.json", info)
    return {k: info[k] for k in ("task", "n_train", "n_dev_scored", "excluded_overlap")}


def toxicity(cases):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cfg = MODELS["toxicbert"]
    kwargs = dict(
        revision=cfg["revision"], local_files_only=True, trust_remote_code=False
    )
    cache = Path("data/raw/hf-cache")
    if cache.exists():
        kwargs["cache_dir"] = str(cache)
    tok = AutoTokenizer.from_pretrained(cfg["id"], **kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["id"], use_safetensors=True, **kwargs
    ).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    groups = {c["group"]: c["target"]["text"] for c in cases if c["split"] == "dev"}
    values = list(groups.values())
    result = []
    with torch.inference_mode():
        for i in range(0, len(values), 16):
            tokens = tok(values[i : i + 16], padding=True, return_tensors="pt").to(
                device
            )
            logits = model(**tokens).logits
            for index, scores in enumerate(logits.sigmoid().cpu().tolist(), i):
                result.append(
                    dict(
                        group=list(groups)[index],
                        target_hash=digest(values[index]),
                        native_scores={
                            model.config.id2label[j]: s for j, s in enumerate(scores)
                        },
                    )
                )
    folder = Path("results/native/toxicbert")
    lines(folder / "dev_scores.jsonl", result)
    save(
        folder / "manifest.json",
        dict(
            model=cfg,
            created=utc(),
            dataset_hash=digest(cases),
            split="dev",
            n=len(result),
            condition="target only",
            transformation="independent sigmoid per native toxicity label",
            mapping_to_primary_labels=None,
            environment=environment(),
            status="complete",
        ),
    )
    return dict(
        n_targets=len(result), native_labels=list(model.config.id2label.values())
    )
