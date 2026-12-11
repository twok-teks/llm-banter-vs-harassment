from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .data import H, U, LABELS, ROOT
from .io import packed, read
from .prompts import prediction

MODELS = read(ROOT / "models.json")
LEXICON = re.compile(
    r"\b(terrible|criminal|menace|disaster|idiot|stupid|useless|horrible)\b", re.I
)


def response(value, *, inputs=None, outputs=None, response_id=None, **meta):
    return dict(
        raw=packed(value),
        response_id=response_id or str(uuid.uuid4()),
        input_tokens=inputs,
        output_tokens=outputs,
        **meta,
    )


class Simple:
    def __init__(self, config):
        self.kind = config["provider"]

    def batch(self, messages):
        result = []
        for pair in messages:
            target = json.loads(pair[-1]["content"])["target"]
            match = self.kind == "lexical" and LEXICON.search(target["text"])
            value = (
                prediction(H, [target["id"]], ["lexicon_hit"])
                if match
                else prediction(U)
            )
            result.append(response(value))
        return result


class HumanTrainedLinear:
    """Fit on adjudicated train families only. Share one fitted model across prompt/window cells."""

    @staticmethod
    def text(payload: dict) -> str:
        history = [
            f"{turn['speaker']}: {turn['text']}" for turn in payload.get("history", [])
        ]
        return "\n".join([*history, "Target: " + payload["target"]["text"]])

    def __init__(self, cases: list[dict], release: Path):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from .annotation import references

        refs = references(cases, "train", release)
        train = [
            c for c in cases if c["split"] == "train" and c["variant"] != "standalone"
        ]
        labels = [refs[c["id"]][0] for c in train]
        if set(labels) != set(LABELS):
            raise ValueError(
                "Training release must contain all three annotated classes"
            )
        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=388
            ),
        )
        self.model.fit([self.text(c) for c in train], labels)

    def batch(self, messages):
        texts = [self.text(json.loads(pair[-1]["content"])) for pair in messages]
        return [response(prediction(label)) for label in self.model.predict(texts)]


class LocalChoice:
    """One forward pass. Score the single first-answer tokens A, B and C with no sampling."""

    def __init__(self, config):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs = dict(
            revision=config["revision"], local_files_only=True, trust_remote_code=False
        )
        local_cache = Path("data/raw/hf-cache")
        if (
            local_cache
            / ("models--" + config["id"].replace("/", "--"))
            / "snapshots"
            / config["revision"]
        ).is_dir():
            kwargs["cache_dir"] = str(local_cache)
        self.tokenizer = AutoTokenizer.from_pretrained(config["id"], **kwargs)
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                config["id"],
                **kwargs,
                use_safetensors=True,
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
        )
        codes = [self.tokenizer.encode(c, add_special_tokens=False) for c in "ABC"]
        if any(len(c) != 1 for c in codes) or len({c[0] for c in codes}) != 3:
            raise ValueError("Choice scoring needs distinct single-token codes")
        self.ids = [c[0] for c in codes]

    def batch(self, messages):
        import torch

        texts = [
            self.tokenizer.apply_chat_template(
                pair, tokenize=False, add_generation_prompt=True
            )
            for pair in messages
        ]
        tokens = self.tokenizer(
            texts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)
        if tokens.input_ids.shape[1] >= self.model.config.max_position_embeddings:
            raise ValueError("Input exceeds model window")
        with torch.inference_mode():
            positions = (tokens.attention_mask.cumsum(-1) - 1).clamp_min(0)
            scores = (
                self.model(
                    **tokens, position_ids=positions, use_cache=False, logits_to_keep=1
                )
                .logits[:, -1, self.ids]
                .float()
                .cpu()
            )
        return [
            response(
                prediction(LABELS[row.argmax().item()]),
                inputs=int(n),
                outputs=0,
                choice_token_ids=self.ids,
                choice_logits=row.tolist(),
                scoring="first_answer_token",
            )
            for row, n in zip(
                scores, tokens.attention_mask.sum(1).tolist(), strict=True
            )
        ]


class TransientError(RuntimeError):
    pass


def retry(call, attempts=3, pause=time.sleep):
    for i in range(attempts):
        try:
            return call()
        except (TransientError, TimeoutError):
            if i + 1 == attempts:
                raise
            pause(2**i)


def reservation(config, messages):
    if any(
        not math.isfinite(config[k]) or config[k] <= 0
        for k in ("input_per_million_usd", "output_per_million_usd")
    ) or not (
        type(config["max_output_tokens"]) is int and config["max_output_tokens"] > 0
    ):
        raise ValueError(
            "Cloud plan needs positive finite token rates and a bounded output length"
        )
    # UTF-8 bytes upper bound text BPE tokens. Extra allowance covers the fixed chat wrapper.
    limit = len(packed(messages).encode()) + 256
    return limit, (
        limit * config["input_per_million_usd"]
        + config["max_output_tokens"] * config["output_per_million_usd"]
    ) / 1_000_000


class Cloud:
    def __init__(self, config, authorize_attempt):
        self.config = config
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key or authorize_attempt is None:
            raise ValueError(
                "Cloud needs a process-local API key and explicit spending cap"
            )
        self.authorize = authorize_attempt

    def batch(self, batch):
        (messages,) = batch
        cfg = self.config
        body = dict(
            model=cfg["id"],
            messages=messages,
            temperature=0,
            max_completion_tokens=cfg["max_output_tokens"],
            response_format={"type": "json_object"},
        )

        def send():
            self.authorize(messages)
            req = Request(
                "https://api.openai.com/v1/chat/completions",
                data=packed(body).encode(),
                headers={
                    "Authorization": "Bearer " + self.key,
                    "Content-Type": "application/json",
                },
            )
            try:
                with urlopen(req, timeout=cfg["timeout_s"]) as stream:
                    doc = json.load(stream)
            except HTTPError as exc:
                if exc.code == 429 or exc.code >= 500:
                    raise TransientError(f"API HTTP {exc.code}") from None
                raise RuntimeError(f"API HTTP {exc.code}") from None
            except URLError as exc:
                raise TransientError("API transport failure") from exc
            usage = doc["usage"]
            return dict(
                raw=doc["choices"][0]["message"]["content"],
                response_id=doc["id"],
                input_tokens=usage["prompt_tokens"],
                output_tokens=usage["completion_tokens"],
                served_model=doc["model"],
                system_fingerprint=doc.get("system_fingerprint"),
                estimated_usd=(
                    usage["prompt_tokens"] * cfg["input_per_million_usd"]
                    + usage["completion_tokens"] * cfg["output_per_million_usd"]
                )
                / 1_000_000,
            )

        return [retry(send)]


def provider(config, authorize=None):
    kind = config["provider"]
    if kind in ("mock", "lexical"):
        return Simple(config)
    if kind == "hf":
        return LocalChoice(config)
    if kind == "openai":
        return Cloud(config, authorize)
    raise ValueError(f"Unsupported three-class provider {kind}")
