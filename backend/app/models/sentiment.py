"""Three-class sentiment with a small local transformer (not the LLM).

score = P(positive) - P(negative), in [-1, 1]. Reviews longer than 512 tokens are truncated,
so the opening is what gets scored. That is a known limit, checked against the 200 hand labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

LABELS = ("negative", "neutral", "positive")


@dataclass(frozen=True)
class SentimentResult:
    label: str
    score: float


class SentimentClassifier:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

    @cached_property
    def _bundle(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        model.to(self.device).eval()
        id2label = {int(i): lbl.lower() for i, lbl in model.config.id2label.items()}
        if set(id2label.values()) != set(LABELS):
            raise ValueError(f"{self.model_name} labels {id2label} are not {LABELS}")
        return torch, tok, model, id2label

    def predict(self, texts: list[str]) -> list[SentimentResult]:
        torch, tok, model, id2label = self._bundle
        idx = {lbl: i for i, lbl in id2label.items()}
        # Batch similar lengths together so short reviews are not padded to the longest one
        # (~3x faster on CPU), then put the results back in input order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[SentimentResult | None] = [None] * len(texts)
        for start in range(0, len(order), self.batch_size):
            ids = order[start : start + self.batch_size]
            batch = [texts[i] for i in ids]
            enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
            for i, p in zip(ids, probs, strict=True):
                out[i] = SentimentResult(
                    label=id2label[int(p.argmax())],
                    score=float(p[idx["positive"]] - p[idx["negative"]]),
                )
        return out  # type: ignore[return-value]
