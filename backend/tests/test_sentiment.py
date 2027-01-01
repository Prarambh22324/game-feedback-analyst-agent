"""SentimentClassifier logic with a fake model: length-sorted batching must not reorder results."""

import torch

from app.models.sentiment import SentimentClassifier


class FakeTokenizer:
    def __call__(self, batch, **_):
        width = max(len(t) for t in batch)
        ids = torch.tensor([[len(t)] * width for t in batch])
        return {"input_ids": ids}


class FakeModel:
    """Positive if the text is longer than 10 chars, negative otherwise."""

    def __call__(self, input_ids):
        lengths = input_ids[:, 0].float()
        pos = (lengths > 10).float() * 10
        logits = torch.stack([10 - pos, torch.zeros_like(pos), pos], dim=1)
        return type("Out", (), {"logits": logits})()


def make_classifier(batch_size=2):
    clf = SentimentClassifier("fake", batch_size=batch_size)
    clf.__dict__["_bundle"] = (
        torch,
        FakeTokenizer(),
        FakeModel(),
        {0: "negative", 1: "neutral", 2: "positive"},
    )
    return clf


def test_results_stay_in_input_order_across_sorted_batches():
    texts = ["a very long positive review", "bad", "another long one here", "meh", "ok"]
    results = make_classifier().predict(texts)
    assert [r.label for r in results] == [
        "positive",
        "negative",
        "positive",
        "negative",
        "negative",
    ]
    assert all(-1.0 <= r.score <= 1.0 for r in results)
    assert results[0].score > 0.9 and results[1].score < -0.9


def test_empty_input():
    assert make_classifier().predict([]) == []
