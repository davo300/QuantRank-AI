"""Score English financial text with an operator-supplied local FinBERT checkpoint."""

from collections.abc import Callable
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
from itertools import batched
from pathlib import Path

from .data import Article, Checkpoint, ScoredNews, ScoredStory, Sentiment

TOKEN_LIMIT = 256
BATCH_SIZE = 16


def score_articles(
    rows: tuple[Article, ...],
    articles_sha256: str,
    checkpoint: Checkpoint,
    scorer: Callable[[list[str]], list[Sentiment]],
) -> ScoredNews:
    """Score each revision once and omit raw news text from the output."""
    stories = []
    for batch in batched(rows, BATCH_SIZE):
        scores = scorer([row.text for row in batch])
        if len(scores) != len(batch):
            raise ValueError("sentiment scorer returned the wrong batch length")
        stories.extend(
            ScoredStory(**row.model_dump(exclude={"text"}), sentiment=score)
            for row, score in zip(batch, scores, strict=True)
        )
    return ScoredNews(
        articles_sha256=articles_sha256, checkpoint=checkpoint, stories=tuple(stories)
    )


def load_finbert(
    path: Path,
    name: str,
    available_at: datetime,
) -> tuple[Checkpoint, Callable[[list[str]], list[Sentiment]]]:
    """Load local safetensors weights and produce positive, neutral, and negative scores."""
    if (
        not path.is_dir()
        or not (path / "config.json").is_file()
        or not any(path.glob("*.safetensors"))
    ):
        raise ValueError(
            "checkpoint must be a local directory with config and safetensors"
        )
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise ValueError("install the nlp extra to score financial news") from error

    digest = sha256()
    for file in sorted(path.iterdir()):
        if file.is_file() and file.suffix in (
            ".json",
            ".txt",
            ".safetensors",
            ".model",
        ):
            digest.update(file.name.encode())
            digest.update(b"\0")
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            digest.update(b"\0")
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    )
    model.eval()
    labels = [
        model.config.id2label[index].lower() for index in range(model.config.num_labels)
    ]
    if sorted(labels) != ["negative", "neutral", "positive"]:
        raise ValueError("expected FinBERT labels positive, negative, and neutral")
    checkpoint = Checkpoint(
        name=name,
        available_at=available_at,
        sha256=digest.hexdigest(),
        runtime={
            "torch": version("torch"),
            "transformers": version("transformers"),
            "device": "cpu",
            "token_limit": str(TOKEN_LIMIT),
        },
    )

    def predict(texts: list[str]) -> list[Sentiment]:
        tokens = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=TOKEN_LIMIT,
            return_tensors="pt",
        )
        with torch.inference_mode():
            probabilities = model(**tokens).logits.softmax(dim=-1).tolist()
        return [
            Sentiment(**dict(zip(labels, scores, strict=True)))
            for scores in probabilities
        ]

    return checkpoint, predict
