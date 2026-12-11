"""Local cosine search over sparse, concept-normalized TF-IDF embeddings."""

import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from pypdf import PdfReader

from .config import DATA, Settings
from .schemas import Passage

STOP = set(
    "a an and are as at be by can do does for from how i in is it may me my of on or our should that the their there these this to what when which with you your marketplace policy policies requirements synthetic demonstration sellerai".split()
)
GROUPS = [
    "defect defective faulty fault broken malfunctioning",
    "return returns returning refund refunds refunded",
    "reorder replenishment replenish stock inventory restock",
    "shipping shipped dispatch shipment dispatching",
    "complaint complaints evidence proof documentation",
    "fee fees commission commissions",
    "listing listings list refurbished reconditioned renewed",
    "warranty guarantee warranties",
    "tracking tracked carrier",
    "seller protection protected",
]
CONCEPT = {word: group.split()[0] for group in GROUPS for word in group.split()}


def terms(text: str) -> Counter:
    return Counter(
        CONCEPT.get(t, t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP
    )


def embedding(counts: Counter, idf: dict) -> dict[str, float]:
    weights = {t: (1 + math.log(n)) * idf[t] for t, n in counts.items() if t in idf}
    norm = math.sqrt(sum(w * w for w in weights.values()))
    return {t: w / norm for t, w in weights.items()}


def extract(path: Path):
    if path.suffix.lower() == ".pdf":
        for page, obj in enumerate(PdfReader(path).pages, 1):
            yield page, path.stem, obj.extract_text() or ""
    else:
        text = path.read_text(encoding="utf-8").strip()
        title = text.splitlines()[0].lstrip("# ") if text else path.stem
        body = (
            "\n".join(
                line
                for line in text.splitlines()[1:]
                if line and not line.startswith("Synthetic demonstration policy")
            )
            if text.startswith("# ")
            else text
        )
        yield 1, title, body


def chunks(directory: Path, size: int, overlap: int):
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in {".pdf", ".md"}:
            continue
        for page, title, body in extract(path):
            for start in range(0, len(body), size - overlap):
                fragment = body[start : start + size].strip()
                if fragment:
                    yield dict(
                        source=f"{path.name}#p{page}-{start}",
                        file=path.name,
                        page=page,
                        title=title,
                        text=fragment,
                    )
                if start + size >= len(body):
                    break


def reviewed_passages(settings: Settings) -> dict:
    directory = DATA / "policies"
    manifest = json.loads((DATA / "reviewed.json").read_text(encoding="utf-8"))
    approved = {
        p.name
        for p in directory.glob("*.md")
        if hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
        == manifest.get(p.name)
    }
    return {
        r["source"]: (r["file"], r["title"], r["text"])
        for r in chunks(directory, settings.chunk_size, settings.overlap)
        if r["file"] in approved
    }


class Index:
    def __init__(self, rows: list[dict], idf: dict):
        self.rows = rows
        self.idf = idf

    @classmethod
    def load(cls, settings: Settings, directory: Path | None = None, rebuild: bool = False):
        rows = list(chunks(directory or settings.policy_dir, settings.chunk_size, settings.overlap))
        signature = hashlib.sha256(
            json.dumps([2, GROUPS, sorted(STOP), rows], sort_keys=True).encode()
        ).hexdigest()
        settings.home.mkdir(parents=True, exist_ok=True)
        path = settings.home / "policy-index.json"
        if path.exists() and not rebuild:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload["signature"] == signature:
                    return cls(payload["rows"], payload["idf"])
            except (ValueError, KeyError):
                pass
        counts = [terms(r["title"] + " " + r["title"] + " " + r["text"]) for r in rows]
        frequencies = Counter(t for count in counts for t in count)
        idf = {t: 1 + math.log((1 + len(rows)) / (1 + n)) for t, n in frequencies.items()}
        for row, count in zip(rows, counts, strict=True):
            row["vector"] = embedding(count, idf)
        with NamedTemporaryFile(mode="w", dir=settings.home, encoding="utf-8", delete=False) as tmp:
            json.dump(dict(signature=signature, rows=rows, idf=idf), tmp)
        os.replace(tmp.name, path)
        return cls(rows, idf)

    def search(self, query: str, top_k: int) -> list[Passage]:
        vector = embedding(terms(query), self.idf)
        matches = []
        for row in self.rows:
            score = sum(w * row["vector"].get(t, 0) for t, w in vector.items())
            if score >= 0.13:
                matches.append(Passage(**row, score=round(score, 4)))
        return sorted(matches, key=lambda p: (-p.score, p.source))[:top_k]
