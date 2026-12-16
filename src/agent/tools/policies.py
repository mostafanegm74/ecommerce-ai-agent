"""Keyword search (BM25) over the store's policy documents, split by ## section."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..errors import ToolError

_STOP = set("""a an the and or of to in on for is are be can i my we our you your it this that do does did
with at by from as how what when which who will would should could if any about me us they them there
have has had was were am not no yes please""".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9$]+(?:\.[0-9]+)?", text.lower())
    out = []
    for w in words:
        if w in _STOP:
            continue
        # light stemming so "returns"/"returned"/"returning" meet "return"
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


# Customers name cities; the policies name countries.
_PLACE = {
    "dubai": "UAE", "abu dhabi": "UAE", "emirates": "UAE", "riyadh": "Saudi Arabia", "jeddah": "Saudi Arabia",
    "ksa": "Saudi Arabia", "london": "UK", "britain": "UK", "england": "UK", "new york": "USA",
    "america": "USA", "united states": "USA", "cairo": "Egypt", "giza": "Egypt", "alexandria": "Egypt",
}


def expand_query(query: str) -> str:
    low = query.lower()
    extra = [country for place, country in _PLACE.items() if re.search(rf"\b{place}\b", low)]
    if re.search(r"how long|how many days|when will", low):
        extra.append("business days times")
    return " ".join([query, *extra])


@dataclass
class Section:
    doc: str
    section: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.doc} > {self.section}"


class PolicyIndex:
    def __init__(self, policies_dir: Path, k1: float = 1.4, b: float = 0.75):
        self.sections: list[Section] = []
        for path in sorted(Path(policies_dir).glob("*.md")):
            title, current, buf = path.stem, None, []
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                elif line.startswith("## "):
                    if current and buf:
                        self.sections.append(Section(title, current, " ".join(buf).strip()))
                    current, buf = line[3:].strip(), []
                elif line.strip():
                    buf.append(line.strip())
            if current and buf:
                self.sections.append(Section(title, current, " ".join(buf).strip()))
        if not self.sections:
            raise FileNotFoundError(f"No policy sections found in {policies_dir}")
        # headings count twice: they are short and precise
        self.docs = [tokenize(f"{s.doc} {s.section} {s.section} {s.text}") for s in self.sections]
        self.avgdl = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]
        self.k1, self.b = k1, b

    def search(self, query: str, top_k: int = 3) -> dict:
        q = tokenize(expand_query(query or ""))
        if not q:
            raise ToolError("The search query has no meaningful words.")
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[: max(1, min(top_k, 5))]
        results = [
            {"citation": self.sections[i].citation, "text": self.sections[i].text, "score": round(scores[i], 3)}
            for i in order
            if scores[i] > 0
        ]
        return {"query": query, "results": results}
