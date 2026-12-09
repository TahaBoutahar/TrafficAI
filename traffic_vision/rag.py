"""Small, traceable document retrieval with explicit abstention."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path


STOP = {"a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "the", "to",
        "what", "when", "which", "why", "with", "un", "une", "de", "des", "du",
        "et", "est", "la", "le", "les", "pour", "que", "qui", "sur"}
UNSUPPORTED = {"cause", "caused", "reason", "accident", "crash", "pourquoi", "cause"}


def tokens(text: str) -> list[str]:
    return [word for word in re.findall(r"[\w]+", text.lower()) if len(word) > 2 and word not in STOP]


class DocumentSearch:
    def __init__(self, path: str | Path):
        self.documents = json.loads(Path(path).read_text(encoding="utf-8"))
        self.bags = [Counter(tokens(item["title"] + " " + item["text"])) for item in self.documents]
        n = len(self.documents)
        self.idf = {word: math.log((n + 1) / (1 + sum(word in bag for bag in self.bags))) + 1
                    for bag in self.bags for word in bag}

    def search(self, query: str, limit: int = 3) -> list[dict]:
        terms = set(tokens(query))
        if not terms:
            return []
        ranked = []
        for item, bag in zip(self.documents, self.bags):
            overlap = terms & bag.keys()
            score = sum((1 + math.log(bag[word])) * self.idf[word] for word in overlap)
            if score:
                ranked.append((score / math.sqrt(sum(v * v for v in bag.values())), item))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [{**item, "score": round(score, 3)} for score, item in ranked[:limit]]

    def answer(self, query: str) -> dict:
        if any(word in UNSUPPORTED for word in tokens(query)):
            return {"answer": "I cannot determine the cause of a jam or predict an accident from this corpus.",
                    "sources": [], "abstained": True}
        matches = self.search(query)
        if not matches or matches[0]["score"] < 0.12:
            return {"answer": "I could not find a supported answer in the indexed documents.",
                    "sources": [], "abstained": True}
        chosen = matches[:2]
        return {"answer": "\n\n".join(f"{item['text']} [{item['title']}]({item['url']})"
                                      for item in chosen),
                "sources": [{"id": item["id"], "title": item["title"], "url": item["url"]}
                            for item in chosen], "abstained": False}
