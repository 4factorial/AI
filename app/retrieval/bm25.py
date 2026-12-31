"""BM25 over Korean character n-grams. Keep postings, not raw text, between calls."""

import math
import re
import unicodedata
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterator

from app.db.repository import Chunk

type Key = tuple[str, str, str]


def terms(text: str) -> Iterator[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    chars = re.sub("[^가-힣a-z0-9]", "", normalized)
    for n in (2, 3, 4):
        for i in range(len(chars) - n + 1):
            yield chars[i : i + n]
    # Preserve standalone one-character words such as "꿈".
    for token in re.findall("[가-힣a-z0-9]+", normalized):
        if len(token) == 1:
            yield token


class BM25:
    def __init__(self, chunks: list[Chunk]):
        self.keys: list[Key] = []
        self.lengths: list[int] = []
        self.postings: dict[str, array] = defaultdict(lambda: array("I"))
        for i, chunk in enumerate(chunks):
            self.keys.append((chunk.notice_id, chunk.chunk_id, chunk.content_hash))
            counts = Counter(terms(chunk.body))
            self.lengths.append(counts.total())
            for term, frequency in counts.items():
                self.postings[term].extend((i, frequency))
        self.average = sum(self.lengths) / max(1, len(chunks)) or 1.0

    def scores(self, question: str) -> dict[Key, float]:
        totals = defaultdict(float)
        k1, b = 1.5, 0.75
        for term, qtf in Counter(terms(question)).items():
            postings = self.postings.get(term)
            if not postings:
                continue
            df = len(postings) // 2
            idf = math.log1p((len(self.keys) - df + 0.5) / (df + 0.5))
            for pos in range(0, len(postings), 2):
                i, tf = postings[pos], postings[pos + 1]
                scale = k1 * (1 - b + b * self.lengths[i] / self.average)
                totals[i] += qtf * idf * tf * (k1 + 1) / (tf + scale)
        return {self.keys[i]: score for i, score in totals.items()}
