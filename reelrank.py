"""Cold-start ranking with a frozen, time-bounded item index."""
import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"


def read_events(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the original GroupLens ml-100k.zip")
    with ZipFile(path) as archive:
        for line in archive.read("ml-100k/u.data").splitlines():
            user, item, rating, timestamp = map(int, line.split())
            if rating >= 4:
                yield timestamp, user, item


def split(events, fraction=0.7):
    events = sorted(events)
    cutoff = events[int(len(events) * fraction)][0]
    train, future = defaultdict(set), defaultdict(list)
    for stamp, user, item in events:
        if stamp < cutoff:
            train[user].add(item)
        elif user not in train:
            future[user].append((stamp, item))
    return train, future


class ItemKNN:
    def __init__(self, histories, shrink=10):
        counts, pairs = Counter(), Counter()
        for items in histories:
            counts.update(items)
            pairs.update(combinations(sorted(items), 2))
        self.popular = sorted(counts, key=lambda i: (-counts[i], i))
        self.neighbors = defaultdict(dict)
        for (i, j), support in pairs.items():
            cosine = support / math.sqrt(counts[i] * counts[j])
            weight = cosine * support / (support + shrink)
            self.neighbors[i][j] = self.neighbors[j][i] = weight

    def rank(self, seeds, personalized=True, k=10):
        scores = Counter()
        if personalized:
            for item in sorted(set(seeds)):
                scores.update(self.neighbors.get(item, {}))
        # Stable sort preserves popularity for ties and unavailable neighbors.
        unseen = [i for i in self.popular if i not in seeds]
        return sorted(unseen, key=lambda i: -scores[i])[:k]


def metrics(ranked, truth, k=10):
    gains = [1 / math.log2(i + 2) for i in range(k)]
    hits = [g for i, g in zip(ranked, gains) if i in truth]
    return len(hits) / len(truth), sum(hits) / sum(gains[:len(truth)])


def benchmark(events):
    train, future = split(events)
    model = ItemKNN(train.values())
    for size in (1, 3, 5):
        for user, timeline in sorted(future.items()):
            if len(timeline) <= size:
                continue
            seeds = {i for _, i in timeline[:size]}
            # Never judge an item from the same timestamp as the last seed.
            end = timeline[size - 1][0]
            truth = {i for t, i in timeline if t > end} - seeds
            if not truth:
                continue
            base = metrics(model.rank(seeds, False), truth)
            candidate = metrics(model.rank(seeds), truth)
            yield dict(user=user, seeds=size, base_recall=base[0],
                       candidate_recall=candidate[0], base=base[1], candidate=candidate[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--export", help="Private paired scores for RankWatch")
    args = parser.parse_args()
    rows = list(benchmark(read_events(args.archive)))
    print("seeds users baseline_R@10 model_R@10 baseline_NDCG@10 model_NDCG@10")
    for size in (1, 3, 5):
        group = [r for r in rows if r["seeds"] == size]
        print(size, len(group), *(f"{mean(r[key] for r in group):.4f}"
              for key in ("base_recall", "candidate_recall", "base", "candidate")))
    if args.export:
        with open(args.export, "x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
