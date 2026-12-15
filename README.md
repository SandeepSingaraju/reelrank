# ReelRank

**How many likes does a movie recommender need?** An offline cold-start experiment comparing item-based collaborative filtering with a popularity baseline on MovieLens 100K.

With one like, the model finds more relevant movies but places them lower in the list. With five likes, it beats popularity on both point estimates. The evidence for a ranking gain is still uncertain.

## Results

| Seed likes | Users | Popular Recall@10 | Item KNN Recall@10 | Popular NDCG@10 | Item KNN NDCG@10 |
|---:|---:|---:|---:|---:|---:|
| 1 | 276 | 0.0759 | **0.0952** | **0.3238** | 0.2868 |
| 3 | 275 | 0.0773 | **0.1135** | 0.3130 | **0.3177** |
| 5 | 267 | 0.0807 | **0.1134** | 0.3054 | **0.3228** |

Recall measures the share of later likes retrieved. NDCG rewards putting them near the top. Both are averaged per user. [RankWatch](https://github.com/SandeepSingaraju/rankwatch) estimates paired confidence intervals for these runs.

## Reproduce locally

Python 3.9+ and the standard library. Download [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) under its research terms. Leave the archive zipped.

```sh
python3 -m unittest -v
python3 reelrank.py ~/Downloads/ml-100k.zip --export paired.csv
```

The optional export creates a new file with one row per user and history size. Keep this file and the archive private. Omit the flag to print only the aggregate results.

## Experiment design

1. Treat ratings of 4 or 5 as positive feedback. Freeze the index at the timestamp of the 70th percentile positive event. All ties at the cutoff go to the future.
2. Count movie pairs across training users. For a pair with support *c* and individual counts *a* and *b*, score similarity as `c / sqrt(a*b) × c / (c+10)`. Shrinkage discounts rare coincidences.
3. Evaluate users with no earlier positive event. Sum neighbor scores from their first 1, 3 or 5 likes. Break ties by popularity then movie ID. Both methods exclude seed movies and use the entire training catalog.
4. Score only likes strictly later than the last seed. Movie ID breaks timestamp ties during seed selection. Skip users without a later target. Keep new movies in the denominator even when unreachable.

## Where this can fail

The cohorts overlap and change with history length. Comparing rows cannot establish the causal effect of asking for more likes. Ratings reflect exposure and selection bias. A low rating is ignored, so a previously disliked movie can surface. The exact pair index costs quadratic work per user history. For larger catalogs, cap histories and retain only the strongest neighbors per item.

A useful next experiment would tune a popularity blend on an earlier validation window, then evaluate once on a fresh time window.

## Data credit

GroupLens Research, University of Minnesota. F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). No ratings are distributed here.
