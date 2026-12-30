from pathlib import Path
import json

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
SOURCE_DIR = DATA_DIR / "cache" / "ml-1m"
STATISTICS_FILE = DATA_DIR / "rating_batch_statistics.json"


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    options = {
        "sep": "::",
        "engine": "python",
        "encoding": "latin-1",
        "header": None,
    }

    ratings = pd.read_csv(
        SOURCE_DIR / "ratings.dat",
        names=["userId", "movieId", "rating", "timestamp"],
        dtype={"userId": "int64", "movieId": "int64",
               "rating": "int64", "timestamp": "int64"},
        **options,
    )

    movies = pd.read_csv(
        SOURCE_DIR / "movies.dat",
        names=["movieId", "title", "genres"],
        dtype={"movieId": "int64"},
        **options,
    )

    return ratings, movies


def distribution(values: pd.Series) -> dict:
    result = {
        "count": int(values.count()),
        "min": float(values.min()) if not values.empty else None,
    }

    if not values.empty:
        quantiles = values.quantile([0.25, 0.5, 0.75, 0.90, 0.95, 0.99])
        result.update({
            "p25": round(float(quantiles.loc[0.25]), 4),
            "median": round(float(quantiles.loc[0.5]), 4),
            "mean": round(float(values.mean()), 4),
            "p75": round(float(quantiles.loc[0.75]), 4),
            "p90": round(float(quantiles.loc[0.90]), 4),
            "p95": round(float(quantiles.loc[0.95]), 4),
            "p99": round(float(quantiles.loc[0.99]), 4),
        })

    result["max"] = float(values.max()) if not values.empty else None

    return result


def percentage(count: int, total: int) -> float:
    return round(count / total * 100, 4) if total else 0.0


def print_statistics(title: str, statistics: dict) -> None:
    print(f"\n=== {title} ===")

    for name, value in statistics.items():
        if isinstance(value, int):
            print(f"{name:<43} {value:>12,}")
        elif isinstance(value, float):
            print(f"{name:<43} {value:>12,.4f}")
        else:
            print(f"{name:<43} {str(value):>12}")


def inspect_batches(ratings: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # A batch is an observed user/timestamp group, not necessarily one HTTP request.
    batches = (
        ratings.groupby(["userId", "timestamp"], sort=True)
        .size()
        .rename("batch_size")
        .reset_index()
    )

    sizes = batches["batch_size"]
    size_distribution = sizes.value_counts().sort_index()

    result = {
        "total_ratings": len(ratings),
        "total_batches": len(batches),
        "single_rating_batches": int(sizes.eq(1).sum()),
        "multi_rating_batches": int(sizes.gt(1).sum()),
        "ratings_in_multi_rating_batches": int(sizes[sizes.gt(1)].sum()),
        "multi_rating_share_pct": percentage(
            int(sizes[sizes.gt(1)].sum()), len(ratings)
        ),
        "batches_of_exactly_10": int(sizes.eq(10).sum()),
        "batches_larger_than_10": int(sizes.gt(10).sum()),
        "batches_larger_than_10_pct": percentage(
            int(sizes.gt(10).sum()), len(batches)
        ),
        "ratings_in_batches_larger_than_10": int(sizes[sizes.gt(10)].sum()),
        "users_with_batches_larger_than_10": int(
            batches.loc[sizes.gt(10), "userId"].nunique()
        ),
        "batch_size_statistics": distribution(sizes),
        "size_distribution": {
            str(size): {
                "batches": int(count),
                "ratings": int(size * count),
                "batches_pct": percentage(int(count), len(batches)),
                "ratings_pct": percentage(int(size * count), len(ratings)),
            }
            for size, count in size_distribution.items()
        },
    }

    if int(sizes.sum()) != len(ratings):
        raise ValueError("Batch counts do not match the source ratings.")

    return batches, result


def inspect_batch_intervals(batches: pd.DataFrame) -> dict:
    # Only intervals between distinct timestamps of the same user.
    gaps = batches.groupby("userId")["timestamp"].diff().dropna()

    ranges = [
        ("1-5 seconds", gaps.between(1, 5)),
        ("6-10 seconds", gaps.between(6, 10)),
        ("11-30 seconds", gaps.between(11, 30)),
        ("31-60 seconds", gaps.between(31, 60)),
        ("61-300 seconds", gaps.between(61, 300)),
        ("301-1800 seconds", gaps.between(301, 1800)),
        ("1801-3600 seconds", gaps.between(1801, 3600)),
        ("3601-86400 seconds", gaps.between(3601, 86400)),
        ("Over 1 day", gaps.gt(86400)),
    ]

    return {
        "gap_seconds": distribution(gaps),
        "gap_ranges": {
            name: {
                "count": int(mask.sum()),
                "pct": percentage(int(mask.sum()), len(gaps)),
            }
            for name, mask in ranges
        },
    }


def inspect_timestamp_alignment(batches: pd.DataFrame) -> dict:
    # Each row represents one user per observed second.
    shared = batches.groupby("timestamp").agg(
        users=("userId", "size"),
        ratings=("batch_size", "sum"),
    )

    multiple_users = shared["users"].gt(1)
    timestamps = batches["timestamp"]

    result = {
        "distinct_timestamps": len(shared),
        "timestamps_with_multiple_users": int(multiple_users.sum()),
        "timestamps_with_multiple_users_pct": percentage(
            int(multiple_users.sum()), len(shared)
        ),
        "user_batches_at_shared_timestamps": int(
            shared.loc[multiple_users, "users"].sum()
        ),
        "ratings_at_shared_timestamps": int(
            shared.loc[multiple_users, "ratings"].sum()
        ),
        "max_users_at_same_timestamp": int(shared["users"].max()),
        "batches_at_minute_boundary": int(timestamps.mod(60).eq(0).sum()),
        "batches_at_5_minute_boundary": int(timestamps.mod(300).eq(0).sum()),
        "batches_at_hour_boundary": int(timestamps.mod(3600).eq(0).sum()),
        "boundary_rates_pct": {
            "minute": percentage(int(timestamps.mod(60).eq(0).sum()), len(batches)),
            "5_minutes": percentage(int(timestamps.mod(300).eq(0).sum()), len(batches)),
            "hour": percentage(int(timestamps.mod(3600).eq(0).sum()), len(batches)),
        },
        "second_of_minute_distribution": {
            str(second): int(count)
            for second, count in timestamps.mod(60).value_counts().sort_index().items()
        },
        "top_shared_timestamps": [
            {
                "timestamp_utc": pd.to_datetime(timestamp, unit="s", utc=True).isoformat(),
                "users": int(row["users"]),
                "ratings": int(row["ratings"]),
            }
            for timestamp, row in shared.sort_values(
                ["users", "ratings"], ascending=False
            ).head(10).iterrows()
        ],
    }

    return result


def inspect_release_years(ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    # Release year is not the year in which a user watched a movie.
    release_year = movies["title"].str.extract(r"\((\d{4})\)\s*$", expand=False)
    year_by_movie = pd.Series(
        pd.to_numeric(release_year, errors="coerce").array,
        index=movies["movieId"],
    )

    rating_year = pd.to_datetime(ratings["timestamp"], unit="s", utc=True).dt.year
    movie_year = ratings["movieId"].map(year_by_movie)

    year_gap = (rating_year - movie_year).dropna().astype("int64")

    ranges = [
        ("Negative", year_gap.lt(0)),
        ("0-1 years", year_gap.between(0, 1)),
        ("2-5 years", year_gap.between(2, 5)),
        ("6-10 years", year_gap.between(6, 10)),
        ("11-20 years", year_gap.between(11, 20)),
        ("Over 20 years", year_gap.gt(20)),
    ]

    return {
        "ratings_with_missing_release_year": int(movie_year.isna().sum()),
        "release_to_rating_year_gap": distribution(year_gap),
        "year_gap_ranges": {
            name: {
                "count": int(mask.sum()),
                "pct": percentage(int(mask.sum()), len(year_gap)),
            }
            for name, mask in ranges
        },
    }


def main() -> None:
    print(f"Dataset location: {SOURCE_DIR}")

    ratings, movies = load_dataset()

    batches, batch_statistics = inspect_batches(ratings)
    intervals = inspect_batch_intervals(batches)
    alignment = inspect_timestamp_alignment(batches)
    release_years = inspect_release_years(ratings, movies)

    print_statistics(
        "Batch overview",
        {key: value for key, value in batch_statistics.items()
         if not isinstance(value, dict)},
    )

    print_statistics("Batch size statistics", batch_statistics["batch_size_statistics"])

    print("\n=== Batch size distribution ===")
    print(pd.DataFrame.from_dict(
        batch_statistics["size_distribution"], orient="index"
    ).rename_axis("batch_size").to_string())

    print_statistics("Intervals between batches (seconds)", intervals["gap_seconds"])
    print("\n=== Interval ranges ===")
    print(pd.DataFrame.from_dict(intervals["gap_ranges"], orient="index").to_string())

    print_statistics(
        "Timestamp alignment and cross-user activity",
        {key: value for key, value in alignment.items()
         if not isinstance(value, (dict, list))},
    )

    print_statistics("Boundary rates (%)", alignment["boundary_rates_pct"])

    print("\n=== Top shared timestamps ===")
    print(pd.DataFrame(alignment["top_shared_timestamps"]).to_string(index=False))

    print("\n=== Second-of-minute distribution ===")
    print(pd.Series(alignment["second_of_minute_distribution"]).to_string())

    print_statistics("Release-to-rating year gap", release_years["release_to_rating_year_gap"])
    print_statistics("Release year data integrity", {
        "ratings_with_missing_release_year": release_years["ratings_with_missing_release_year"]
    })

    print("\n=== Release-to-rating year gap ranges ===")
    print(pd.DataFrame.from_dict(
        release_years["year_gap_ranges"], orient="index"
    ).to_string())

    statistics = {
        "time_zone": "UTC",
        "batches": batch_statistics,
        "intervals": intervals,
        "timestamp_alignment": alignment,
        "release_years": release_years,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STATISTICS_FILE.write_text(
        json.dumps(statistics, indent=4, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    print(f"\nStatistics saved to: {STATISTICS_FILE}")


if __name__ == "__main__":
    main()
