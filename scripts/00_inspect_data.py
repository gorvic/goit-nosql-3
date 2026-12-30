from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from shutil import copyfileobj
from hashlib import sha256
import json

import pandas as pd
import ssl
import certifi


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
SOURCE_DIR = CACHE_DIR / "ml-1m"
SOURCE_URL = "http://files.grouplens.org/datasets/movielens/ml-1m.zip"
ARCHIVE_FILE = CACHE_DIR / "ml-1m.zip"

SOURCE_FILES = ("movies.dat", "users.dat", "ratings.dat", "README")
STATISTICS_FILE = DATA_DIR / "movielens_statistics.json"
ACTIVITY_FILE = DATA_DIR / "user_activity.csv"

AGE_GROUPS = {
    1: "Under 18",
    18: "18-24",
    25: "25-34",
    35: "35-44",
    45: "45-49",
    50: "50-55",
    56: "56+",
}

OCCUPATIONS = {
    0: "Other / unspecified",
    1: "Academic / educator",
    2: "Artist",
    3: "Clerical / admin",
    4: "College / graduate student",
    5: "Customer service",
    6: "Doctor / health care",
    7: "Executive / managerial",
    8: "Farmer",
    9: "Homemaker",
    10: "K-12 student",
    11: "Lawyer",
    12: "Programmer",
    13: "Retired",
    14: "Sales / marketing",
    15: "Scientist",
    16: "Self-employed",
    17: "Technician / engineer",
    18: "Tradesman / craftsman",
    19: "Unemployed",
    20: "Writer",
}


def prepare_dataset() -> None:
    # Reuse extracted files or the local archive on subsequent runs.
    if all((SOURCE_DIR / name).is_file() for name in SOURCE_FILES):
        print(f"Using cached dataset: {SOURCE_DIR}")
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not ARCHIVE_FILE.is_file():
        print(f"Downloading: {SOURCE_URL}")
        temporary_file = ARCHIVE_FILE.with_suffix(".zip.part")

        ssl_context = ssl.create_default_context(cafile=certifi.where())

        with (urlopen(SOURCE_URL, timeout=60, context=ssl_context) as response,
              temporary_file.open("wb") as output):
            copyfileobj(response, output)

        # Validate the archive before publishing it to the cache.
        with ZipFile(temporary_file) as archive:
            damaged_file = archive.testzip()

            if damaged_file is not None:
                raise ValueError(f"Invalid archive member: {damaged_file}")

        temporary_file.replace(ARCHIVE_FILE)
    else:
        print(f"Using cached archive: {ARCHIVE_FILE}")

    SOURCE_DIR.mkdir(parents=True, exist_ok=True)

    # Extract only the expected files.
    with ZipFile(ARCHIVE_FILE) as archive:
        for name in SOURCE_FILES:
            target = SOURCE_DIR / name
            temporary_file = target.with_suffix(target.suffix + ".part")

            with archive.open(f"ml-1m/{name}") as source, \
                    temporary_file.open("wb") as output:
                copyfileobj(source, output)

            temporary_file.replace(target)

    print(f"Dataset extracted to: {SOURCE_DIR}")


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return sha256(file.read()).hexdigest()


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    options = {
        "sep": "::",
        "engine": "python",
        "encoding": "latin-1",
        "header": None,
        "keep_default_na": False,
    }

    movies = pd.read_csv(
        SOURCE_DIR / "movies.dat",
        names=["movieId", "title", "genres"],
        dtype={"movieId": int, "title": str, "genres": str},
        **options,
    )

    users = pd.read_csv(
        SOURCE_DIR / "users.dat",
        names=["userId", "gender", "age", "occupation", "zip"],
        dtype={
            "userId": int,
            "gender": str,
            "age": int,
            "occupation": int,
            "zip": str,
        },
        **options,
    )

    ratings = pd.read_csv(
        SOURCE_DIR / "ratings.dat",
        names=["userId", "movieId", "rating", "timestamp"],
        dtype=int,
        **options,
    )

    return movies, users, ratings


def print_section(title: str, values: dict) -> None:
    print(f"\n=== {title} ===")

    for key, value in values.items():
        if isinstance(value, bool):
            print(f"{key:<36} {value}")
        elif isinstance(value, int):
            print(f"{key:<36} {value:>12,}")
        elif isinstance(value, float):
            print(f"{key:<36} {value:>12,.4f}")
        else:
            print(f"{key:<36} {value}")


def distribution(values: pd.Series) -> dict:
    values = values.dropna()

    if values.empty:
        return {"count": 0}

    quantiles = values.quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99])

    return {
        "count": int(values.count()),
        "min": float(values.min()),
        "p25": float(quantiles.loc[0.25]),
        "median": float(quantiles.loc[0.5]),
        "mean": float(values.mean()),
        "p75": float(quantiles.loc[0.75]),
        "p90": float(quantiles.loc[0.9]),
        "p95": float(quantiles.loc[0.95]),
        "p99": float(quantiles.loc[0.99]),
        "max": float(values.max()),
    }


def count_values(values: pd.Series) -> dict:
    return {
        str(key): int(value)
        for key, value in values.value_counts().sort_index().items()
    }


def inspect_dataset(
    movies: pd.DataFrame,
    users: pd.DataFrame,
    ratings: pd.DataFrame,
) -> dict:
    movie_genres = movies.assign(genre=movies["genres"].str.split("|")).explode("genre")
    years = pd.to_numeric(
        movies["title"].str.extract(r"\((\d{4})\)\s*$")[0],
        errors="coerce",
    )

    stats = {
        "overview": {
            "movies": len(movies),
            "users": len(users),
            "ratings": len(ratings),
            "unique_movie_ids": int(movies["movieId"].nunique()),
            "unique_user_ids": int(users["userId"].nunique()),
            "unique_rated_movies": int(ratings["movieId"].nunique()),
            "unique_rating_users": int(ratings["userId"].nunique()),
            "genres": int(movie_genres["genre"].nunique()),
            "movie_genre_relationships": len(movie_genres),
        },
        "integrity": {
            "duplicate_movie_ids": int(movies.duplicated("movieId").sum()),
            "duplicate_user_ids": int(users.duplicated("userId").sum()),
            "duplicate_rating_rows": int(ratings.duplicated().sum()),
            "duplicate_user_movie_pairs": int(
                ratings.duplicated(["userId", "movieId"]).sum()
            ),
            "orphan_user_ratings": int(
                (~ratings["userId"].isin(users["userId"])).sum()
            ),
            "orphan_movie_ratings": int(
                (~ratings["movieId"].isin(movies["movieId"])).sum()
            ),
            "invalid_rating_values": int((~ratings["rating"].between(1, 5)).sum()),
            "invalid_timestamps": int((ratings["timestamp"] <= 0).sum()),
            "invalid_age_codes": int((~users["age"].isin(AGE_GROUPS)).sum()),
            "invalid_occupation_codes": int(
                (~users["occupation"].isin(OCCUPATIONS)).sum()
            ),
            "invalid_gender_codes": int((~users["gender"].isin(["F", "M"])).sum()),
            "missing_release_year": int(years.isna().sum()),
            "missing_title": int(movies["title"].str.strip().eq("").sum()),
            "missing_genres": int(movie_genres["genre"].str.strip().eq("").sum()),
            "duplicate_movie_genre_pairs": int(
                movie_genres.duplicated(["movieId", "genre"]).sum()
            ),
            "movies_without_ratings": int(
                (~movies["movieId"].isin(ratings["movieId"])).sum()
            ),
            "users_without_ratings": int(
                (~users["userId"].isin(ratings["userId"])).sum()
            ),
        },
        "rating_distribution": count_values(ratings["rating"]),
        "genre_distribution": count_values(movie_genres["genre"]),
        "gender_distribution": count_values(users["gender"]),
        "age_distribution": {
            AGE_GROUPS.get(int(key), f"Unknown ({key})"): int(value)
            for key, value in users["age"].value_counts().sort_index().items()
        },
        "occupation_distribution": {
            OCCUPATIONS.get(int(key), f"Unknown ({key})"): int(value)
            for key, value in users["occupation"].value_counts().sort_index().items()
        },
        "genres_per_movie": distribution(
            movie_genres.groupby("movieId")["genre"].size()
        ),
        "ratings_per_user": distribution(
            ratings.groupby("userId").size().reindex(users["userId"], fill_value=0)
        ),
        "ratings_per_movie": distribution(
            ratings.groupby("movieId").size().reindex(movies["movieId"], fill_value=0)
        ),
    }

    subgroups = [
        ("Dataset overview", "overview"),
        ("Data integrity", "integrity"),
        ("Rating distribution", "rating_distribution"),
        ("Genre distribution", "genre_distribution"),
        ("Gender distribution", "gender_distribution"),
        ("Age distribution", "age_distribution"),
        ("Occupation distribution", "occupation_distribution"),
        ("Genres per movie", "genres_per_movie"),
        ("Ratings per user", "ratings_per_user"),
        ("Ratings per movie (including zero)", "ratings_per_movie"),
    ]

    for title, key in subgroups:
        print_section(title, stats[key])

    return stats


def inspect_activity(ratings: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # Timestamp is the rating event time, not the viewing time.
    # Use UTC calendar days for reproducibility.
    events = ratings.sort_values(["userId", "timestamp"]).copy()
    events["rated_at"] = pd.to_datetime(events["timestamp"], unit="s", utc=True)
    events["day"] = events["rated_at"].dt.floor("D")
    events["high_rating"] = events["rating"].ge(4)
    events["gap_seconds"] = events.groupby("userId")["timestamp"].diff()

    # Count all events sharing the same second within each user's history.
    events["same_second"] = events.duplicated(
        ["userId", "timestamp"],
        keep=False,
    )

    grouped = events.groupby("userId")

    activity = grouped.agg(
        ratings=("rating", "size"),
        high_ratings=("high_rating", "sum"),
        mean_rating=("rating", "mean"),
        distinct_ratings=("rating", "nunique"),
        distinct_timestamps=("timestamp", "nunique"),
        same_second_ratings=("same_second", "sum"),
        first_rating=("rated_at", "min"),
        last_rating=("rated_at", "max"),
        median_gap_seconds=("gap_seconds", "median"),
    )
    activity["rating_std"] = grouped["rating"].std(ddof=0)

    daily = events.groupby(["userId", "day"], sort=True).size()
    daily_grouped = daily.groupby(level="userId")

    activity["active_days"] = daily_grouped.size()
    activity["max_ratings_per_day"] = daily_grouped.max()
    activity["first_day_ratings"] = daily_grouped.first()
    activity["max_ratings_per_second"] = (
        events.groupby(["userId", "timestamp"]).size().groupby(level="userId").max()
    )
    activity["span_days"] = (
        activity["last_rating"] - activity["first_rating"]
    ).dt.total_seconds() / 86_400

    activity["mean_ratings_per_active_day"] = (
        activity["ratings"] / activity["active_days"]
    )
    activity["peak_day_share"] = activity["max_ratings_per_day"] / activity["ratings"]
    activity["first_day_share"] = activity["first_day_ratings"] / activity["ratings"]
    activity["same_second_share"] = activity["same_second_ratings"] / activity["ratings"]
    activity["high_rating_share"] = activity["high_ratings"] / activity["ratings"]

    # Descriptive thresholds only. No users or ratings are excluded.
    overview = {
        "time_zone": "UTC",
        "first_rating": events["rated_at"].min().isoformat(),
        "last_rating": events["rated_at"].max().isoformat(),
        "calendar_days_with_ratings": int(events["day"].nunique()),
        "active_user_days": len(daily),
        "users_with_one_active_day": int(activity["active_days"].eq(1).sum()),
        "users_with_at_least_50_ratings_in_a_day": int(
            activity["max_ratings_per_day"].ge(50).sum()
        ),
        "users_with_at_least_100_ratings_in_a_day": int(
            activity["max_ratings_per_day"].ge(100).sum()
        ),
        "users_with_at_least_500_ratings_in_a_day": int(
            activity["max_ratings_per_day"].ge(500).sum()
        ),
        "users_with_1000_or_more_ratings": int(activity["ratings"].ge(1000).sum()),
        "users_with_at_least_half_ratings_on_peak_day": int(
            activity["peak_day_share"].ge(0.5).sum()
        ),
        "users_with_repeated_timestamps": int(
            activity["same_second_ratings"].gt(0).sum()
        ),
        "ratings_sharing_timestamp_with_same_user": int(
            events["same_second"].sum()
        ),
        "users_with_only_one_rating_value": int(activity["distinct_ratings"].eq(1).sum()),
    }

    print_section("Temporal activity overview", overview)

    metrics = [
        "active_days",
        "span_days",
        "mean_ratings_per_active_day",
        "max_ratings_per_day",
        "median_gap_seconds",
        "max_ratings_per_second",
        "peak_day_share",
        "first_day_share",
        "same_second_share",
        "high_rating_share",
        "rating_std",
    ]

    metric_stats = {key: distribution(activity[key]) for key in metrics}

    print("\n=== Temporal activity distributions ===")
    print(pd.DataFrame(metric_stats).T.round(4).to_string())

    profile_columns = [
        "ratings",
        "active_days",
        "span_days",
        "max_ratings_per_day",
        "peak_day_share",
        "first_day_share",
        "max_ratings_per_second",
        "median_gap_seconds",
        "high_rating_share",
        "rating_std",
    ]

    print("\n=== TOP 15 users by total ratings ===")
    print(
        activity.sort_values("ratings", ascending=False)
        .head(15)[profile_columns].round(4).to_string()
    )

    print("\n=== TOP 15 users by maximum daily ratings ===")
    print(
        activity.sort_values(
            ["max_ratings_per_day", "ratings"],
            ascending=False,
        ).head(15)[profile_columns].round(4).to_string()
    )

    print("\n=== Users with at least 1,000 ratings ===")
    print(
        activity.loc[activity["ratings"].ge(1000), profile_columns]
        .sort_values("ratings", ascending=False).round(4).to_string()
    )

    return activity, {
        "overview": overview,
        "distributions": metric_stats,
        "daily_rating_counts": {
            day.strftime("%Y-%m-%d"): int(count)
            for day, count in events.groupby("day").size().items()
        },
    }


def main() -> None:
    prepare_dataset()

    print(f"\nDataset location: {SOURCE_DIR}")

    movies, users, ratings = load_dataset()
    stats = inspect_dataset(movies, users, ratings)
    activity, activity_stats = inspect_activity(ratings)

    stats["source_url"] = SOURCE_URL
    stats["source_sha256"] = {
        name: file_sha256(SOURCE_DIR / name) for name in SOURCE_FILES
    }
    stats["temporal_activity"] = activity_stats

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    activity.to_csv(ACTIVITY_FILE, encoding="utf-8")
    STATISTICS_FILE.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    print(f"\nStatistics saved to: {STATISTICS_FILE}")
    print(f"User activity saved to: {ACTIVITY_FILE}")


if __name__ == "__main__":
    main()
