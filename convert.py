from pathlib import Path
from collections.abc import Callable
import csv
import re


ROOT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = ROOT_DIR / "data" / "cache" / "ml-1m"
IMPORT_DIR = ROOT_DIR / "import"

TITLE_PATTERN = re.compile(r"^(.*?)\s*\((\d{4})\)\s*$")


def convert_movie(row: list[str]) -> tuple[int, str, int, str]:
    movie_id, raw_title, genres = row
    match = TITLE_PATTERN.fullmatch(raw_title)

    if match is None:
        raise ValueError(f"Missing release year: {raw_title}")

    title, year = match.groups()
    title = title.strip()

    if not title or not genres.strip():
        raise ValueError(f"Missing movie title or genres: {movie_id}")

    return int(movie_id), title, int(year), genres


def convert_user(row: list[str]) -> tuple[int, str, int, int]:
    user_id, gender, age, occupation, _ = row

    # Age and occupation are original MovieLens category codes.
    # The ZIP code is not required for the graph.
    return int(user_id), gender, int(age), int(occupation)


def convert_rating(row: list[str]) -> tuple[int, int, int, int]:
    user_id, movie_id, rating, timestamp = map(int, row)

    if not 1 <= rating <= 5 or timestamp < 0:
        raise ValueError(f"Invalid rating or timestamp: {row}")

    # Preserve the original Unix timestamp in seconds.
    return user_id, movie_id, rating, timestamp


def convert_file(
    source_file: str,
    target_file: str,
    columns: tuple[str, ...],
    transform: Callable[[list[str]], tuple],
    expected_count: int,
) -> int:
    source = SOURCE_DIR / source_file
    target = IMPORT_DIR / target_file
    temporary = target.with_suffix(".csv.part")
    count = 0

    try:
        with source.open("r", encoding="latin-1") as source_stream, \
                temporary.open("w", encoding="utf-8", newline="") as target_stream:
            writer = csv.writer(target_stream, lineterminator="\n")
            writer.writerow(columns)

            for line_number, line in enumerate(source_stream, start=1):
                row = line.rstrip("\r\n")

                if not row.strip():
                    continue

                try:
                    writer.writerow(transform(row.split("::")))
                except ValueError as error:
                    raise ValueError(
                        f"{source_file}, line {line_number}: {error}"
                    ) from error

                count += 1

        if count != expected_count:
            raise ValueError(
                f"{source_file}: expected {expected_count:,} records, "
                f"got {count:,}"
            )

        # Replace an existing CSV only after successful conversion.
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    size_mib = target.stat().st_size / 1024 ** 2

    print(f"{source_file:<15} -> {target_file:<15} "
          f"{count:>11,} records | {size_mib:>7.2f} MiB")

    return count


def main() -> None:
    source_files = ("movies.dat", "users.dat", "ratings.dat")

    for filename in source_files:
        if not (SOURCE_DIR / filename).is_file():
            raise FileNotFoundError(
                f"Missing source file: {SOURCE_DIR / filename}. "
                "Run scripts/00_inspect_data.py first."
            )

    IMPORT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Source: {SOURCE_DIR}")
    print(f"Destination: {IMPORT_DIR}")
    print("\n=== CSV conversion ===")

    movies = convert_file(
        "movies.dat", "movies.csv",
        ("movieId", "title", "year", "genres"),
        convert_movie, 3883,
    )

    users = convert_file(
        "users.dat","users.csv",
        ("userId", "gender", "age", "occupation"),
        convert_user, 6040,
    )

    ratings = convert_file(
        "ratings.dat","ratings.csv",
        ("userId", "movieId", "rating", "timestamp"),
        convert_rating, 1000209,
    )

    print("\n=== Conversion summary ===")
    print(f"Movies:  {movies:>11,}")
    print(f"Users:   {users:>11,}")
    print(f"Ratings: {ratings:>11,}")
    print("Encoding: UTF-8")
    print("Delimiter: comma")
    print("Status: Complete")


if __name__ == "__main__":
    main()
