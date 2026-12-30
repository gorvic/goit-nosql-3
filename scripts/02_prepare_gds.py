from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]
IMPORT_DIR = ROOT_DIR / "import"

MIN_RATING = 4
MIN_MOVIE_RATINGS = 20
MAX_RELATIONSHIPS = 50_000
BLOCK_SIZE = 256


def build_rating_matrix(
    ratings: pd.DataFrame,
    user_ids: np.ndarray,
    movie_ids: np.ndarray,
) -> csr_matrix:
    liked = ratings[ratings["rating"] >= MIN_RATING]

    rows = np.searchsorted(
        user_ids, liked["userId"].to_numpy()
    )
    cols = np.searchsorted(
        movie_ids, liked["movieId"].to_numpy()
    )

    return csr_matrix(
        (
            np.ones(len(liked), dtype=np.int32),
            (rows, cols),
        ),
        shape=(len(user_ids), len(movie_ids)),
        dtype=np.int32,
    )


def select_top_pairs(
    sources: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.lexsort(
        (targets, sources, -weights)
    )[:MAX_RELATIONSHIPS]

    return sources[order], targets[order], weights[order]


def build_relationships(
    matrix: csr_matrix,
    node_ids: np.ndarray,
    output_file: Path,
    title: str,
    id_column: str,
) -> None:
    started_at = perf_counter()

    matrix_t = matrix.T.tocsr()
    node_count = matrix.shape[0]

    best_sources = np.empty(0, dtype=np.int64)
    best_targets = np.empty(0, dtype=np.int64)
    best_weights = np.empty(0, dtype=np.int32)

    candidate_count = 0
    weight_sum = 0

    print(f"\n=== {title} ===")
    print(f"Matrix shape: {matrix.shape}")
    print(f"Non-zero elements: {matrix.nnz:,}")

    for start in tqdm(
        range(0, node_count, BLOCK_SIZE),
        desc="Computing similarities",
    ):
        stop = min(start + BLOCK_SIZE, node_count)

        # Compute shared positive ratings for a block of nodes
        block = (matrix[start:stop] @ matrix_t).tocoo()

        rows = block.row + start
        cols = block.col

        # Exclude self-loops and duplicated symmetric pairs
        mask = rows < cols

        sources = node_ids[rows[mask]]
        targets = node_ids[cols[mask]]
        weights = block.data[mask]

        candidate_count += len(weights)
        weight_sum += int(weights.sum(dtype=np.int64))

        # Keep only the strongest relationships from this block
        sources, targets, weights = select_top_pairs(
            sources, targets, weights
        )

        # Update the global top relationships
        best_sources, best_targets, best_weights = select_top_pairs(
            np.concatenate((best_sources, sources)),
            np.concatenate((best_targets, targets)),
            np.concatenate((best_weights, weights)),
        )

    result = pd.DataFrame({
        f"source{id_column}": best_sources,
        f"target{id_column}": best_targets,
        "weight": best_weights,
    })

    result.to_csv(
        output_file,
        index=False,
        encoding="utf-8",
    )

    elapsed = perf_counter() - started_at

    print(f"Candidate relationships: {candidate_count:,}")
    print(f"Total candidate weight: {weight_sum:,}")
    print(f"Selected relationships: {len(result):,}")

    if not result.empty:
        print(f"Min weight: {best_weights.min():,}")
        print(f"Max weight: {best_weights.max():,}")
        print(f"Mean weight: {best_weights.mean():.2f}")

    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Output: {output_file}")
    print(f"File size: {output_file.stat().st_size / 1024**2:.2f} MiB")

    print("\nTop 10 relationships:")
    print(result.head(10).to_string(index=False))


def main() -> None:
    ratings = pd.read_csv(
        IMPORT_DIR / "ratings.csv",
        usecols=["userId", "movieId", "rating"],
    )

    users = pd.read_csv(
        IMPORT_DIR / "users.csv",
        usecols=["userId"],
    )

    movies = pd.read_csv(
        IMPORT_DIR / "movies.csv",
        usecols=["movieId"],
    )

    user_ids = np.sort(users["userId"].unique())
    movie_ids = np.sort(movies["movieId"].unique())

    if ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("Duplicate user-movie ratings found")

    if not ratings["userId"].isin(user_ids).all():
        raise ValueError("Unknown user IDs found")

    if not ratings["movieId"].isin(movie_ids).all():
        raise ValueError("Unknown movie IDs found")

    if not ratings["rating"].between(1, 5).all():
        raise ValueError("Invalid ratings found")

    print("=== Source data ===")
    print(f"Users: {len(user_ids):,}")
    print(f"Movies: {len(movie_ids):,}")
    print(f"Ratings: {len(ratings):,}")
    print(f"Minimum positive rating: {MIN_RATING}")
    print(f"Relationship limit: {MAX_RELATIONSHIPS:,}")
    print(f"Block size: {BLOCK_SIZE}")

    matrix = build_rating_matrix(
        ratings, user_ids, movie_ids
    )

    print(f"Rating matrix shape: {matrix.shape}")
    print(f"Positive ratings: {matrix.nnz:,}")
    print(
        f"Matrix density: "
        f"{matrix.nnz / np.prod(matrix.shape):.4%}"
    )

    # Movie eligibility is based on all ratings,
    # not only positive ratings
    movie_rating_counts = (
        ratings.groupby("movieId")
        .size()
        .reindex(movie_ids, fill_value=0)
        .to_numpy()
    )

    eligible_movies = (
        movie_rating_counts > MIN_MOVIE_RATINGS
    )

    print(f"Eligible movies: {eligible_movies.sum():,}")

    # A.T @ A — movie-to-movie relationships
    build_relationships(
        matrix=matrix[:, eligible_movies].T.tocsr(),
        node_ids=movie_ids[eligible_movies],
        output_file=IMPORT_DIR / "movie_co_rated.csv",
        title="Movie co-rating graph",
        id_column="MovieId",
    )

    # A @ A.T — user-to-user relationships
    build_relationships(
        matrix=matrix,
        node_ids=user_ids,
        output_file=IMPORT_DIR / "user_similarity.csv",
        title="User similarity graph",
        id_column="UserId",
    )

    print("\nStatus: Complete")


if __name__ == "__main__":
    main()
