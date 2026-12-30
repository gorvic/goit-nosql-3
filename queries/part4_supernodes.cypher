// Part 4. Supernodes and denormalization
// Run after part2_load.cypher.

// 1. Degree distribution by node type.
CALL () {
  MATCH (u:User)
  RETURN 'User' AS nodeType, COUNT { (u)-[:RATED]->() } AS degree

    UNION ALL
  MATCH (m:Movie)
  RETURN
    'Movie' AS nodeType,
    COUNT { (m)<-[:RATED]-() } + COUNT { (m)-[:HAS_GENRE]->() } AS degree

    UNION ALL
  MATCH (g:Genre)
  RETURN 'Genre' AS nodeType, COUNT { (g)<-[:HAS_GENRE]-() } AS degree
}

RETURN
  nodeType,
  count(*) AS nodeCount,
  min(degree) AS minDegree,
  round(avg(degree), 2) AS avgDegree,
  percentileCont(degree, 0.50) AS medianDegree,
  percentileCont(degree, 0.95) AS p95,
  percentileCont(degree, 0.99) AS p99,
  max(degree) AS maxDegree
ORDER BY nodeType;

// 2. Top 10 users by degree.

MATCH (u:User)
WITH u, COUNT { (u)-[:RATED]->() } AS degree
RETURN u.userId AS userId, degree
ORDER BY degree DESC, userId
LIMIT 10;

// 3. Top 10 movies by degree.

MATCH (m:Movie)
WITH
  m,
  COUNT { (m)<-[:RATED]-() } AS ratingDegree,
  COUNT { (m)-[:HAS_GENRE]->() } AS genreDegree
RETURN
  m.movieId AS movieId,
  m.title AS title,
  ratingDegree,
  genreDegree,
  ratingDegree + genreDegree AS totalDegree
ORDER BY totalDegree DESC, movieId
LIMIT 10;

// 4. Genre nodes by degree.

MATCH (g:Genre)
RETURN g.name AS genre, COUNT { (g)<-[:HAS_GENRE]-() } AS degree
ORDER BY degree DESC, genre;

// 5. Select a movie with a typical number of ratings.

MATCH (m:Movie)
WITH m, COUNT { (m)<-[:RATED]-() } AS ratingDegree
ORDER BY ratingDegree, m.movieId
WITH
  collect({movieId: m.movieId, title: m.title, ratingDegree: ratingDegree}) AS movies
RETURN movies[toInteger(size(movies) / 2)] AS typicalMovie;

// 6. Baseline: rating statistics for a high-degree and a typical movie.
// The original RATED relationships are read even on subsequent runs.

PROFILE
MATCH (m:Movie {movieId: 2858})<-[r:RATED]-(:User)
RETURN m.title AS title, count(r) AS ratingCount, avg(r.rating) AS avgRating;

PROFILE
MATCH (m:Movie {movieId: 1629})<-[r:RATED]-(:User)
RETURN m.title AS title, count(r) AS ratingCount, avg(r.rating) AS avgRating;

// 7. Baseline: rating statistics for high- and low-degree genres.

PROFILE
MATCH (:Genre {name: 'Drama'})<-[:HAS_GENRE]-(m:Movie)<-[r:RATED]-(:User)
RETURN count(r) AS ratingCount, avg(r.rating) AS avgRating;

PROFILE
MATCH (:Genre {name: 'Film-Noir'})<-[:HAS_GENRE]-(m:Movie)<-[r:RATED]-(:User)
RETURN count(r) AS ratingCount, avg(r.rating) AS avgRating;

// 8. Materialize rating statistics.
// Recompute from the source relationships to keep this step idempotent.

MATCH (m:Movie)
OPTIONAL MATCH (m)<-[r:RATED]-(:User)
WITH m, count(r) AS ratingCount, coalesce(sum(r.rating), 0) AS ratingSum
SET m.ratingCount = ratingCount, m.ratingSum = ratingSum
RETURN
  count(m) AS updatedMovies,
  sum(ratingCount) AS totalRatings,
  sum(ratingSum) AS totalRatingSum;

// 9. Validate the materialized properties for every movie.

MATCH (m:Movie)
OPTIONAL MATCH (m)<-[r:RATED]-(:User)
WITH m, count(r) AS actualCount, coalesce(sum(r.rating), 0) AS actualSum
WHERE
  m.ratingCount IS NULL OR
  m.ratingSum IS NULL OR
  m.ratingCount <> actualCount OR
  m.ratingSum <> actualSum
RETURN count(m) AS mismatchedMovies;

// 10. Optimized: movie statistics without traversing RATED relationships.

PROFILE
MATCH (m:Movie {movieId: 2858})
RETURN
  m.title AS title,
  m.ratingCount AS ratingCount,
  CASE
    WHEN m.ratingCount > 0 THEN toFloat(m.ratingSum) / m.ratingCount
    ELSE null
  END AS avgRating;

PROFILE
MATCH (m:Movie {movieId: 1629})
RETURN
  m.title AS title,
  m.ratingCount AS ratingCount,
  CASE
    WHEN m.ratingCount > 0 THEN toFloat(m.ratingSum) / m.ratingCount
    ELSE null
  END AS avgRating;

// 11. Optimized: weighted genre averages using movie-level statistics.

PROFILE
MATCH (:Genre {name: 'Drama'})<-[:HAS_GENRE]-(m:Movie)
WITH sum(m.ratingCount) AS ratingCount, sum(m.ratingSum) AS ratingSum
RETURN
  ratingCount,
  CASE
    WHEN ratingCount > 0 THEN toFloat(ratingSum) / ratingCount
    ELSE null
  END AS avgRating;

PROFILE
MATCH (:Genre {name: 'Film-Noir'})<-[:HAS_GENRE]-(m:Movie)
WITH sum(m.ratingCount) AS ratingCount, sum(m.ratingSum) AS ratingSum
RETURN
  ratingCount,
  CASE
    WHEN ratingCount > 0 THEN toFloat(ratingSum) / ratingCount
    ELSE null
  END AS avgRating;