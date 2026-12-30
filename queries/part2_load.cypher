// Part 2. MovieLens 1M graph import
// Run against a dedicated Neo4j database.

// 1. Uniqueness constraints and their backing range indexes.

CREATE CONSTRAINT user_id_unique IF NOT EXISTS
FOR (u:User)
REQUIRE u.userId IS UNIQUE;

CREATE CONSTRAINT movie_id_unique IF NOT EXISTS
FOR (m:Movie)
REQUIRE m.movieId IS UNIQUE;

CREATE CONSTRAINT genre_name_unique IF NOT EXISTS
FOR (g:Genre)
REQUIRE g.name IS UNIQUE;

CALL db.awaitIndexes(300);

SHOW INDEXES
YIELD name, type, entityType, labelsOrTypes, properties, state
RETURN name, type, entityType, labelsOrTypes, properties, state
ORDER BY name;

// 2. Import users.

LOAD CSV WITH HEADERS FROM 'file:///users.csv' AS row
MERGE (u:User {userId: toInteger(row.userId)})
SET u.gender = row.gender,
    u.age = toInteger(row.age),
    u.occupation = toInteger(row.occupation)
RETURN count(*) AS userRows;

// 3. Import movies.

LOAD CSV WITH HEADERS FROM 'file:///movies.csv' AS row
MERGE (m:Movie {movieId: toInteger(row.movieId)})
SET m.title = row.title,
    m.year = toInteger(row.year)
RETURN count(*) AS movieRows;

// 4. Import unique genres and movie-genre relationships.

LOAD CSV WITH HEADERS FROM 'file:///movies.csv' AS row
MATCH (m:Movie {movieId: toInteger(row.movieId)})
UNWIND split(row.genres, '|') AS genre
WITH m, trim(genre) AS genreName
MERGE (g:Genre {name: genreName})
MERGE (m)-[:HAS_GENRE]->(g)
RETURN count(*) AS movieGenreRows;

// 5. Import ratings in batches.
// MERGE identifies the relationship by its endpoints.
// SET preserves the original rating and Unix timestamp.
// Serial transactions avoid concurrent writes to shared endpoints.

CALL apoc.periodic.iterate(
    "LOAD CSV WITH HEADERS FROM 'file:///ratings.csv' AS row
     RETURN toInteger(row.userId) AS userId,
            toInteger(row.movieId) AS movieId,
            toInteger(row.rating) AS rating,
            toInteger(row.timestamp) AS timestamp",

    "MATCH (u:User {userId: userId})
     MATCH (m:Movie {movieId: movieId})
     MERGE (u)-[r:RATED]->(m)
     SET r.rating = rating,
         r.timestamp = timestamp",

    {
        batchSize: 10000,
        parallel: false,
        retries: 3
    }
)
YIELD batches, total, timeTaken, committedOperations,
      failedOperations, failedBatches, retries, errorMessages,
      wasTerminated, updateStatistics
CALL apoc.util.validate(
    wasTerminated OR failedBatches > 0 OR failedOperations > 0
        OR total <> 1000209 OR committedOperations <> total,
    'Ratings import incomplete: total=%s, committed=%s, errors=%s',
    [total, committedOperations, errorMessages]
)
RETURN batches, total, committedOperations, timeTaken AS seconds,
       failedOperations, failedBatches, retries, errorMessages,
       wasTerminated, updateStatistics;

// 6. Validate graph counts against the inspected source dataset.

CALL () {
    MATCH (u:User)
    RETURN count(u) AS users
}
CALL () {
    MATCH (m:Movie)
    RETURN count(m) AS movies
}
CALL () {
    MATCH (g:Genre)
    RETURN count(g) AS genres
}
CALL () {
    MATCH (:User)-[r:RATED]->(:Movie)
    RETURN count(r) AS ratings
}
CALL () {
    MATCH (:Movie)-[r:HAS_GENRE]->(:Genre)
    RETURN count(r) AS movieGenres
}
CALL apoc.util.validate(
    users <> 6040 OR movies <> 3883 OR genres <> 18
        OR ratings <> 1000209 OR movieGenres <> 6408,
    'Unexpected graph counts: users=%s, movies=%s, genres=%s, ratings=%s, movieGenres=%s',
    [users, movies, genres, ratings, movieGenres]
)
RETURN users, movies, genres, ratings, movieGenres,
       users + movies + genres AS totalNodes,
       ratings + movieGenres AS totalRelationships;

// 7. Verify that no duplicate user-movie or movie-genre edges exist.
// Check each source node independently to limit aggregation memory.

MATCH (u:User)
CALL (u) {
    MATCH (u)-[r:RATED]->(m:Movie)
    RETURN count(r) - count(DISTINCT m) AS duplicates
}
WITH sum(duplicates) AS duplicateRatingRelationships
CALL apoc.util.validate(
    duplicateRatingRelationships <> 0,
    'Duplicate RATED relationships: %s',
    [duplicateRatingRelationships]
)
RETURN duplicateRatingRelationships;

MATCH (m:Movie)
CALL (m) {
    MATCH (m)-[r:HAS_GENRE]->(g:Genre)
    RETURN count(r) - count(DISTINCT g) AS duplicates
}
WITH sum(duplicates) AS duplicateGenreRelationships
CALL apoc.util.validate(
    duplicateGenreRelationships <> 0,
    'Duplicate HAS_GENRE relationships: %s',
    [duplicateGenreRelationships]
)
RETURN duplicateGenreRelationships;

// 8. Verify imported rating values and timestamps.

MATCH ()-[r:RATED]->()
WHERE r.rating IS NULL OR r.rating < 1 OR r.rating > 5
   OR r.timestamp IS NULL OR r.timestamp < 0
WITH count(r) AS invalidRatings
CALL apoc.util.validate(
    invalidRatings <> 0,
    'Invalid ratings: %s',
    [invalidRatings]
)
RETURN invalidRatings;

// 9. Check unrated movies and rating distribution.

MATCH (m:Movie)
WHERE NOT EXISTS {
    MATCH (:User)-[:RATED]->(m)
}
WITH count(m) AS moviesWithoutRatings
CALL apoc.util.validate(
    moviesWithoutRatings <> 177,
    'Unexpected number of unrated movies: %s',
    [moviesWithoutRatings]
)
RETURN moviesWithoutRatings;

MATCH ()-[r:RATED]->()
RETURN r.rating AS rating, count(r) AS ratings
ORDER BY rating;

// 10. Show a small sample of the imported graph.

MATCH (u:User {userId: 1})-[r:RATED]->(m:Movie)-[:HAS_GENRE]->(g:Genre)
WITH u, r, m, collect(g.name) AS genres
RETURN u.userId AS userId,
       m.movieId AS movieId,
       m.title AS title,
       m.year AS year,
       r.rating AS rating,
       r.timestamp AS timestamp,
       genres
ORDER BY movieId
LIMIT 10;

