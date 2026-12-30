// Part 3. MovieLens 1M graph queries

// Query 1. Highly rated thrillers

MATCH (:Genre {name: 'Thriller'})<-[:HAS_GENRE]-(m:Movie)<-[r:RATED]-(:User)
WITH m, avg(r.rating) AS avgRating, count(r) AS ratingCount
WHERE avgRating > 4.0
RETURN
  m.movieId AS movieId,
  m.title AS title,
  m.year AS year,
  round(avgRating, 3) AS avgRating,
  ratingCount
ORDER BY avgRating DESC, ratingCount DESC, movieId;

// Query 2. Users with more than 50 five-star ratings

MATCH (u:User)-[r:RATED]->(:Movie)
WHERE r.rating = 5
WITH u, count(r) AS fiveStarCount
WHERE fiveStarCount > 50
RETURN u.userId AS userId, fiveStarCount
ORDER BY fiveStarCount DESC, userId;

// Query 3. Common highly rated movies

MATCH
  (u1:User {userId: 1})-[r1:RATED]->(m:Movie)<-[r2:RATED]-(u2:User {userId: 2})
WHERE r1.rating >= 4 AND r2.rating >= 4
RETURN
  m.movieId AS movieId,
  m.title AS title,
  m.year AS year,
  r1.rating AS user1Rating,
  r2.rating AS user2Rating
ORDER BY m.title, m.movieId;

// Query 4. Average rating by genre

MATCH (:User)-[r:RATED]->(m:Movie)-[:HAS_GENRE]->(g:Genre)
WITH
  g,
  avg(r.rating) AS avgRating,
  count(r) AS ratingCount,
  count(DISTINCT m) AS movieCount
ORDER BY avgRating DESC, ratingCount DESC, g.name
RETURN
  g.name AS genre,
  round(avgRating, 4) AS avgRating,
  ratingCount,
  movieCount;

// Query 5A. Recommendations based on common highly rated movies

MATCH
  (target:User {userId: 1})-[r1:RATED]->(shared:Movie)<-[r2:RATED]-(peer:User)
WHERE peer <> target AND r1.rating >= 4 AND r2.rating >= 4

WITH target, peer, count(shared) AS commonLikes
WHERE commonLikes >= 3
ORDER BY commonLikes DESC, peer.userId
LIMIT 20

MATCH (peer)-[r:RATED]->(m:Movie)
WHERE
  r.rating >= 4 AND
  NOT EXISTS {
    MATCH (target)-[:RATED]->(m)
  }

WITH
  m,
  count(*) AS supportingUsers,
  avg(r.rating) AS avgRating,
  sum(commonLikes) AS score
ORDER BY score DESC, supportingUsers DESC, avgRating DESC, m.movieId
LIMIT 10

RETURN
  m.movieId AS movieId,
  m.title AS title,
  m.year AS year,
  supportingUsers,
  round(avgRating, 3) AS avgRating,
  score;

// Query 5B. Recommendations based on Jaccard similarity

MATCH (target:User {userId: 1})-[r:RATED]->(:Movie)
WHERE r.rating >= 4

WITH target, count(r) AS targetLikes

MATCH (target)-[r1:RATED]->(shared:Movie)<-[r2:RATED]-(peer:User)
WHERE peer <> target AND r1.rating >= 4 AND r2.rating >= 4

WITH target, targetLikes, peer, count(shared) AS commonLikes
WHERE commonLikes >= 3

CALL (peer) {
  MATCH (peer)-[r:RATED]->(:Movie)
  WHERE r.rating >= 4
  RETURN count(r) AS peerLikes
}

WITH
  target,
  peer,
  commonLikes,
  toFloat(commonLikes) / (targetLikes + peerLikes - commonLikes) AS similarity
ORDER BY similarity DESC, commonLikes DESC, peer.userId
LIMIT 20

MATCH (peer)-[r:RATED]->(m:Movie)
WHERE
  r.rating >= 4 AND
  NOT EXISTS {
    MATCH (target)-[:RATED]->(m)
  }

WITH
  m,
  count(*) AS supportingUsers,
  avg(r.rating) AS avgRating,
  sum(similarity) AS score
ORDER BY score DESC, supportingUsers DESC, avgRating DESC, m.movieId
LIMIT 10

RETURN
  m.movieId AS movieId,
  m.title AS title,
  m.year AS year,
  supportingUsers,
  round(avgRating, 3) AS avgRating,
  round(score, 6) AS score;

// Query 6A. Shortest path between two users

MATCH
  p = SHORTESTPATH ((u1:User {userId: 1})-[:RATED*1..6]-(u2:User {userId: 2}))

RETURN
  p AS path,
  length(p) AS hops,
  [
    n IN nodes(p)
    | CASE
      WHEN n:User THEN 'User ' + toString(n.userId)
      ELSE n.title
    END
  ] AS chain;

// Query 6B. Shortest path without directly shared movies

MATCH (u1:User {userId: 1})-[:RATED]->(:Movie)<-[:RATED]-(direct:User)

WITH u1, collect(DISTINCT direct.userId) AS directlyConnectedUsers

MATCH (u2:User)
WHERE u2 <> u1 AND NOT (u2.userId IN directlyConnectedUsers)

WITH u1, u2
ORDER BY u2.userId
LIMIT 1

MATCH p = SHORTESTPATH ((u1)-[:RATED*1..6]-(u2))

RETURN
  u1.userId AS sourceUserId,
  u2.userId AS targetUserId,
  length(p) AS hops,
  p AS path,
  [
    n IN nodes(p)
    | CASE
      WHEN n:User THEN 'User ' + toString(n.userId)
      ELSE n.title
    END
  ] AS chain;
