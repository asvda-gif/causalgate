MATCH (d:Dataset)
SEARCH d IN (FULLTEXT INDEX dataset_ft FOR $query LIMIT $limit) SCORE AS score
OPTIONAL MATCH (d)-[:CONTAINS]->(v:Variable {observed: true})
RETURN d.id AS dataset_id,
       d.title AS title,
       d.archetype AS archetype,
       d.verification_status AS verification_status,
       round(score, 4) AS score,
       collect(DISTINCT v.name) AS observed_variables
ORDER BY score DESC