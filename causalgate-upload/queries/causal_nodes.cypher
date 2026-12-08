MATCH (x:Variable {uid: $x_uid})-[:CAUSES*1..12]->(c:Variable {dataset_id: $dataset_id})-[:CAUSES*0..12]->(y:Variable {uid: $y_uid})
WHERE c.uid <> $x_uid
RETURN DISTINCT c.uid AS uid, c.name AS name