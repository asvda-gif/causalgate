MATCH (s:Variable {dataset_id: $dataset_id})-[:CAUSES*0..12]->(d:Variable {dataset_id: $dataset_id})
WHERE s.uid IN $source_uids
RETURN DISTINCT d.uid AS uid, d.name AS name, d.observed AS observed