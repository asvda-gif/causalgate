MATCH (a:Variable {dataset_id: $dataset_id, observed: true}),
      (b:Variable {dataset_id: $dataset_id, observed: true})
WHERE a.uid < b.uid
  AND NOT EXISTS { (a)-[:CAUSES]-(b) }
RETURN a.uid AS a_uid, a.name AS a_name, b.uid AS b_uid, b.name AS b_name
ORDER BY a.name, b.name