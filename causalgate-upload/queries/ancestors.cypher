MATCH p = (a:Variable {dataset_id: $dataset_id})-[:CAUSES*0..12]->(t:Variable {dataset_id: $dataset_id})
WHERE t.uid IN $target_uids
  AND ($exclude_out_uid = '' OR ALL(r IN relationships(p) WHERE startNode(r).uid <> $exclude_out_uid))
  AND ($exclude_in_uid = '' OR ALL(r IN relationships(p) WHERE endNode(r).uid <> $exclude_in_uid))
  AND (size($pbd_causal_uids) = 0 OR ALL(r IN relationships(p) WHERE NOT (startNode(r).uid = $pbd_x_uid AND endNode(r).uid IN $pbd_causal_uids)))
RETURN DISTINCT a.uid AS uid, a.name AS name, a.observed AS observed