MATCH (u:Variable {dataset_id: $dataset_id})-[r:CAUSES]-(v:Variable {dataset_id: $dataset_id})
WHERE (u.uid IN $up_uids OR u.uid IN $down_uids)
  AND ($exclude_out_uid = '' OR startNode(r).uid <> $exclude_out_uid)
  AND ($exclude_in_uid = '' OR endNode(r).uid <> $exclude_in_uid)
  AND (size($pbd_causal_uids) = 0 OR NOT (startNode(r).uid = $pbd_x_uid AND endNode(r).uid IN $pbd_causal_uids))
WITH u, v, r,
     (startNode(r).uid = v.uid) AS v_is_parent,
     (startNode(r).uid = u.uid) AS v_is_child
WHERE (u.uid IN $up_uids AND NOT (u.uid IN $z_uids))
   OR (u.uid IN $down_uids AND v_is_child AND NOT (u.uid IN $z_uids))
   OR (u.uid IN $down_uids AND v_is_parent AND (u.uid IN $z_anc_uids))
RETURN DISTINCT u.uid AS from_uid,
                u.name AS from_name,
                v.uid AS to_uid,
                v.name AS to_name,
                CASE WHEN v_is_parent THEN 'UP' ELSE 'DOWN' END AS next_dir,
                startNode(r).name AS edge_src,
                endNode(r).name AS edge_dst