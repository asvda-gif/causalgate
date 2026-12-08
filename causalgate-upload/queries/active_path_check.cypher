MATCH p = (x:Variable {uid: $x_uid})-[:CAUSES*1..12]-(y:Variable {uid: $y_uid})
WITH nodes(p) AS ns, relationships(p) AS rs
WHERE ALL(i IN range(0, size(ns) - 1) WHERE ALL(j IN range(i + 1, size(ns) - 1) WHERE ns[i].uid <> ns[j].uid))
  AND ($exclude_out_uid = '' OR ALL(r IN rs WHERE startNode(r).uid <> $exclude_out_uid))
  AND ($exclude_in_uid = '' OR ALL(r IN rs WHERE endNode(r).uid <> $exclude_in_uid))
  AND (size($pbd_causal_uids) = 0 OR ALL(r IN rs WHERE NOT (startNode(r).uid = $pbd_x_uid AND endNode(r).uid IN $pbd_causal_uids)))
  AND ALL(k IN range(1, size(ns) - 2) WHERE
    CASE
      WHEN endNode(rs[k - 1]).uid = ns[k].uid AND endNode(rs[k]).uid = ns[k].uid
        THEN ns[k].uid IN $z_anc_uids
      ELSE NOT (ns[k].uid IN $z_uids)
    END
  )
RETURN [n IN ns | n.name] AS path_nodes,
       [n IN ns | n.uid] AS path_uids,
       [r IN rs | [startNode(r).name, endNode(r).name]] AS directed_edges
LIMIT $limit