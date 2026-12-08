MATCH p = (x:Variable {uid: $x_uid})-[:CAUSES*1..12]->(y:Variable {uid: $y_uid})
WHERE NONE(n IN nodes(p) WHERE n.uid IN $avoid_uids)
RETURN [n IN nodes(p) | n.name] AS path_nodes
LIMIT 1