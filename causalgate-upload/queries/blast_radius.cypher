MATCH (d:Dataset {id: $dataset_id})-[:HAS_AUDIT]->(ar:AuditRecord)-[:AUDITS]->(ap:AnalysisPlan)
OPTIONAL MATCH (ap)-[:CONTROLS_FOR]->(c:Variable)
RETURN ar.id AS audit_id,
       ar.script_path AS script_path,
       ar.commit_sha AS commit_sha,
       ar.status AS previous_status,
       ar.computed_effect AS computed_effect,
       ap.treatment AS treatment,
       ap.outcome AS outcome,
       collect(DISTINCT c.name) AS controls
ORDER BY ar.id