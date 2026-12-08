import init, { RelateDb } from "@relate/relate-wasm";
import { isWasmTrap } from "@relate/relate-wasm/trap.js";
import bundle from "../generated/bundle.json";

export interface CypherLogEntry {
  id: number;
  label: string;
  cypher: string;
  params: Record<string, unknown>;
  rowCount: number;
  ms: number;
}

type BundleDataset = (typeof bundle.datasets)[number];

let mainDb: RelateDb | null = null;
let wasmReady = false;
let logSeq = 1;
let queryLog: CypherLogEntry[] = [];

const Q = bundle.queries as Record<string, string>;

function execCypher(
  db: RelateDb,
  label: string,
  cypher: string,
  params: Record<string, unknown> = {},
  recordLog = true
): Array<Record<string, any>> {
  const t0 = performance.now();
  const raw = db.execute(cypher, JSON.stringify(params));
  const ms = Number((performance.now() - t0).toFixed(2));
  const parsed = JSON.parse(raw);
  if (parsed.error) {
    throw new Error(`Relate Cypher error in [${label}]: ${parsed.error}`);
  }
  const rows: Array<Record<string, any>> = Array.isArray(parsed.rows)
    ? parsed.rows.map((r: any) => {
        if (Array.isArray(r) && Array.isArray(parsed.columns)) {
          const obj: Record<string, any> = {};
          parsed.columns.forEach((col: string, idx: number) => {
            obj[col] = r[idx];
          });
          return obj;
        }
        return r;
      })
    : [];

  if (recordLog) {
    queryLog.unshift({
      id: logSeq++,
      label,
      cypher,
      params,
      rowCount: rows.length,
      ms,
    });
    if (queryLog.length > 40) queryLog = queryLog.slice(0, 40);
  }
  return rows;
}

function seedDatasetIntoDb(db: RelateDb, ds: BundleDataset, overrideEdges?: string[][], overrideId?: string) {
  const dsId = overrideId ?? ds.id;
  execCypher(
    db,
    `seed:${dsId}`,
    `CREATE (:Dataset {id: $id, title: $title, archetype: $archetype, description: $description})`,
    { id: dsId, title: ds.title, archetype: ds.archetype, description: ds.description },
    false
  );
  execCypher(
    db,
    `seed_vars:${dsId}`,
    `UNWIND $vars AS v
     MATCH (d:Dataset {id: $ds})
     CREATE (node:Variable {uid: v.uid, dataset_id: $ds, name: v.name, observed: v.observed, role: v.role})
     CREATE (d)-[:CONTAINS]->(node)`,
    {
      ds: dsId,
      vars: ds.variables.map((v) => ({
        uid: `${dsId}:${v.name}`,
        name: v.name,
        observed: v.observed,
        role: v.role,
      })),
    },
    false
  );
  const edges = overrideEdges ?? ds.edges;
  if (edges.length > 0) {
    execCypher(
      db,
      `seed_edges:${dsId}`,
      `UNWIND $edges AS e
       MATCH (a:Variable {uid: e.s}), (b:Variable {uid: e.d})
       CREATE (a)-[:CAUSES]->(b)`,
      {
        edges: edges.map(([s, d]) => ({ s: `${dsId}:${s}`, d: `${dsId}:${d}` })),
      },
      false
    );
  }
  for (const audit of ds.audits) {
    execCypher(
      db,
      `seed_audit:${audit.audit_id}`,
      `MATCH (d:Dataset {id: $ds})
       CREATE (ar:AuditRecord {id: $aid, dataset_id: $ds, script_path: $sp, commit_sha: $sha, status: $st, computed_effect: $eff})
       CREATE (ap:AnalysisPlan {id: $pid, dataset_id: $ds, treatment: $trt, outcome: $out})
       CREATE (d)-[:HAS_AUDIT]->(ar)-[:AUDITS]->(ap)
       WITH ap
       UNWIND $c_uids AS cu
       MATCH (v:Variable {uid: cu})
       CREATE (ap)-[:CONTROLS_FOR]->(v)`,
      {
        ds: dsId,
        aid: audit.audit_id,
        pid: `plan_${audit.audit_id}`,
        sp: audit.script_path,
        sha: audit.commit_sha,
        st: audit.status,
        eff: audit.computed_effect,
        trt: audit.treatment,
        out: audit.outcome,
        c_uids: audit.controls.map((c: string) => `${dsId}:${c}`),
      },
      false
    );
  }
}

async function ensureDb(): Promise<RelateDb> {
  if (!wasmReady) {
    await init();
    wasmReady = true;
  }
  if (!mainDb) {
    const db = new RelateDb();
    for (const ds of bundle.datasets) {
      seedDatasetIntoDb(db, ds);
    }
    mainDb = db;
  }
  return mainDb;
}

function uid(dsId: string, name: string) {
  return `${dsId}:${name}`;
}

function formatWitness(nodes: string[], edges: string[][]): string {
  if (!nodes.length) return "";
  const parts = [nodes[0]];
  for (let i = 0; i < edges.length; i++) {
    const [src, dst] = edges[i];
    const a = nodes[i], b = nodes[i + 1];
    parts.push(src === a && dst === b ? "->" : src === b && dst === a ? "<-" : "--");
    parts.push(b);
  }
  return parts.join(" ");
}

function checkDSep(
  db: RelateDb,
  datasetId: string,
  x: string,
  y: string,
  z: string[],
  opts: { excludeOut?: string; pbdX?: string; pbdCausalUids?: string[]; limit?: number; log?: boolean } = {}
) {
  const xUid = uid(datasetId, x);
  const yUid = uid(datasetId, y);
  const zUids = z.filter((v) => v !== x && v !== y).map((v) => uid(datasetId, v));
  const zUidSet = new Set(zUids);
  const excludeOutUid = opts.excludeOut ? uid(datasetId, opts.excludeOut) : "";
  const pbdXUid = opts.pbdX ? uid(datasetId, opts.pbdX) : "";
  const pbdCausalUids = opts.pbdCausalUids ?? [];
  const limit = opts.limit ?? 3;
  const doLog = opts.log ?? true;

  let zAncUids: string[] = [];
  if (zUids.length > 0) {
    const ancRows = execCypher(
      db,
      "ancestors.cypher",
      Q.ancestors,
      {
        dataset_id: datasetId,
        target_uids: zUids,
        exclude_out_uid: excludeOutUid,
        exclude_in_uid: "",
        pbd_x_uid: pbdXUid,
        pbd_causal_uids: pbdCausalUids,
      },
      doLog
    );
    zAncUids = ancRows.map((r) => r.uid);
  }

  const visited = new Set<string>([`${xUid}|UP`, `${xUid}|DOWN`]);
  const parent = new Map<string, { pUid: string; pDir: string; pName: string; eSrc: string; eDst: string }>();
  let upFrontier: string[] = [xUid];
  let downFrontier: string[] = [];
  const witnesses: string[] = [];
  const witnessNodeSets: string[][] = [];
  const seen = new Set<string>();

  const reconstruct = (fUid: string, fDir: string, fName: string, tName: string, eSrc: string, eDst: string) => {
    const nodes = [tName, fName];
    const edges = [[eSrc, eDst]];
    let cur = `${fUid}|${fDir}`;
    let guard = 0;
    while (parent.has(cur) && guard < 48) {
      guard++;
      const p = parent.get(cur)!;
      nodes.push(p.pName);
      edges.push([p.eSrc, p.eDst]);
      cur = `${p.pUid}|${p.pDir}`;
    }
    nodes.reverse();
    edges.reverse();
    return { nodes, edges };
  };

  while ((upFrontier.length > 0 || downFrontier.length > 0) && witnesses.length < limit) {
    const upSet = new Set(upFrontier);
    const rows = execCypher(
      db,
      "bayes_ball_step.cypher",
      Q.bayes_ball_step,
      {
        dataset_id: datasetId,
        up_uids: upFrontier,
        down_uids: downFrontier,
        z_uids: zUids,
        z_anc_uids: zAncUids,
        exclude_out_uid: excludeOutUid,
        exclude_in_uid: "",
        pbd_x_uid: pbdXUid,
        pbd_causal_uids: pbdCausalUids,
      },
      doLog
    );

    const nextUp: string[] = [];
    const nextDown: string[] = [];
    for (const r of rows) {
      const fDir = upSet.has(r.from_uid) && !zUidSet.has(r.from_uid) ? "UP" : "DOWN";
      if (r.to_uid === yUid) {
        const path = reconstruct(r.from_uid, fDir, r.from_name, r.to_name, r.edge_src, r.edge_dst);
        const w = formatWitness(path.nodes, path.edges);
        if (!seen.has(w)) {
          seen.add(w);
          witnesses.push(w);
          witnessNodeSets.push(path.nodes);
          if (witnesses.length >= limit) break;
        }
        continue;
      }
      const key = `${r.to_uid}|${r.next_dir}`;
      if (!visited.has(key)) {
        visited.add(key);
        parent.set(key, {
          pUid: r.from_uid,
          pDir: fDir,
          pName: r.from_name,
          eSrc: r.edge_src,
          eDst: r.edge_dst,
        });
        if (r.next_dir === "UP") nextUp.push(r.to_uid);
        else nextDown.push(r.to_uid);
      }
    }
    upFrontier = nextUp;
    downFrontier = nextDown;
  }

  return { isDSeparated: witnesses.length === 0, witnesses, witnessNodeSets };
}

function verifyAdjustment(
  db: RelateDb,
  datasetId: string,
  treatment: string,
  outcome: string,
  controls: string[],
  log = true
) {
  const xUid = uid(datasetId, treatment);
  const yUid = uid(datasetId, outcome);

  const causalRows = execCypher(
    db,
    "causal_nodes.cypher",
    Q.causal_nodes,
    { dataset_id: datasetId, x_uid: xUid, y_uid: yUid },
    log
  );
  const causalUids = causalRows.map((r) => r.uid);

  let forbiddenUids = new Set<string>();
  if (causalUids.length > 0) {
    const descRows = execCypher(
      db,
      "descendants.cypher",
      Q.descendants,
      { dataset_id: datasetId, source_uids: causalUids },
      log
    );
    forbiddenUids = new Set(descRows.map((r) => r.uid));
  }

  const forbiddenControls = controls.filter(
    (c) => forbiddenUids.has(uid(datasetId, c)) || c === treatment || c === outcome
  );

  const pbd = checkDSep(db, datasetId, treatment, outcome, controls, {
    pbdX: treatment,
    pbdCausalUids: causalUids,
    limit: 3,
    log,
  });

  // Compute canonical minimal adjustment set
  const ancXY = execCypher(
    db,
    "ancestors.cypher",
    Q.ancestors,
    {
      dataset_id: datasetId,
      target_uids: [xUid, yUid],
      exclude_out_uid: "",
      exclude_in_uid: "",
      pbd_x_uid: "",
      pbd_causal_uids: [],
    },
    false
  );
  const canonical = Array.from(
    new Set(
      ancXY
        .filter((r) => r.observed && !forbiddenUids.has(r.uid) && r.uid !== xUid && r.uid !== yUid)
        .map((r) => r.name as string)
    )
  ).sort();

  let minimal: string[] | null = null;
  if (checkDSep(db, datasetId, treatment, outcome, [], { pbdX: treatment, pbdCausalUids: causalUids, limit: 1, log: false }).isDSeparated) {
    minimal = [];
  } else if (checkDSep(db, datasetId, treatment, outcome, canonical, { pbdX: treatment, pbdCausalUids: causalUids, limit: 1, log: false }).isDSeparated) {
    let cur = [...canonical];
    let changed = true;
    while (changed) {
      changed = false;
      for (const node of canonical) {
        if (!cur.includes(node)) continue;
        const trial = cur.filter((v) => v !== node);
        if (checkDSep(db, datasetId, treatment, outcome, trial, { pbdX: treatment, pbdCausalUids: causalUids, limit: 1, log: false }).isDSeparated) {
          cur = trial;
          changed = true;
        }
      }
    }
    minimal = cur.sort();
  }

  const valid = forbiddenControls.length === 0 && pbd.isDSeparated;
  return {
    valid,
    forbiddenControls,
    openedBiasPaths: pbd.witnesses,
    witnessNodeSets: pbd.witnessNodeSets,
    minimalValidControls: minimal,
  };
}

function enumerateImpliedIndependencies(db: RelateDb, datasetId: string) {
  const pairs = execCypher(db, "non_adjacent_observed_pairs.cypher", Q.non_adjacent_observed_pairs, {
    dataset_id: datasetId,
  });
  const claims: Array<{ x: string; y: string; z: string[] }> = [];
  const untestable: Array<[string, string]> = [];

  for (const p of pairs) {
    const a: string = p.a_name;
    const b: string = p.b_name;
    const ancRows = execCypher(
      db,
      "ancestors.cypher",
      Q.ancestors,
      {
        dataset_id: datasetId,
        target_uids: [p.a_uid, p.b_uid],
        exclude_out_uid: "",
        exclude_in_uid: "",
        pbd_x_uid: "",
        pbd_causal_uids: [],
      },
      false
    );
    const candZ = Array.from(
      new Set(ancRows.filter((r) => r.observed && r.name !== a && r.name !== b).map((r) => r.name as string))
    ).sort();

    let sep: string[] | null = null;
    if (checkDSep(db, datasetId, a, b, [], { limit: 1, log: false }).isDSeparated) {
      sep = [];
    } else if (checkDSep(db, datasetId, a, b, candZ, { limit: 1, log: false }).isDSeparated) {
      let cur = [...candZ];
      for (const node of candZ) {
        const trial = cur.filter((v) => v !== node);
        if (checkDSep(db, datasetId, a, b, trial, { limit: 1, log: false }).isDSeparated) {
          cur = trial;
        }
      }
      sep = cur.sort();
    }

    if (sep !== null) claims.push({ x: a, y: b, z: sep });
    else untestable.push([a, b]);
  }
  return { claims, untestable };
}

function runEphemeralClone<T>(ds: BundleDataset, fn: (clone: RelateDb) => T, overrideEdges?: string[][]): T {
  const clone = new RelateDb();
  try {
    seedDatasetIntoDb(clone, ds, overrideEdges);
    return fn(clone);
  } finally {
    clone.free();
  }
}

self.onmessage = async (ev: MessageEvent) => {
  const { id, action, payload } = ev.data;
  try {
    const db = await ensureDb();

    if (action === "init") {
      self.postMessage({ id, ok: true, data: { ready: true, datasetCount: bundle.datasets.length }, logs: queryLog });
      return;
    }

    if (action === "verify") {
      const { datasetId, treatment, outcome, controls } = payload;
      const res = verifyAdjustment(db, datasetId, treatment, outcome, controls, true);
      self.postMessage({ id, ok: true, data: res, logs: queryLog });
      return;
    }

    if (action === "falsify_claims") {
      const { datasetId, hallucinated } = payload;
      const ds = bundle.datasets.find((d) => d.id === datasetId)!;
      if (!hallucinated) {
        const res = enumerateImpliedIndependencies(db, datasetId);
        self.postMessage({ id, ok: true, data: { ...res, edges: ds.edges }, logs: queryLog });
      } else {
        // Hallucinated agent DAG omits drug_treatment -> hospitalized (or onboarding_coaching -> support_ticket)
        const badEdges =
          datasetId === "hospital_berkson"
            ? [
                ["age", "drug_treatment"],
                ["age", "recovery_score"],
                ["drug_treatment", "recovery_score"],
                ["hospitalized", "recovery_score"],
              ]
            : ds.edges.slice(0, Math.max(1, ds.edges.length - 2));
        const res = runEphemeralClone(
          ds,
          (clone) => enumerateImpliedIndependencies(clone, datasetId),
          badEdges
        );
        self.postMessage({ id, ok: true, data: { ...res, edges: badEdges }, logs: queryLog });
      }
      return;
    }

    if (action === "blast_radius") {
      const { datasetId, addEdge } = payload as { datasetId: string; addEdge: [string, string] };
      const ds = bundle.datasets.find((d) => d.id === datasetId)!;
      const res = runEphemeralClone(ds, (clone) => {
        const audits = execCypher(clone, "blast_radius.cypher", Q.blast_radius, { dataset_id: datasetId });
        const before = new Map<string, boolean>();
        for (const a of audits) {
          before.set(
            a.audit_id,
            verifyAdjustment(clone, datasetId, a.treatment, a.outcome, a.controls, false).valid
          );
        }
        execCypher(
          clone,
          "stage_edge_revision",
          `MATCH (a:Variable {uid: $s}), (b:Variable {uid: $d}) MERGE (a)-[:CAUSES]->(b)`,
          { s: uid(datasetId, addEdge[0]), d: uid(datasetId, addEdge[1]) },
          true
        );
        return audits.map((a) => {
          const after = verifyAdjustment(clone, datasetId, a.treatment, a.outcome, a.controls, false);
          return {
            audit_id: a.audit_id,
            script_path: a.script_path,
            commit_sha: a.commit_sha,
            controls: a.controls,
            wasValid: before.get(a.audit_id),
            nowValid: after.valid,
            newlyBroken: Boolean(before.get(a.audit_id)) && !after.valid,
            newBiasPaths: after.openedBiasPaths,
          };
        });
      });
      self.postMessage({ id, ok: true, data: res, logs: queryLog });
      return;
    }

    if (action === "stress_test") {
      const { datasetId, treatment, outcome, controls } = payload;
      const ds = bundle.datasets.find((d) => d.id === datasetId)!;
      const baseline = verifyAdjustment(db, datasetId, treatment, outcome, controls, false);

      const breakingFlips: Array<{ edge: string; flipped: string; witness: string }> = [];
      for (const [src, dst] of ds.edges) {
        const flippedEdges = ds.edges.map(([a, b]) => (a === src && b === dst ? [dst, src] : [a, b]));
        runEphemeralClone(
          ds,
          (clone) => {
            const cyc = execCypher(
              clone,
              "cycle_check",
              `MATCH p = (a:Variable {uid: $s})-[:CAUSES*1..10]->(b:Variable {uid: $s}) RETURN count(p) AS c LIMIT 1`,
              { s: uid(datasetId, src) },
              false
            );
            if (cyc[0]?.c > 0) return;
            const after = verifyAdjustment(clone, datasetId, treatment, outcome, controls, false);
            if (baseline.valid && !after.valid) {
              breakingFlips.push({
                edge: `${src} -> ${dst}`,
                flipped: `${dst} -> ${src}`,
                witness: after.openedBiasPaths[0] || `Forbidden: ${after.forbiddenControls.join(", ")}`,
              });
            }
          },
          flippedEdges
        );
      }

      const obs = ds.variables.filter((v) => v.observed).map((v) => v.name);
      const pairs: Array<[string, string]> = [[treatment, outcome]];
      for (const c of controls) {
        if (c !== treatment && c !== outcome) pairs.push([treatment, c], [c, outcome]);
      }
      for (const v of obs) {
        if (v !== treatment && v !== outcome && !controls.includes(v)) pairs.push([v, outcome]);
      }

      const seenPair = new Set<string>();
      const breakingLatents: Array<{ injected: string; witness: string }> = [];
      for (const [a, b] of pairs) {
        const key = [a, b].sort().join("|");
        if (seenPair.has(key) || a === b) continue;
        seenPair.add(key);

        runEphemeralClone(ds, (clone) => {
          execCypher(
            clone,
            "inject_latent_confounder",
            `MATCH (a:Variable {uid: $a}), (b:Variable {uid: $b})
             CREATE (u:Variable {uid: $u, dataset_id: $ds, name: 'U_hyp', observed: false})
             CREATE (u)-[:CAUSES]->(a), (u)-[:CAUSES]->(b)`,
            { a: uid(datasetId, a), b: uid(datasetId, b), u: uid(datasetId, "U_hyp"), ds: datasetId },
            true
          );
          const after = verifyAdjustment(clone, datasetId, treatment, outcome, controls, false);
          if (baseline.valid && !after.valid) {
            breakingLatents.push({
              injected: `${a} <- U_hyp -> ${b}`,
              witness: after.openedBiasPaths[0] || "Unidentifiable",
            });
          }
        });
      }

      const rating = !baseline.valid
        ? "ALREADY_INVALID"
        : breakingFlips.length === 0 && breakingLatents.length <= 1
        ? "LOW_FRAGILITY"
        : breakingFlips.length <= 2
        ? "MODERATE_FRAGILITY"
        : "HIGH_FRAGILITY";

      self.postMessage({
        id,
        ok: true,
        data: { baselineValid: baseline.valid, rating, breakingFlips, breakingLatents },
        logs: queryLog,
      });
      return;
    }
  } catch (err: any) {
    if (isWasmTrap(err)) {
      mainDb = null;
      wasmReady = false;
    }
    self.postMessage({ id, ok: false, error: err?.message ?? String(err), logs: queryLog });
  }
};