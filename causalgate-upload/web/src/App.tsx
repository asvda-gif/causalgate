import { useEffect, useMemo, useRef, useState } from "react";
import bundle from "./generated/bundle.json";
import { DagSvg } from "./components/DagSvg";
import { estimateOlsBrowser, runHolmFalsificationBrowser } from "./lib/math";
import type { FilterSpec } from "./lib/math";
import type { CypherLogEntry } from "./worker/relateWorker";

type TabId = "firewall" | "falsifier" | "blast";

const REPLAY_STEPS = [
  {
    step: 1,
    short: "01 · Biased Row Filter",
    badge: "BLOCKED · COLLIDER BIAS",
    badgeClass: "pill-danger",
    tone: "danger",
    lines: [
      { text: 'sub = df[df["hospitalized"] == 1]', highlight: "danger" },
      { text: 'smf.ols("recovery_score ~ drug_treatment + age", data=sub).fit()', highlight: "none" },
    ],
    controls: ["age", "hospitalized"],
    olsControls: ["age"],
    filters: [{ column: "hospitalized", op: "==", value: 1 }] as FilterSpec[],
    note: "Filtering hospitalized == 1 opens the Berkson collider path drug_treatment -> hospitalized <- disease_severity -> recovery_score, inverting a +4.0 treatment effect negative.",
  },
  {
    step: 2,
    short: "02 · CausalGate Rewrite",
    badge: "ALLOWED · SIGN RESTORED",
    badgeClass: "pill-success",
    tone: "success",
    lines: [
      { text: "# CausalGate Verified Python (minimal backdoor set: age)", highlight: "none" },
      { text: 'smf.ols("recovery_score ~ drug_treatment + age", data=df).fit()', highlight: "success" },
    ],
    controls: ["age"],
    olsControls: ["age"],
    filters: [] as FilterSpec[],
    note: "Removing the collider filter closes the bias path. The live OLS estimate flips back to ~+4.0, matching the true structural causal effect.",
  },
  {
    step: 3,
    short: "03 · Valid CATE Filter",
    badge: "ALLOWED · 0% FALSE POSITIVE",
    badgeClass: "pill-info",
    tone: "info",
    lines: [
      { text: 'seniors = df[df["age"] >= 65]', highlight: "info" },
      { text: 'smf.ols("recovery_score ~ drug_treatment + age", data=seniors).fit()', highlight: "none" },
    ],
    controls: ["age"],
    olsControls: ["age"],
    filters: [{ column: "age", op: ">=", value: 65 }] as FilterSpec[],
    note: "Conditioning on pre-treatment age >= 65 opens zero bias paths. CausalGate approves valid subgroup CATE estimation without false-positive blocks.",
  },
];

export default function App() {
  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef(1);
  const pendingRef = useRef(new Map<number, (res: any) => void>());

  const [ready, setReady] = useState(false);
  const [tab, setTab] = useState<TabId>("firewall");
  const [datasetId, setDatasetId] = useState("hospital_berkson");
  const [controls, setControls] = useState<string[]>(["age", "hospitalized"]);
  const [olsControls, setOlsControls] = useState<string[]>(["age"]);
  const [activeFilters, setActiveFilters] = useState<FilterSpec[]>([
    { column: "hospitalized", op: "==", value: 1 },
  ]);
  const [replayIdx, setReplayIdx] = useState<number | null>(0);

  const [verdict, setVerdict] = useState<any>(null);
  const [logs, setLogs] = useState<CypherLogEntry[]>([]);

  const [hallucinatedDag, setHallucinatedDag] = useState(true);
  const [falsifyData, setFalsifyData] = useState<any>(null);

  const [blastResults, setBlastResults] = useState<any[] | null>(null);
  const [stressResult, setStressResult] = useState<any>(null);
  const [stagedEdge, setStagedEdge] = useState<[string, string] | null>(null);

  const dataset = useMemo(
    () => bundle.datasets.find((d) => d.id === datasetId) ?? bundle.datasets[0],
    [datasetId]
  );

  function callWorker(action: string, payload: Record<string, unknown> = {}): Promise<any> {
    return new Promise((resolve, reject) => {
      const id = reqIdRef.current++;
      pendingRef.current.set(id, (msg) => {
        if (msg.logs) setLogs(msg.logs);
        if (msg.ok) resolve(msg.data);
        else reject(new Error(msg.error));
      });
      workerRef.current?.postMessage({ id, action, payload });
    });
  }

  useEffect(() => {
    const w = new Worker(new URL("./worker/relateWorker.ts", import.meta.url), { type: "module" });
    workerRef.current = w;
    w.onmessage = (ev: MessageEvent) => {
      const handler = pendingRef.current.get(ev.data.id);
      if (handler) {
        pendingRef.current.delete(ev.data.id);
        handler(ev.data);
      }
    };
    callWorker("init").then(() => setReady(true));
    return () => w.terminate();
  }, []);

  useEffect(() => {
    if (!ready) return;
    callWorker("verify", {
      datasetId: dataset.id,
      treatment: dataset.default_treatment,
      outcome: dataset.default_outcome,
      controls,
    }).then(setVerdict);
  }, [ready, dataset, controls]);

  useEffect(() => {
    if (!ready || tab !== "falsifier") return;
    callWorker("falsify_claims", {
      datasetId: "hospital_berkson",
      hallucinated: hallucinatedDag,
    }).then((res) => {
      const hosp = bundle.datasets.find((d) => d.id === "hospital_berkson")!;
      const tested = runHolmFalsificationBrowser(hosp.csv_data as any, res.claims);
      setFalsifyData({ ...res, tested });
    });
  }, [ready, tab, hallucinatedDag]);

  const applyReplay = (idx: number) => {
    const step = REPLAY_STEPS[idx];
    setDatasetId("hospital_berkson");
    setReplayIdx(idx);
    setControls(step.controls);
    setOlsControls(step.olsControls);
    setActiveFilters(step.filters);
  };

  const handleSelectDataset = (id: string) => {
    setDatasetId(id);
    setReplayIdx(null);
    setActiveFilters([]);
    if (id === "hospital_berkson") {
      setControls(["age", "hospitalized"]);
      setOlsControls(["age", "hospitalized"]);
    } else if (id === "saas_churn_collider") {
      setControls(["plan_tier", "support_ticket"]);
      setOlsControls(["plan_tier", "support_ticket"]);
    } else if (id === "ad_spend_mediator") {
      setControls(["seasonality", "website_clicks"]);
      setOlsControls(["seasonality", "website_clicks"]);
    } else {
      setControls([]);
      setOlsControls([]);
    }
  };

  const toggleNode = (name: string) => {
    setReplayIdx(null);
    setActiveFilters([]);
    setControls((prev) => {
      const next = prev.includes(name) ? prev.filter((c) => c !== name) : [...prev, name];
      setOlsControls(next);
      return next;
    });
  };

  const ols = useMemo(
    () =>
      estimateOlsBrowser(
        dataset.csv_data as any,
        dataset.default_treatment,
        dataset.default_outcome,
        olsControls,
        activeFilters
      ),
    [dataset, olsControls, activeFilters]
  );

  const runBlastRadius = async () => {
    const edge: [string, string] = ["disease_severity", "drug_treatment"];
    setStagedEdge(edge);
    const res = await callWorker("blast_radius", { datasetId: "hospital_berkson", addEdge: edge });
    setBlastResults(res);
  };

  const runStressTest = async () => {
    const res = await callWorker("stress_test", {
      datasetId: "hospital_berkson",
      treatment: "drug_treatment",
      outcome: "recovery_score",
      controls: ["age"],
    });
    setStressResult(res);
  };

  const hospDataset = bundle.datasets.find((d) => d.id === "hospital_berkson")!;
  const activeStep = replayIdx !== null ? REPLAY_STEPS[replayIdx] : null;

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-row">
            <h1>CausalGate</h1>
            <span className="version-tag">Relate WASM</span>
          </div>
          <p className="subtitle">
            Causal-Inference Firewall for AI Data Agents · Local Cypher Verification · Zero API Keys
          </p>
        </div>
        <div className={`engine-status ${ready ? "is-ready" : "is-booting"}`}>
          <span className={`status-dot ${ready ? "ready" : "booting"}`} />
          <span>{ready ? "Relate WASM · Web Worker" : "Initializing WASM…"}</span>
        </div>
      </header>

      <nav className="nav-tabs" aria-label="Studio sections">
        <button className={tab === "firewall" ? "active" : ""} onClick={() => setTab("firewall")}>
          Agent Code Firewall
        </button>
        <button className={tab === "falsifier" ? "active" : ""} onClick={() => setTab("falsifier")}>
          Empirical DAG Falsifier
        </button>
        <button className={tab === "blast" ? "active" : ""} onClick={() => setTab("blast")}>
          Blast Radius & Fragility
        </button>
      </nav>

      <main className="workspace">
        <section className="main-col">
          {tab === "firewall" && (
            <>
              <div className="panel">
                <div className="panel-head">
                  <span className="eyebrow">Guided Agent Interception</span>
                  <div className="segmented">
                    {REPLAY_STEPS.map((s, idx) => (
                      <button
                        key={s.step}
                        className={replayIdx === idx ? `active tone-${s.tone}` : ""}
                        onClick={() => applyReplay(idx)}
                      >
                        {s.short}
                      </button>
                    ))}
                  </div>
                </div>

                {activeStep && (
                  <div className="replay-detail">
                    <div className={`code-surface tone-${activeStep.tone}`}>
                      <div className="code-meta">
                        <span className="code-lang">Python · Agent Proposal</span>
                        <span className={`pill ${activeStep.badgeClass}`}>{activeStep.badge}</span>
                      </div>
                      <div className="code-lines">
                        {activeStep.lines.map((line, i) => (
                          <div key={i} className={`code-line hl-${line.highlight}`}>
                            <span className="line-no">{i + 1}</span>
                            <code>{line.text}</code>
                          </div>
                        ))}
                      </div>
                    </div>
                    <p className="caption">{activeStep.note}</p>
                  </div>
                )}
              </div>

              <div className="panel">
                <div className="panel-head">
                  <div className="select-wrap">
                    <label htmlFor="ds-select" className="eyebrow">
                      Causal Graph
                    </label>
                    <select
                      id="ds-select"
                      value={datasetId}
                      onChange={(e) => handleSelectDataset(e.target.value)}
                    >
                      {bundle.datasets.map((d) => (
                        <option key={d.id} value={d.id}>
                          {d.title}
                        </option>
                      ))}
                    </select>
                  </div>
                  <span className="micro-hint">Click any observed node to toggle conditioning</span>
                </div>

                <div className="dag-frame">
                  <DagSvg
                    variables={dataset.variables}
                    edges={dataset.edges}
                    treatment={dataset.default_treatment}
                    outcome={dataset.default_outcome}
                    controls={controls}
                    biasNodeSets={verdict?.witnessNodeSets ?? []}
                    isValid={Boolean(verdict?.valid)}
                    onToggleControl={toggleNode}
                  />
                </div>

                <div className="legend">
                  <span><i className="sw sw-trt" /> Treatment</span>
                  <span><i className="sw sw-out" /> Outcome</span>
                  <span><i className="sw sw-ctrl" /> Conditioned</span>
                  <span><i className="sw sw-lat" /> Latent</span>
                  <span><i className="sw sw-valid" /> Verified Causal Path</span>
                  <span><i className="sw sw-bias" /> Active Bias Path</span>
                </div>
              </div>

              <div className="split-row">
                <div className={`panel verdict-panel ${verdict?.valid ? "is-valid" : "is-blocked"}`}>
                  <div className="verdict-top">
                    <span className="eyebrow">Relate Cypher Verdict</span>
                    <span className={`pill ${verdict?.valid ? "pill-success" : "pill-danger"}`}>
                      {verdict?.valid ? "ALLOWED" : "BLOCKED"}
                    </span>
                  </div>
                  <dl className="kv-list">
                    <div>
                      <dt>Conditioned Set</dt>
                      <dd className="mono">{controls.length ? controls.join(", ") : "∅ (empty)"}</dd>
                    </div>
                    {verdict?.openedBiasPaths?.length > 0 && (
                      <div>
                        <dt>Witness Path</dt>
                        <dd className="mono text-danger">{verdict.openedBiasPaths[0]}</dd>
                      </div>
                    )}
                    {verdict?.forbiddenControls?.length > 0 && (
                      <div>
                        <dt>Post-Treatment</dt>
                        <dd className="mono text-danger">{verdict.forbiddenControls.join(", ")}</dd>
                      </div>
                    )}
                    <div>
                      <dt>Minimal Valid Set</dt>
                      <dd className="mono text-info">
                        {verdict?.minimalValidControls === null
                          ? "None (Front-Door / IV required)"
                          : verdict?.minimalValidControls?.length
                          ? verdict.minimalValidControls.join(", ")
                          : "∅ (empty)"}
                      </dd>
                    </div>
                  </dl>
                </div>

                <div className={`panel ols-panel ${ols ? (ols.estimate >= 0 ? "is-pos" : "is-neg") : ""}`}>
                  <div className="verdict-top">
                    <span className="eyebrow">Live Empirical OLS Estimate</span>
                    <span className="micro-hint">{dataset.csv_data ? "Bundled CSV" : "Structural DAG"}</span>
                  </div>
                  {ols ? (
                    <>
                      <div className="metric-block">
                        <span className={`metric-num ${ols.estimate >= 0 ? "text-success" : "text-danger"}`}>
                          {ols.estimate >= 0 ? "+" : ""}
                          {ols.estimate}
                        </span>
                        <span className="metric-sub">
                          ± {ols.stdError} SE · n = {ols.n}
                        </span>
                      </div>
                      <div className="scale-bar">
                        <div className="scale-zero" />
                        <div
                          className={`scale-fill ${ols.estimate >= 0 ? "pos" : "neg"}`}
                          style={{
                            width: `${Math.min(48, Math.abs(ols.estimate / (Math.abs(dataset.true_effect) || 1)) * 32)}%`,
                            left: ols.estimate >= 0 ? "50%" : undefined,
                            right: ols.estimate < 0 ? "50%" : undefined,
                          }}
                        />
                      </div>
                      <div className="scale-footer">
                        <span>Negative Effect</span>
                        <span>
                          True SCM Ref:{" "}
                          <strong className="mono">
                            {dataset.true_effect > 0 ? `+${dataset.true_effect}` : dataset.true_effect}
                          </strong>
                        </span>
                        <span>Positive Effect</span>
                      </div>
                    </>
                  ) : (
                    <p className="caption">
                      Structural benchmark graph verified against NetworkX <code>is_d_separator</code> across 200+ randomized DAGs.
                    </p>
                  )}
                </div>
              </div>
            </>
          )}

          {tab === "falsifier" && (
            <div className="panel">
              <div className="panel-head">
                <div>
                  <span className="eyebrow">Empirical DAG Falsification</span>
                  <h2 className="panel-title">Holm-Bonferroni Independence Audit</h2>
                </div>
                <div className="segmented">
                  <button
                    className={hallucinatedDag ? "active tone-danger" : ""}
                    onClick={() => setHallucinatedDag(true)}
                  >
                    Agent-Hallucinated DAG
                  </button>
                  <button
                    className={!hallucinatedDag ? "active tone-success" : ""}
                    onClick={() => setHallucinatedDag(false)}
                  >
                    Expert-Verified DAG
                  </button>
                </div>
              </div>
              <p className="caption">
                Relate WASM enumerates every testable conditional independence implied by the DAG and tests them against <code>hospital_berkson.csv</code> before certifying any regression.
              </p>

              <div className="dag-frame">
                <DagSvg
                  variables={hospDataset.variables}
                  edges={falsifyData?.edges ?? hospDataset.edges}
                  treatment="drug_treatment"
                  outcome="recovery_score"
                  controls={[]}
                  biasNodeSets={[]}
                  isValid={!hallucinatedDag}
                  interactive={false}
                />
              </div>

              {falsifyData && (
                <>
                  <div
                    className={`callout ${
                      falsifyData.tested.some((t: any) => t.violated) ? "callout-danger" : "callout-success"
                    }`}
                  >
                    <strong>
                      {falsifyData.tested.some((t: any) => t.violated)
                        ? "REJECTED_FALSIFIED_BY_DATA"
                        : "EMPIRICALLY_UNFALSIFIED"}
                    </strong>
                    <span>
                      {falsifyData.tested.some((t: any) => t.violated)
                        ? "Observed data strongly violates an implied conditional independence — missing edge or unmeasured confounder detected."
                        : "All testable implied conditional independencies hold under Holm-Bonferroni correction."}
                    </span>
                  </div>

                  <table className="clean-table">
                    <thead>
                      <tr>
                        <th>Implied Independence (Relate Cypher)</th>
                        <th className="num">Partial r</th>
                        <th className="num">Holm p-value</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {falsifyData.tested.map((row: any, idx: number) => (
                        <tr key={idx}>
                          <td className="mono">
                            {row.x} ⊥ {row.y} | {row.z.length ? row.z.join(", ") : "∅"}
                          </td>
                          <td className="num mono">{row.r}</td>
                          <td className="num mono">
                            {row.holmP < 0.0001 ? "< 0.0001" : row.holmP.toFixed(4)}
                          </td>
                          <td>
                            <span className={`pill ${row.violated ? "pill-danger" : "pill-success"}`}>
                              {row.violated ? "VIOLATED" : "PASS"}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
            </div>
          )}

          {tab === "blast" && (
            <div className="stack">
              <div className="panel">
                <div className="panel-head">
                  <div>
                    <span className="eyebrow">Causal Change Control</span>
                    <h2 className="panel-title">:AuditRecord Decision Blast Radius</h2>
                  </div>
                  <button className="btn-primary" onClick={runBlastRadius}>
                    Stage Edge: disease_severity → drug_treatment
                  </button>
                </div>
                <p className="caption">
                  Stages a newly discovered confounder edge in an isolated Relate clone (mirroring Python ACID rollback) to identify which previously approved production scripts break before committing.
                </p>

                <div className="dag-frame">
                  <DagSvg
                    variables={hospDataset.variables}
                    edges={hospDataset.edges}
                    treatment="drug_treatment"
                    outcome="recovery_score"
                    controls={["age"]}
                    biasNodeSets={
                      blastResults?.some((b) => b.newlyBroken)
                        ? [["drug_treatment", "disease_severity", "recovery_score"]]
                        : []
                    }
                    isValid={!blastResults?.some((b) => b.newlyBroken)}
                    extraEdge={stagedEdge}
                    interactive={false}
                  />
                </div>

                {blastResults && (
                  <table className="clean-table">
                    <thead>
                      <tr>
                        <th>Production Script (:AuditRecord)</th>
                        <th>Controls</th>
                        <th>Before</th>
                        <th>After Staged Edge</th>
                      </tr>
                    </thead>
                    <tbody>
                      {blastResults.map((b) => (
                        <tr key={b.audit_id}>
                          <td className="mono">{b.script_path}</td>
                          <td className="mono">{b.controls.join(", ")}</td>
                          <td>{b.wasValid ? "APPROVED" : "BLOCKED"}</td>
                          <td>
                            {b.newlyBroken ? (
                              <span className="text-danger mono">
                                NEWLY BROKEN · {b.newBiasPaths[0]}
                              </span>
                            ) : b.nowValid ? (
                              <span className="text-success">STILL VALID</span>
                            ) : (
                              <span className="muted">ALREADY BLOCKED</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              <div className="panel">
                <div className="panel-head">
                  <div>
                    <span className="eyebrow">Counterfactual Sensitivity</span>
                    <h2 className="panel-title">Fragility Score (Confounder & Edge-Flip Stress Test)</h2>
                  </div>
                  <button className="btn-secondary" onClick={runStressTest}>
                    Run Stress Test
                  </button>
                </div>

                {stressResult ? (
                  <div className="stress-output">
                    <div className="stress-summary">
                      <span className="pill pill-warn">{stressResult.rating}</span>
                      <span className="caption">
                        {stressResult.breakingFlips.length} breaking edge reversals ·{" "}
                        {stressResult.breakingLatents.length} breaking single-confounder injections
                      </span>
                    </div>
                    <ul className="stress-list">
                      {stressResult.breakingLatents.map((item: any, i: number) => (
                        <li key={`lat-${i}`}>
                          <span className="pill pill-danger">LATENT</span>
                          <code className="mono">{item.injected}</code>
                          <span className="muted">→ {item.witness}</span>
                        </li>
                      ))}
                      {stressResult.breakingFlips.map((item: any, i: number) => (
                        <li key={`flip-${i}`}>
                          <span className="pill pill-warn">FLIP</span>
                          <code className="mono">
                            {item.edge} ⇒ {item.flipped}
                          </code>
                          <span className="muted">→ {item.witness}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : (
                  <p className="caption">
                    Tests every acyclic edge reversal and single unobserved confounder injection on <code>hospital_berkson</code> using isolated Relate instances.
                  </p>
                )}
              </div>
            </div>
          )}
        </section>

        <aside className="inspector">
          <div className="inspector-head">
            <span className="eyebrow">Live Cypher Inspector</span>
            <span className="query-count">{logs.length} queries</span>
          </div>
          <p className="caption">
            Shared <code>queries/*.cypher</code> executed live inside <code>@relate/relate-wasm</code>.
          </p>
          <div className="log-stream">
            {logs.map((entry) => (
              <div key={entry.id} className="log-card">
                <div className="log-row">
                  <span className="log-name">{entry.label}</span>
                  <span className="log-stat">
                    {entry.rowCount}r · {entry.ms} ms
                  </span>
                </div>
                <pre className="log-sql">{entry.cypher}</pre>
              </div>
            ))}
          </div>
        </aside>
      </main>
    </div>
  );
}