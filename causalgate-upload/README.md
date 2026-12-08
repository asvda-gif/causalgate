\# CausalGate — Causal-Inference Firewall for AI Data Agents



> \*\*Relate by Neo4j Hackathon 2026 ("Context, Connected")\*\*  

> Catches hidden selection bias, bad controls, hallucinated causal DAGs, and sign-flipping regressions before AI coding agents execute bad analysis code—running 100% locally on an embedded `.rl` graph and in-browser via `@relate/relate-wasm` with \*\*zero paid API keys\*\*.



\* \*\*Live Browser Studio (Zero Install):\*\* `<PASTE\_VERCEL\_OR\_GITHUB\_PAGES\_URL>`

\* \*\*Demo Video (95 sec):\*\* `<PASTE\_DEMO\_VIDEO\_URL>`



\---



\## Use case



AI coding and data-science agents routinely write bug-free Python and SQL that recommend the \*\*wrong\*\* medical or business decision because they confuse correlation with causation. Recent 2026 benchmarks show cleanly executing LLM workflows still compute the wrong causal estimand \*\*15.5%\*\* of the time (\*CausalVerify\*, \[arXiv:2609.07944](https://arxiv.org/abs/2609.07944)), while supplying a verified causal-design oracle jumps joint estimate-and-SE recovery from \*\*15.0% to 51.5%\*\* (see also \*CausalDS\*, \[arXiv:2607.08093](https://arxiv.org/abs/2607.08093)).



\*\*CausalGate\*\* embeds directly beside an agent's workspace to close three real production gaps:

1\. \*\*Sneaky Selection-Bias Code Interception (`audit\_analysis\_code`):\*\* Parses real Python (`statsmodels`, `scikit-learn`, pandas boolean masks, `.query()`, `.drop()`, `.groupby()`) and SQL (`WHERE`, `GROUP BY`, `INNER JOIN`). Catches hidden Berkson collider filters like `df\[df\["hospitalized"] == 1]` or `INNER JOIN support\_ticket` and rewrites the code—while cleanly \*\*allowing valid pre-treatment CATE subgroup filters\*\* like `df\[df\["age"] >= 65]` (\*\*0.0% false-positive block rate\*\*).

2\. \*\*Empirical DAG Falsification (`register\_causal\_graph`):\*\* Prevents \*"garbage graph in, certified garbage out."\* Uses Relate's own d-separation engine to enumerate testable implied conditional independencies ($X \\perp\\!\\!\\!\\perp Y \\mid Z$ with observed $Z$) and tests them against CSV data under \*\*Holm-Bonferroni correction\*\* before accepting a proprietary DAG.

3\. \*\*Transactional `:AuditRecord` Decision Blast Radius \& Fragility (`stage\_dag\_revision`, `stress\_test\_dag`):\*\* Stages causal edge revisions inside an uncommitted Relate ACID transaction to report exactly which previously approved production scripts break before a team commits the schema change.



\---



\## How it uses Relate



\* \*\*Mode:\*\* Single-file embedded `.rl` store (`data/causalgate.rl`) accessed via Python `relate-db` (custom 6-tool FastMCP server + CLI) \*\*and\*\* in-browser WebAssembly (`@relate/relate-wasm`) inside a dedicated Web Worker. Shared Cypher files in `queries/\*.cypher` serve as the single source of truth across both runtimes.

\* \*\*Why this mode:\*\* Causal identification is pure graph topology—finding active d-separation paths, opened colliders, and descendant-of-collider traps cannot be done cleanly in flat SQL or vector search. Running Relate embedded in-process unlocks:

&#x20; \* \*\*Zero-server, zero-API-key local privacy\*\* for proprietary company schemas and clinical datasets.

&#x20; \* \*\*True ACID `rollback()` reasoning loops\*\* in Python `relate-db` for unobserved confounder injection, edge-direction reversal stress tests, and uncommitted Decision Blast Radius previews without dirtying disk state. \*(Because `@relate/relate-wasm` ships without a transaction API, the browser Web Worker mirrors rollback isolation using ephemeral `new RelateDb()` clones cleanly disposed via `.free()` and guarded by `isWasmTrap`.)\*

&#x20; \* \*\*Native Cypher 25 `FULLTEXT INDEX` + `SEARCH`\*\* for matching natural-language hypotheses to registered causal graphs without deprecated `db.index.\*` procedures.

\* \*\*What the graph models:\*\* Three connected layers inside `data/causalgate.rl` (strictly namespaced by `dataset\_id`, with unobserved confounders modeled cleanly as `:Variable {observed: false}` so every causal edge shares one directed `:CAUSES` relationship type):

&#x20; \* \*\*Causal Structure:\*\* `(:Dataset)-\[:CONTAINS]->(:Variable {uid, dataset\_id, name, observed, role})-\[:CAUSES]->(:Variable)`

&#x20; \* \*\*Analysis Specifications:\*\* `(:AnalysisPlan {treatment, outcome})-\[:CONTROLS\_FOR]->(:Variable)`

&#x20; \* \*\*Organizational Audit Lineage:\*\* `(:Dataset)-\[:HAS\_AUDIT]->(:AuditRecord {script\_path, commit\_sha, status, computed\_effect})-\[:AUDITS]->(:AnalysisPlan)`



\### Algorithmic Verification \& Scope Honesty



\* \*\*Exact $O(|V| + |E|)$ Cypher Bayes-Ball \& Canonical Adjustment:\*\* `queries/bayes\_ball\_step.cypher` implements exact 1-hop Bayes-Ball traversal (preventing walk-materialization memory blowups on dense graphs), paired with Shpitser/Perković's polynomial canonical adjustment set $\\text{Adjust}(X, Y, G) = (\\text{Anc}(\\{X, Y\\}) \\setminus (\\text{Forb}(X, Y) \\cup \\{X, Y\\})) \\cap V\_{\\text{obs}}$ and fixed-point dual-order pruning for inclusion-minimal control sets.

\* \*\*Independent Oracle:\*\* \*\*218 automated `pytest` tests\*\*—including \*\*200 randomized DAGs\*\*—cross-check every Relate Cypher d-separation, Proper Backdoor validity, and inclusion-minimality verdict against NetworkX's `is\_d\_separator` oracle (`218 passed in \~3.8s`).

\* \*\*Parametric \& Identification Caveats:\*\* When backdoor adjustment fails, CausalGate checks Pearl's full 3-condition \*\*Front-Door criterion\*\* and unified conditional \*\*Instrumental Variable\*\* criteria in $G\_{\\underline{X}}$ and explicitly flags estimator assumptions (nonparametric positivity vs. linear additive two-stage Front-Door; linear/homogeneous 2SLS or LATE monotonicity for IV). Full recursive semi-Markovian C-component factorization is out of scope and clearly reported as unidentifiable.



\---



\## Verification \& 28-Case Benchmark Results



Reproduce locally (runs on an isolated temporary copy of `data/causalgate.rl`, zero API keys):



```bash

python bench/run\_benchmark.py

