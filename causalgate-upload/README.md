| System | Overall Accuracy (28) | Bias-Trap Catch Rate (20) | False-Positive Block Rate (8 Valid TNs) | Sign-Flip Prevention (6 CSVs) |
|---|---:|---:|---:|---:|
| Unguarded AI Agent (Pass-All) | 8/28 (28.6%) | 0/20 (0.0%) | 0/8 (0.0%) | 0/6 (0.0%) |
| Naive Include-All-Covariates Heuristic | 7/28 (25.0%) | 6/20 (30.0%) | 7/8 (87.5%) | N/A |
| **CausalGate (Relate by Neo4j)** | **28/28 (100.0%)** | **20/20 (100.0%)** | **0/8 (0.0%)** | **6/6 (100.0%)** |

*Total runtime: 247.5 ms across all 28 cases on an isolated temporary copy of `data/causalgate.rl` (`bench/results.json`).*
