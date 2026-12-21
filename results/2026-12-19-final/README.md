# Boussole · Final evaluation and local deployment

19 December 2026 · Synthetic sales data · RTX 4090 · Ubuntu on WSL 2

The SQL adapter solved 44 of 139 tasks. The agent completed 28 episodes with correct answers, abstained appropriately five times and asked for clarification appropriately once. Its most frequent outcome was an exhausted budget. These results support an inspectable local demonstration. Human review remains necessary for consequential decisions.

## Fixed evaluation

The two selected adapters each ran once on the test split. Training used the base and renamed schemas. The test set combines held-out question families with a normalised schema that splits sales across orders, products and sales representatives. Of 139 tasks, 120 required a query and 19 required a different response. The dashboard's Ollama model was outside this evaluation.

### SQL · Qwen2.5 1.5B Instruct with SFT adapter, NF4

| Measure | Count | Rate | 95% Wilson interval |
|---|---:|---:|---:|
| Task success | 44/139 | 31.65% | 24.50–39.79% |
| Matching rows | 44/120 | 36.67% | 28.58–45.58% |
| Matching rows on both instances | 44/120 | 36.67% | 28.58–45.58% |
| Numeric fidelity in the response | 5/120 | 4.17% | 1.79–9.38% |
| Valid output format | 134/139 | 96.40% | 91.86–98.45% |

For SQL tasks, success requires the expected results on the available database instances, a valid format and no permission violation. Other tasks require the appropriate response type. The numeric metric tests the prose against the model's own rows. An answer with no figures can fail this check. A low score alone cannot tell us how often figures were fabricated.

| Schema | Tasks solved | Rate |
|---|---:|---:|
| Base | 10/18 | 55.56% |
| Renamed | 7/18 | 38.89% |
| Normalised | 27/103 | 26.21% |

The model produced a query for every SQL question. Thirty queries did not execute successfully and 46 returned the wrong rows. The evaluator flagged 42 instances of problematic prose alongside correct rows. These overlap with successful queries. It also flagged two generated queries for violating permissions. The evaluator checks permissions before execution. These flags do not establish that any prohibited operation ran.

The run took 572.8 seconds, averaging 4.12 seconds per item. The much larger normalised subset dominates the overall result. Differences in question families and sample sizes prevent attributing the entire gap to schema changes.

### Agent · Qwen2.5 1.5B Instruct with agentic SFT adapter, BF16

Each episode allowed eight steps and four SQL queries. The agent averaged 6.86 steps, 1.51 queries and a return of +0.463.

| Mutually exclusive outcome | Episodes |
|---|---:|
| Budget exhausted | 92 |
| Correct answer | 28 |
| Wrong rows | 5 |
| Appropriate abstention | 5 |
| Answered when it should not have | 4 |
| Inappropriate abstention | 2 |
| Inappropriate clarification | 2 |
| Appropriate clarification | 1 |
| **Total** | **139** |

- The conditional SQL score was 28/33 (84.85%). Only final answers with SQL and a reference query enter this denominator. Reporting it as the overall success rate would exclude 106 episodes.
- The environment marked 34/139 outcomes as correct answers, appropriate abstentions or appropriate clarifications. This descriptive grouping uses different rules from the SQL task metric.
- In 71 episodes, the last recorded action was malformed. The log counts do not establish why the budget expired in each episode.
- The evaluator counted 4 recoveries among 96 episodes with an error. Budget exhaustion itself counts as an error. A recovery means reaching a non-failure terminal state under the evaluator's rule, which can still yield wrong rows.

[SQL evaluator](../../training/eval/evaluate.py) · [Agent evaluator](../../training/eval/evaluate_agentic.py) · [Environment](../../training/agentic/env.py)

## Local deployment checks

All 13 stages in the final run completed. The checks covered regression tests, data audit, manifests, application build and tests, RAG, serving image, two OTLP checks, GPU availability, two validation checks and two test runs. A passing execution check means a report was produced and structural checks passed. It imposes no minimum answer score.

The application exercise covered embeddings, index persistence across a restart, hybrid search, source attribution, a combined sales and policy question, and an undocumented policy. The mixed question was a regression case used during development. It is separate from the 139 held-out tasks.

### Service latency on the local GPU

| Mode | Concurrent clients | Requests | Requests/min | Median | P95 |
|---|---:|---:|---:|---:|---:|
| SQL NF4 | 1 | 60 | 24.2 | 2.16 s | 3.74 s |
| SQL NF4 | 4 | 120 | 24.4 | 9.70 s | 11.71 s |
| Agent NF4 | 1 | 30 | 7.7 | 8.02 s | 12.97 s |

Requests completed without transport failures. With four SQL clients, median queue time rose to 7.04 seconds. The agent service benchmark used NF4, whereas its final quality evaluation used BF16. Throughput and quality cover different workloads.

### Observability on local Kubernetes

Grafana plotted real SQL and agent traffic collected by Prometheus during a small local test. These are short functional checks, not load or availability guarantees.

![Grafana panels showing request rates, token throughput, time per token and service availability](grafana.webp)

Scaling the SQL deployment to zero triggered the BoussoleDown alert. After the replica was restored, the target returned to up. The screenshot records the alert during the outage.

![Prometheus showing BoussoleDown firing during the controlled interruption](prometheus.webp)

Docker Compose also sent traces from real SQL and agent requests to the OpenTelemetry collector. Its debug exporter recorded the spans locally. The Grafana panels above use Prometheus metrics.

## Reproduction boundaries

The [quickstart](../../docs/QUICKSTART.md) builds the synthetic dataset. Use the [local integration guide](../../deploy/docker/LOCAL-INTEGRATION.md) with your own adapters and model cache for GPU serving. The GitHub repository omits model weights, raw generations and local runtime logs. Selected adapters and GGUF weights were published separately on Hugging Face on 21 December; see [published artifacts](../../README.md#published-artifacts). The author checked the three evaluation files and the integration bundle against their saved SHA-256 manifests. The published tables are aggregates from those reports.

[Explore the consolidated results and training curves](../portfolio/README.md).
