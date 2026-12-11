# Architecture and engineering decisions

## Request lifecycle

The CLI, FastAPI endpoint and Streamlit form create a validated `Query` and invoke `SellerService.query`. A service owns one compiled graph, index and store. Graph state is allocated per invocation. The session UUID is a correlation ID. Concurrent requests share immutable retrieval data and open independent read-only SQLite connections.

| Stage | Inputs and outputs | Failure behavior |
| --- | --- | --- |
| Input | Classify the task and identify one order or SKU. Initialize messages and metrics. | Ambiguous identity cannot authorize a record read. |
| Experience lookup | Load current, verified procedural lessons scoped to the configured seller and task. | Expired and stale-policy experiences are excluded. |
| ReAct | LangChain tool schemas, current messages and allowed entity go to the planner. Offline mode uses an observation-driven routing function. | Malformed plans, unknown tools and out-of-scope record keys are rejected. |
| Tool dispatch | Validate arguments and run allowlisted tools. Append a tool message for each call and collect unique source passages. | A failed lookup produces a typed error observation. The final evidence check requires review. |
| Evidence | Check entity, reviewed passages, required records, source figures and recognized conflicting quantities. Derive a reference assessment from explicit rules. | Missing evidence and mismatched policy text produce an escalation. An unverified defect has a specific evidence-request rule. |
| Structured analysis | Generate a Pydantic assessment from the question and observations. Live samples do not receive the validator’s reference decision. | Parsing or provider failures count as failed samples. |
| Conditional sampling | Defect disputes draw the configured number when enabled. Other cases draw one. The first draw happens in the analysis node. Up to four additional draws run concurrently. | Each draw is independent. A failed draw stays in the denominator. |
| Vote | Group normalized labels and choose the first candidate with the winning label if it clears the threshold. | A tie, no valid candidates or insufficient agreement triggers human review. |
| Final validation | Compare the candidate label and citations with independently computed requirements. Reconstruct the public facts and actions from verified observations. | An evidence escalation takes precedence. An unsupported winner is rejected even with unanimous agreement. |
| Reflexion | Record an attempt summary and diagnose a recoverable failure. Keep the candidate lesson in graph state. Retry a targeted read or reanalyze existing observations with a new vote. | Missing external inputs, policy drift and spent budgets route to human review. |
| Experience promotion | After a successful retry, promote the preceding correction using a reviewed procedural template. | Unsuccessful attempts never promote their lesson. A failed memory write is reported separately. |
| Response | Return the validated assessment, observations, sources, candidate summaries, voting result, errors and measured metrics. | Internal exception messages and credentials are excluded from tool error responses. |

The custom tool dispatcher preserves a structured observation for validation while returning a standard `ToolMessage` to the planner. The state graph controls transitions explicitly. The planner can stop after gathering sufficient evidence or ask another question of a tool. Each request can use at most nine tool calls per round. [Graph implementation](../src/seller_ai/graph.py)

## Records and rules

The package includes ten orders, six SKUs, nine policies and a reviewed-policy digest manifest. The seed contains fictional records keyed by order ID and SKU. Initialization uses a transaction and an idempotent insert for each row. Published examples are fixed snapshots of delivery age and recent sales. The three descriptive example inputs map to fixtures; explicit identifiers are preferable for other queries.

| Domain | Decision rule |
| --- | --- |
| Standard return | Day 30 is included. Later change-of-mind returns can be declined. |
| Defect | Through day 90, request missing proof. With verified proof use the buyer’s preferred remedy. Later claims receive warranty review. |
| Stock | Daily velocity = units sold / period days. Compare coverage with lead time + 3 days. Equality triggers a reorder. Zero observed velocity requires review. |
| Profit | Gross = price − product cost. Net = gross − shipping − advertising − marketplace fee. Margin = net / price × 100. Commission is 10% + €0.30, rounded half-up to cents. |
| Break-even | Solve for the price including commission, then test the lower adjacent cent against the actual rounded fee. Use the smallest price covering all variable costs. |
| Policy QA | Publish the strongest reviewed passage found for the question. A live planner’s search results must also rank for the original question. |

The calculator tools accept a SKU, then load canonical inputs. Models cannot change variables by passing invented amounts. The validator recalculates from the separately retrieved source observations. Financial outputs are decimal strings in EUR, with percentage points in `margin_pct`. Common-code arithmetic errors remain possible, so independent unit tests assert numerical outputs and boundary behavior.

## Retrieval and document trust

The loader splits Markdown or text-bearing PDF pages into overlapping character chunks. Each source ID includes the filename, one-based page and character offset. Both modes use the same local search. Term counts are grouped by curated marketplace synonyms, given logarithmic term frequency and inverse-document-frequency weights, then L2-normalized. Cosine scores below 0.13 are discarded. The exact scan is suitable for the bundled corpus.

The persisted JSON index includes the vectors and weighting table. A content signature incorporates the corpus and vocabulary. The loader extracts the corpus on startup to detect changes and reuses vector weights when the signature matches. A fresh index is written to a temporary file before atomic replacement. Set `SELLER_POLICY_DIR` to test ingestion of another local corpus. Query processes load the index at startup; restart them after a rebuild.

Reviewed Markdown file digests are computed on UTF-8 text with normalized newlines. Validation compares passage text, title and source against the approved packaged corpus. A changed policy with a familiar filename still needs review. The corpus, rules and manifest are part of the trusted installation. This mechanism assumes the operator controls the package and filesystem. It does not authenticate external marketplace policies. [Ingestion and search](../src/seller_ai/rag.py) · [Manifest](../src/seller_ai/data/reviewed.json)

## Costs, failures and observability

The graph measures elapsed time per query. Initialization and HTTP transit are outside this metric. `model_calls` counts planner, assessment and reflection invocations. SDK retries are disabled. The operator sets per-call and whole-request time budgets. The service stops waiting at the deadline. An in-flight synchronous read or provider request may finish in its worker afterward; its result cannot enter the decision or memory. A provider may still bill an accepted request. Token totals are nullable when the provider omits usage or an invocation fails. The application stores no conversation transcript in SQLite.

The evaluation reports per-case correctness, exact tool-set match, required-policy recall and whether all published citations were retrieved. Citation validity checks identity. It cannot prove a passage entails every claim. The denominator for recall includes cases that declare expected policies, and the denominator for citation validity includes cases with a published citation. The validation failure rate includes appropriate escalations and unresolved votes. Offline results use known scenarios and deterministic routing. The paired comparison uses the intersection of case IDs.

A direct model call is a useful baseline for latency and cost. Adding retrieval gives it supporting text. ReAct adds record lookups as needed but requires more model turns and tighter tool limits. Structured outputs allow machine checks at the expense of a fixed decision vocabulary. Independent samples can reveal disagreement, while systematic bias can make them agree on the same error. Live pricing is provider-specific. The evaluator estimates costs only with both prices and complete token counts.

## Operational limits

The APIs expose synthetic single-seller data and are intended for loopback use. Tool outputs are untrusted in prompts. The public assessment comes from a read-only, deterministic decision layer. A provider operator receives the question and evidence in live mode, and the API response includes preliminary candidates and raw observations for inspection. Use the validated assessment when rendering decisions.

The English category and identity resolver has a bounded vocabulary. The demo supports a single entity per case, per-unit economics, one fixed sales period per SKU, and a single reviewed policy snapshot. It cannot continuously reconcile free-form assertions, multiple postings or real marketplace jurisdictions. Large corpora would also need incremental indexing and a held-out retrieval benchmark. Future deployments could add tenant-scoped authentication, separately authorized integrations, time-aware policy versions and independent reviewer labels.
