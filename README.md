# SellerAI

SellerAI — A feedback-driven agentic AI system for e-commerce decision support, combining ReAct, RAG, structured reasoning, Self-Consistency, Reflexion and deterministic validation using LangChain and LangGraph.

![Python 3.11–3.14](https://img.shields.io/badge/Python-3.11%E2%80%933.14-3776AB)
![Offline demo](https://img.shields.io/badge/demo-offline-13695e)
![MIT license](https://img.shields.io/badge/license-MIT-475569)

A buyer reports a fault 35 days after delivery. The standard return window has closed. Can the seller decline? SellerAI checks the order, reads the complaint, retrieves the defect exception, and shows what evidence the seller still needs. Every recommendation includes the records and policy passages behind it.

**Status** · Runnable local demonstration with CLI, FastAPI and Streamlit interfaces. The records, marketplace, policies and financial assumptions are synthetic. All operations are advisory. The evaluated configuration runs entirely offline. An OpenAI-compatible provider can supply the planner and assessment samples in live mode.

![Streamlit dashboard displaying the completed laptop dispute, sampling controls and case evidence](docs/screenshots/dispute.png)

## Try it locally

From the repository root, with Python 3.11+ and uv installed, run the following in PowerShell, Bash or another shell. The lockfile supports Python 3.11 through 3.14. The first install needs access to a package index. Subsequent offline queries need only the installed files.

~~~sh
uv sync --locked --extra dev
uv run seller-ai init
uv run seller-ai query "Should I refund the defective laptop on ORD-1001?"
uv run streamlit run src/seller_ai/dashboard.py
~~~

Open the local address printed by Streamlit, normally [localhost:8501](http://localhost:8501). The three sample business questions without identifiers map to specific demonstration records. Use an order ID or SKU for other questions.

To start from a published copy, use its clone URL in the following command. This checkout has no published remote.

~~~sh
git clone <repository-clone-url> seller-ai-agent
cd seller-ai-agent
~~~

`uv sync` creates the project virtual environment and installs the package. For an explicit environment creation step, run `uv venv --python 3.11` before syncing. For a conventional pip environment, run `python -m venv .venv`, activate it, and run `python -m pip install -e ".[dev]"`. Commands below use the locked uv environment.

| Operation | Command |
| --- | --- |
| List the four example questions | `uv run seller-ai examples` |
| Rebuild policy vectors | `uv run seller-ai index` |
| Start the API and OpenAPI docs | `uv run uvicorn seller_ai.api:app --port 8000` |
| Run offline tests with coverage | `uv run pytest -m "not live" --cov=seller_ai` |
| Check code and formatting | `uv run ruff check .` and `uv run ruff format --check .` |
| Generate the offline evaluation | `uv run python evaluation/evaluate.py` |
| Start both services with Docker | `docker compose up --build` |

Both services automatically initialize their local data on first use. Compose binds the API and UI to loopback and gives each a persistent data volume.

## What the assistant can resolve

| Seller question | Required evidence | Offline result |
| --- | --- | --- |
| “Should I refund ORD-1001?” | Delivery age, complaint, defect evidence and return policies | Request a photo or diagnostic report. The 35-day-old claim can qualify for the 90-day defect exception. |
| “Should I reorder LAPTOP?” | 12 units on hand, 60 sold in 30 days, 10-day lead time | Reorder. Six days of coverage falls short of the 13-day threshold including the buffer. |
| “Is HEADSET profitable?” | €99 price, €48 product cost, €7 shipping, €12 advertising and the fee policy | €51 gross profit, €10.20 fees, €21.80 net profit, 22.02% margin and €74.78 break-even price. |
| “What must refurbished electronics listings disclose?” | Reviewed listing policy | Disclose the grade, functional testing, accessories, warranty terms and cosmetic defects. |

The intended users are sellers investigating a case and engineers inspecting how an agent arrived at an answer. A text-only chatbot lacks the current stock, complaint evidence and policy provenance needed for these decisions. The dashboard exposes the tool arguments, observations, retrieved passages, vote counts, validation outcome, latency and logical model calls.

## Architecture

~~~mermaid
flowchart TD
    UI[Streamlit case desk] --> S[Shared seller service]
    API[FastAPI] --> S
    CLI[CLI] --> S
    S --> G[LangGraph input and entity scope]
    G --> L[Load relevant verified lessons]
    MEM[(Seller-scoped experience memory)] --> L
    L --> R[ReAct planner]
    R -->|tool calls| T[Read-only LangChain tools]
    T --> DB[(SQLite records)]
    T --> V[(Local policy vectors)]
    MD[Markdown and text PDFs] --> I[Chunk and embed]
    I --> V
    DB --> O[Tool observations]
    V --> O
    O --> R
    R -->|finished or bounded| E[Evidence checks]
    E --> A[Structured assessment]
    A -->|complex defect case| SC[Independent assessment samples]
    A -->|single sample| VOTE[Aggregate decisions]
    SC --> VOTE
    VOTE --> VAL[Deterministic validation]
    VAL -->|passes| F[Validated recommendation]
    VAL -->|recoverable failure| X[Structured reflection]
    X --> B{Recovery budget}
    B -->|targeted retrieval or tool retry| R
    B -->|new assessment| A
    B -->|exhausted| H[Human review]
    VAL -->|external evidence unavailable| H
    F -->|validated recovery only| MEM
~~~

LangGraph owns request state and conditional transitions. LangChain supplies typed tools, message objects and the provider adapter. Pydantic checks request and response shapes. SQLite provides reproducible records with no database service, and the local vector index ships without a model download. Streamlit and FastAPI share one application service. [Architecture and data contracts](docs/architecture.md)

## How the agent makes and revises decisions

### ReAct chooses actions

The live planner receives the previous tool observations and the allowlisted tool schemas on each turn. The graph routes tool calls back to the planner. For example, a defect complaint can trigger another policy search after the standard window is found. Removing the loop would require predicting every evidence dependency up front. Each live planning round adds latency and a model invocation. [Graph](src/seller_ai/graph.py) · [Provider adapter](src/seller_ai/model.py)

~~~python
builder.add_edge("tools", "react")
builder.add_conditional_edges(
    "react", lambda s: "tools" if s["calls"] else "evidence", ["tools", "evidence"]
)
~~~

### RAG supplies external evidence

A planner can ask for the rules without knowing their contents. The retriever embeds the query and the policy chunks in the same sparse vector space. Domain terms such as *reconditioned* and *refurbished* share a feature, and TF-IDF weights distinguish common and identifying words. Cosine similarity ranks the passages. Exact text, filename, page and offset travel with each hit. Removing retrieval leaves no external policy text for validation. ReAct controls **when** to retrieve, while RAG supplies **what** the corpus says. Embeddings and vector indexes are design choices for retrieval. A RAG system can also use keyword search or database lookup. [Index and ingestion](src/seller_ai/rag.py) · [Retrieval tool](src/seller_ai/tools.py)

~~~python
vector = embedding(terms(query), self.idf)
score = sum(w * row["vector"].get(t, 0) for t, w in vector.items())
~~~

The small index supports local inspection and fast exact search. Vocabulary outside its concept groups depends on word overlap. A general-purpose semantic encoder would require separate dependencies and relevance evaluation.

### Structured assessment evaluates the case

The CoT-inspired adaptation asks for public facts, applicable policies, missing information, a decision, a short justification and the next action. It requires no private model reasoning. A defect case checks the reported age, exception, verification and buyer preference. Inventory and profit cases use calculator output. Removing this contract would leave prose that is hard to vote on or validate. The schema limits expressiveness and makes unsupported cases visible. [Assessment schema](src/seller_ai/schemas.py) · [Evidence rules](src/seller_ai/rules.py)

~~~python
# The payload contains the question and tool observations.
candidate, usage = self.model.analyze(payload)
assessment = Assessment.model_validate(candidate)
~~~

### Self-Consistency tests agreement

A defect dispute can request five independent live assessments of the same evidence. Each assessment has its own model invocation. Other categories normally use one. The normalized decision labels are counted and a tie, failed quorum or low agreement sends the case to review. The vote denominator includes failed samples. Removing sampling saves calls and loses the disagreement signal. A unanimous group can still cite the wrong policy or recommend an unsupported refund. [Voting](src/seller_ai/consistency.py) · [Override tests](tests/test_graph.py)

~~~python
agreement = votes / requested
~~~

Validation checks the winner against independently reconstructed facts, arithmetic and reviewed policy text. The final public explanation comes from verified records. Offline sampling exercises the same vote path with deterministic assessments. Its agreement measures fixture behavior.

### Reflexion recovers from a failed attempt

The actor gathers evidence and proposes a decision. An independent evaluator checks the records, applicable policy passages, arithmetic and vote. If it detects a recoverable failure, the reflection stage produces a public diagnosis, the missing evidence, and a corrective action. A missing exception can trigger a focused search. An invalid citation can trigger fresh analysis on the same observations. A transient tool error can trigger another read in the original entity scope. An unavailable buyer record or an unreviewed policy goes to human review.

ReAct chooses the next action within an attempt. Self-Consistency tests how often the samples agree. Reflexion uses the evaluator’s feedback to change the next attempt. An ordinary retry simply runs the actor again with its observations. Every recovery starts a new vote. The dispatcher reuses successful tool observations and the evaluator checks the resulting decision again. Neither a reflection nor a remembered lesson can approve a remedy or establish a policy. [Evaluator diagnoses](src/seller_ai/reflexion.py) · [Graph routing](src/seller_ai/graph.py)

**Run the recovery demonstration** with `uv run seller-ai recovery-demo`, or choose **Run the 35-day recovery demonstration** in the offline dashboard. The demo uses an isolated temporary database and a deliberately narrow offline actor. The following trace comes from executing it.

| Case and attempt | Evidence or correction | Candidate and evaluator outcome |
| --- | --- | --- |
| ORD-1001, attempt 1 | The defective laptop was delivered 35 days ago. The actor retrieved only `returns.md`. | All five simulated samples proposed `REJECT_REFUND`. The evaluator reported `INCOMPLETE_RETRIEVAL`. |
| ORD-1001, attempt 2 | Targeted searches retrieved `defects.md` and `complaints.md`. The order and complaint reads were reused. | `REQUEST_EVIDENCE` passed validation. One procedural lesson was promoted. |
| ORD-1004, independent run | A fresh service loaded the verified lesson and searched for the defect exception after observing the claim. This buyer had a verified diagnostic report and requested a replacement. | `RECOMMEND_REPLACEMENT` passed on the first attempt. |

The real model call count in this deterministic run was zero. In live mode the reflection adapter can phrase the corrective lesson and prioritize the evaluator’s approved searches. The evaluator owns the allowed recovery action and final decision. [Executed trace](examples/recovery-demo.json)

**Memory lifecycle.** Attempt summaries and candidate reflections live in LangGraph request state. Only the correction immediately preceding a validated recovery is eligible for persistent memory. SQLite stores its procedural template, reviewed query vocabulary, failure and action categories, validation feedback, outcome, identifier, timestamp, verification status and policy version. Seller questions, order IDs, customer details and free-form model instructions stay out of these rows. This limits the opportunity for an incidental success or an injected instruction to contaminate later cases. Successful recovery still provides limited evidence about how widely a lesson applies.

Retrieval filters by the operator’s seller scope, task, policy version and expiry. A defect-specific search hint is applied after a defect is observed. Changing the indexed corpus or reviewed passages invalidates old versions. Run `uv run seller-ai memory-reset` to clear the configured seller’s lessons. The demo uses one synthetic business dataset. Its seller identifier scopes memory and supplies no user authentication. [Experience store](src/seller_ai/memory.py)

## Walkthrough · the €1,200 laptop

The example request asks whether to refund the defective laptop on `ORD-1001`. The captured offline API response records these actions in order. [Request](examples/dispute.json) · [Full response](examples/dispute-response.json)

| Step | Tool or stage | Observed outcome |
| --- | --- | --- |
| 1 | `get_order` | €1,200 sale, delivered 35 days ago. |
| 2 | `get_customer_complaint` | The unit shuts down during use. The buyer wants a refund. No verified diagnostic or photo is attached. |
| 3 | Search “standard returns window” | Retrieved `returns.md#p1-0` and `defects.md#p1-0`. The 30-day standard window has closed. The 90-day defect exception applies for assessment. |
| 4 | Search “customer complaint evidence” | Retrieved `complaints.md#p1-0` and the seller-protection passage. The complaint policy requires fault evidence. Only applicable passages are cited. |
| 5 | Assess and vote | All five simulated assessments returned `REQUEST_EVIDENCE`. Zero model calls. |
| 6 | Validate | Order, claim and cited passages matched the rules. No validation errors. |

**Recommendation** · Request a clear photo or diagnostic report before deciding the remedy. A later verified defect on the same facts can support the buyer’s preferred remedy.

## API

With FastAPI running, open [interactive OpenAPI documentation](http://localhost:8000/docs). These curl requests were exercised against a local server. In Windows PowerShell, use `curl.exe` if `curl` resolves to a PowerShell alias.

~~~sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/api/v1/examples
curl -fsS -H "Content-Type: application/json" --data-binary "@examples/dispute.json" http://127.0.0.1:8000/api/v1/query
~~~

The query body requires `question` (3–1,600 trimmed characters). Optional fields are `session_id` (UUID), `samples`, `consistency`, `reflexion` and `top_k`. Set `reflexion` to false for a single-attempt comparison. The operator’s global switch takes precedence. The response’s `recovery` field includes attempt decisions, evaluator feedback, newly collected evidence, memory status and additional latency and model calls. Invalid requests return HTTP 422. A completed assessment, including a decision to escalate, returns HTTP 200. Unexpected server errors use a generic HTTP 500 response.

The response includes `assessment`, `sources`, `history`, `candidates`, `vote`, `validation_errors`, `errors`, `metrics`, `mode`, `category`, `session_id` and the synthetic data notice. Candidate assessments are preliminary. Use `assessment` for the validated recommendation. [Exact response model](src/seller_ai/schemas.py)

## Configuration and live mode

Defaults work without a configuration file. To override them, copy `.env.example` to `.env` with `Copy-Item .env.example .env` in PowerShell or `cp .env.example .env` on POSIX. Process environment values take precedence. Restart the service after changing settings.

| Variable | Default | Meaning |
| --- | --- | --- |
| `SELLER_MODE` | `offline` | Set to `live` to use a provider for planning and assessments. |
| `SELLER_API_KEY` | unset | Required in live mode. Keep the key in the process environment or ignored local file. |
| `SELLER_MODEL` | `gpt-4o-mini` | Model ID configured at your provider. |
| `SELLER_BASE_URL` | provider default | Operator-controlled OpenAI-compatible Chat Completions endpoint. |
| `SELLER_HOME` | `.seller-ai` | Directory containing SQLite and the persisted policy index. |
| `SELLER_POLICY_DIR` | packaged policies | Local Markdown/PDF directory for retrieval. Changed or unreviewed passages trigger review. |
| `SELLER_CONSISTENCY` | `true` | Enable selective multi-sampling for defect complaints. |
| `SELLER_SAMPLES` | 5 | Requested assessments, 1–9. |
| `SELLER_TEMPERATURE` | 0.7 | Assessment temperature, 0–2 on compatible models. Planner temperature is zero. |
| `SELLER_AGREEMENT` | 0.6 | Minimum winner fraction, greater than 0.5 and at most 1. |
| `SELLER_TOP_K` | 3 | Maximum passages per search, 1–9. |
| `SELLER_ITERATIONS` | 10 | Maximum tool rounds, 1–20. |
| `SELLER_TIMEOUT` | 25 | Provider request timeout in seconds, up to 120. SDK retries are disabled so the graph controls the call budget. |
| `SELLER_CHUNK_SIZE` | 800 | Characters per chunk, 400–4,000. |
| `SELLER_OVERLAP` | 80 | Character overlap, from zero to one less than chunk size. |
| `ENABLE_REFLEXION` | true | Allow evaluator-directed recovery and experience reuse. |
| `MAX_REFLEXION_ATTEMPTS` | 2 | Additional attempts after the first, from 0 to 5. |
| `ENABLE_PERSISTENT_MEMORY` | true | Read and promote verified experience in the local SQLite store. |
| `MAX_MEMORY_ITEMS` | 8 | Maximum stored lessons per seller and maximum retrieved per request. |
| `SELLER_ID` | demo | Operator-configured experience namespace. |
| `SELLER_MEMORY_DAYS` | 30 | Lifetime of a verified lesson in days. |
| `MAX_TOTAL_MODEL_CALLS` | 32 | Shared cap for planning, assessment samples and reflections. A sampling batch must fit before it starts. |
| `MAX_TOTAL_TOOL_CALLS` | 30 | Shared cap for uncached tool dispatches, including rejected or failed calls. |
| `MAX_EXECUTION_TIME` | 90 | Request deadline in seconds. Late provider or tool results are discarded. |
| `MAX_AGENT_ITERATIONS` | 10 | Total ReAct tool rounds across attempts. Overrides `SELLER_ITERATIONS` when set. |

For a live query, set `SELLER_MODE=live`, `SELLER_API_KEY` and your model ID in the environment or local file, then run `uv run seller-ai query "Should I refund ORD-1001?"`. Live mode sends the question and synthetic evidence to the configured endpoint. The adapter needs tool calling, structured function outputs and temperature support. The paid smoke test additionally requires `SELLER_TEST_LIVE=1` and runs with `uv run pytest -m live`.

## Evaluation

### Recovery experiment

Run `uv run python evaluation/evaluate.py --recovery`. One memory-building order is excluded from all six held-out orders. The evaluator freezes the resulting memory during scoring. Four test orders exercise the injected narrow-retrieval failure, one is a standard return, and one lacks a complaint. Every arm receives the same questions. The ordinary-retry and feedback arms share the same two-retry allowance.

| Offline strategy | Correct first candidate | Correct final decision | Average retries |
| --- | ---: | ---: | ---: |
| ReAct + RAG | 2/6 | 2/6 | 0 |
| Add structured assessment and validation | 2/6 | 2/6 | 0 |
| Add selective Self-Consistency | 2/6 | 2/6 | 0 |
| Repeat the actor without feedback | 2/6 | 2/6 | 1.33 |
| Reflexion with request-local feedback | 2/6 | 6/6 | 0.67 |
| Reflexion with verified persistent experience | 6/6 | 6/6 | 0 |

Four of five initially failed validations recovered with feedback. The missing complaint correctly stayed with human review. Ordinary retries repeated the same failure on all eight retry attempts. Memory let the four defect cases retrieve the exception on their first attempt. These measurements exercise a deliberately reproducible failure and shared synthetic rules. Six orders provide no estimate of real seller accuracy or live model improvement.

The JSON report includes per-order outcomes, wall time, latency relative to the single-attempt Self-Consistency arm, additional model calls, failed validations per attempt, repeated failures per retry, recovery success among initial failures, and escalation rate. An escalation includes a warranty review. Unavailable token counts and undefined ratios are null. Live recovery can add a reflection call and a new batch of assessment calls per retry. Add `--live` for the provider comparison and supply both per-million token prices to estimate cost. The live benchmark remains unmeasured. [Scenario split](evaluation/recovery_cases.json) · [Measured recovery report](evaluation/output/recovery-offline.json)

### Single-attempt regression benchmark

The suite includes 40 labeled synthetic cases spanning return boundaries, defect evidence, inventory, profitability, policy retrieval, missing data and injected failures. Each case declares its expected decision, policy files and tool set. The test suite also checks the report’s labels and retrieval expectations per case. [Dataset](evaluation/dataset.jsonl) · [Runner](evaluation/evaluate.py) · [Measured report](evaluation/output/offline.json)

| Full offline workflow | Measured result |
| --- | ---: |
| Expected final decision | 40 / 40 |
| Exact set of tools | 40 / 40 |
| Mean required-policy recall, 33 applicable cases | 1.00 |
| All published citations retrieved, 30 citing cases | 30 / 30 |
| Cases with a validation error or intervention | 10 / 40 |
| Mean end-to-end service latency on the verification host | 29.5 ms |
| Model calls | 0 |

The 10 interventions include expected review paths for missing or inconsistent evidence. On the 35 shared non-fault scenarios, single-sample and selective multi-sample modes both matched all labels, with observed mean latencies of 28.4 and 29.4 ms respectively. The same synthetic rules generate offline assessments and check their validity. These figures measure implementation behavior on the bundled cases. They cannot establish accuracy on unseen seller questions or model quality.

**Live benchmark results are unmeasured.** With provider credentials, `uv run python evaluation/evaluate.py --live` compares direct prompting, single-search RAG, tool-using ReAct with RAG, single structured assessment with validation, and selective Self-Consistency with validation. All five run on the same 35 non-fault cases. The report includes provider token counts when available. Supply `--input-price` and `--output-price` in the same currency per million tokens to estimate inference cost. At the default settings a complex case uses four extra assessment calls. Parallel execution can shorten elapsed time while consuming the same number of samples.

## Repository map

~~~text
src/seller_ai/
  api.py  cli.py  dashboard.py          Application entry points
  graph.py  model.py  routing.py       Orchestration and provider integration
  schemas.py  config.py                Data contracts and operator settings
  tools.py  store.py  business.py      Record access and arithmetic
  rag.py  rules.py  consistency.py     Retrieval, verification and voting
  reflexion.py  memory.py  budget.py   Failure diagnosis, experience storage and deadlines
  recovery_demo.py                    Controlled offline recovery fixture
  data/                               Synthetic records and reviewed policies
evaluation/                           Labeled scenarios, runner and offline report
examples/                             Executed example request and response
tests/                                Unit, workflow, provider and interface tests
docs/                                 Architecture, handover and dashboard capture
.github/workflows/ci.yml              Offline lint, format, tests and evaluation
Dockerfile  docker-compose.yml        Local container setup
pyproject.toml  uv.lock               Packaging and resolved dependencies
~~~

## Engineering boundaries and next steps

The allowlist contains read-only record lookups, search and calculators. SQLite reads use bound parameters and read-only connections. The graph enforces entity scope and caps tool rounds. Reviewed passage hashes and source IDs protect the final assessment from altered policy text. A vote cannot authorize a refund, purchase or database write.

This is a local, single-seller demonstration. It has no user authentication or tenant isolation. Entity matching covers the included English examples and explicit IDs. Financial calculations use per-unit EUR inputs and exclude taxes, overhead, and currency conversion. Policy answers quote the strongest applicable reviewed passage. Text PDFs require an extractable text layer. A session ID correlates one response and carries no conversation memory. Keep the application local and use synthetic inputs.

The next evaluation should use independently labeled, held-out paraphrases and compare retrieval encoders. A deployment with real seller records would also need authenticated tenant-scoped data access, policy versioning by effective date, and an audit trail for human decisions. Docker Compose configuration was validated locally. A Docker daemon was unavailable for image execution. [Design decisions and limitations](docs/architecture.md)

## References and license

- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*. [Paper](https://arxiv.org/abs/2210.03629)
- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. [Paper](https://arxiv.org/abs/2005.11401)
- Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. [Paper](https://arxiv.org/abs/2201.11903)
- Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*. [Paper](https://arxiv.org/abs/2203.11171)
- Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning*. [Paper](https://arxiv.org/abs/2303.11366)
- Implementation references include the [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api), [LangChain tools](https://docs.langchain.com/oss/python/langchain/tools) and [ChatOpenAI adapter](https://docs.langchain.com/oss/python/integrations/chat/openai).

SellerAI is available under the [MIT license](LICENSE). See the [contribution guide](CONTRIBUTING.md) for development and policy changes.

