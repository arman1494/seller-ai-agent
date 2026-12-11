# SellerAI engineering handover

**Verified on Windows with Python 3.11.9.** The checkout contains the four seller workflows, the live provider adapter, a key-free offline planner and evaluator, and three entry points backed by the same compiled LangGraph service. The dashboard screenshot and API example are from actual local executions.

## Run the application

~~~sh
uv sync --locked --extra dev
uv run seller-ai query "Should I refund ORD-1001?"
uv run streamlit run src/seller_ai/dashboard.py
~~~

For an API client use `uv run uvicorn seller_ai.api:app --port 8000`. Local data initializes on first run. A manual rebuild uses `uv run seller-ai init` and `uv run seller-ai index`. Configuration, live mode and curl examples are in the [README](../README.md).

## Reflexion extension

The shared service now supports bounded recovery and seller-scoped verified experience. Run `uv run seller-ai recovery-demo` to reproduce the rejected first candidate, the corrected second attempt and reuse on another order. The API response and dashboard expose the attempt history.

The extended suite passed **126 tests**, skipped one opt-in paid endpoint test and measured **85% statement coverage**. Ruff lint and formatting passed. The source distribution and wheel built locally. The provider adapter’s structured reflection request was exercised with an in-memory HTTP transport. Live provider recovery and inference cost remain unmeasured.

The six-order held-out experiment produced 2/6 expected outcomes with ordinary retries, 6/6 with request-local corrective feedback and 6/6 first-attempt matches with verified memory. The original 40-case single-attempt evaluation still matched all expected labels. [Recovery report](../evaluation/output/recovery-offline.json) · [Executed example](../examples/recovery-demo.json)

## Initial implementation verification record

| Check | Command or execution | Observed outcome |
| --- | --- | --- |
| Install | `uv sync --extra dev` with the local Python 3.11 executable | Resolved the lockfile and installed the editable project and development dependencies. |
| Lock integrity | `uv lock --check --offline` | Matched the project metadata. |
| Packaging | `uv build --offline`, then `uv pip install` of the wheel into a second virtual environment | Built both distributions. The installed CLI initialized and rebuilt nine passages and returned `REQUEST_EVIDENCE` for ORD-1001. |
| Automated suite | `python -m pytest -q --cov=seller_ai --cov-report=term-missing` | **104 passed, 1 skipped**, 85% statement coverage. The skipped case requires an explicit paid-provider opt-in. |
| Static checks | `ruff check .` and `ruff format --check .` | Both passed. |
| Evaluation | `python evaluation/evaluate.py` | **40/40** full-workflow labels matched, 40/40 exact tool sets, ten expected validation interventions, zero LLM calls. Mean service latency 29.5 ms on this host. |
| API | Started Uvicorn, used curl for health, examples and the dispute query | All three returned HTTP 200. Captured the JSON response under `examples/`. |
| Dashboard | Streamlit AppTest and headless Chromium | Submitted the dispute and profitability cases in AppTest. Captured the completed dispute dashboard in the browser. |
| Provider adapter | In-memory OpenAI-compatible HTTP transport | Exercised tool schemas, observation round trips, five separate structured calls, sampling temperature and usage accounting. |
| Containers | `docker compose config -q` and `docker version` | Compose validated. Docker Desktop’s Linux engine was unavailable for image execution. |
| Git | `git status --short --branch`, `git ls-files --others --exclude-standard`, `git diff --check` and `git check-ignore` | Initialized local main. The new project files are uncommitted. Runtime data, environments and local secrets are ignored. |

The full report includes per-scenario decisions, retrieved source IDs, tool calls and timings. Independent model performance, real token consumption, inference cost and hosted GitHub Actions execution remain unmeasured. [Evaluation report](../evaluation/output/offline.json)

## Repository tree

~~~text
.github/workflows/ci.yml
.streamlit/config.toml
src/seller_ai/
  api.py, cli.py, dashboard.py, graph.py, model.py
  routing.py, consistency.py, rules.py, business.py
  schemas.py, config.py, store.py, tools.py, rag.py, __init__.py
  data/
    seed.json, reviewed.json
    policies/
      returns.md, defects.md, complaints.md, protection.md, warranty.md
      inventory.md, fees.md, listings.md, shipping.md
evaluation/
  dataset.jsonl, evaluate.py, output/offline.json
examples/
  dispute.json, dispute-response.json
tests/
  conftest.py, test_business.py, test_retrieval.py, test_graph.py
  test_provider.py, test_interfaces.py, test_evaluation.py
docs/
  architecture.md, handover.md, screenshots/dispute.png
Dockerfile, docker-compose.yml, .dockerignore, .gitignore, .env.example
pyproject.toml, uv.lock, LICENSE, CONTRIBUTING.md, README.md, Roadmap.md
~~~

## Decisions and follow-up

The Python package carries its data so a wheel installation works outside the checkout. The local sparse index uses a marketplace vocabulary and needs no embedding service. A custom dispatch node records tool outcomes and enforces the entity boundary. A deterministic layer owns arithmetic, policy checks and the publishable action. Selective sampling exposes disagreement on defect disputes while keeping simple cases inexpensive.

The demo assumes one seller and a fixed policy snapshot. The next engineering work would be independent held-out relevance and decision labels, then a budgeted live comparison of the five evaluation variants. A service handling real records would require identity, tenant isolation and versioned policies. [Architecture details](architecture.md)

Suggested first commit message: `feat: implement evidence-grounded SellerAI seller assistant`
