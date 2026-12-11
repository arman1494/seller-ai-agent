# Contributing to SellerAI

Use a Python 3.11–3.14 environment and uv. Start with `uv sync --locked --extra dev`. Run the following from the repository root before submitting a change.

~~~sh
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not live"
uv run python evaluation/evaluate.py --output evaluation/output/local.json
~~~

For a business-rule change, include a case that distinguishes the old and new behavior. Add the expected decision, policy files and tool names to the synthetic evaluation dataset. Keep real customer information and provider credentials outside the repository. Review changes in the per-case report before replacing the reference run.

For a policy change, update the source passage, explicit rules and boundary tests together. After reviewing the exact text, update its SHA-256 digest in `src/seller_ai/data/reviewed.json`. Compute the digest from UTF-8 text with normalized newlines. Run `uv run seller-ai index` and verify the cited passage in the API response.

The local HTTP-transport test exercises the provider adapter without contacting a model. The separately marked live test sends a paid request when explicitly enabled. Include the model ID, parameters and measurement method with any live benchmark claim. For UI changes, exercise a completed case in Streamlit and inspect the evidence and execution tabs.

In a pull request describe the seller-facing behavior, relevant tests and any changes to policy assumptions or the public response schema.
