FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY .streamlit ./.streamlit
RUN uv sync --locked --no-dev --no-editable && useradd --create-home seller && mkdir /data && chown seller /data
ENV PATH="/app/.venv/bin:$PATH"
ENV SELLER_HOME=/data SELLER_MODE=offline PYTHONUNBUFFERED=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
USER seller
EXPOSE 8000 8501
CMD ["uvicorn", "seller_ai.api:app", "--host", "0.0.0.0", "--port", "8000"]
