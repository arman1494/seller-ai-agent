import streamlit as st

from seller_ai.config import NOTICE, Settings
from seller_ai.graph import SellerService
from seller_ai.routing import EXAMPLES
from seller_ai.schemas import Query

st.set_page_config(page_title="SellerAI | Case desk", layout="wide")


@st.cache_resource
def service():
    return SellerService(Settings())


engine = service()
settings = engine.settings
st.title("SellerAI")
st.caption(NOTICE)
with st.sidebar:
    st.header("Case settings")
    st.info(
        "Offline demo · deterministic simulation"
        if settings.mode == "offline"
        else f"Live model · {settings.model}"
    )
    consistent = st.toggle("Sample complex disputes", value=settings.consistency)
    samples = st.slider("Samples", 1, 9, settings.samples, disabled=not consistent)
    top_k = st.slider("Passages per search", 1, 9, settings.top_k)
    st.caption("Model and endpoint are configured by the service operator.")


def choose():
    st.session_state.question = EXAMPLES[st.session_state.example]


st.selectbox(
    "Example case",
    range(4),
    format_func=lambda n: [
        "Laptop dispute",
        "Inventory coverage",
        "Unit profitability",
        "Refurbished listings",
    ][n],
    key="example",
    on_change=choose,
)
if "question" not in st.session_state:
    choose()
with st.form("case"):
    question = st.text_area("Seller question", key="question", max_chars=1600)
    submitted = st.form_submit_button("Analyze case", type="primary")
if submitted:
    if len(question.strip()) < 3:
        st.error("Enter a question of at least three characters.")
    else:
        with st.spinner("Checking records and policies…"):
            st.session_state.result = engine.query(
                Query(question=question, consistency=consistent, samples=samples, top_k=top_k)
            )
            st.session_state.case_question = question
if settings.mode == "offline":
    if st.button("Run the 35-day recovery demonstration"):
        from seller_ai.recovery_demo import BUILD_QUESTION, demo_runs

        first, reuse = demo_runs()
        st.session_state.result = first
        st.session_state.case_question = BUILD_QUESTION
        st.info(
            f"Independent case after memory reuse: {reuse.assessment.decision.value} in {len(reuse.recovery.attempts)} attempt(s). The demo uses an isolated temporary memory."
        )
if "result" in st.session_state:
    r = st.session_state.result
    a = r.assessment
    st.divider()
    st.caption(st.session_state.case_question)
    st.subheader(a.decision.value.replace("_", " ").title())
    st.write(a.brief_justification)
    cols = st.columns(3)
    for col, label, value in zip(
        cols,
        ["Task", "Latency", "Model calls"],
        [r.category.title(), f"{r.metrics.latency_ms:,.0f} ms", r.metrics.model_calls],
        strict=True,
    ):
        col.metric(label, value)
    for action in a.recommended_actions:
        st.info(action)
    if a.missing_information:
        st.warning("\n".join(a.missing_information))
    evidence, policies, trace = st.tabs(["Case evidence", "Policy sources", "Execution"])
    with evidence:
        for fact in a.relevant_facts:
            st.write(fact)
        for e in r.history:
            if e.ok and e.tool.startswith("calculate_"):
                st.table([e.observation])
    with policies:
        for p in r.sources:
            with st.expander(
                p.title + " · " + p.source, expanded=p.source in a.applicable_policies
            ):
                st.text(p.text)
    with trace:
        st.write(
            f"Agreement: {r.vote.agreement:.0%} of {r.vote.requested} requested samples · {r.vote.failed} failed"
        )
        st.caption(
            "Agreement measures shared decisions across samples. Offline votes use a deterministic fixture."
        )
        st.json(r.vote.counts)
        for e in r.history:
            with st.expander(e.tool):
                st.json(e.model_dump())
        if r.validation_errors or r.errors:
            st.warning("\n".join(r.validation_errors + r.errors))
        else:
            st.success("Deterministic validation passed.")
    if r.recovery:
        recovery = r.recovery
        with st.expander("Reflexion and recovery", expanded=len(recovery.attempts) > 1):
            st.write(
                f"Attempt {len(recovery.attempts)} · Final validation {'requires human review' if r.validation_errors else 'passed'}"
            )
            for attempt in recovery.attempts:
                decision = attempt.candidate.value if attempt.candidate else "No agreed decision"
                st.markdown(f"**Attempt {attempt.number} · {decision}**")
                st.text("Tools: " + (", ".join(attempt.new_tools) or "No additional calls"))
                st.text("New passages: " + (", ".join(attempt.new_sources) or "None"))
                for error in attempt.validation_errors:
                    st.text(error)
                if attempt.reflection:
                    st.text(attempt.reflection.corrective_lesson)
                    st.text("Recovery action: " + attempt.reflection.next_action.value)
                    for query in attempt.reflection.suggested_queries:
                        st.text(query)
            st.caption(
                f"Memory {recovery.memory_status} · {len(recovery.loaded_lessons)} lessons retrieved · {len(recovery.saved_lessons)} saved"
            )
            st.caption(
                f"Recovery overhead: {recovery.additional_latency_ms:g} ms · {recovery.additional_model_calls} additional model calls"
            )
            if recovery.stop_reason:
                st.text(recovery.stop_reason)
