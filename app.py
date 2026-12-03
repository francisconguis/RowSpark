"""
RowSpark: Text-to-SQL Data Analytics Copilot (Streamlit Web Application).

Translates plain-English questions into validated, read-only SQLite
queries via Gemini, executes them safely in read-only URI mode, and
renders summary KPIs, interactive Plotly charts, and downloadable data tables.
"""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from db_setup import DEFAULT_DB_PATH, init_db
from sql_agent import (
    MODEL_NAME,
    SQLQueryPlan,
    SQLSafetyError,
    execute_readonly_query,
    generate_fallback_questions,
    generate_sql_plan,
    generate_suggested_questions,
    get_database_schema,
)

SAMPLE_QUESTIONS: list[str] = [
    "Which product category generated the highest net revenue?",
    "Show monthly revenue trends over the past year",
    "Top 5 customers by total spend",
    "Which region has the highest return rate?",
    "Compare sales rep performance by total completed orders",
]

st.set_page_config(
    page_title="RowSpark | Text-to-SQL Data Analytics Copilot",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_local_env_key(env_var: str = "GEMINI_API_KEY") -> str:
    """
    Resolve GEMINI_API_KEY from environment variables, Streamlit secrets,
    or a local `.env` file (without requiring extra dependencies).
    """
    if value := os.getenv(env_var):
        return value.strip()

    try:
        if env_var in st.secrets:
            return str(st.secrets[env_var]).strip()
    except Exception:
        pass

    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == env_var:
                cleaned = val.strip().strip('"').strip("'")
                if cleaned and cleaned != "your_api_key_here":
                    return cleaned
    return ""


@st.cache_resource(show_spinner="Initializing retail analytics database...")
def ensure_database() -> Path:
    """Ensure `retail_analytics.db` exists and is seeded on startup."""
    return init_db(DEFAULT_DB_PATH)


@st.cache_data(show_spinner=False)
def load_schema_metadata(db_path_str: str) -> dict:
    """Cache live PRAGMA table_info metadata for the sidebar schema viewer."""
    return get_database_schema(db_path_str)


def _sanitize_identifier(raw_name: str, fallback: str = "table_data") -> str:
    """Convert arbitrary filenames or CSV headers into safe snake_case SQLite identifiers."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw_name).strip()).strip("_").lower()
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def load_csvs_to_sqlite(uploaded_files: list) -> tuple[Path, list[str], int]:
    """
    Save one or more uploaded CSV files into a session-isolated temporary SQLite DB.

    Returns:
        (db_path, table_names, total_rows)
    """
    # Clean up previous temporary DB for this session if present
    prev_path_str = st.session_state.get("custom_db_path")
    if prev_path_str:
        try:
            Path(prev_path_str).unlink(missing_ok=True)
        except OSError:
            pass

    tmp_file = tempfile.NamedTemporaryFile(prefix="copilot_upload_", suffix=".db", delete=False)
    tmp_path = Path(tmp_file.name)
    tmp_file.close()

    table_names: list[str] = []
    used_tables: set[str] = set()
    total_rows = 0

    with sqlite3.connect(tmp_path) as conn:
        for idx, uploaded in enumerate(uploaded_files):
            uploaded.seek(0)
            try:
                df = pd.read_csv(uploaded)
            except UnicodeDecodeError:
                uploaded.seek(0)
                df = pd.read_csv(uploaded, encoding="latin-1")

            if df.empty or len(df.columns) == 0:
                raise ValueError(f"Uploaded file '{uploaded.name}' is empty or has no columns.")

            # Sanitize column names and deduplicate collisions
            clean_cols: list[str] = []
            seen_cols: dict[str, int] = {}
            for col_idx, col in enumerate(df.columns):
                base = _sanitize_identifier(col, fallback=f"col_{col_idx + 1}")
                count = seen_cols.get(base, 0)
                seen_cols[base] = count + 1
                clean_cols.append(base if count == 0 else f"{base}_{count + 1}")
            df.columns = clean_cols

            # Sanitize table name from filename
            base_table = _sanitize_identifier(Path(uploaded.name).stem, fallback=f"dataset_{idx + 1}")
            table_name = base_table
            suffix = 2
            while table_name in used_tables:
                table_name = f"{base_table}_{suffix}"
                suffix += 1
            used_tables.add(table_name)

            df.to_sql(table_name, conn, if_exists="replace", index=False)
            table_names.append(table_name)
            total_rows += len(df)

    return tmp_path, table_names, total_rows


def _format_metric_value(value: float, col_name: str, is_custom_dataset: bool = False) -> str:
    """Format numeric KPI values cleanly based on column naming hints."""
    lower = col_name.lower()
    if any(token in lower for token in ("rate", "pct", "percent", "margin", "ratio")):
        return f"{value:,.2f}%"
    if not is_custom_dataset and any(
        token in lower for token in ("rev", "spend", "sales", "total", "price", "cost", "amount", "quota", "profit", "aov")
    ):
        return f"₱{value:,.2f}"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


def _resolve_axes(
    df: pd.DataFrame,
    suggested_x: Optional[str],
    suggested_y: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """
    Match Gemini's suggested X/Y columns against the actual DataFrame columns,
    falling back gracefully to detected categorical and numeric columns.
    """
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    x_col = None
    if suggested_x:
        x_col = suggested_x if suggested_x in cols else lower_map.get(suggested_x.lower())

    y_col = None
    if suggested_y:
        y_col = suggested_y if suggested_y in cols else lower_map.get(suggested_y.lower())

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    non_numeric_cols = [c for c in cols if c not in numeric_cols]

    if y_col is None or y_col not in numeric_cols:
        y_col = numeric_cols[0] if numeric_cols else None

    if x_col is None or x_col == y_col:
        if non_numeric_cols:
            x_col = non_numeric_cols[0]
        else:
            other_cols = [c for c in cols if c != y_col]
            x_col = other_cols[0] if other_cols else None

    return x_col, y_col


def build_plotly_chart(df: pd.DataFrame, plan: SQLQueryPlan) -> Optional[go.Figure]:
    """Build an interactive Plotly figure matching `plan.recommended_chart`."""
    if df.empty or plan.recommended_chart == "table" or len(df) < 2:
        return None

    x_col, y_col = _resolve_axes(df, plan.x_col, plan.y_col)
    if not x_col or not y_col:
        return None

    x_label = x_col.replace("_", " ").title()
    y_label = y_col.replace("_", " ").title()
    chart_type = plan.recommended_chart

    if chart_type == "line":
        fig = px.line(
            df,
            x=x_col,
            y=y_col,
            markers=True,
            title=f"{y_label} by {x_label}",
            labels={x_col: x_label, y_col: y_label},
        )
        fig.update_traces(line=dict(width=3))
    elif chart_type == "pie":
        fig = px.pie(
            df,
            names=x_col,
            values=y_col,
            hole=0.4,
            title=f"{y_label} Share by {x_label}",
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
    else:
        fig = px.bar(
            df,
            x=x_col,
            y=y_col,
            color=x_col if df[x_col].nunique() <= 10 else None,
            text_auto=".2s",
            title=f"{y_label} by {x_label}",
            labels={x_col: x_label, y_col: y_label},
        )
        fig.update_layout(showlegend=False)

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=20),
        height=420,
        hovermode="x unified" if chart_type == "line" else "closest",
    )
    return fig


def render_summary_metrics(df: pd.DataFrame, plan: SQLQueryPlan, is_custom_dataset: bool = False) -> None:
    """Render a row of key summary metrics (`st.metric`) when numeric data is returned."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if df.empty or not numeric_cols:
        return

    x_col, y_col = _resolve_axes(df, plan.x_col, plan.y_col)
    primary_metric = y_col if y_col in numeric_cols else numeric_cols[0]
    metric_label = primary_metric.replace("_", " ").title()

    series = df[primary_metric].dropna()
    if series.empty:
        return

    is_rate = any(
        token in primary_metric.lower()
        for token in ("rate", "pct", "percent", "avg", "average", "ratio", "margin")
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows Returned", f"{len(df):,}")

    if is_rate:
        col2.metric(
            f"Average {metric_label}",
            _format_metric_value(float(series.mean()), primary_metric, is_custom_dataset),
        )
    else:
        col2.metric(
            f"Total {metric_label}",
            _format_metric_value(float(series.sum()), primary_metric, is_custom_dataset),
        )

    col3.metric(
        f"Mean {metric_label}",
        _format_metric_value(float(series.mean()), primary_metric, is_custom_dataset),
    )

    max_idx = series.idxmax()
    top_val = _format_metric_value(float(series.loc[max_idx]), primary_metric, is_custom_dataset)
    top_label = str(df.loc[max_idx, x_col]) if x_col and x_col in df.columns else None
    col4.metric(
        f"Highest {metric_label}",
        top_val,
        delta=top_label if top_label and len(df) > 1 else None,
        delta_color="off",
    )


def render_sidebar(default_db_path: Path) -> tuple[str, Path, Optional[str]]:
    """Render sidebar controls: API key, CSV upload, sample questions, and live schema viewer."""
    selected_sample: Optional[str] = None

    with st.sidebar:
        st.title("⚡ RowSpark")
        st.caption(f"Powered by `{MODEL_NAME}` • Read-Only SQLite")

        server_key = _load_local_env_key("GEMINI_API_KEY")
        if server_key:
            st.success("API key configured (server-managed)", icon="✅")
            with st.expander("Use your own Gemini API key (optional)", expanded=False):
                user_override_key = st.text_input(
                    "Custom Gemini API Key",
                    value="",
                    type="password",
                    placeholder="Paste your own key to override...",
                    help="Optional: enter your own Gemini API key for this session. The server key is never exposed to the browser.",
                )
            api_key = user_override_key.strip() if user_override_key.strip() else server_key
        else:
            api_key = st.text_input(
                "Gemini API Key",
                value=st.session_state.get("user_gemini_api_key", ""),
                type="password",
                placeholder="Paste your Gemini API key...",
                help="Required to run queries. Stored only in your current browser session.",
            ).strip()
            st.session_state["user_gemini_api_key"] = api_key
            if api_key:
                st.success("API key configured", icon="✅")
            else:
                st.warning("Enter your Gemini API key to run queries.", icon="🔑")

        st.divider()
        st.subheader("Upload Your Dataset (CSV)")
        uploader_version = st.session_state.get("csv_uploader_key", 0)
        uploader_widget_key = f"csv_uploader_{uploader_version}"

        upload_label_col, remove_all_col = st.columns([2.4, 1.6], vertical_alignment="center")
        upload_label_col.caption("Upload one or more CSV files")
        if remove_all_col.button(
            "Remove all",
            key="remove_all_csvs_btn",
            use_container_width=True,
            disabled=not bool(st.session_state.get(uploader_widget_key)),
            help="Clear all selected CSV files from the uploader",
        ):
            st.session_state["csv_uploader_key"] = uploader_version + 1
            st.rerun()

        uploaded_files = st.file_uploader(
            "Upload one or more CSV files",
            type=["csv"],
            accept_multiple_files=True,
            key=uploader_widget_key,
            label_visibility="collapsed",
            help="Stored in a temporary, session-isolated SQLite database queried in strict read-only mode.",
        )

        if st.button(
            "Upload & Generate Questions",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        ):
            with st.spinner("Loading CSV into SQLite and generating tailored questions..."):
                try:
                    custom_db, table_names, total_rows = load_csvs_to_sqlite(uploaded_files)
                    st.session_state["custom_db_path"] = str(custom_db)
                    st.session_state["dataset_label"] = (
                        f"Uploaded CSV ({', '.join(table_names)} • {total_rows:,} rows)"
                    )
                    st.session_state["last_result"] = None
                    load_schema_metadata.clear()

                    try:
                        questions = generate_suggested_questions(api_key=api_key, db_path=custom_db, num_questions=5)
                    except Exception:
                        questions = generate_fallback_questions(db_path=custom_db)

                    st.session_state["active_questions"] = questions
                    st.rerun()
                except Exception as exc:
                    st.error(f"CSV Upload Error: {exc}")

        is_custom = bool(st.session_state.get("custom_db_path")) and Path(
            st.session_state["custom_db_path"]
        ).exists()

        if is_custom:
            st.info(f"Active: **{st.session_state.get('dataset_label', 'Uploaded CSV')}**", icon="📁")
            preview_open = st.session_state.get("show_csv_preview", False)
            if st.button(
                "Hide CSV Preview" if preview_open else "👁️ Preview Uploaded CSV",
                use_container_width=True,
            ):
                st.session_state["show_csv_preview"] = not preview_open
                st.rerun()

            if st.button("Reset to Sample Retail DB", use_container_width=True):
                try:
                    Path(st.session_state["custom_db_path"]).unlink(missing_ok=True)
                except OSError:
                    pass
                st.session_state.pop("custom_db_path", None)
                st.session_state.pop("dataset_label", None)
                st.session_state["show_csv_preview"] = False
                st.session_state["csv_uploader_key"] = uploader_version + 1
                st.session_state["active_questions"] = SAMPLE_QUESTIONS
                st.session_state["last_result"] = None
                load_schema_metadata.clear()
                st.rerun()

        active_db_path = Path(st.session_state["custom_db_path"]) if is_custom else default_db_path
        active_questions: list[str] = st.session_state.get("active_questions") or SAMPLE_QUESTIONS

        st.divider()
        q_head_col, q_refresh_col = st.columns([4, 1], vertical_alignment="center")
        q_head_col.subheader("Suggested Questions" if is_custom else "Sample Questions")
        if q_refresh_col.button(
            "🔄",
            key="refresh_questions_btn",
            help="Generate 5 new questions for the active dataset",
            use_container_width=True,
        ):
            if not api_key or not api_key.strip():
                st.warning("Enter your Gemini API key above to generate new AI questions.")
            else:
                with st.spinner("Generating fresh questions..."):
                    try:
                        new_questions = generate_suggested_questions(
                            api_key=api_key,
                            db_path=active_db_path,
                            num_questions=5,
                            exclude_questions=active_questions,
                        )
                        st.session_state["active_questions"] = new_questions
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not refresh questions: {exc}")

        st.caption("Click any prompt below to run it immediately:")
        for idx, sample in enumerate(active_questions):
            if st.button(sample, key=f"sample_q_{idx}", use_container_width=True):
                selected_sample = sample

        st.divider()
        with st.expander("Live Database Schema (`PRAGMA table_info`)", expanded=False):
            schema = load_schema_metadata(str(active_db_path))
            for table_name, info in schema.items():
                st.markdown(f"**`{table_name}`** — `{info['row_count']:,}` rows")
                cols_df = pd.DataFrame(
                    [
                        {
                            "Column": c["name"],
                            "Type": c["type"],
                            "Key": "PK" if c["pk"] else "",
                        }
                        for c in info["columns"]
                    ]
                )
                st.dataframe(cols_df, hide_index=True, use_container_width=True)

        st.divider()
        st.caption(
            "🛡️ **Safety Guardrails Active**: Regex validation blocks non-SELECT/WITH "
            "statements, DDL/DML keywords, comments, and multi-statements. SQLite opens "
            "in strict `?mode=ro` read-only URI mode."
        )

    return api_key, active_db_path, selected_sample


def run_analysis(question: str, api_key: str, db_path: Path) -> None:
    """Execute the full Text-to-SQL pipeline and store results in session state."""
    if not api_key or not api_key.strip():
        st.error("Please provide a valid Gemini API key in the sidebar before running an analysis.")
        return

    if not question or not question.strip():
        st.warning("Please enter a question first.")
        return

    with st.spinner("Generating read-only SQL query and analyzing results..."):
        try:
            plan = generate_sql_plan(question=question, api_key=api_key, db_path=db_path)
            df = execute_readonly_query(sql=plan.sql_query, db_path=db_path)
            st.session_state["last_result"] = {
                "question": question.strip(),
                "plan": plan,
                "df": df,
                "error": None,
            }
        except SQLSafetyError as exc:
            st.session_state["last_result"] = {
                "question": question.strip(),
                "plan": None,
                "df": None,
                "error": f"🛡️ Safety Guardrail Blocked Query: {exc}",
            }
        except sqlite3.Error as exc:
            st.session_state["last_result"] = {
                "question": question.strip(),
                "plan": None,
                "df": None,
                "error": f"SQLite Execution Error: {exc}",
            }
        except Exception as exc:
            st.session_state["last_result"] = {
                "question": question.strip(),
                "plan": None,
                "df": None,
                "error": f"API or Query Generation Error: {exc}",
            }


def render_uploaded_dataset_preview(db_path: Path) -> None:
    """Render a full interactive preview of the user's uploaded CSV table(s)."""
    schema = load_schema_metadata(str(db_path))
    table_names = list(schema.keys())
    if not table_names:
        return

    with st.container(border=True):
        header_col, close_col = st.columns([5, 1])
        header_col.subheader("Uploaded Dataset Preview")
        if close_col.button("Close Preview", use_container_width=True):
            st.session_state["show_csv_preview"] = False
            st.rerun()

        if len(table_names) == 1:
            table_name = table_names[0]
            preview_df = execute_readonly_query(f'SELECT * FROM "{table_name}"', db_path=db_path)
            st.caption(f"Table: `{table_name}` • **{len(preview_df):,}** rows × **{len(preview_df.columns)}** columns")
            st.dataframe(preview_df, use_container_width=True, height=450)
        else:
            tabs = st.tabs([f"{name} ({schema[name]['row_count']:,} rows)" for name in table_names])
            for tab, table_name in zip(tabs, table_names):
                with tab:
                    preview_df = execute_readonly_query(f'SELECT * FROM "{table_name}"', db_path=db_path)
                    st.caption(
                        f"Table: `{table_name}` • **{len(preview_df):,}** rows × **{len(preview_df.columns)}** columns"
                    )
                    st.dataframe(preview_df, use_container_width=True, height=450)


def main() -> None:
    default_db_path = ensure_database()
    api_key, db_path, selected_sample = render_sidebar(default_db_path)
    is_custom_dataset = db_path != default_db_path

    # Header
    st.title("⚡ RowSpark")
    st.caption("Text-to-SQL Data Analytics Copilot")
    if is_custom_dataset:
        st.markdown(
            f"Analyzing **{st.session_state.get('dataset_label', 'your uploaded CSV dataset')}**. "
            "Ask plain-English questions below or click one of the AI-generated starter prompts in the sidebar."
        )
        if st.session_state.get("show_csv_preview", False):
            render_uploaded_dataset_preview(db_path)
    else:
        st.markdown(
            "Ask plain-English questions about the built-in retail dataset — "
            "or upload any CSV dataset in the sidebar. Every query runs as transparent, read-only SQL."
        )

    if selected_sample:
        st.session_state["question_input"] = selected_sample

    with st.form("query_form", clear_on_submit=False):
        question = st.text_input(
            "Ask a question about your data",
            key="question_input",
            placeholder="e.g., Which product category generated the highest net revenue?",
        )
        submitted = st.form_submit_button("Run Analysis", type="primary")

    if selected_sample:
        run_analysis(selected_sample, api_key, db_path)
    elif submitted:
        run_analysis(question, api_key, db_path)

    # Render latest analysis result
    result = st.session_state.get("last_result")
    if not result:
        st.info(
            "👆 Type a question above or click one of the **Suggested / Sample Questions** in the sidebar to begin."
        )
        return

    if result["error"]:
        st.error(result["error"])
        return

    plan: SQLQueryPlan = result["plan"]
    df: pd.DataFrame = result["df"]

    st.success(f"**Insight Logic:** {plan.explanation}", icon="💡")

    with st.expander("Generated SQL & Logic", expanded=False):
        st.code(plan.sql_query, language="sql")
        meta_cols = st.columns(3)
        meta_cols[0].caption(f"**Chart Type:** `{plan.recommended_chart}`")
        meta_cols[1].caption(f"**X Column:** `{plan.x_col or 'N/A'}`")
        meta_cols[2].caption(f"**Y Column:** `{plan.y_col or 'N/A'}`")

    if df.empty:
        st.warning("The query executed safely, but returned 0 rows. Try broadening your question.")
        return

    render_summary_metrics(df, plan, is_custom_dataset=is_custom_dataset)
    st.divider()

    fig = build_plotly_chart(df, plan)
    if fig is not None:
        chart_col, table_col = st.columns([1.35, 1.0], gap="large")
        with chart_col:
            st.subheader("Interactive Visualization")
            st.plotly_chart(fig, use_container_width=True)
        with table_col:
            st.subheader("Query Results")
            st.dataframe(df, use_container_width=True, hide_index=True, height=370)
            st.download_button(
                label="Download CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="analytics_results.csv",
                mime="text/csv",
                use_container_width=True,
            )
    else:
        st.subheader("Query Results")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            label="Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="analytics_results.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
