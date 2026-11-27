import os
import time
import random
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from google.genai.errors import APIError

st.set_page_config(page_title="Automated Data Analyst App", page_icon="📊", layout="centered")

st.title("📊 Automated Data Analyst App")

# Active high-throughput Flash models (automatically fails over if one is busy)
FLASH_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]


@st.cache_resource
def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", None)
    if not api_key:
        st.error("Missing GEMINI_API_KEY. Set it as an environment variable or in Streamlit Secrets.")
        st.stop()
    return genai.Client(api_key=api_key)


@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    """Cache parsed CSV so typing questions doesn't re-read the file on every Enter press."""
    from io import BytesIO
    try:
        return pd.read_csv(BytesIO(file_bytes))
    except UnicodeDecodeError:
        return pd.read_csv(BytesIO(file_bytes), encoding="latin1")


@st.cache_data(show_spinner=False)
def build_dataset_context(file_bytes: bytes, max_sample_rows: int = 25) -> str:
    """
    Build a rich, compact statistical profile of ANY CSV file.
    Prevents payload-too-large timeouts and server overload on multi-MB CSVs.
    """
    df = load_csv(file_bytes)
    lines = [
        f"Dataset Shape: {df.shape[0]:,} rows x {df.shape[1]} columns",
        "\n--- COLUMN SCHEMA & MISSING VALUES ---",
    ]

    for col in df.columns:
        dtype = str(df[col].dtype)
        null_count = int(df[col].isna().sum())
        null_pct = (null_count / len(df) * 100) if len(df) > 0 else 0.0
        unique_count = int(df[col].nunique(dropna=True))
        lines.append(
            f"- {col} | type={dtype} | missing={null_count} ({null_pct:.1f}%) | unique={unique_count}"
        )

    # Numeric column statistics
    num_df = df.select_dtypes(include="number")
    if not num_df.empty:
        lines.append("\n--- NUMERIC SUMMARY STATISTICS ---")
        lines.append(num_df.describe().round(3).to_string())

    # Categorical / text column top values
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    if cat_cols:
        lines.append("\n--- CATEGORICAL TOP VALUES ---")
        for col in cat_cols[:15]:
            top_vals = df[col].value_counts(dropna=True).head(5).to_dict()
            lines.append(f"- {col}: {top_vals}")

    # Sample rows
    lines.append(f"\n--- SAMPLE ROWS (FIRST {min(max_sample_rows, len(df))}) ---")
    lines.append(df.head(max_sample_rows).to_string(index=False))

    return "\n".join(lines)


def ask_gemini_safely(client: genai.Client, prompt: str) -> str:
    """
    Calls Gemini Flash with automatic exponential backoff + multi-model fallback
    so transient 429/503 'Model is busy' errors never break the user experience.
    """
    retryable_codes = {408, 429, 500, 502, 503, 504}
    status_box = st.empty()

    for model_name in FLASH_MODELS:
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            "You are an expert Data Analyst. Answer the user's question clearly, "
                            "accurately, and concisely using the provided dataset profile and statistics. "
                            "If a CSV is provided, ground every number in the dataset summary. "
                            "Use bullet points and Markdown tables when helpful."
                        ),
                        temperature=0.2,
                    ),
                )
                status_box.empty()
                return response.text or "No response generated."

            except APIError as e:
                code = getattr(e, "code", None)
                if code in retryable_codes:
                    if attempt < 3:
                        wait_sec = (1.5 ** attempt) + random.uniform(0.2, 0.7)
                        status_box.info(
                            f"High server traffic on `{model_name}` — retrying automatically in {wait_sec:.1f}s..."
                        )
                        time.sleep(wait_sec)
                    else:
                        # Switch immediately to next Flash model
                        break
                else:
                    status_box.empty()
                    return f"API Error ({code}): {e.message}"

            except Exception:
                if attempt < 3:
                    time.sleep(1.5)
                else:
                    break

    status_box.empty()
    return "All Flash models are temporarily busy due to heavy traffic. Please press Enter again in a few seconds."


# --- UI matching your screenshot ---
uploaded_file = st.file_uploader("Upload a CSV file (Optional)", type=["csv"])

dataset_context = ""
if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    df = load_csv(file_bytes)
    st.dataframe(df.head(100), use_container_width=True)
    dataset_context = build_dataset_context(file_bytes)

question = st.text_input(
    "Type your question here and press Enter",
    placeholder="summarize dataset",
)

if question.strip():
    # Prevent duplicate calls on fast double-Enter for the exact same prompt + file
    file_id = uploaded_file.name if uploaded_file else "no_file"
    cache_key = f"{file_id}::{question.strip()}"

    if "qa_cache" not in st.session_state:
        st.session_state["qa_cache"] = {}

    if cache_key in st.session_state["qa_cache"]:
        answer = st.session_state["qa_cache"][cache_key]
    else:
        client = get_client()
        if dataset_context:
            full_prompt = (
                f"User Question: {question.strip()}\n\n"
                f"Uploaded CSV Dataset Profile:\n{dataset_context}"
            )
        else:
            full_prompt = f"User Question (no CSV uploaded): {question.strip()}"

        with st.spinner("Analyzing..."):
            answer = ask_gemini_safely(client, full_prompt)
            st.session_state["qa_cache"][cache_key] = answer

    st.markdown("### Answer")
    st.markdown(answer)