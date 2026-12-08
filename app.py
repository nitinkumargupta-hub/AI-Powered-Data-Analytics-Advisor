import os
import json
import pandas as pd
import streamlit as st
from pydantic import BaseModel, Field
from typing import List
from google import genai
from google.genai import types

# ---------------------------------------------------------
# 1. Pydantic Schemas for Guaranteed Structured Output
# ---------------------------------------------------------
class DataQualityIssue(BaseModel):
    column_or_scope: str = Field(description="Affected column name or 'Dataset-wide'")
    issue_type: str = Field(description="e.g., Missing Values, High Cardinality, Skewness, Duplicates, Type Mismatch")
    severity: str = Field(description="High, Medium, or Low")
    preprocessing_recommendation: str = Field(description="Specific actionable fix")

class RankedAlgorithm(BaseModel):
    rank: int
    algorithm_name: str = Field(description="Unrestricted ML algorithm name best suited for this task")
    suitability_score: str = Field(description="e.g., 95% or High")
    justification: str = Field(description="Why this algorithm fits the dataset size, feature types, and objective")

class AnalyticalObjective(BaseModel):
    objective_title: str = Field(description="Business/analytical goal, e.g., Customer Churn Prediction")
    problem_type: str = Field(description="e.g., Binary Classification, Regression, Clustering, Time-Series Forecasting, Anomaly Detection")
    target_variable: str = Field(description="Exact column name to predict, or 'None (Unsupervised)'")
    relevant_input_variables: List[str] = Field(description="List of exact predictor column names")
    best_suited_algorithm: str = Field(description="Top-ranked algorithm for this specific objective")
    best_algorithm_justification: str = Field(description="Detailed justification for selecting this algorithm over alternatives")
    ranked_algorithms: List[RankedAlgorithm] = Field(description="Top 3-4 ranked algorithms for this objective")

class StatisticalTechnique(BaseModel):
    technique_name: str = Field(description="e.g., Chi-Square Test, ANOVA, Pearson Correlation, PCA, Mann-Whitney U")
    applicable_columns: List[str]
    purpose: str = Field(description="What insight this statistical method uncovers")

class BusinessImpact(BaseModel):
    business_applications: List[str] = Field(description="Concrete real-world business use cases")
    expected_outcomes: List[str] = Field(description="Measurable KPIs or operational improvements")
    limitations_and_risks: List[str] = Field(description="Data biases, overfitting risks, or analytical caveats")

class AnalyticsAdvisorReport(BaseModel):
    dataset_domain_summary: str = Field(description="Brief inference of what domain/industry this dataset represents")
    data_quality_and_preprocessing: List[DataQualityIssue]
    analytical_objectives: List[AnalyticalObjective]
    statistical_techniques: List[StatisticalTechnique]
    business_impact: BusinessImpact


# ---------------------------------------------------------
# 2. Automatic Dataset Profiling Function
# ---------------------------------------------------------
def profile_dataset(df: pd.DataFrame) -> dict:
    """Extracts structural metadata, stats, missingness, and samples without overflowing LLM context."""
    total_rows, total_cols = df.shape
    duplicate_rows = int(df.duplicated().sum())

    columns_info = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0
        unique_count = int(series.nunique(dropna=True))
        dtype_str = str(series.dtype)

        col_summary = {
            "column_name": str(col),
            "pandas_dtype": dtype_str,
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "unique_values": unique_count,
            "sample_values": [str(x) for x in series.dropna().unique()[:5]]
        }

        # Add numeric stats if applicable
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            desc = series.describe()
            col_summary["stats"] = {
                "min": round(float(desc.get("min", 0)), 4) if pd.notna(desc.get("min")) else None,
                "mean": round(float(desc.get("mean", 0)), 4) if pd.notna(desc.get("mean")) else None,
                "median": round(float(series.median()), 4) if pd.notna(series.median()) else None,
                "max": round(float(desc.get("max", 0)), 4) if pd.notna(desc.get("max")) else None,
                "std": round(float(desc.get("std", 0)), 4) if pd.notna(desc.get("std")) else None,
            }
        columns_info.append(col_summary)

    # Include first 5 rows as JSON records for semantic context
    sample_rows = json.loads(df.head(5).to_json(orient="records", date_format="iso"))

    return {
        "row_count": total_rows,
        "column_count": total_cols,
        "duplicate_rows": duplicate_rows,
        "columns": columns_info,
        "sample_rows": sample_rows
    }


# ---------------------------------------------------------
# 3. Gemini API Integration
# ---------------------------------------------------------
def generate_ai_recommendations(profile: dict, api_key: str) -> AnalyticsAdvisorReport:
    client = genai.Client(api_key=api_key)

    prompt = f"""
    You are an expert Principal Data Scientist and Business Analytics Consultant.
    Analyze the following automated dataset profile and generate a comprehensive, dynamic Machine Learning and Data Analytics advisory report.

    Requirements:
    1. Examine column names, data types, distributions, missing values, and sample records to infer the dataset's domain.
    2. Identify all data quality issues (missing values, high cardinality, potential leakage, class imbalance, skewness, formatting issues) and exact preprocessing steps.
    3. Formulate 2 to 4 distinct, high-value analytical objectives (e.g., supervised prediction, segmentation/clustering, anomaly detection, or forecasting depending strictly on the actual columns).
    4. For each objective, specify exact target and input variables from the dataset, recommend and rank the most appropriate ML algorithms (DO NOT limit yourself to a basic list—consider gradient boosting, deep learning, linear/kernel methods, clustering, association rules, survival analysis, time-series models, etc. as appropriate for the data size and structure), and justify the #1 best-suited algorithm.
    5. Suggest relevant statistical and exploratory analytical techniques tailored to the specific column types.
    6. Detail business applications, expected measurable outcomes, and real-world limitations/risks.

    Dataset Profile:
    {json.dumps(profile, indent=2)}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AnalyticsAdvisorReport,
            temperature=0.2,
        ),
    )

    return AnalyticsAdvisorReport.model_validate_json(response.text)


# ---------------------------------------------------------
# 4. Streamlit User Interface
# ---------------------------------------------------------
st.set_page_config(page_title="AI-Powered Data Analytics Advisor", page_icon="📊", layout="wide")

st.title("📊 AI-Powered Data Analytics Advisor")
st.caption("Upload any CSV or Excel dataset for automated structural profiling and dynamic Gemini-powered ML strategy recommendations.")

# Sidebar for API Key configuration
with st.sidebar:
    st.header("Configuration")
    default_key = os.environ.get("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Google Gemini API Key",
        value=default_key,
        type="password",
        help="Get your key from Google AI Studio (aistudio.google.com)"
    )
    st.markdown("---")
    st.markdown("**Capabilities:**")
    st.markdown("- Automatic CSV/Excel schema & quality profiling")
    st.markdown("- Dynamic objective & target variable discovery")
    st.markdown("- Unrestricted ML algorithm ranking & justification")
    st.markdown("- Statistical methods & business impact mapping")

# File Uploader
uploaded_file = st.file_uploader("Upload Dataset (CSV or Excel)", type=["csv", "xlsx", "xls"])

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Error reading file: {e}")
        st.stop()

    # Step 1: Automated Data Profiling UI
    st.header("1. Automated Dataset Profiling")
    profile = profile_dataset(df)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Rows", f"{profile['row_count']:,}")
    m2.metric("Total Columns", profile["column_count"])
    m3.metric("Duplicate Rows", profile["duplicate_rows"])
    total_missing = sum(c["missing_count"] for c in profile["columns"])
    m4.metric("Total Missing Cells", f"{total_missing:,}")

    tab_schema, tab_preview = st.tabs(["Column Metadata & Data Types", "Data Preview (Top 10 Rows)"])

    with tab_schema:
        schema_df = pd.DataFrame([
            {
                "Column Name": c["column_name"],
                "Data Type": c["pandas_dtype"],
                "Missing Count": c["missing_count"],
                "Missing (%)": f"{c['missing_percentage']}%",
                "Unique Values": c["unique_values"],
                "Sample Values": ", ".join(c["sample_values"][:3])
            }
            for c in profile["columns"]
        ])
        st.dataframe(schema_df, use_container_width=True, hide_index=True)

    with tab_preview:
        st.dataframe(df.head(10), use_container_width=True)

    st.markdown("---")

    # Step 2: Gemini AI Recommendations
    st.header("2. Gemini AI Analytical & ML Recommendations")

    if not api_key:
        st.warning("Please enter your Google Gemini API Key in the sidebar (or configure `GEMINI_API_KEY` in environment secrets) to generate AI recommendations.")
    else:
        if st.button("🚀 Generate AI Analytics Strategy", type="primary"):
            with st.spinner("Analyzing dataset structure, quality, and optimal ML algorithms via Gemini API..."):
                try:
                    report = generate_ai_recommendations(profile, api_key)
                    st.session_state["report"] = report
                    st.session_state["file_analyzed"] = uploaded_file.name
                except Exception as e:
                    st.error(f"Gemini API Error: {e}")

        # Display report if generated for the current file
        if "report" in st.session_state and st.session_state.get("file_analyzed") == uploaded_file.name:
            report: AnalyticsAdvisorReport = st.session_state["report"]

            st.info(f"**Inferred Domain & Context:** {report.dataset_domain_summary}")

            # Requirement 3: Data Quality & Preprocessing
            st.subheader("A. Data Quality Issues & Preprocessing Requirements")
            dq_df = pd.DataFrame([
                {
                    "Column / Scope": item.column_or_scope,
                    "Issue Type": item.issue_type,
                    "Severity": item.severity,
                    "Recommended Preprocessing": item.preprocessing_recommendation
                }
                for item in report.data_quality_and_preprocessing
            ])
            st.dataframe(dq_df, use_container_width=True, hide_index=True)

            # Requirements 4, 5, 6: Objectives, Target/Inputs, Ranked Algorithms & Best Selection
            st.subheader("B. Analytical Objectives & Ranked ML Algorithms")
            for idx, obj in enumerate(report.analytical_objectives, 1):
                with st.expander(f"Objective {idx}: {obj.objective_title} ({obj.problem_type})", expanded=(idx == 1)):
                    c1, c2 = st.columns([1, 2])
                    c1.markdown(f"**Target Variable:** `{obj.target_variable}`")
                    c2.markdown(f"**Input Features:** {', '.join([f'`{v}`' for v in obj.relevant_input_variables])}")

                    st.success(f"🏆 **Best-Suited Algorithm:** **{obj.best_suited_algorithm}** — {obj.best_algorithm_justification}")

                    st.markdown("**Algorithm Ranking:**")
                    rank_df = pd.DataFrame([
                        {
                            "Rank": r.rank,
                            "Algorithm": r.algorithm_name,
                            "Suitability": r.suitability_score,
                            "Justification": r.justification
                        }
                        for r in sorted(obj.ranked_algorithms, key=lambda x: x.rank)
                    ])
                    st.table(rank_df)

            # Requirement 7: Statistical & Analytical Techniques
            st.subheader("C. Recommended Statistical & Analytical Techniques")
            stat_df = pd.DataFrame([
                {
                    "Technique": s.technique_name,
                    "Applicable Columns": ", ".join(s.applicable_columns),
                    "Analytical Purpose": s.purpose
                }
                for s in report.statistical_techniques
            ])
            st.dataframe(stat_df, use_container_width=True, hide_index=True)

            # Requirement 8: Business Applications, Outcomes & Limitations
            st.subheader("D. Business Impact, Expected Outcomes & Limitations")
            b1, b2, b3 = st.columns(3)
            with b1:
                st.markdown("**💼 Business Applications**")
                for app_item in report.business_impact.business_applications:
                    st.markdown(f"- {app_item}")
            with b2:
                st.markdown("**📈 Expected Outcomes**")
                for out_item in report.business_impact.expected_outcomes:
                    st.markdown(f"- {out_item}")
            with b3:
                st.markdown("**⚠️ Limitations & Risks**")
                for lim_item in report.business_impact.limitations_and_risks:
                    st.markdown(f"- {lim_item}")
