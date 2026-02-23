import streamlit as st
import pandas as pd
import plotly.express as px
from openai import OpenAI
from sklearn.linear_model import LinearRegression

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="AI Job Market Analytics Platform",
    layout="wide"
)

# ===============================
# DARK STARTUP STYLE
# ===============================
st.markdown("""
<style>
.block-container {padding-top: 1.5rem;}
h1 {font-weight:700;}
header {visibility: visible;}
</style>
""", unsafe_allow_html=True)

# ===============================
# SAFE AI CLIENT (INDUSTRY STYLE)
# ===============================
try:
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
    AI_ENABLED = True
except Exception:
    client = None
    AI_ENABLED = False

# ===============================
# HEADER
# ===============================
st.title("🚀 Job Market Analytics Platform")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "📈 Insights",
    "🔎 Dataset",
    "🤖 AI Assistant",
    "🧠 ML Predictor"
])

# ===============================
# LOAD DATA
# ===============================
@st.cache_data
def load_data():
    df = pd.read_csv("data/jobs.csv")

    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    exp_map = {'EN':'Entry Level','MI':'Mid Level','SE':'Senior Level','EX':'Executive Level'}
    remote_map = {0:'Onsite',50:'Hybrid',100:'Remote'}

    df['experience_level'] = df['experience_level'].map(exp_map)
    df['remote_ratio'] = df['remote_ratio'].map(remote_map)

    return df

df = load_data()

# ===============================
# SIDEBAR CONTROLS
# ===============================
st.sidebar.header("🎯 Dashboard Controls")

selected_jobs = st.sidebar.multiselect(
    "Compare Roles",
    df['job_title'].unique(),
    default=[df['job_title'].unique()[0]],
    key="job_select"
)

selected_exp = st.sidebar.selectbox(
    "Experience Level",
    df['experience_level'].unique(),
    key="exp_select"
)

salary_range = st.sidebar.slider(
    "Salary Range",
    int(df.salary_in_usd.min()),
    int(df.salary_in_usd.max()),
    (int(df.salary_in_usd.min()), int(df.salary_in_usd.max())),
    key="salary_slider"
)

filtered_df = df[
    (df['experience_level']==selected_exp) &
    (df['job_title'].isin(selected_jobs)) &
    (df['salary_in_usd']>=salary_range[0]) &
    (df['salary_in_usd']<=salary_range[1])
]

# ===============================
# TAB 1 — OVERVIEW (IMPROVED UI)
# ===============================
with tab1:

    base_df = filtered_df if not filtered_df.empty else df

    # ---------- KPI ROW ----------
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Jobs", len(base_df))
    col2.metric("Avg Salary", int(base_df.salary_in_usd.mean()))
    col3.metric("Remote %", int((base_df.remote_ratio=="Remote").mean()*100))

    st.markdown("---")

    # ---------- MINI VISUAL ROW ----------
    colA, colB = st.columns(2)

    with colA:
        st.markdown("### 📈 Salary Trend Overview")

        trend_df = base_df.groupby("work_year")["salary_in_usd"].mean().reset_index()

        fig_trend = px.line(
            trend_df,
            x="work_year",
            y="salary_in_usd",
            markers=True
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with colB:
        st.markdown("### 🧩 Top Roles Snapshot")

        role_df = base_df['job_title'].value_counts().head(5).reset_index()
        role_df.columns = ['job_title','count']

        fig_roles = px.bar(
            role_df,
            x='job_title',
            y='count',
            color='count'
        )
        st.plotly_chart(fig_roles, use_container_width=True)

    st.markdown("---")

    # ---------- QUICK DATA SNAPSHOT ----------
    st.markdown("### 🔎 Quick Data Preview")

    st.dataframe(base_df.head(10), use_container_width=True)

# ===============================
# TAB 2 — INSIGHTS
# ===============================
with tab2:

    st.subheader("📊 Top Job Roles")

    top_roles = df['job_title'].value_counts().head(10).reset_index()
    top_roles.columns=['job_title','count']

    fig1 = px.bar(top_roles,x='job_title',y='count',color='count')
    st.plotly_chart(fig1,use_container_width=True)

    if not filtered_df.empty:

        st.subheader("💰 Salary by Experience")

        exp_df = filtered_df.groupby('experience_level')['salary_in_usd'].mean().reset_index()

        fig2 = px.bar(exp_df,x='experience_level',y='salary_in_usd',color='experience_level')
        st.plotly_chart(fig2,use_container_width=True)

        st.subheader("📈 Salary Trend Compare")

        trend_df = filtered_df.groupby(['work_year','job_title'])['salary_in_usd'].mean().reset_index()

        fig3 = px.line(trend_df,x='work_year',y='salary_in_usd',
                       color='job_title',markers=True)
        st.plotly_chart(fig3,use_container_width=True)

        st.subheader("🧩 Role Distribution")

        pie_df = df['job_title'].value_counts().head(5).reset_index()
        pie_df.columns=['job_title','count']

        fig4 = px.pie(pie_df,values='count',names='job_title')
        st.plotly_chart(fig4,use_container_width=True)

        st.subheader("📊 Salary Distribution")

        fig5 = px.histogram(df,x='salary_in_usd',nbins=30)
        st.plotly_chart(fig5,use_container_width=True)

# ===============================
# TAB 3 — DATASET
# ===============================
with tab3:
    st.dataframe(df,use_container_width=True)

# ===============================
# TAB 4 — AI ASSISTANT (FIXED)
# ===============================
with tab4:

    st.subheader("🤖 AI Insights")

    if not AI_ENABLED:
        st.warning("⚠️ AI Assistant disabled — No API key found.")
    else:

        if st.button("Generate AI Market Insight", key="ai_insight_btn"):

            if not filtered_df.empty:

                summary = filtered_df.groupby(
                    ['job_title','experience_level']
                )['salary_in_usd'].mean().head(10).to_string()

                prompt = f"Give professional data science insights:\n{summary}"

                response = client.chat.completions.create(
                    model="gpt-5-mini",
                    messages=[{"role":"user","content":prompt}]
                )

                st.success(response.choices[0].message.content)

        user_query = st.text_input("Ask anything about this dataset", key="ai_query")

        if user_query:

            context = filtered_df.head(20).to_string()

            response = client.chat.completions.create(
                model="gpt-5-mini",
                messages=[{"role":"user","content":f"{user_query}\n{context}"}]
            )

            st.info(response.choices[0].message.content)

# ===============================
# TAB 5 — ML PREDICTOR
# ===============================
with tab5:

    st.subheader("🧠 Salary Prediction Model")

    ml_df = df[['experience_level','job_title','salary_in_usd']].dropna()

    X = pd.get_dummies(ml_df[['experience_level','job_title']])
    y = ml_df['salary_in_usd']

    model = LinearRegression()
    model.fit(X,y)

    pred_exp = st.selectbox("Experience",df['experience_level'].unique(),key="ml_exp")
    pred_job = st.selectbox("Role",df['job_title'].unique(),key="ml_job")

    input_df = pd.DataFrame({
        'experience_level':[pred_exp],
        'job_title':[pred_job]
    })

    input_encoded = pd.get_dummies(input_df).reindex(columns=X.columns,fill_value=0)

    if st.button("Predict Salary", key="predict_salary_btn"):
        prediction = model.predict(input_encoded)[0]
        st.success(f"💰 Estimated Salary: ${int(prediction):,}")