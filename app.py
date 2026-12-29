"""Mortgage Default Risk Dashboard (Streamlit)
Run:  streamlit run app.py
Looks for mortgage_applications.csv and repayment_history.csv next to this file,
in ./data, or lets you upload them from the sidebar."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Mortgage Risk Dashboard", page_icon="🏠", layout="wide")
RED, BLUE, GREEN = "#e5484d", "#2f6fed", "#16a394"
st.markdown("""<style>
.block-container{padding-top:1.6rem}
div[data-testid="stMetric"]{background:rgba(120,130,160,.10);border:1px solid rgba(120,130,160,.25);
 padding:14px 16px;border-radius:14px}
</style>""", unsafe_allow_html=True)

NUM = ["age", "income", "credit_score", "employment_years", "loan_amount", "interest_rate", "loan_term"]
CAT = ["occupation", "home_ownership"]

# ---------- data ----------
def find(name):
    for p in (Path(__file__).parent / name, Path(__file__).parent / "data" / name, Path(__file__).parent.parent / "data" / name, Path("data") / name):
        if p.exists():
            return p
    return None

@st.cache_data(show_spinner=False)
def load(app_src, rep_src):
    a, r = pd.read_csv(app_src), pd.read_csv(rep_src)
    d = a.merge(r, on="loan_id", how="inner")
    d["credit_band"] = pd.cut(d.credit_score, [0, 580, 670, 740, 900], right=False,
        labels=["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Excellent (740+)"]).astype(object).fillna("Unknown")
    d["income_band"] = pd.cut(d.income, [0, 40e3, 70e3, 100e3, 150e3, 1e9], right=False,
        labels=["<40k", "40-70k", "70-100k", "100-150k", "150k+"]).astype(object).fillna("Unknown")
    d["age_group"] = pd.cut(d.age, [0, 31, 41, 51, 61, 120], right=False,
        labels=["<31", "31-40", "41-50", "51-60", "61+"]).astype(str)
    d["term_label"] = d.loan_term.astype(int).astype(str) + " yrs"
    d["status"] = np.where(d["default"] == 1, "Default", "Repaid")
    return d

pa, pr = find("mortgage_applications.csv"), find("repayment_history.csv")
with st.sidebar:
    st.title("🏠 Mortgage Risk")
    if not (pa and pr):
        st.warning("CSV files not found - upload them.")
        fa = st.file_uploader("mortgage_applications.csv", type="csv")
        fr = st.file_uploader("repayment_history.csv", type="csv")
        if not (fa and fr):
            st.stop()
        pa, pr = fa, fr
df = load(pa, pr)

# ---------- filters ----------
with st.sidebar:
    st.subheader("Filters")
    occ = st.multiselect("Occupation", sorted(df.occupation.unique()), default=sorted(df.occupation.unique()))
    home = st.multiselect("Home ownership", sorted(df.home_ownership.unique()), default=sorted(df.home_ownership.unique()))
    term = st.multiselect("Loan term (years)", sorted(df.loan_term.unique()), default=sorted(df.loan_term.unique()))
    age = st.slider("Age", int(df.age.min()), int(df.age.max()), (int(df.age.min()), int(df.age.max())))
    lo, hi = int(df.loan_amount.min() // 1000 * 1000), int(-(-df.loan_amount.max() // 1000) * 1000)
    amt = st.slider("Loan amount ($)", lo, hi, (lo, hi), step=1000)
    cb = st.multiselect("Credit band", ["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Excellent (740+)", "Unknown"],
                        default=["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Excellent (740+)", "Unknown"])
f = df[df.occupation.isin(occ) & df.home_ownership.isin(home) & df.loan_term.isin(term)
       & df.age.between(*age) & df.loan_amount.between(*amt) & df.credit_band.isin(cb)]
if f.empty:
    st.error("No loans match the current filters.")
    st.stop()

st.title("Mortgage Portfolio Risk Dashboard")
st.caption(f"Showing {len(f):,} of {len(df):,} loans")

# ---------- KPIs ----------
rate, base = f["default"].mean(), df["default"].mean()
k = st.columns(6)
k[0].metric("Applications", f"{len(f):,}")
k[1].metric("Loan volume", f"${f.loan_amount.sum()/1e6:,.1f}M")
k[2].metric("Default rate", f"{rate:.1%}", f"{(rate-base)*100:+.1f} pts vs all", delta_color="inverse")
k[3].metric("Avg interest", f"{f.interest_rate.mean():.2f}%")
k[4].metric("Avg credit score", f"{f.credit_score.mean():.0f}")
k[5].metric("Exposure in default", f"{f.loc[f['default']==1,'loan_amount'].sum()/f.loan_amount.sum():.1%}")

t1, t2, t3, t4 = st.tabs(["📊 Overview", "🔍 Risk drivers", "🤖 Model & scorer", "🗂 Data"])

def rate_bar(col, title, order=None):
    g = f.groupby(col)["default"].agg(rate="mean", n="size").reset_index()
    if order:
        g[col] = pd.Categorical(g[col], [o for o in order if o in set(g[col])], ordered=True)
        g = g.sort_values(col)
    fig = px.bar(g, x=col, y="rate", text=g.rate.map("{:.0%}".format), hover_data={"n": True, "rate": ":.1%"},
                 color="rate", color_continuous_scale=["#16a394", "#f5a524", "#e5484d"], title=title)
    fig.add_hline(y=base, line_dash="dot", annotation_text="portfolio avg")
    fig.update_layout(coloraxis_showscale=False, yaxis_tickformat=".0%", yaxis_title="Default rate", xaxis_title=None,
                      margin=dict(t=50, b=10))
    return fig

with t1:
    c1, c2 = st.columns(2)
    c1.plotly_chart(rate_bar("credit_band", "Default rate by credit score band",
        ["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Excellent (740+)", "Unknown"]), width="stretch")
    c2.plotly_chart(rate_bar("income_band", "Default rate by income band",
        ["<40k", "40-70k", "70-100k", "100-150k", "150k+", "Unknown"]), width="stretch")
    c3, c4 = st.columns(2)
    c3.plotly_chart(rate_bar("home_ownership", "Default rate by home ownership"), width="stretch")
    c4.plotly_chart(rate_bar("occupation", "Default rate by occupation"), width="stretch")
    c5, c6 = st.columns([1, 2])
    pie = px.pie(f, names="status", color="status", hole=.55, title="Outcome split",
                 color_discrete_map={"Default": RED, "Repaid": GREEN})
    c5.plotly_chart(pie, width="stretch")
    ag = f.groupby("age_group").agg(apps=("loan_id", "size"), rate=("default", "mean")).reset_index()
    fig = go.Figure([go.Bar(x=ag.age_group, y=ag.apps, name="Applications", marker_color=BLUE, opacity=.7),
                     go.Scatter(x=ag.age_group, y=ag.rate, name="Default rate", yaxis="y2", mode="lines+markers",
                                line=dict(color=RED, width=3))])
    fig.update_layout(title="Applications and default rate by age group", margin=dict(t=50),
                      yaxis2=dict(overlaying="y", side="right", tickformat=".0%", showgrid=False), legend=dict(orientation="h"))
    c6.plotly_chart(fig, width="stretch")

with t2:
    st.markdown("**Heat-map:** default rate by credit band and income band (cell label = loans in cell)")
    ho = ["<40k", "40-70k", "70-100k", "100-150k", "150k+", "Unknown"]
    ro = ["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Excellent (740+)", "Unknown"]
    pv = f.pivot_table(index="credit_band", columns="income_band", values="default", aggfunc="mean").reindex(index=ro, columns=ho)
    cn = f.pivot_table(index="credit_band", columns="income_band", values="default", aggfunc="size").reindex(index=ro, columns=ho)
    hm = go.Figure(go.Heatmap(z=pv.values, x=ho, y=ro, colorscale="RdYlGn_r", zmin=0, zmax=1,
                              text=[[("" if pd.isna(v) else f"{v:.0%}\n(n={int(c)})") for v, c in zip(a, b)] for a, b in zip(pv.values, cn.values)],
                              texttemplate="%{text}", colorbar=dict(tickformat=".0%")))
    hm.update_layout(height=430, margin=dict(t=10))
    st.plotly_chart(hm, width="stretch")
    a, b = st.columns(2)
    x = a.selectbox("X axis", NUM, index=2)
    y = b.selectbox("Y axis", NUM, index=5)
    samp = f.sample(min(len(f), 3000), random_state=1)
    st.plotly_chart(px.scatter(samp, x=x, y=y, color="status", opacity=.55, size="loan_amount", size_max=11,
                    color_discrete_map={"Default": RED, "Repaid": GREEN}, hover_data=["loan_id"],
                    title="Loan scatter (sample of up to 3,000 loans)"), width="stretch")
    st.plotly_chart(px.box(f, x="status", y="income", color="status", color_discrete_map={"Default": RED, "Repaid": GREEN},
                    title="Income distribution: default vs repaid"), width="stretch")
    st.info("Note: in this data every loan with 2+ missed payments is flagged as default, so missed payments and days past due "
            "restate the outcome. They are excluded from the model below.")

@st.cache_resource(show_spinner="Training model...")
def train(_d, key):
    X, y = _d[NUM + CAT], _d["default"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=37, stratify=y)
    pre = ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM),
                             ("c", OneHotEncoder(handle_unknown="ignore"), CAT)])
    m = Pipeline([("p", pre), ("lr", LogisticRegression(max_iter=500))]).fit(Xtr, ytr)
    pr_ = m.predict_proba(Xte)[:, 1]
    return m, accuracy_score(yte, pr_ > .5), roc_auc_score(yte, pr_), confusion_matrix(yte, pr_ > .5)

with t3:
    model, acc, auc, cm = train(df, len(df))
    st.subheader("Logistic Regression on application-time features")
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy (20% test)", f"{acc:.1%}"); m2.metric("ROC AUC", f"{auc:.3f}")
    m3.metric("Recall (default)", f"{cm[1,1]/cm[1].sum():.1%}")
    cc1, cc2 = st.columns(2)
    cmf = px.imshow(cm, text_auto=True, x=["Pred: repaid", "Pred: default"], y=["Actual: repaid", "Actual: default"],
                    color_continuous_scale="Blues", title="Confusion matrix")
    cmf.update_layout(coloraxis_showscale=False)
    cc1.plotly_chart(cmf, width="stretch")
    cc2.markdown("#### Your Spark MLlib run (reference)")
    cc2.table(pd.DataFrame({"Income band": ["Under $40k", "$40k-$69,999", "$70k-$99,999", "$100k-$149,999", "$150k+"],
                            "Predicted": [.5763, .4418, .3228, .2088, .0914], "Observed": [.7281, .4208, .2635, .201, .25],
                            "Borrowers": [217, 518, 812, 408, 20]}).set_index("Income band"))
    cc2.caption("Spark: accuracy 0.7858, ROC AUC 0.8185 (1,975 test rows). This tab retrains a similar model with scikit-learn.")
    st.divider()
    st.subheader("Score a new applicant")
    s = st.columns(4)
    v = dict(age=s[0].number_input("Age", 18, 90, 40), income=s[1].number_input("Annual income ($)", 0, 1_000_000, 70000, 5000),
             credit_score=s[2].number_input("Credit score", 300, 850, 680), employment_years=s[3].number_input("Employment years", 0.0, 50.0, 8.0))
    s = st.columns(5)
    v.update(loan_amount=s[0].number_input("Loan amount ($)", 10000, 2_000_000, 300000, 10000),
             interest_rate=s[1].number_input("Interest rate (%)", 1.0, 20.0, 6.5, .25), loan_term=s[2].selectbox("Term (yrs)", [10, 15, 20, 25, 30], 3),
             occupation=s[3].selectbox("Occupation", sorted(df.occupation.unique())), home_ownership=s[4].selectbox("Home", sorted(df.home_ownership.unique())))
    p = float(model.predict_proba(pd.DataFrame([v]))[0, 1])
    g = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"}, title={"text": "Predicted default probability"},
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color="#333"),
                   steps=[dict(range=[0, 25], color="#bfe8de"), dict(range=[25, 50], color="#fde2a8"), dict(range=[50, 100], color="#f6b9bb")])))
    g.update_layout(height=300, margin=dict(t=50, b=0))
    st.plotly_chart(g, width="stretch")
    st.write("Risk level: " + ("🟢 Low" if p < .25 else "🟡 Medium" if p < .5 else "🔴 High"))

with t4:
    st.dataframe(f.drop(columns=["status"]), width="stretch", height=450)
    st.download_button("⬇ Download filtered data (CSV)", f.to_csv(index=False).encode(), "filtered_mortgages.csv", "text/csv")
