from __future__ import annotations

import io
import uuid
import logging
import time
import os
import json
import hashlib
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from datanex import engine, storage, email_service, ocr
from datanex.collections import CollectionJoinError, combine_related_frames
from datanex.business_intel import assess_compatibility, recommendations
from datanex.industry_intelligence import analyze_industry


st.set_page_config(page_title="DataNex Â· Data intelligence", page_icon="â—ˆ", layout="wide", initial_sidebar_state="expanded")
storage.init_db()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("datanex")
try:
    email_service.validate_production()
    email_config_error=None
except email_service.EmailConfigurationError as exc:
    email_config_error=str(exc)


@st.cache_data(max_entries=8, show_spinner=False)
def load_frame_cached(path: str, file_mtime: float, file_size: int, filename: str) -> pd.DataFrame:
    return engine.read_dataset(filename, Path(path).read_bytes())


@st.cache_data(max_entries=24, show_spinner=False)
def cached_profile(frame: pd.DataFrame) -> dict:
    return engine.profile(frame)


@st.cache_data(max_entries=24, show_spinner=False)
def cached_column_profile(frame: pd.DataFrame) -> pd.DataFrame:
    return engine.column_profile(frame)


@st.cache_data(max_entries=24, show_spinner=False)
def cached_issues(frame: pd.DataFrame) -> pd.DataFrame:
    return engine.issues(frame)


@st.cache_data(max_entries=24, show_spinner=False)
def cached_quality(frame: pd.DataFrame) -> dict:
    return engine.quality(frame)


@st.cache_data(max_entries=24, show_spinner=False)
def cached_correlation(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    return frame[list(columns)].corr(numeric_only=True)


@st.cache_data(max_entries=24, show_spinner=False)
def cached_business_insights(frame: pd.DataFrame, industry: str) -> list[dict]:
    return recommendations(frame, industry)


@st.cache_data(max_entries=24, show_spinner=False)
def cached_industry_analysis(frame:pd.DataFrame,industry:str,overrides_json:str)->dict:
    return analyze_industry(frame,industry,json.loads(overrides_json))

INDUSTRIES = ["Retail", "Healthcare", "Manufacturing"]
ROLES = ["Business owner", "Data analyst", "Data scientist", "Data engineer", "Administrator", "Developer", "Operations manager", "Other"]
NAV = ["Overview", "Dashboard", "Data Sources", "Upload Dataset", "Upload related files", "Data Profiling", "Exploratory Data Analysis", "Data Quality", "Anomaly Detection", "Data Cleaning", "Feature Intelligence", "Document Intelligence", "ML Workspace", "Predictions", "Model Comparison", "Experiment History", "Business Insights", "Industry Analytics", "Reports", "Dataset History", "Settings", "Help and Documentation", "My Profile", "Workspace Settings", "Account Settings", "Security", "Change Password"]
NAV_GROUPS = {
    "GENERAL": ["Overview", "Dashboard", "Data Sources", "Upload Dataset", "Upload related files"],
    "DATA INTELLIGENCE": ["Data Profiling", "Exploratory Data Analysis", "Data Quality", "Anomaly Detection", "Data Cleaning", "Feature Intelligence", "Document Intelligence"],
    "MACHINE LEARNING": ["ML Workspace", "Predictions", "Model Comparison", "Experiment History"],
    "BUSINESS INTELLIGENCE": ["Business Insights", "Industry Analytics", "Reports"],
    "MANAGEMENT": ["Dataset History", "Settings", "Help and Documentation", "Security", "Change Password"],
}


def _target_suggestions(df: pd.DataFrame) -> list[str]:
    """Put explicitly outcome-like fields first without silently selecting one."""
    preferred = ("target", "outcome", "label", "charges", "claim", "cost", "revenue", "sales", "defect", "status", "price")
    eligible = []
    for column in df.columns:
        series = df[column]
        unique = series.nunique(dropna=True)
        if unique < 2:
            continue
        if pd.api.types.is_numeric_dtype(series) and unique >= 2:
            eligible.append(column)
        elif 2 <= unique <= min(30, max(2, len(df) // 2)):
            eligible.append(column)
    return sorted(eligible or list(df.columns), key=lambda c: (not any(term in str(c).lower() for term in preferred), list(df.columns).index(c)))


def business_field_label(column:str)->str:
    """Turn common field names into labels a nontechnical owner can scan."""
    known={"age":"Age","bmi":"Body mass index (BMI)","smoker":"Smoking status","sex":"Sex","children":"Number of dependents","region":"Area / region","charges":"Recorded charges","revenue":"Recorded revenue","sales":"Recorded sales","quantity":"Units / quantity","quantity_sold":"Units sold","product":"Product","product_name":"Product","price":"Price","unit_price":"Price per unit","cost":"Cost","date":"Date","appointment_date":"Appointment date","wait_minutes":"Waiting time (minutes)","production_output":"Production output","defect_count":"Defect count","target":"Outcome"}
    normalized=str(column).strip().lower().replace("-","_").replace(" ","_")
    return known.get(normalized,normalized.replace("_"," ").strip().capitalize())


def render_evaluation_metric_guide(task:str|None=None)->None:
    with st.expander("What the saved evaluation measures mean"):
        if task in (None,"regression"):
            st.write("For numeric outcomes, MAE and RMSE measure prediction error in the target's units; lower is closer on the held-out records. RMSE gives larger errors more weight. MSE is squared error in squared target units. RÂ² measures variance explained against an average-only baseline; it is not business value and can be negative.")
        if task in (None,"classification"):
            st.write("For categories, accuracy is the share assigned correctly. Precision describes how often positive flags were correct (false alarms); recall describes how many actual positives were found (missed cases). Weighted F1 combines precision and recall across classes, weighted by class size. The appropriate trade-off depends on the use case.")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#080a12; --surface:#10131e; --raised:#151a28; --line:#252b3a; --text:#eef1fa; --muted:#8f98ad; --blue:#6487ff; --cyan:#48d7e8; --violet:#9b70ff; }
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:radial-gradient(ellipse at 92% 4%,rgba(29,180,255,.18),transparent 34%),radial-gradient(ellipse at 8% 28%,rgba(136,70,255,.16),transparent 32%),var(--bg);color:var(--text);}
[data-testid="stHeader"] {background:rgba(8,10,18,.85);}
[data-testid="stToolbar"], [data-testid="stStatusWidget"], .stDeployButton {display:none!important;}
[data-testid="stSidebar"] {background:#0b0e17;border-right:1px solid var(--line);}
[data-testid="stSidebar"] > div {padding-top:1rem;}
h1,h2,h3 {font-family:'Manrope',sans-serif;letter-spacing:-.035em;color:#f4f6ff;}
p, label, [data-testid="stMarkdownContainer"] {color:#c5cad8;}
div[data-testid="stMetric"] {background:#18264b;border:1px solid #526dc488;padding:18px 20px;border-radius:14px;box-shadow:0 10px 28px rgba(28,55,132,.14);}
[data-testid="stMetricLabel"] {color:#99a4bb!important;font-size:.84rem;}
[data-testid="stMetricValue"] {color:#f3f5ff!important;font-weight:700;}
.hero {position:relative;overflow:hidden;min-height:440px;border:1px solid #35477a;border-radius:26px;padding:clamp(30px,5.5vw,72px);background:radial-gradient(ellipse at 90% 20%,rgba(26,211,236,.34),transparent 30%),radial-gradient(ellipse at 72% 80%,rgba(173,68,255,.42),transparent 36%),linear-gradient(118deg,#10172d,#152c66 56%,#27205c);box-shadow:0 28px 90px rgba(32,92,255,.18);}
.hero:after {content:'';position:absolute;inset:0;pointer-events:none;opacity:.62;background:linear-gradient(112deg,transparent 38%,rgba(59,209,245,.12) 68%,rgba(184,92,255,.15));}
.hero-copy {position:relative;z-index:2;max-width:690px;}
.eyebrow {color:#90b6ff;text-transform:uppercase;letter-spacing:.16em;font-size:.75rem;font-weight:700;}
.hero h1 {font-size:clamp(2.7rem,5.4vw,4.5rem);line-height:1.02;margin:18px 0;color:#fff;}
.hero p {font-size:1.1rem;line-height:1.75;color:#d5e4ff;max-width:590px;}
.hero-points {display:flex;flex-wrap:wrap;gap:10px;margin-top:24px}.hero-point {padding:8px 13px;border:1px solid #ffffff35;border-radius:999px;background:#ffffff12;color:#eff8ff;font-size:.82rem;font-weight:600;}
.feature-card {height:100%;min-height:178px;padding:24px;border:1px solid #ffffff24;border-radius:18px;background:#17243b;transition:transform .18s,border-color .18s,box-shadow .18s;}
.feature-card:hover {transform:translateY(-4px);border-color:#8db7ff88;box-shadow:0 16px 32px #08112688;}
.feature-card h3 {font-size:1.08rem;margin:12px 0 8px;color:#fff}.feature-card p {font-size:.92rem;color:#d0d8e8;line-height:1.6}
.feature-card-blue {background:#17345d;border-top:3px solid #66a9ff}.feature-card-cyan {background:#16404a;border-top:3px solid #57d9dc}.feature-card-violet {background:#332552;border-top:3px solid #b28aff}.feature-card-coral {background:#49293e;border-top:3px solid #ff8b9b}.feature-card-green {background:#1b3e39;border-top:3px solid #60d3a3}
.feature-label {font-size:.72rem;color:#b6dcff;text-transform:uppercase;letter-spacing:.15em;font-weight:750;}
.section-label {color:#91a0be;letter-spacing:.14em;text-transform:uppercase;font-size:.73rem;font-weight:700;}
.auth-panel {height:100%;min-height:590px;padding:clamp(30px,5vw,68px);border:1px solid var(--line);border-radius:18px;background:#0d1019;}
.auth-panel-marker {display:none;}
div[data-testid="stColumn"]:has(.auth-panel-marker) {min-height:590px;padding:clamp(24px,3.8vw,54px);border:1px solid var(--line);border-radius:18px;background:linear-gradient(150deg,#111622,#0b0e15);}
.auth-visual {height:100%;min-height:590px;border:1px solid #292d48;border-radius:18px;position:relative;overflow:hidden;background:radial-gradient(ellipse at 44% 45%,#263d99 0%,#14204c 38%,#101321 76%);display:flex;align-items:flex-end;padding:34px;}
.auth-visual:before {content:'';position:absolute;width:390px;height:390px;left:16%;top:11%;border:2px solid #79c7ff77;border-radius:40%;transform:rotate(35deg);box-shadow:0 0 45px #3357db88,inset 0 0 45px #51b5ff55;}
.auth-visual:after {content:'';position:absolute;width:290px;height:290px;left:30%;top:24%;border:2px solid #b482ff88;border-radius:43%;transform:rotate(-28deg);box-shadow:0 0 45px #8261f877;}
.auth-visual-copy {position:relative;z-index:2;max-width:390px}.auth-visual-copy h2{font-size:1.7rem}.auth-visual-copy p{color:#c2c8de}
.stButton>button {border-radius:9px;border:1px solid #34415d;background:linear-gradient(100deg,#466bea,#7956df);color:white;font-weight:650;min-height:42px;transition:filter .15s,transform .15s;}
.stButton>button:hover {filter:brightness(1.12);border-color:#8298ff;transform:translateY(-1px);}
.stDownloadButton>button {border-radius:9px;border:1px solid #33405a;background:#141a28;color:#e8ecfa;}
input,textarea,[data-baseweb="select"]>div {border-radius:8px!important;}
hr {border-color:#242a38!important;}
@media(max-width:850px){.hero{min-height:420px}.auth-visual{min-height:320px}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
</style>
""", unsafe_allow_html=True)


def brand():
    st.markdown("<div style='font:800 1.35rem Manrope;color:#f3f5ff;letter-spacing:-.06em'>DATANEX <span style='font:500 .72rem DM Sans;color:#a8bedc;letter-spacing:.12em'>BUSINESS INTELLIGENCE</span></div>",unsafe_allow_html=True)


def login_page():
    brand()
    local_reset_allowed=email_service.development_reset_link_enabled(st.get_option("server.address"))
    if email_config_error: st.error(f"Administrator configuration required: {email_config_error}")
    st.write("")
    left, right = st.columns([1.04, .96], gap="large")
    with left:
        st.markdown("<div class='auth-visual'><div class='auth-visual-copy'><div class='eyebrow'>Transform data. Discover intelligence.</div><h2>Make every dataset more useful.</h2><p>Understand the shape, quality, and potential of your data in one focused workspace.</p></div></div>", unsafe_allow_html=True)
    with right:
        st.markdown("<span class='auth-panel-marker'></span>", unsafe_allow_html=True)
        next_mode=st.session_state.pop("pending_auth_mode",None)
        if next_mode in ("Sign in","Create account","Forgot password"):
            st.session_state.auth_mode=next_mode
        mode = st.radio("Account", ["Sign in", "Create account", "Forgot password"], horizontal=True, label_visibility="collapsed", key="auth_mode")
        st.markdown("### Welcome back." if mode == "Sign in" else "### Reset your password" if mode=="Forgot password" else "### Create your workspace")
        st.caption("Sign in to continue to your DataNex workspace." if mode == "Sign in" else "Enter your account email. We will email a one-time reset link when delivery is configured; in local development, a reset link is shown here." if mode=="Forgot password" else "Set up your account and choose an industry workspace.")
        if mode == "Sign in":
            with st.form("login"):
                email = st.text_input("Email", placeholder="you@company.com")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in", use_container_width=True)
            if submitted:
                user = storage.authenticate(email, password)
                if user:
                    st.session_state.user = user
                    st.rerun()
                else:
                    st.error("Email or password is incorrect.")
            if st.button("Forgot password?"):
                st.session_state.pending_auth_mode="Forgot password"; st.rerun()
        elif mode == "Forgot password":
            with st.form("forgot_password"):
                email=st.text_input("Account email")
                submitted=st.form_submit_button("Send reset instructions",use_container_width=True)
            if submitted:
                try:
                    status,token=storage.request_password_reset(email)
                    if status=="rate_limited":
                        st.warning("Too many reset requests were made for this address. Wait one hour before requesting another link.")
                    elif not token:
                        st.success("If an account matches this address, youâ€™ll receive reset instructions if email delivery is available.")
                    else:
                        base=os.getenv("APP_BASE_URL", "http://127.0.0.1:8501").rstrip("/")
                        reset_url=f"{base}/?reset_token={token}"
                        if email_service.provider():
                            try:
                                email_service.send_reset_email(email.strip(),reset_url)
                                st.success("If an account matches this address, reset instructions have been sent.")
                            except Exception:
                                logger.exception("password_reset_email_delivery_failed")
                                if local_reset_allowed:
                                    st.warning("Email delivery failed in this development workspace. Use this one-time reset link instead; it expires in 30 minutes.")
                                    st.code(reset_url)
                                else:
                                    st.error("We could not deliver the reset email. Please try later or contact the workspace administrator.")
                        elif local_reset_allowed:
                            st.info("No email provider is configured for this local workspace. Use this one-time reset link; it expires in 30 minutes and can be used once.")
                            st.code(reset_url)
                        else:
                            st.success("If an account matches this address, youâ€™ll receive reset instructions if email delivery is available.")
                            st.caption("Administrator: configure Resend or SMTP to deliver reset emails, or enable development reset links for a local workspace.")
                except Exception:
                    logger.exception("password_reset_email_failed")
                    st.error("We could not deliver the reset email. Please try later or contact the workspace administrator.")
        else:
            with st.form("register"):
                name = st.text_input("Full name")
                email = st.text_input("Work email")
                organization = st.text_input("Organization")
                industry = st.selectbox("Industry", INDUSTRIES)
                role = st.selectbox("Your role", ROLES)
                p1 = st.text_input("Password Â· 10 characters minimum", type="password")
                p2 = st.text_input("Confirm password", type="password")
                agree = st.checkbox("I understand this local workspace stores files on this device.")
                submitted = st.form_submit_button("Create account", use_container_width=True)
            if submitted:
                if p1 != p2:
                    st.error("Passwords do not match.")
                elif not agree:
                    st.error("Please acknowledge the local storage behavior.")
                else:
                    ok, message = storage.create_user(name,email,p1,organization,industry,role)
                    (st.success if ok else st.error)(message)


def password_reset_page(token:str):
    brand()
    st.markdown("## Choose a new password")
    with st.form("reset_password"):
        first=st.text_input("New password Â· at least 10 characters",type="password")
        second=st.text_input("Confirm new password",type="password")
        submitted=st.form_submit_button("Reset password",type="primary")
    if submitted:
        if first!=second: st.error("Passwords do not match.")
        else:
            ok,message=storage.consume_password_reset(token,first)
            if ok:
                st.success(message)
                st.query_params.clear()
                st.session_state.auth_mode="Sign in"
                st.rerun()
            else: st.error(message)
    if st.button("Back to sign in"):
        st.query_params.clear(); st.session_state.auth_mode="Sign in"; st.rerun()


def landing_page():
    nav, links, actions = st.columns([1.2, 3, 1.5])
    with nav:
        brand()
    with links:
        st.markdown("<div style='display:flex;justify-content:center;gap:24px;padding-top:10px'><a href='#home'>Home</a><a href='#product'>What you can do</a><a href='#industries'>Industries</a><a href='#how-it-works'>How it works</a></div>",unsafe_allow_html=True)
    with actions:
        left,right=st.columns(2)
        if left.button("Sign in",use_container_width=True):st.session_state.auth_mode="Sign in";st.rerun()
        if right.button("Create account",use_container_width=True):st.session_state.auth_mode="Create account";st.rerun()
    st.markdown("""
    <div id='home'></div>
    <section class='hero'>
      <div class='hero-copy'>
        <div class='eyebrow'>Clear insights for everyday business</div>
        <h1>Make your data<br>work for your business.</h1>
        <p>Bring related files together, see what is changing, and get a clear explanation of what your business data may mean. No coding or data science background needed.</p>
        <div class='hero-points'><span class='hero-point'>Understand sales and costs</span><span class='hero-point'>Spot operational issues</span><span class='hero-point'>Plan your next step</span></div>
      </div>
    </section>
    """,unsafe_allow_html=True)
    st.write("")
    st.markdown("<div id='product'></div>",unsafe_allow_html=True)
    st.markdown("### From business files to clear next steps")
    st.caption("Upload one file or combine related files. DataNex keeps originals safe and explains results in plain language.")
    cards=[
        ("01 / START WITH YOUR DATA","Upload and combine","Bring sales, stock, customer, billing or production files together using the fields you choose.","feature-card-blue"),
        ("02 / SEE WHAT IS INSIDE","Understand your data","Get a clear view of records, missing information, unusual values and patterns.","feature-card-cyan"),
        ("03 / FIND WHAT MATTERS","Review business insights","See evidence-backed findings for retail, healthcare operations or manufacturing.","feature-card-violet"),
        ("04 / PLAN WITH CONTEXT","Explore an estimate","Check an evaluated estimate against past records and see what it means in familiar language.","feature-card-coral"),
        ("05 / TAKE THE NEXT STEP","Keep control","Review suggestions, correct field meanings and decide what action makes sense for your business.","feature-card-green"),
    ]
    cols=st.columns(5)
    for col,(label,title,description,color) in zip(cols,cards):
        with col:st.markdown(f"<div class='feature-card {color}'><div class='feature-label'>{label}</div><h3>{title}</h3><p>{description}</p></div>",unsafe_allow_html=True)
    st.markdown("<div id='industries'></div>",unsafe_allow_html=True)
    st.write("")
    st.markdown("### Built around the work you do")
    industries=[
        ("RETAIL","Retail business","Review recorded sales, product margins and stock patterns when the required fields are available.","feature-card-blue"),
        ("HEALTHCARE","Healthcare operations","Understand appointment flow, waiting patterns and resource use. DataNex does not make clinical decisions.","feature-card-cyan"),
        ("MANUFACTURING","Manufacturing","Review production, quality and downtime patterns without treating an unusual reading as proof of failure.","feature-card-violet"),
    ]
    cols=st.columns(3)
    for col,(label,title,description,color) in zip(cols,industries):
        with col:st.markdown(f"<div class='feature-card {color}'><div class='feature-label'>{label}</div><h3>{title}</h3><p>{description}</p></div>",unsafe_allow_html=True)
    st.markdown("<div id='how-it-works'></div>",unsafe_allow_html=True)
    st.write("")
    st.markdown("### A straightforward way to work with your data")
    st.markdown("<div class='feature-card feature-card-green'><p><strong>Choose your files.</strong> Upload one table or link related files.</p><p><strong>Check the evidence.</strong> Review the data and the patterns it supports.</p><p><strong>Understand the result.</strong> See what is measured, what is estimated and what remains uncertain.</p><p><strong>Decide what to do.</strong> Review recommended next steps. DataNex never makes consequential decisions for you.</p></div>",unsafe_allow_html=True)


def get_frame(user: dict, all_data: list[dict]) -> tuple[pd.DataFrame | None, dict | None]:
    if not all_data:
        return None, None
    labels = {f"{d['name']} Â· {d['created_at'][:10]} Â· {d['id'][:6]}": d for d in all_data}
    preferred = st.session_state.get("active_dataset")
    chosen = next((label for label,d in labels.items() if d["id"] == preferred), next(iter(labels)))
    record=labels[chosen]
    try:
        path=Path(record["original_path"])
        stat=path.stat()
        frame=load_frame_cached(str(path),stat.st_mtime,stat.st_size,record["name"])
        return frame,record
    except Exception as exc:
        st.error(f"Dataset could not be opened: {exc}")
        return None,record


def upload_page(user:dict):
    st.title("Add a dataset")
    st.write("Upload a CSV or Excel file. The original is retained as an immutable source version.")
    with st.form("upload_dataset",clear_on_submit=True):
        file=st.file_uploader("Choose a dataset",type=["csv","xlsx","xls"])
        industry=st.selectbox("Workspace", INDUSTRIES, index=INDUSTRIES.index(user["industry"]) if user["industry"] in INDUSTRIES else 0)
        description=st.text_input("Optional description")
        submit=st.form_submit_button("Validate and add dataset",use_container_width=True)
    if submit:
        if not file: st.error("Choose a CSV or Excel file first."); return
        try:
            content=file.getvalue()
            started=time.perf_counter()
            with st.spinner("Validating file and reading datasetâ€¦"):
                progress=st.progress(10,text="Checking file size and format")
                df=engine.read_dataset(file.name,content)
                progress.progress(70,text="Checking dataset structure")
            if df.empty: st.warning("The file has no data rows. It can be stored, but analysis will be limited.")
            if len(df.columns)==0: st.error("No columns were found."); return
            dataset_id=uuid.uuid4().hex
            suffix=Path(file.name).suffix.lower()
            path=storage.UPLOAD_DIR/f"{user['id']}_{dataset_id}{suffix}"
            try:
                path.write_bytes(content)
                storage.save_dataset(user["id"],dataset_id,file.name,industry,path,description=description)
            except Exception:
                path.unlink(missing_ok=True)
                raise
            st.session_state.active_dataset=dataset_id
            progress.progress(100,text="Dataset added")
            logger.info("dataset_upload user_id=%s dataset_id=%s rows=%s columns=%s duration_s=%.3f",user["id"],dataset_id,len(df),len(df.columns),time.perf_counter()-started)
            st.success(f"Added {file.name}: {len(df):,} rows and {len(df.columns):,} columns.")
            st.dataframe(df.head(12),use_container_width=True)
        except ValueError as exc: st.error(str(exc))
        except Exception:
            logger.exception("dataset_upload_failed user_id=%s",user["id"])
            st.error("The dataset could not be saved. Check local storage permissions and available disk space, then try again.")


def related_files_page(user:dict)->None:
    st.title("Upload related files")
    st.write("Bring several tables together for one analysis. DataNex keeps each original file and creates a separate combined dataset for ML Workspace and Predictions.")
    st.caption("Choose a main file, then tell DataNex which fields connect each related file. It will preview the match before saving anything.")
    batch=st.session_state.setdefault("related_upload_batch",uuid.uuid4().hex)
    if st.session_state.get("related_saved_notice"):
        st.success(st.session_state.pop("related_saved_notice"))
    name=st.text_input("Name this dataset group",placeholder="For example: Store sales and inventory",key=f"related_name_{batch}")
    industry=st.selectbox("Industry",INDUSTRIES,index=INDUSTRIES.index(user["industry"]) if user["industry"] in INDUSTRIES else 0,key=f"related_industry_{batch}")
    files=st.file_uploader("Choose 2 to 6 CSV or Excel files",type=["csv","xlsx","xls"],accept_multiple_files=True,key=f"related_files_{batch}")
    if files:
        total_bytes=sum(file.size for file in files)
        st.caption(f"{len(files)} file(s) selected · {total_bytes/1024/1024:.1f} MB total · maximum 6 files and 100 MB combined.")
    if st.button("Read files and set up matches",type="primary",key=f"read_related_{batch}"):
        if not name.strip():st.error("Give this group a name so you can find it later.")
        elif not files or len(files)<2:st.error("Select at least two related files.")
        elif len(files)>6:st.error("Upload no more than 6 files at a time.")
        elif sum(file.size for file in files)>100*1024*1024:st.error("The selected files exceed the 100 MB combined upload limit.")
        else:
            try:
                parsed=[];progress=st.progress(0,text="Checking selected files")
                with st.spinner("Checking file formats, sizes, and rows…"):
                    for index,file in enumerate(files,1):
                        content=file.getvalue()
                        frame=engine.read_dataset(file.name,content)
                        if frame.empty:raise ValueError(f"'{Path(file.name).name}' has no data rows.")
                        frame.columns=frame.columns.map(str)
                        if frame.columns.duplicated().any():raise ValueError(f"'{Path(file.name).name}' has repeated field names. Rename those columns and upload again.")
                        parsed.append({"name":Path(file.name).name,"content":content,"frame":frame})
                        progress.progress(int(index/len(files)*100),text=f"Checked {index} of {len(files)} files")
                if len({item["name"].casefold() for item in parsed})!=len(parsed):raise ValueError("Two files have the same name. Rename them so each source can be identified in the dataset group.")
                st.session_state.related_upload_data={"batch":batch,"industry":industry,"name":name.strip(),"files":parsed}
                st.session_state.pop("related_join_preview",None)
                st.success("Files checked. Now choose the matching fields below.")
            except ValueError as exc:st.error(str(exc))
            except Exception:
                logger.exception("related_file_read_failed user_id=%s",user["id"])
                st.error("One of the files could not be read. Check the file type and try again.")
    loaded=st.session_state.get("related_upload_data")
    if not loaded:return
    if loaded["batch"]!=batch or loaded["industry"]!=industry:
        st.info("The selected files or industry changed. Read the files again before continuing.");return
    available_files=loaded["files"]
    if files and [Path(file.name).name for file in files]!=[item["name"] for item in available_files]:
        st.info("The file selection changed. Read the files again to refresh the match setup.");return
    main_file_name=st.selectbox("Which file is the main table? Its rows will be kept in the combined dataset.",[item["name"] for item in available_files],key=f"related_main_{batch}")
    source_files=[next(item for item in available_files if item["name"]==main_file_name)]+[item for item in available_files if item["name"]!=main_file_name]
    st.markdown("### File contents")
    st.dataframe(pd.DataFrame([{"Role":"Main file" if i==0 else "Related file","File":item["name"],"Rows":len(item["frame"]),"Fields":len(item["frame"].columns)} for i,item in enumerate(source_files)]),use_container_width=True,hide_index=True)
    base_columns=[str(column) for column in source_files[0]["frame"].columns]
    join_items=[]
    with st.form(f"related_join_form_{batch}"):
        st.markdown("### Match each related file to the main file")
        for index,item in enumerate(source_files[1:],1):
            related_columns=[str(column) for column in item["frame"].columns]
            common=[column for column in base_columns if column in related_columns]
            default_left=common[0] if common else base_columns[0]
            default_right=default_left if default_left in related_columns else related_columns[0]
            st.markdown(f"**{item['name']}**")
            left_col,right_col,repeat_col=st.columns([1,1,1.3])
            left_key=left_col.selectbox("Match field in main file",base_columns,index=base_columns.index(default_left),key=f"related_left_{batch}_{index}")
            right_key=right_col.selectbox("Matching field in this file",related_columns,index=related_columns.index(default_right),key=f"related_right_{batch}_{index}")
            allow_multiple=repeat_col.checkbox("Allow repeated matches",help="Use only when one main row is expected to match several rows here. The combined file can become larger.",key=f"related_multiple_{batch}_{index}")
            join_items.append({"name":item["name"],"frame":item["frame"],"left_key":left_key,"right_key":right_key,"allow_multiple":allow_multiple})
        preview=st.form_submit_button("Preview combined dataset",type="primary")
    if preview:
        try:
            with st.spinner("Combining a preview and checking row counts…"):
                combined,summary=combine_related_frames(source_files[0]["name"],source_files[0]["frame"],join_items)
            st.session_state.related_join_preview={"batch":batch,"main_file":main_file_name,"frame":combined,"summary":summary,"join_items":[{key:value for key,value in item.items() if key!="frame"} for item in join_items]}
        except CollectionJoinError as exc:
            st.session_state.pop("related_join_preview",None);st.error(str(exc))
    preview_data=st.session_state.get("related_join_preview")
    if not preview_data or preview_data["batch"]!=batch:return
    current_join_items=[{key:value for key,value in item.items() if key!="frame"} for item in join_items]
    if preview_data["main_file"]!=main_file_name or preview_data["join_items"]!=current_join_items:
        st.info("You changed a match field. Preview the combined dataset again before saving.");return
    combined=preview_data["frame"]
    st.markdown("### Preview and match coverage")
    st.caption(f"The combined file will have {len(combined):,} rows and {len(combined.columns)} fields. It keeps every row from the main file.")
    st.dataframe(pd.DataFrame([{ "Related file":item["file"],"Match fields":f"{item['main_field']} → {item['related_field']}","Main rows matched":f"{item['main_rows_matched']:,} of {item['main_rows_checked']:,}","Match coverage":f"{item['match_rate']:.1f}%","Rows after match":f"{item['rows_after_join']:,}"} for item in preview_data["summary"]]),use_container_width=True,hide_index=True)
    if any(item["multiple_matches_allowed"] for item in preview_data["summary"]):
        st.warning("Repeated matches can duplicate main-file rows. Check the preview and choose the final prediction outcome carefully.")
    st.dataframe(combined.head(15),use_container_width=True,hide_index=True)
    if st.button("Save originals and use combined dataset",type="primary",key=f"save_related_{batch}"):
        ids=[uuid.uuid4().hex for _ in source_files];combined_id=uuid.uuid4().hex;collection_id=uuid.uuid4().hex
        items=[];paths=[];registered=False
        try:
            for index,(source,dataset_id) in enumerate(zip(source_files,ids)):
                suffix=Path(source["name"]).suffix.lower();path=storage.UPLOAD_DIR/f"{user['id']}_{dataset_id}{suffix}";path.write_bytes(source["content"]);paths.append(path)
                role="main" if index==0 else "related"
                items.append({"id":dataset_id,"name":f"{name.strip()} · {role} · {source['name']}","path":path,"description":f"Original source file for collection {collection_id}"})
            combined_path=storage.UPLOAD_DIR/f"{user['id']}_{combined_id}.csv";combined.to_csv(combined_path,index=False);paths.append(combined_path)
            items.append({"id":combined_id,"name":f"{name.strip()} · Combined analysis.csv","path":combined_path,"parent_id":ids[0],"description":"Combined table built from related source files; sources preserved."})
            storage.save_dataset_collection(user["id"],collection_id,name.strip(),industry,items)
            registered=True
            try:storage.audit(user["id"],combined_id,"Combined related files",json.dumps(preview_data["join_items"],ensure_ascii=False))
            except Exception:logger.exception("related_dataset_audit_failed user_id=%s collection_id=%s",user["id"],collection_id)
            st.session_state.active_dataset=combined_id
            st.session_state.related_saved_notice=f"Saved {len(source_files)} original files and created an analysis dataset with {len(combined):,} rows. Open ML Workspace to choose what to estimate."
            st.session_state.pop("related_upload_data",None);st.session_state.pop("related_join_preview",None)
            st.session_state.related_upload_batch=uuid.uuid4().hex
            st.rerun()
        except Exception:
            if not registered:
                for path in paths:path.unlink(missing_ok=True)
            logger.exception("related_dataset_save_failed user_id=%s collection_id=%s",user["id"],collection_id)
            st.error("The related files could not be saved. Your original files were not changed; check available storage and retry." if not registered else "The files were saved, but the workflow could not finish. Your data is preserved; select the combined dataset from Data Sources.")


def render_dataset_compatibility(df:pd.DataFrame,industry:str)->dict:
    assessment=assess_compatibility(df,industry)
    left,right=st.columns([1,2])
    left.metric("Dataset fit",assessment["status"])
    left.caption(f"Detected context: {assessment['domain']}")
    right.caption(f"{assessment['rows']:,} records Â· {assessment['columns']} fields Â· {assessment['missing_cells']:,} missing cells Â· {assessment['duplicate_rows']:,} exact duplicates")
    if assessment["time_coverage"]!="No date/time column detected":
        right.caption(f"Date coverage: {assessment['time_coverage']}")
    if assessment["supported"]:
        st.markdown("**Analysis supported by available fields**")
        st.write(" Â· ".join(assessment["supported"]))
    if assessment["unsupported"]:
        with st.expander("What this file cannot support yet"):
            st.write(" Â· ".join(assessment["unsupported"]))
            if assessment["missing"]:
                st.caption("Missing or unrecognized: "+", ".join(assessment["missing"]))
    if assessment["next_step"]:
        st.info(assessment["next_step"])
    return assessment


def get_industry_analysis(df:pd.DataFrame,user:dict,record:dict|None,industry:str)->dict:
    overrides=storage.get_column_mappings(user["id"],record["id"],industry) if record else {}
    return cached_industry_analysis(df,industry,json.dumps(overrides,sort_keys=True,ensure_ascii=False))


def render_industry_kpis(analysis:dict)->None:
    kpis=analysis.get("kpis",[])
    if kpis:
        cols=st.columns(min(4,len(kpis)))
        for index,item in enumerate(kpis):
            cols[index%len(cols)].metric(item["label"],item["value"],help=item["help"])
    else:
        st.info("No industry KPI can be calculated from the mapped fields yet. Review the field meanings below.")
    if analysis.get("warnings"):
        for warning in analysis["warnings"]:st.info(warning)
    if analysis.get("supported"):
        st.caption("Supported from mapped fields: "+" Â· ".join(analysis["supported"]))
    if analysis.get("missing"):
        with st.expander("Analyses that need more information"):
            for item in analysis["missing"]:st.write(f"**{item['analysis']}** â€” {item['needs']}")
    render_insights(analysis.get("insights",[]),analysis.get("industry",""))


def render_mapping_editor(df:pd.DataFrame,user:dict,record:dict,industry:str,analysis:dict)->None:
    with st.expander("Review or correct detected field meanings"):
        st.caption("Names are suggestions. Confirm units and row meaning before using financial or operational calculations. Fields marked for review are excluded from those calculations until you save a mapping.")
        rows=[]
        for key,item in analysis["mappings"].items():
            rows.append({"Concept key":key,"Business meaning":item["label"],"Mapped field":item["column"] if item.get("column") in df.columns else "Not mapped","Match status":item["status"],"Confidence":item["confidence"],"Reason":item["reason"]})
        table=pd.DataFrame(rows)
        options=["Not mapped"]+[str(col) for col in df.columns]
        edited=st.data_editor(table,use_container_width=True,hide_index=True,key=f"semantics_{record['id']}_{industry}",disabled=["Concept key","Business meaning","Match status","Confidence","Reason"],column_config={"Mapped field":st.column_config.SelectboxColumn("Mapped field",options=options),"Confidence":st.column_config.NumberColumn("Confidence",format="%.2f")})
        if st.button("Save field meanings",key=f"save_semantics_{record['id']}_{industry}",type="primary"):
            overrides={}
            for _,row in edited.iterrows():
                selected=row["Mapped field"]
                overrides[str(row["Concept key"])]=str(selected) if selected in df.columns else None
            storage.save_column_mappings(user["id"],record["id"],industry,overrides)
            st.success("Field meanings saved for this dataset and industry. Source data is unchanged.")
            st.rerun()


def render_insights(items:list[dict],industry:str=""):
    if not items:
        requirements={"Retail":"sales/revenue, product/SKU, and inventory/stock columns","Healthcare":"appointment/admission/arrival dates, waiting times, occupied-bed/capacity, or insurance charge/claim fields","Manufacturing":"production/defect labels and machine sensor readings such as temperature or vibration"}
        st.info(f"No {industry.lower()}-specific findings could be supported by this file's columns. Try **Data Profiling** or **Exploratory Data Analysis** for general results. For industry insights, useful fields include: {requirements.get(industry,'relevant operational fields')}.")
        return
    for item in items:
        with st.container(border=True):
            st.markdown(f"### {item['Finding']}")
            evidence=item.get("Evidence","");why=item.get("Why it matters",item.get("Business implication",""))
            st.markdown(f"**What the data shows**  \n{evidence}")
            st.markdown(f"**Why it matters**  \n{why}")
            if item.get("Where resources may be wasted"):st.markdown(f"**Where money or resources may be wasted**  \n{item['Where resources may be wasted']}")
            if item.get("How the organization could improve"):st.markdown(f"**How to improve**  \n{item['How the organization could improve']}")
            st.markdown(f"**Recommended action**  \n{item.get('Recommended action','')}")
            st.markdown(f"**Potential impact**  \n{item.get('Potential impact','')}")
            a,b=st.columns(2)
            a.caption(f"Confidence and limits Â· {item.get('Confidence and limitations',item.get('Confidence','Not assessed'))}")
            b.caption(f"Time horizon Â· {item.get('Time horizon','Not established from the available data')}")


def document_intelligence_page(user:dict,datasets:list[dict],industry:str,active_df:pd.DataFrame|None=None,active_record:dict|None=None)->None:
    st.title("Document Intelligence")
    st.caption("Upload a supported operational document, review extracted fields, then import it as a new dataset version.")
    if industry=="Healthcare":st.warning("Use administrative billing or resource forms only. Do not upload clinical notes, diagnoses, treatment details, or patient identifiers.")
    schemas=ocr.document_types(industry)
    if not schemas:st.info("Document extraction is not configured for this industry.");return
    uploaded=st.file_uploader("Choose a document image or PDF",type=sorted(ocr.SUPPORTED_SUFFIXES),key="document_upload")
    doc_type=st.selectbox("Document type",list(schemas),format_func=lambda key:schemas[key]["label"],key="document_type")
    st.caption(schemas[doc_type]["description"])
    content=None
    if uploaded:
        try:
            content=uploaded.getvalue();ocr.validate_upload(uploaded.name,content)
            st.image(ocr.preview_first_page(uploaded.name,content),caption="First page preview",use_container_width=True)
        except (ValueError,ocr.OCRUnavailableError) as exc:st.error(str(exc));content=None
        if content and st.button("Extract fields for review",type="primary",key="extract_document"):
            digest=hashlib.sha256(content).hexdigest()
            if storage.has_document_hash(user["id"],digest):st.warning("This document was already uploaded. Select it below to review or retry it.")
            else:
                document_id=uuid.uuid4().hex;path=None
                try:
                    with st.spinner("Reading document text and preparing fieldsâ€¦"):
                        ocr_progress=st.progress(0,text="Loading OCR model and preparing pages")
                        path,actual_digest=storage.store_document_bytes(user["id"],document_id,uploaded.name,content)
                        storage.save_document_record(document_id,user["id"],industry,doc_type,uploaded.name,path,actual_digest,"processing")
                        result=ocr.recognize_document(uploaded.name,content,lambda page,total:ocr_progress.progress(int(page/total*100),text=f"Reading page {page} of {total}"))
                        extracted=ocr.extract_fields(result["lines"],industry,doc_type)
                        extracted.update({"raw_text":result["text"],"lines":result["lines"],"pages":result["pages"],"elapsed_seconds":result["elapsed_seconds"],"engine":result["engine"]})
                        storage.update_document_review(user["id"],document_id,"review",extracted)
                    logger.info("document_ocr_complete user_id=%s document_id=%s pages=%s duration_s=%.3f",user["id"],document_id,result["pages"],result["elapsed_seconds"])
                    st.success("Text extracted. Review every field before importing.");st.rerun()
                except (ocr.OCRInputError,ocr.OCRUnavailableError,storage.document_security.DocumentEncryptionError) as exc:
                    if storage.get_document(user["id"],document_id):storage.update_document_review(user["id"],document_id,"failed",{"error":str(exc)})
                    elif path:path.unlink(missing_ok=True)
                    st.error(str(exc))
                except Exception:
                    logger.exception("document_ocr_failed user_id=%s document_id=%s",user["id"],document_id)
                    if storage.get_document(user["id"],document_id):storage.update_document_review(user["id"],document_id,"failed",{"error":"OCR failed unexpectedly."})
                    st.error("We could not process this document. The original dataset was not changed. Try a clearer file or retry later.")
    documents=storage.list_documents(user["id"])
    if not documents:st.info("No saved documents yet. Extracted documents stay private to this local account.");return
    st.markdown("### Saved documents")
    labels={f"{d['document_type']} Â· {d['created_at'][:16]} Â· {d['id'][:8]} Â· {d['status']}":d for d in documents}
    label=st.selectbox("Review a document",list(labels),key="review_document_select")
    document=storage.get_document(user["id"],labels[label]["id"])
    if not document:st.error("This saved document is no longer available.");return
    extracted=document["extracted"]
    if document["status"]=="failed":
        st.error(extracted.get("error","Document extraction failed. Retry with a clearer scan."))
        if st.button("Retry extraction",key=f"retry_document_{document['id']}"):
            try:
                with st.spinner("Retrying document extractionâ€¦"):
                    source=storage.read_document_bytes(user["id"],document["id"])
                    result=ocr.recognize_document(document["filename"],source)
                    extracted=ocr.extract_fields(result["lines"],industry,document["document_type"])
                    extracted.update({"raw_text":result["text"],"lines":result["lines"],"pages":result["pages"],"elapsed_seconds":result["elapsed_seconds"],"engine":result["engine"]})
                    storage.update_document_review(user["id"],document["id"],"review",extracted)
                st.success("Extraction completed. Review the fields below.");st.rerun()
            except Exception as exc:st.error(str(exc))
        return
    try:st.image(ocr.preview_first_page(document["filename"],storage.read_document_bytes(user["id"],document["id"])),caption="Saved source Â· first page",use_container_width=True)
    except Exception as exc:st.warning(f"Preview unavailable: {exc}")
    lines=extracted.get("lines",[])
    if lines:
        with st.expander("Recognized text and source positions"):
            st.caption(f"{extracted.get('pages',1)} page(s) Â· OCR time {extracted.get('elapsed_seconds',0):.2f}s Â· {extracted.get('engine','OCR')}")
            st.text_area("Recognized text",extracted.get("raw_text",""),height=160,disabled=True,key=f"ocr_text_{document['id']}")
            st.dataframe(pd.DataFrame([{ "Page":x["page"],"Text":x["text"],"Confidence":x["confidence"],"Position":str(x.get("bbox",[]))} for x in lines]),use_container_width=True,hide_index=True)
    fields=extracted.get("fields",[])
    if not fields:st.info("This document has no extracted fields to review.");return
    table=pd.DataFrame([{ "Field":x["key"],"Value":x.get("value",""),"Confidence":x.get("confidence",0),"Status":x.get("status","not_found")} for x in fields])
    edited=st.data_editor(table,use_container_width=True,hide_index=True,key=f"document_fields_{document['id']}",disabled=["Field","Confidence","Status"],column_config={"Value":st.column_config.TextColumn("Reviewed value"),"Confidence":st.column_config.NumberColumn("OCR confidence",format="%.2f")})
    updated={**extracted,"fields":[]}
    for i,old in enumerate(fields):
        item=dict(old);item["value"]=str(edited.iloc[i]["Value"]).strip()
        if item["value"]!=str(old.get("value","")):item["status"]="manually_reviewed"
        updated["fields"].append(item)
    issues=ocr.validate_review(document["document_type"],industry,updated)
    identifier=next((str(x.get("value","")).strip() for x in updated["fields"] if x["key"] in {"invoice_number","receipt_number","document_id"}),"")
    if storage.document_identifier_exists(user["id"],industry,document["document_type"],identifier,document["id"]):issues.append({"severity":"error","message":"A reviewed document with this identifier already exists in this account."})
    for issue in issues:(st.error if issue["severity"]=="error" else st.warning)(issue["message"])
    if st.button("Save reviewed fields",key=f"save_document_{document['id']}"):
        storage.update_document_review(user["id"],document["id"],"review",updated,identifier);st.success("Review saved. The source image is unchanged.");st.rerun()
    if document["status"] in {"review","approved"} and not any(x["severity"]=="error" for x in issues):
        confirmed=st.checkbox("I checked these values against the source document",key=f"confirm_document_{document['id']}")
        if st.button("Import as a new dataset version",type="primary",key=f"import_document_{document['id']}",disabled=not confirmed):
            row={x["key"]:x.get("value","") for x in updated["fields"]};row.update({"source_document_id":document["id"],"source_document_type":document["document_type"],"document_imported_at":document["created_at"]})
            imported=pd.DataFrame([row]);parent=active_record if active_record and active_record["industry"]==industry else None
            if parent is not None and active_df is not None:
                existing=active_df.copy()
                for column in imported.columns:
                    if column not in existing:existing[column]=pd.NA
                for column in existing.columns:
                    if column not in imported:imported[column]=pd.NA
                imported=pd.concat([existing,imported[existing.columns]],ignore_index=True)
            dataset_id=uuid.uuid4().hex;path=storage.UPLOAD_DIR/f"{user['id']}_{dataset_id}.csv"
            try:
                imported.to_csv(path,index=False);name=f"{Path(parent['name']).stem if parent else schemas[document['document_type']]['label']} Â· reviewed document.csv"
                storage.save_dataset(user["id"],dataset_id,name,industry,path,parent_id=parent["id"] if parent else None,description=f"Reviewed document import {document['id']}")
                storage.audit(user["id"],dataset_id,"Imported reviewed document",f"document_id={document['id']}")
                storage.update_document_review(user["id"],document["id"],"imported",updated,identifier,dataset_id)
                st.session_state.active_dataset=dataset_id;st.success("Imported as a new version. The previous dataset and source document were preserved.");st.rerun()
            except Exception:
                if not storage.get_dataset(user["id"],dataset_id):path.unlink(missing_ok=True)
                logger.exception("document_import_failed user_id=%s document_id=%s",user["id"],document["id"])
                st.error("Import failed and the original dataset is unchanged. Check storage space and retry.")
    if document["status"] not in {"imported","rejected"} and st.button("Reject document",key=f"reject_document_{document['id']}"):
        storage.update_document_review(user["id"],document["id"],"rejected",updated,identifier);st.info("Document rejected; no dataset was changed.");st.rerun()


def _render_intelligence(df:pd.DataFrame,user:dict,record:dict|None,datasets:list[dict],industry:str,show_mapping:bool=False)->dict:
    analysis=get_industry_analysis(df,user,record,industry)
    if show_mapping and record:render_mapping_editor(df,user,record,industry,analysis)
    render_industry_kpis(analysis)
    extra=cached_business_insights(df,industry)
    if extra:
        with st.expander("Additional measured observations"):
            render_insights(extra,industry)
    return analysis


def page_content(page:str,user:dict,df:pd.DataFrame|None,record:dict|None,datasets:list[dict],mode:str,industry:str|None=None):
    industry=industry or user["industry"]
    if page == "Overview":
        st.title(f"{industry} Intelligence")
        st.caption(f"{user['organization']} Â· Your workspace, grounded in your uploaded data")
        st.markdown("### Turn source data into a clear next step")
        if df is None:
            st.info("Your workspace is ready. Upload a dataset to see your real data profile, quality signals, and analysis.")
            if st.button("Upload your first dataset",type="primary"): st.session_state.pending_page="Upload Dataset"; st.rerun()
        else:
            p=cached_profile(df)
            cols=st.columns(4)
            for c,label,value in zip(cols,["Records","Fields","Missing values","Dataset versions"],[f"{p['rows']:,}",p['columns'],f"{p['missing']:,}",len(datasets)]): c.metric(label,value)
            st.markdown(f"#### Current dataset Â· {record['name']}")
            st.caption(f"Source uploaded {record['created_at'][:10]} Â· Findings below use measured values from this dataset.")
            _render_intelligence(df,user,record,datasets,industry)
    elif page == "Dashboard":
        st.title(f"{industry} Dashboard")
        if df is None: st.info("Upload a dataset to populate this dashboard with measured values.")
        else:
            p=cached_profile(df)
            a,b,c=st.columns(3); a.metric("Records",f"{p['rows']:,}"); b.metric("Fields",p['columns']); c.metric("Missing cells",f"{p['missing']:,}")
            _render_intelligence(df,user,record,datasets,industry)
    elif page == "Business Insights":
        st.title(f"{industry} Â· Business Insights")
        if df is None: st.info("Upload a dataset to see evidence-based findings and suggested operational reviews.")
        else:
            st.caption(f"Dataset: {record['name']} Â· Findings describe these records. Suggestions are for review and are never executed automatically.")
            assessment=render_dataset_compatibility(df,industry)
            insight_industry=industry
            if assessment["domain"]=="Healthcare insurance costs":
                contexts=[f"Selected industry Â· {industry}","Healthcare insurance costs"]
                selected=st.selectbox("Analysis context",contexts,key="business_analysis_context")
                if selected=="Healthcare insurance costs": insight_industry="Healthcare"
            _render_intelligence(df,user,record,datasets,insight_industry)
    elif page == "Industry Analytics":
        st.title(f"{industry} Â· Industry Analytics")
        if df is None:
            st.info("Upload or select a dataset to see which industry analyses its fields can support.")
        else:
            st.caption(f"Source: {record['name']} Â· This page checks field compatibility and reports only measured observations.")
            assessment=render_dataset_compatibility(df,industry)
            if assessment["domain"]=="Healthcare insurance costs":
                st.subheader("Insurance cost observations")
            st.caption("Only calculations supported by mapped fields appear. Ambiguous columns can be corrected below; changing meanings never edits the original file.")
            _render_intelligence(df,user,record,datasets,industry,show_mapping=True)
    elif page == "Data Sources":
        st.title("Data Sources")
        if not datasets: st.info("No datasets connected yet.")
        else:
            st.dataframe(pd.DataFrame([{ "Dataset":d["name"],"File group":d.get("collection_name") or "Single upload","Industry":d["industry"],"Added":d["created_at"][:19],"Version": "Original" if not d["parent_id"] else "Combined or derived"} for d in datasets]),use_container_width=True,hide_index=True)
            st.caption("Grouped source files stay separate and unchanged. The combined analysis dataset is the one to select for ML Workspace and Predictions.")
    elif page == "Upload Dataset": upload_page(user)
    elif page == "Upload related files": related_files_page(user)
    elif page == "Document Intelligence": document_intelligence_page(user,datasets,industry,df,record)
    elif page == "Data Profiling":
        st.title("Data Profiling")
        if df is None: st.info("Select or upload a dataset to profile.")
        else:
            p=cached_profile(df); cols=st.columns(5)
            for c,label,val in zip(cols,["Rows","Columns","Missing cells","Duplicate rows","Memory"],[f"{p['rows']:,}",p['columns'],f"{p['missing']:,}",f"{p['duplicate_rows']:,}",f"{p['memory_mb']} MB"]): c.metric(label,val)
            st.subheader("Column profile")
            st.dataframe(cached_column_profile(df),use_container_width=True,hide_index=True)
            st.subheader("Preview")
            st.dataframe(df.head(100),use_container_width=True)
    elif page == "Exploratory Data Analysis":
        st.title("Exploratory Analysis")
        if df is None: st.info("Select or upload a dataset to explore.")
        else:
            nums=list(df.select_dtypes(include="number").columns); cats=list(df.select_dtypes(exclude="number").columns)
            if nums:
                c1,c2=st.columns(2)
                with c1:
                    selected=st.selectbox("Distribution",nums,key="eda_hist")
                    st.plotly_chart(px.histogram(df,x=selected,nbins=30,title=f"Distribution Â· {selected}",template="plotly_dark",color_discrete_sequence=["#7289ff"]),use_container_width=True)
                with c2:
                    if len(nums)>1:
                        x=st.selectbox("X axis",nums,key="eda_x"); y=st.selectbox("Y axis",[n for n in nums if n!=x],key="eda_y")
                        st.plotly_chart(px.scatter(df,x=x,y=y,title=f"{x} vs {y}",template="plotly_dark",opacity=.72,color_discrete_sequence=["#56d2e8"]),use_container_width=True)
                    else: st.info("Add another numeric field to inspect pairwise relationships.")
                if len(nums)>1:
                    corr=cached_correlation(df,tuple(nums))
                    st.plotly_chart(px.imshow(corr,text_auto=".2f",aspect="auto",color_continuous_scale="PuBu",title="Numeric correlation Â· association only"),use_container_width=True)
            if cats:
                cat=st.selectbox("Category frequency",cats,key="eda_cat")
                counts=df[cat].astype("string").fillna("(missing)").value_counts().head(20).rename_axis(cat).reset_index(name="Records")
                st.plotly_chart(px.bar(counts,x=cat,y="Records",title=f"Most common values Â· {cat}",template="plotly_dark",color_discrete_sequence=["#9b70ff"]),use_container_width=True)
            if not nums and not cats: st.info("This dataset contains no analyzable columns.")
    elif page in ("Data Quality","Anomaly Detection"):
        st.title("Data Quality" if page=="Data Quality" else "Anomaly Detection")
        if df is None: st.info("Select or upload a dataset to inspect quality.")
        else:
            q=cached_quality(df)
            if mode == "Technical Mode":
                st.caption(q["formula"])
                c=st.columns(5)
                for col,label,key in zip(c,["Overall heuristic","Completeness","Uniqueness","Validity heuristic","Consistency baseline"],["overall","completeness","uniqueness","validity","consistency"]): col.metric(label,f"{q[key]}/100")
                st.progress(int(q["overall"])/100)
            else:
                st.info(f"This file is {q['completeness']:.1f}% complete by cell count. Missing fields may have different importance; check the specific findings below.")
            st.markdown("### Evidence requiring review")
            findings=cached_issues(df)
            if findings.empty: st.success("No configured quality signals were detected in this dataset.")
            else: st.dataframe(findings,use_container_width=True,hide_index=True)
            st.caption("IQR outlier candidates are statistical flags. They may be valid values and should be reviewed in context.")
    elif page == "Data Cleaning":
        st.title("Controlled Data Cleaning")
        if df is None: st.info("Select or upload a dataset before preparing a cleaned version.")
        else:
            st.write("Choose operations, preview their effects, then explicitly save a new version. The original stays unchanged.")
            c1,c2=st.columns(2)
            with c1: numeric=st.selectbox("Numeric missing values",["Leave unchanged","Median","Mean"])
            with c2: category=st.selectbox("Categorical missing values",["Leave unchanged","Mode","Missing label"])
            blank=st.checkbox("Convert blank/whitespace strings to missing values")
            duplicates=st.checkbox("Remove exact duplicate rows",value=False)
            if st.button("Preview cleaning",type="primary"):
                with st.spinner("Preparing a separate cleaned previewâ€¦"):
                    cleaned,summary=engine.clean(df,None if numeric=="Leave unchanged" else numeric,None if category=="Leave unchanged" else category,duplicates,blank)
                st.session_state.clean_preview=cleaned; st.session_state.clean_summary=summary
            if "clean_preview" in st.session_state:
                cleaned=st.session_state.clean_preview; summary=st.session_state.clean_summary
                st.markdown("#### Proposed changes")
                st.write(f"Rows: {summary['rows_before']:,} â†’ {summary['rows_after']:,}. Modified cells/records: {sum(a['modified_rows'] for a in summary['actions']):,}.")
                if summary["actions"]: st.dataframe(pd.DataFrame(summary["actions"]),use_container_width=True,hide_index=True)
                else: st.info("No changes result from the selected operations.")
                c1,c2=st.columns(2)
                with c1: st.caption("Preview Â· first 20 rows"); st.dataframe(cleaned.head(20),use_container_width=True)
                with c2: st.caption("Original Â· first 20 rows"); st.dataframe(df.head(20),use_container_width=True)
                if record and summary["actions"] and st.button("Approve and save as new version"):
                    new_id=uuid.uuid4().hex; path=storage.UPLOAD_DIR/f"{user['id']}_{new_id}.csv"
                    cleaned.to_csv(path,index=False)
                    name=f"{Path(record['name']).stem} Â· cleaned.csv"
                    storage.save_dataset(user["id"],new_id,name,record["industry"],path,parent_id=record["id"])
                    storage.audit(user["id"],new_id,"Approved cleaning",str(summary["actions"]))
                    st.session_state.pop("clean_preview",None); st.success("New cleaned version saved. The source version is unchanged."); st.rerun()
                if summary["actions"]:
                    st.download_button("Download preview as CSV",cleaned.to_csv(index=False).encode(),file_name="datanex_cleaned.csv",mime="text/csv")
    elif page == "Feature Intelligence":
        st.title("Feature Intelligence")
        if df is None: st.info("Select or upload a dataset for feature assessment.")
        else:
            rows=[]
            for col in df.columns:
                s=df[col]; unique=s.nunique(dropna=True); cardinality=unique/max(len(s),1)
                concerns=[]
                if unique<=1: concerns.append("Constant feature")
                elif unique==2: concerns.append("Low variation")
                if cardinality>.9 and len(s)>20: concerns.append("Possible identifier / high cardinality")
                if str(col).lower() in {"id","uuid","index","patient_id","customer_id","machine_id"}: concerns.append("Identifier-like name; verify role")
                rows.append({"Feature":str(col),"Type":str(s.dtype),"Unique":unique,"Cardinality %":round(cardinality*100,1),"Review signals":", ".join(concerns) if concerns else "No basic signal"})
            st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
            nums=list(df.select_dtypes(include="number").columns)
            if len(nums)>1:
                corr=df[nums].corr().abs(); pairs=[]
                for i,a in enumerate(nums):
                    for b in nums[i+1:]:
                        v=float(corr.loc[a,b])
                        if v>=.85:pairs.append({"Feature A":a,"Feature B":b,"Absolute correlation":round(v,3)})
                st.markdown("#### Highly correlated numeric pairs")
                if pairs: st.dataframe(pd.DataFrame(pairs),use_container_width=True,hide_index=True)
                else: st.caption("No numeric pairs met the 0.85 review threshold.")
            st.caption("Signals are prompts for review. DataNex does not remove features automatically.")
    elif page == "ML Workspace":
        st.title("Prediction Readiness" if mode=="Business Mode" else "ML Readiness")
        if df is None: st.info("Add a dataset to inspect its suitability for downstream modeling.")
        else:
            numeric=len(df.select_dtypes(include="number").columns); categorical=len(df.select_dtypes(exclude="number").columns)
            candidates=_target_suggestions(df)
            if not candidates:
                st.warning("This file has no fields with multiple observed values to model.")
                return
            suggested=candidates[0]
            if mode=="Business Mode":
                st.write(f"Your file has **{len(df):,} records** and **{numeric+categorical} fields**. Choose the outcome you want to understand; DataNex will check whether the data is suitable before showing an estimate.")
            else:
                st.metric("Rows available",f"{len(df):,}")
                st.write(f"Numeric fields: **{numeric}** Â· Categorical or other fields: **{categorical}**")
            st.markdown("#### Readiness observations")
            if len(df)<50:
                st.warning("Fewer than 50 rows: there are few examples to compare, so the check may vary.") if mode=="Business Mode" else st.warning("Fewer than 50 rows: model validation estimates may be unstable.")
            if df.isna().any().any():
                st.warning("Some cells are blank. DataNex can work around some missing values, but results may be less dependable.") if mode=="Business Mode" else st.warning("Missing values are present; treatment is learned within each training fold to avoid leakage.")
            if df[target_suggestion:=suggested].nunique(dropna=True)>min(30,max(2,len(df)//2)):
                st.warning(f"{target_suggestion} has many unique values. Confirm that it is a meaningful outcome rather than an identifier before training.")
            st.markdown("### Choose what you want to understand" if mode=="Business Mode" else "### Set up a model evaluation")
            st.caption("DataNex never assumes the last column is the result. Choose what you want it to estimate; suggested fields are based on names and data types.")
            with st.form("model_evaluation"):
                target=st.selectbox("What do you want DataNex to estimate?" if mode=="Business Mode" else "Outcome field",candidates,index=candidates.index(suggested))
                outcome=df[target]
                likely_regression=pd.api.types.is_numeric_dtype(outcome) and outcome.nunique(dropna=True)>10
                if mode=="Business Mode":
                    task_label=st.selectbox("What kind of outcome is this?",["Estimate a number","Predict a category"],index=0 if likely_regression else 1)
                    task_label="Regression" if task_label=="Estimate a number" else "Classification"
                else:
                    task_label=st.selectbox("Evaluation type",["Regression","Classification"],index=0 if likely_regression else 1)
                available=[c for c in df.columns if c!=target]
                default_features=available[:min(8,len(available))]
                features=st.multiselect("Fields to use as supporting information",available,default=default_features)
                algorithms=( ["Linear Regression","Random Forest Regressor","Gradient Boosting Regressor"] if task_label=="Regression" else ["Logistic Regression","Decision Tree","Random Forest Classifier"] )
                algorithm=st.selectbox("Algorithm",algorithms) if mode=="Technical Mode" else ("Random Forest Regressor" if task_label=="Regression" else "Random Forest Classifier")
                run=st.form_submit_button("Check against past records" if mode=="Business Mode" else "Train and evaluate",type="primary")
            if run:
                try:
                    model_config=(target,tuple(features),task_label,algorithm)
                    with st.spinner("Training and validating the selected baselineâ€¦"):
                        result=engine.evaluate_model(df,target,features,"regression" if task_label=="Regression" else "classification",algorithm)
                    st.session_state.model_result=result
                    st.session_state.model_result_dataset=record["id"] if record else None
                    st.session_state.model_result_config=model_config
                    try:
                        storage.save_experiment(user["id"],record["id"],result["task"],target,algorithm,
                                                {"features":features,"mode":mode},result["holdout"])
                    except Exception:
                        logger.exception("experiment_save_failed user_id=%s dataset_id=%s",user["id"],record["id"] if record else "unknown")
                        st.warning("The evaluation completed, but its history record could not be saved. You can still use the result in this session.")
                except ValueError as exc:
                    st.error(str(exc))
                except Exception:
                    logger.exception("model_evaluation_failed user_id=%s dataset_id=%s",user["id"],record["id"] if record else "unknown")
                    st.error("Evaluation failed unexpectedly. Your dataset is unchanged; try a simpler predictor set or another algorithm.")
            result=st.session_state.get("model_result")
            active_config=(target,tuple(features),task_label,algorithm)
            if result and st.session_state.get("model_result_dataset")== (record["id"] if record else None) and st.session_state.get("model_result_config")==active_config:
                st.success(f"Check complete for **{business_field_label(target) if mode=='Business Mode' else target}**. You can now enter an example in Predictions and see what the data suggests.")
                st.caption(f"DataNex learned from {result['train_rows']:,} records and checked itself on {result['test_rows']:,} separate records.")
                if result["task"]=="regression":
                    st.metric("Average difference on checked records" if mode=="Business Mode" else "Mean absolute error · target units",result["holdout"]["MAE"])
                    if mode=="Technical Mode":
                        st.dataframe(pd.DataFrame([result["holdout"]]),use_container_width=True,hide_index=True)
                    else:
                        st.caption(f"On the held-out records, estimates differed from observed {target} values by {result['holdout']['MAE']:,.4g} units on average. This describes this evaluation split, not expected business savings or future accuracy.")
                else:
                    st.metric("Categories matched in the separate check",f"{result['holdout']['Accuracy']*100:.1f}%")
                    if mode=="Technical Mode":
                        st.dataframe(pd.DataFrame([result["holdout"]]),use_container_width=True,hide_index=True)
                    else:
                        st.caption("This is the share of held-out records assigned to the observed category. False alarms and missed cases can have different costs; review those trade-offs before use.")
                with st.expander("What these evaluation measures mean"):
                    if result["task"] == "regression":
                        st.write(f"MAE is the average absolute prediction error in the same units as **{target}**. RMSE is also in those units and gives larger errors more weight. RÂ² measures variance explained compared with an average-only baseline; it is not a measure of business value and can be negative on held-out data.")
                    else:
                        st.write("Accuracy is the share of holdout records classified correctly. Precision is how often positive flags were correct; low precision means more false alarms. Recall is how many actual positives were found; low recall means more missed cases. Weighted F1 combines precision and recall across classes, weighted by class size.")
                        st.warning("The operational cost of false alarms and missed cases depends on the use case. These metrics do not define the right trade-off, and this output must not drive clinical decisions.")
                if mode=="Technical Mode" and result["cv"]:
                    st.markdown("**Cross-validation on the selected data**")
                    st.dataframe(pd.DataFrame([result["cv"]]),use_container_width=True,hide_index=True)
                if mode=="Technical Mode" and result["confusion"] is not None:
                    st.markdown("**Holdout confusion matrix** Â· rows are actual classes, columns are predicted classes")
                    st.dataframe(pd.DataFrame(result["confusion"],index=result["classes"],columns=result["classes"]),use_container_width=True)
                if mode=="Technical Mode":
                    st.caption(f"Estimator: {result['algorithm']} Â· {result['feature_count']} predictors Â· seed 42. Time-dependent data needs chronological validation, which this baseline evaluator does not provide.")
                else:
                    st.caption("These results describe the selected dataset and split. Predictions are estimates, not guarantees, and should be checked before consequential decisions.")
                if st.button("Open Predictions",type="primary"):
                    st.session_state.pending_page="Predictions"; st.rerun()
            else:
                st.info("No matching evaluation is available for the current outcome and predictor choices. Submit the evaluation form to create one.")
    elif page == "Predictions":
        st.title("Understand an estimate" if mode=="Business Mode" else "Predictions")
        result=st.session_state.get("model_result")
        usable=bool(result and record and st.session_state.get("model_result_dataset")==record["id"])
        if not usable:
            st.markdown("#### Your workflow")
            st.write("1. Choose the outcome in ML Workspace.  2. Check it against past records.  3. Enter an example here to get an estimate.")
            st.progress(0.33 if df is not None else 0.0,text="Step 1 of 3: choose and check an outcome" if df is not None else "Upload a dataset to begin")
            st.info("DataNex needs an evaluated model before it can estimate a result. It does not forecast future periods.")
            if df is not None and st.button("Open ML Workspace",type="primary"):
                st.session_state.pending_page="ML Workspace"; st.rerun()
        else:
            st.progress(0.67,text="Step 2 of 3: describe a situation to estimate")
            if mode=="Technical Mode":
                st.caption(f"Estimator: {result['algorithm']} | target column: {result['target']} | dataset: {record['name']}")
            else:
                st.caption(f"We are estimating **{business_field_label(result['target'])}** using patterns in **{record['name']}**.")
                st.info("This is a guide based on past records, not a promise. It can be wrong, especially for situations unlike the examples in your file. Check the result before acting.")
            st.caption("The starting values are typical values from your file. Change them to describe the situation you want to understand.")
            row={}
            with st.form("prediction_input"):
                for feature in result["features"]:
                    series=df[feature]
                    if pd.api.types.is_numeric_dtype(series):
                        median=pd.to_numeric(series,errors="coerce").median()
                        initial=float(median) if pd.notna(median) else 0.0
                        step=1.0 if pd.api.types.is_integer_dtype(series) else .1
                        row[feature]=st.number_input(business_field_label(feature),value=initial,step=step,help=f"Enter {business_field_label(feature).lower()} for the situation you want to check.",key=f"prediction_{record['id']}_{feature}")
                    else:
                        values=series.dropna().astype(str).value_counts().head(20).index.tolist()
                        row[feature]=st.selectbox(business_field_label(feature),values or ["Unknown"],help="Choose the value that best matches your situation.",key=f"prediction_{record['id']}_{feature}")
                outcome_unit=st.text_input("What unit is the result measured in? (optional)",placeholder="For example: dollars, items, or minutes")
                predict=st.form_submit_button("Generate estimate",type="primary")
            if predict:
                try:
                    estimate=result["pipeline"].predict(pd.DataFrame([row],columns=result["features"]))[0]
                    st.progress(1.0,text="Step 3 of 3 ? estimate ready")
                    unit=outcome_unit.strip() or "dataset units"
                    with st.expander("Values used for this estimate"):
                        for key,value in row.items():st.write(f"**{business_field_label(key)}:** {value}")
                    if result["task"]=="regression":
                        st.metric(f"Estimated {business_field_label(result['target'])}",f"{float(estimate):,.4g} {unit}")
                        st.markdown("### What this means for your example")
                        st.write(f"For the details you entered, the data suggests **{float(estimate):,.4g} {unit}** for {business_field_label(result['target']).lower()}. This is based on patterns in the records you provided.")
                        actual=pd.to_numeric(df[result["target"]],errors="coerce").dropna()
                        if len(actual):
                            middle=float(actual.median());difference=float(estimate)-middle
                            direction="above" if difference>=0 else "below"
                            st.write(f"The middle recorded value in your file is **{middle:,.4g} {unit}**. This example is about **{abs(difference):,.4g} {unit} {direction}** that value.")
                        error=result["holdout"].get("MAE")
                        st.markdown("### How close were similar estimates in the past?")
                        if error is not None:
                            st.write(f"When DataNex checked itself on records held aside from your file, estimates were off by an average of about **{float(error):,.4g} {unit}**. Some were closer and some further away. This describes that check; it is not a guaranteed range for this example.")
                        else:st.write("A past accuracy check is not available for this estimate yet.")
                        st.caption("Review the source records and your business context before making a financial or operational decision.")
                    else:
                        st.metric("Estimated category",str(estimate))
                        st.markdown("### What this means for your example")
                        st.write(f"For the details you entered, **{estimate}** is the closest matching category found in the historical records. The model does not explain why, and this label can be wrong.")
                        accuracy=float(result["holdout"].get("Accuracy",0));checked=int(result.get("test_rows",0));correct=round(accuracy*checked)
                        st.markdown("### How often did it match past records?")
                        st.write(f"In a separate check of **{checked:,}** records held aside from your file, it matched the recorded category in about **{correct:,} of {checked:,} cases ({accuracy*100:.1f}%)**. That does not tell us whether this specific estimate is right.")
                        st.info("A wrong category can create an unnecessary follow-up; a missed category can leave something unchecked. Decide which mistakes matter in your situation, and verify the record before acting.")
                    outside=[]
                    for feature,(low,high) in result["training_ranges"].items():
                        if row.get(feature) is not None and not low<=float(row[feature])<=high:outside.append(feature)
                    if outside:st.warning("These values are outside the range seen in your file: "+", ".join(business_field_label(feature) for feature in outside)+". The estimate relies on patterns beyond the examples, so treat it with extra caution.")
                    if mode=="Technical Mode":
                        st.markdown("### Technical evaluation details")
                        st.dataframe(pd.DataFrame([result["holdout"]]),use_container_width=True,hide_index=True)
                        st.caption(f"{result['feature_count']} predictors. Time-dependent data needs chronological validation, which this baseline evaluator does not provide.")
                except Exception:
                    logger.exception("prediction_failed user_id=%s dataset_id=%s",user["id"],record["id"])
                    st.error("This estimate could not be generated from the entered values. Your source dataset is unchanged; review the inputs or retrain the model.")
    elif page == "Model Comparison":
        st.title("Model Comparison")
        experiments=storage.list_experiments(user["id"],record["id"] if record else None)
        if not experiments:
            st.info("Evaluated model summaries for this dataset will appear here. Run an evaluation in ML Workspace to compare results.")
            if df is not None and st.button("Go to ML Workspace"):
                st.session_state.pending_page="ML Workspace"; st.rerun()
        else:
            st.caption("Only evaluations for the active dataset are compared. Metrics describe held-out records; they do not establish business value.")
            comparable=[e for e in experiments if e["target"]==experiments[0]["target"] and e["task"]==experiments[0]["task"]]
            if not comparable: comparable=experiments
            rows=[]
            for e in comparable:
                row={"Evaluated":e["created_at"][:19],"Outcome":e["target"],"Type":e["task"],"Estimator":e["algorithm"]}
                row.update(e["metrics"]); rows.append(row)
            st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
            render_evaluation_metric_guide(comparable[0]["task"])
            st.caption("Compare estimates only when outcome, dataset version, validation split, and intended use match. Current comparisons use saved summaries; fitted models are kept in the active session only.")
    elif page == "Experiment History":
        st.title("Experiment History")
        experiments=storage.list_experiments(user["id"])
        if not experiments:
            st.info("No model evaluations have been saved yet. Start in ML Workspace after selecting a dataset.")
        else:
            rows=[]
            for e in experiments:
                row={"Date":e["created_at"][:19],"Dataset":e["dataset_name"],"Outcome":e["target"],"Task":e["task"],"Estimator":e["algorithm"]}
                row.update(e["metrics"]); rows.append(row)
            st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
            render_evaluation_metric_guide()
            st.caption("History contains evaluation settings and score summaries. It does not store fitted model files or prediction inputs.")
    elif page == "Help and Documentation":
        st.title("Help and Documentation")
        st.markdown("### Find the main menu")
        st.write("Use the grouped navigation in the left sidebar: **General**, **Data Intelligence**, **Machine Learning**, **Business Intelligence**, and **Management**. The highlighted item is the page currently open.")
        st.markdown("### Upload another file or switch datasets")
        st.write("Use **Upload file** at the top of any workspace page to add one CSV or Excel file. To combine tables, open **Upload related files**, choose the main table and its matching fields, then preview before saving. Use **Active dataset** to switch between files and combined analyses; originals are preserved.")
        st.markdown("### Find your results")
        st.write("Open **Business Insights** for evidence-based observations, **Data Profiling** for field summaries, or **Exploratory Data Analysis** for charts. For predictions, open **ML Workspace**, choose an outcome and predictors, run an evaluation, then go to **Predictions** and enter a sample case.")
        st.markdown("### Modes and industry context")
        st.write("Business Mode uses plain language. Technical Mode shows algorithms and evaluation details. Your selected industry remains a workspace preference; DataNex reports when the selected dataset fits another context, such as insurance costs rather than hospital operations.")
    elif page == "Reports":
        st.title("Reports and Exports")
        if df is None: st.info("Select a dataset to export its data and analysis summary.")
        else:
            st.download_button("Download dataset Â· CSV",df.to_csv(index=False).encode(),file_name="datanex_dataset.csv",mime="text/csv")
            buf=io.BytesIO()
            with pd.ExcelWriter(buf,engine="openpyxl") as writer:
                df.to_excel(writer,index=False,sheet_name="Dataset")
                cached_column_profile(df).to_excel(writer,index=False,sheet_name="Profile")
                cached_issues(df).to_excel(writer,index=False,sheet_name="Quality findings")
            st.download_button("Download analysis workbook Â· Excel",buf.getvalue(),file_name="datanex_analysis.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            st.download_button("Download quality findings Â· CSV",cached_issues(df).to_csv(index=False).encode(),file_name="datanex_quality.csv",mime="text/csv")
    elif page == "Dataset History":
        st.title("Dataset History")
        versions=pd.DataFrame([{ "Version":d["name"],"Industry":d["industry"],"Created":d["created_at"][:19],"Based on":d["parent_id"] or "Original upload"} for d in datasets])
        if versions.empty: st.info("Dataset versions will appear here after an upload.")
        else: st.dataframe(versions,use_container_width=True,hide_index=True)
        logs=storage.history(user["id"])
        if logs:
            st.markdown("#### Cleaning audit trail")
            st.dataframe(pd.DataFrame([{ "Dataset":r["name"],"Operation":r["operation"],"Details":r["details"],"Time":r["created_at"]} for r in logs]),use_container_width=True,hide_index=True)
    elif page == "Settings":
        st.title("Settings")
        st.markdown("#### Workspace")
        st.write(f"**{user['organization']}** Â· {user['industry']} Â· {user['role']}")
        st.caption("Edit these details from the profile menu. Workspace membership administration is not part of this local single-user setup.")
        st.markdown("#### Local data location")
        st.code(str(storage.DATA_DIR))
        st.caption("Keep this directory private. Removing it deletes the local account database and uploaded data.")
    elif page in ("My Profile","Workspace Settings","Account Settings"):
        st.title(page)
        with st.form("profile_edit"):
            name=st.text_input("Full name",user["name"])
            organization=st.text_input("Organization",user["organization"])
            industry=st.selectbox("Industry",INDUSTRIES,index=INDUSTRIES.index(user["industry"]) if user["industry"] in INDUSTRIES else 0)
            role=st.selectbox("Role",ROLES,index=ROLES.index(user["role"]) if user["role"] in ROLES else 0)
            st.text_input("Email",user["email"],disabled=True)
            saved=st.form_submit_button("Save profile",type="primary")
        if saved:
            ok,msg=storage.update_profile(user["id"],name,organization,industry,role)
            if ok:
                st.session_state.user.update({"name":name.strip(),"organization":organization.strip(),"industry":industry,"role":role})
                st.success(msg)
            else: st.error(msg)
    elif page == "Security":
        st.title("Security")
        st.write("Passwords are stored as PBKDF2-HMAC-SHA256 hashes. Reset links are single-use and expire after 30 minutes.")
        st.caption("This local Streamlit setup does not provide centralized session revocation across browsers or devices.")
        if st.button("Sign out",type="primary"):
            st.session_state.pop("user",None); st.session_state.pop("clean_preview",None); st.session_state.auth_mode="Sign in"; st.rerun()
    elif page == "Change Password":
        st.title("Change Password")
        with st.form("change_password"):
            current=st.text_input("Current password",type="password")
            new=st.text_input("New password Â· at least 10 characters",type="password")
            confirm=st.text_input("Confirm new password",type="password")
            submitted=st.form_submit_button("Change password",type="primary")
        if submitted:
            if new!=confirm: st.error("New passwords do not match.")
            else:
                ok,msg=storage.change_password(user["id"],current,new)
                if ok:
                    st.success(msg); st.session_state.pop("user",None); st.session_state.auth_mode="Sign in"; st.rerun()
                else: st.error(msg)


def app_home():
    user=st.session_state.user
    now=time.time()
    if now-st.session_state.get("auth_last_seen",now)>12*60*60:
        st.session_state.pop("user",None)
        st.session_state.pop("auth_last_seen",None)
        st.session_state.auth_mode="Sign in"
        st.rerun()
    st.session_state.auth_last_seen=now
    datasets=storage.list_datasets(user["id"])
    pending = st.session_state.pop("pending_page", None)
    profile_menu=st.session_state.get("profile_menu","Profile menu")
    if profile_menu in NAV: pending=profile_menu
    elif profile_menu=="Sign Out":
        st.session_state.pop("user",None); st.session_state.pop("clean_preview",None); st.session_state.auth_mode="Sign in"; st.rerun()
    st.session_state.profile_menu="Profile menu"
    if pending in NAV:
        st.session_state.page=pending
    if "page" not in st.session_state: st.session_state.page="Overview"
    st.sidebar.markdown("<div style='padding:4px 4px 16px;font:800 1.2rem Manrope;color:#f3f5ff'>DATANEX</div>",unsafe_allow_html=True)
    st.sidebar.caption(f"{user['organization']} Â· {user['industry']}")
    st.sidebar.selectbox("USER MENU",["Profile menu","My Profile","Workspace Settings","Account Settings","Security","Change Password","Sign Out"],key="profile_menu")
    mode=st.sidebar.radio("Interface mode",["Business Mode","Technical Mode"],index=0,key="interface_mode")
    if "page" not in st.session_state: st.session_state.page="Overview"
    for section,items in NAV_GROUPS.items():
        st.sidebar.markdown(f"<div class='section-label' style='padding-top:12px'>{section}</div>",unsafe_allow_html=True)
        for destination in items:
            active=destination==st.session_state.page
            label=f"{destination} (open)" if active else destination
            st.sidebar.button(label,key=f"nav_{destination.lower().replace(' ','_')}",use_container_width=True,on_click=_navigate,args=(destination,))
    page=st.session_state.page
    if st.sidebar.button("Add dataset",use_container_width=True): st.session_state.pending_page="Upload Dataset"; st.rerun()
    st.sidebar.divider()
    st.sidebar.caption(f"Signed in as\n**{user['name']}**")
    if st.sidebar.button("Sign out",use_container_width=True):
        st.session_state.pop("user",None); st.session_state.pop("clean_preview",None); st.session_state.auth_mode="Sign in"; st.rerun()
    st.markdown(f"<div class='workspace-bar'><span class='eyebrow'>DATANEX WORKSPACE</span><span style='float:right;color:#aeb8ce'>{page}</span></div>",unsafe_allow_html=True)
    st.caption("WORKSPACE PAGES")
    shortcuts=st.columns([.8,.9,1.1,1.1,1,.85,1.2])
    for col,label,destination in zip(shortcuts,["Overview","Upload dataset","Related files","Data profiling","Business insights","ML Workspace","Predictions"],["Overview","Upload Dataset","Upload related files","Data Profiling","Business Insights","ML Workspace","Predictions"]):
        col.button(label,key=f"quick_nav_{destination.lower().replace(' ','_')}",use_container_width=True,on_click=_navigate,args=(destination,))
    controls=st.columns([2.1,.9])
    with controls[0]:
        if datasets:
            dataset_labels={f"{d['name']} Â· {d['created_at'][:10]} Â· {d['id'][:6]}":d for d in datasets}
            previous_label=st.session_state.get("last_toolbar_dataset")
            current_label=st.session_state.get("toolbar_dataset")
            if current_label and current_label!=previous_label and current_label in dataset_labels:
                st.session_state.active_dataset=dataset_labels[current_label]["id"]
            active_label=next((label for label,d in dataset_labels.items() if d["id"]==st.session_state.get("active_dataset")),next(iter(dataset_labels)))
            st.session_state.toolbar_dataset=active_label
            st.session_state.last_toolbar_dataset=active_label
            chosen=st.selectbox("Active dataset",list(dataset_labels),key="toolbar_dataset")
            st.session_state.active_dataset=dataset_labels[chosen]["id"]
        else:
            st.selectbox("Active dataset",["No dataset uploaded"],disabled=True,key="toolbar_dataset_empty")
    with controls[1]:
        st.write("")
        if st.button("Upload file",type="primary",use_container_width=True):
            st.session_state.pending_page="Upload Dataset"; st.rerun()
    if page=="Overview" and datasets:
        quick=st.columns([1,1,1,1.5])
        if quick[0].button("View profile",use_container_width=True): st.session_state.pending_page="Data Profiling"; st.rerun()
        if quick[1].button("Check quality",use_container_width=True): st.session_state.pending_page="Data Quality"; st.rerun()
        if quick[2].button("Explore charts",use_container_width=True): st.session_state.pending_page="Exploratory Data Analysis"; st.rerun()
        quick[3].caption("Upload another file or switch datasets using the controls above.")
    df,record=get_frame(user,datasets)
    page_content(page,user,df,record,datasets,mode)


def _navigate(destination:str):
    st.session_state.page=destination


if "user" in st.session_state:
    token=st.query_params.get("reset_token")
    if token: password_reset_page(token)
    else: app_home()
elif st.query_params.get("reset_token"):
    password_reset_page(st.query_params.get("reset_token"))
elif st.session_state.get("auth_mode") in ("Sign in","Create account","Forgot password"):
    login_page()
else:
    landing_page()
    st.write("")
    if st.button("Sign in / Create account",type="primary"):
        st.session_state.auth_mode="Sign in"; st.rerun()
