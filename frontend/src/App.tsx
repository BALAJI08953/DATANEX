import { FormEvent, useEffect, useMemo, useState } from "react";
import { api, DataQuality, Dataset, Profile, User } from "./api";
import DocumentIntelligence from "./DocumentIntelligence";
import ChatAssistant from "./ChatAssistant";

type Page = "Overview" | "Data sources" | "Upload dataset" | "Data profiling" | "Data Quality" | "Anomaly Detection" | "Feature Intelligence" | "Document Intelligence" | "Chat Assistant";


function formatDate(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? value.slice(0, 10) : date.toLocaleDateString();
}

function Login({ onLogin }: { onLogin: (user: User) => void }) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [organization, setOrganization] = useState("");
  const [industry, setIndustry] = useState("Retail");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      if (import.meta.env.VITE_GITHUB_PAGES_PREVIEW === "true" && (import.meta.env.VITE_API_BASE_URL ?? "/api") === "/api") {
        throw new Error(`${mode === "register" ? "Account creation" : "Sign in"} is unavailable until the public DataNex API is deployed and configured.`);
      }
      const result = mode === "register"
        ? await api.register(name, email, password, organization, industry)
        : await api.login(email, password);
      onLogin(result.user);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Sign in failed. Try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="login-layout">
      <section className="login-story">
        <div className="brand"><span className="brand-mark">D</span> DataNex</div>
        <p className="eyebrow">BUSINESS DATA WORKSPACE</p>
        <h1>Make your data easier to act on.</h1>
        <p className="login-copy">Bring your files together, see what they contain, and find a clear next step.</p>
        <div className="story-tags"><span>Retail</span><span>Healthcare operations</span><span>Manufacturing</span></div>
      </section>
      <section className="login-card">
        <div className="eyebrow">{mode === "register" ? "GET STARTED" : "WELCOME BACK"}</div>
        <h2>{mode === "register" ? "Create your account" : "Sign in to DataNex"}</h2>
        <p className="muted">{mode === "register" ? "Create a workspace to start exploring your data." : "Use your DataNex workspace account."}</p>
        {import.meta.env.VITE_GITHUB_PAGES_PREVIEW === "true" && <div className="alert warning" role="status">Account creation, sign-in, uploads, and chat need a separately hosted DataNex API. This GitHub Pages preview has no API URL configured yet. Set the VITE_API_BASE_URL repository variable after deploying the API.</div>}
        <form onSubmit={submit} className="form-stack">
          {mode === "register" && <>
            <label>Your name<input type="text" autoComplete="name" value={name} onChange={(event) => setName(event.target.value)} maxLength={120} required /></label>
            <label>Organization<input type="text" autoComplete="organization" value={organization} onChange={(event) => setOrganization(event.target.value)} maxLength={200} required /></label>
            <label>Industry<select value={industry} onChange={(event) => setIndustry(event.target.value)}><option>Retail</option><option>Healthcare</option><option>Manufacturing</option></select></label>
          </>}
          <label>Email address<input type="email" autoComplete="username" value={email} onChange={(event) => setEmail(event.target.value)} required /></label>
          <label>Password<input type="password" autoComplete={mode === "register" ? "new-password" : "current-password"} value={password} onChange={(event) => setPassword(event.target.value)} minLength={mode === "register" ? 10 : undefined} required /></label>
          {error && <div className="alert error" role="alert">{error}</div>}
          <button className="button primary full" disabled={busy}>{busy ? (mode === "register" ? "Creating account..." : "Signing in...") : (mode === "register" ? "Create account" : "Sign in")}</button>
        </form>
        <p className="small-note">{mode === "register" ? "Use at least 10 characters for your password." : "Password recovery is not yet available in this React workspace."} <button className="text-button" type="button" onClick={() => { setMode(mode === "login" ? "register" : "login"); setError(""); }}>{mode === "register" ? "Already have an account? Sign in" : "New to DataNex? Create an account"}</button></p>
      </section>
    </main>
  );
}

function Metric({ label, value, note, color }: { label: string; value: string | number; note: string; color: string }) {
  return <article className={`metric ${color}`}><span>{label}</span><strong>{value}</strong><small>{note}</small></article>;
}

function App() {
  const [user, setUser] = useState<User | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [page, setPage] = useState<Page>("Overview");
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [activeId, setActiveId] = useState("");
  const [profile, setProfile] = useState<Profile | null>(null);
  const [dataQuality, setDataQuality] = useState<DataQuality | null>(null);
  const [dataQualityForId, setDataQualityForId] = useState("");
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [pageLoading, setPageLoading] = useState(false);
  const [error, setError] = useState("");
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [quickChat, setQuickChat] = useState(false);

  const activeDataset = useMemo(() => datasets.find((item) => item.id === activeId) ?? null, [datasets, activeId]);

  async function loadWorkspace(preferredId = activeId) {
    setPageLoading(true);
    setError("");
    try {
      const result = await api.datasets();
      setDatasets(result.datasets);
      const chosen = result.datasets.find((item) => item.id === preferredId) ?? result.datasets[0] ?? null;
      setActiveId(chosen?.id ?? "");
      if (chosen) setProfile(await api.profile(chosen.id));
      else setProfile(null);
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : "Could not load your datasets.";
      if (message.includes("session has expired")) setUser(null);
      setError(message);
    } finally {
      setPageLoading(false);
    }
  }

  useEffect(() => {
    let cancelled = false;
    api.me().then((result) => {
      if (!cancelled) setUser(result.user);
    }).catch(() => {
      if (!cancelled) setUser(null);
    }).finally(() => {
      if (!cancelled) setAuthLoading(false);
    });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (user) void loadWorkspace("");
  }, [user?.id]);

  useEffect(() => {
    if (!user || !activeId || !["Data Quality", "Anomaly Detection", "Feature Intelligence"].includes(page)) return;
    if (dataQuality && dataQualityForId === activeId) return;
    let cancelled = false;
    setAnalysisLoading(true);
    api.dataQuality(activeId).then((result) => { if (!cancelled) { setDataQuality(result); setDataQualityForId(activeId); } })
      .catch((reason) => { if (!cancelled) setError(reason instanceof Error ? reason.message : "Could not analyze this dataset."); })
      .finally(() => { if (!cancelled) setAnalysisLoading(false); });
    return () => { cancelled = true; };
  }, [user?.id, activeId, page, dataQuality, dataQualityForId]);

  async function chooseDataset(id: string) {
    setActiveId(id);
    setProfile(null);
    setError("");
    setPageLoading(true);
    try {
      setProfile(await api.profile(id));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not open this dataset.");
    } finally {
      setPageLoading(false);
    }
  }

  async function upload() {
    if (!pendingFile) return;
    setUploadBusy(true);
    setError("");
    setNotice("");
    try {
      const result = await api.upload(pendingFile);
      setProfile(result);
      setActiveId(result.dataset.id);
      setPendingFile(null);
      setPage("Data profiling");
      setNotice(`${result.dataset.name} is ready. The source file has been kept unchanged.`);
      try {
        const refreshed = await api.datasets();
        setDatasets(refreshed.datasets);
      } catch {
        setDatasets((current) => [result.dataset, ...current.filter((item) => item.id !== result.dataset.id)]);
        setError("Your file was saved, but the file list could not refresh. You can keep reviewing its profile.");
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Upload failed. Your file has not been added.");
    } finally {
      setUploadBusy(false);
    }
  }

  async function signOut() {
    try { await api.logout(); } catch { /* Clear the local workspace even if the session already expired. */ }
    setUser(null); setDatasets([]); setProfile(null); setPage("Overview");
  }

  if (authLoading) return <div className="center-state"><div className="loader" /><span>Opening your workspace…</span></div>;
  if (!user) return <Login onLogin={(nextUser) => setUser(nextUser)} />;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" onClick={(event) => { event.preventDefault(); setPage("Overview"); }}><span className="brand-mark">D</span> DataNex</a>
        <div className="workspace-label"><span className="status-dot" /> WORKSPACE</div>
        <nav aria-label="Main navigation">
          <p className="nav-heading">YOUR DATA</p>
          {(["Overview", "Data sources", "Upload dataset", "Data profiling", "Data Quality", "Anomaly Detection", "Feature Intelligence", "Document Intelligence", "Chat Assistant"] as Page[]).map((item) =>
            <button className={`nav-item ${page === item ? "active" : ""}`} key={item} onClick={() => { setPage(item); setError(""); }}>
              <span className={`nav-marker marker-${item.toLowerCase().replaceAll(" ", "-")}`} />{item}
            </button>,
          )}
        </nav>
        <div className="sidebar-lower">
          <div className="account-row"><div className="avatar">{user.name.slice(0, 1).toUpperCase()}</div><div className="account-copy"><strong>{user.name}</strong><span>{user.organization}</span></div><button className="quiet-button" onClick={signOut} aria-label="Sign out">Sign out</button></div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div><span className="eyebrow">{user.industry.toUpperCase()} WORKSPACE</span><span className="topbar-subtitle">A clearer view of your business data</span></div>
          <div className="topbar-actions">
            <label className="dataset-picker"><span>Active file</span><select value={activeId} onChange={(event) => void chooseDataset(event.target.value)} disabled={!datasets.length}><option value="">{datasets.length ? "Choose a dataset" : "No dataset yet"}</option>{datasets.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
            <button className="button primary" onClick={() => { setPage("Upload dataset"); setNotice(""); }}>Add dataset</button>
            {page !== "Chat Assistant" && <button className="button outline" aria-expanded={quickChat} onClick={() => setQuickChat((open) => !open)}>Ask assistant</button>}
          </div>
        </header>

        <div className="content-wrap">
          {error && <div className="alert error" role="alert">{error}<button onClick={() => setError("")} aria-label="Dismiss error">Dismiss</button></div>}
          {notice && <div className="alert success" role="status">{notice}<button onClick={() => setNotice("")} aria-label="Dismiss message">Dismiss</button></div>}
          {pageLoading && <div className="loading-bar"><span /></div>}

          {page === "Overview" && <>
            <section className="hero-panel">
              <div className="hero-copy"><span className="eyebrow">YOUR DATA, MADE CLEARER</span><h1>Good decisions start with a clear picture.</h1><p>Bring your business files into one place. DataNex will show what is in them and help you decide what to explore next.</p><div className="hero-actions"><button className="button dark" onClick={() => setPage("Upload dataset")}>Upload a dataset</button><button className="button outline" onClick={() => setPage("Data sources")}>View data sources</button></div></div>
              <div className="hero-graphic" aria-hidden="true"><div className="graphic-orbit orbit-one" /><div className="graphic-orbit orbit-two" /><div className="graphic-core"><span>DATA</span><strong>TO</strong><span>DECISIONS</span></div><div className="graphic-chip chip-top">Clear evidence</div><div className="graphic-chip chip-bottom">Useful next steps</div></div>
            </section>
            <section className="section-heading"><div><span className="eyebrow">WORKSPACE SNAPSHOT</span><h2>Your data at a glance</h2></div><button className="text-button" onClick={() => setPage("Data sources")}>See all files</button></section>
            {profile ? <div className="metric-grid"><Metric label="Records" value={profile.summary.rows.toLocaleString()} note="Rows in the active file" color="blue" /><Metric label="Fields" value={profile.summary.columns} note="Columns available to explore" color="teal" /><Metric label="Missing values" value={profile.summary.missing.toLocaleString()} note="Cells without a recorded value" color="coral" /><Metric label="Files" value={datasets.length} note="Saved to your workspace" color="violet" /></div> : <EmptyState title="Your workspace is ready" detail="Upload a CSV or Excel file to see a simple summary here." action="Upload a dataset" onAction={() => setPage("Upload dataset")} />}
            {datasets.length > 0 && <section className="recent-panel"><div className="section-heading compact"><div><span className="eyebrow">RECENT FILES</span><h2>Recently added</h2></div></div><DatasetTable datasets={datasets.slice(0, 5)} onOpen={(item) => { void chooseDataset(item.id); setPage("Data profiling"); }} /></section>}
          </>}

          {page === "Data sources" && <section className="page-section"><div className="page-title-row"><div><span className="eyebrow">YOUR FILES</span><h1>Data sources</h1><p>Files are saved in your private local workspace. Uploading keeps the original file intact.</p></div><button className="button primary" onClick={() => setPage("Upload dataset")}>Upload a file</button></div>{datasets.length ? <DatasetTable datasets={datasets} onOpen={(item) => { void chooseDataset(item.id); setPage("Data profiling"); }} /> : <EmptyState title="No files yet" detail="Add a CSV or Excel file to start exploring your data." action="Upload a dataset" onAction={() => setPage("Upload dataset")} />}</section>}

          {page === "Upload dataset" && <section className="page-section"><div className="page-title-row"><div><span className="eyebrow">ADD BUSINESS DATA</span><h1>Upload a dataset</h1><p>Choose a CSV or Excel file. DataNex checks the file before it is added to your workspace.</p></div></div><div className="upload-layout"><label className={`drop-zone ${pendingFile ? "has-file" : ""}`}><input type="file" accept=".csv,.xlsx,.xls" onChange={(event) => { setPendingFile(event.target.files?.[0] ?? null); setError(""); }} /><span className="upload-badge">DATA FILE</span><strong>{pendingFile ? pendingFile.name : "Choose a file from your computer"}</strong><span>{pendingFile ? `${(pendingFile.size / 1024 / 1024).toFixed(2)} MB · ${pendingFile.type || "CSV or Excel"}` : "CSV, XLSX or XLS. Up to 50 MB per file."}</span><span className="browse-link">Browse files</span></label><aside className="upload-help"><span className="eyebrow">WHAT HAPPENS NEXT</span><ol><li><b>We check your file.</b><span>DataNex validates the format and configured row limit.</span></li><li><b>Your original is kept.</b><span>Analysis starts from the uploaded source and does not overwrite it.</span></li><li><b>You get a quick summary.</b><span>Review record count, fields and missing values before going further.</span></li></ol><button className="button primary full" disabled={!pendingFile || uploadBusy} onClick={() => void upload()}>{uploadBusy ? "Checking and saving…" : "Upload and review"}</button></aside></div></section>}

          {page === "Data profiling" && <section className="page-section"><div className="page-title-row"><div><span className="eyebrow">DATA PROFILING</span><h1>{profile?.dataset.name ?? "Choose a dataset"}</h1><p>A quick, factual summary of this file. It describes what was uploaded and does not predict future results.</p></div>{activeDataset && <span className="pill">{activeDataset.industry}</span>}</div>{profile ? <><div className="metric-grid"><Metric label="Records" value={profile.summary.rows.toLocaleString()} note="Rows in this file" color="blue" /><Metric label="Fields" value={profile.summary.columns} note="Columns in this file" color="teal" /><Metric label="Missing values" value={profile.summary.missing.toLocaleString()} note="Blank or unrecorded cells" color="coral" /><Metric label="Repeated rows" value={profile.summary.duplicate_rows.toLocaleString()} note="Rows identical across every field" color="violet" /></div><div className="profile-grid"><section className="surface-card"><div className="card-heading"><div><span className="eyebrow">FIELD GUIDE</span><h2>What is in this file</h2></div></div><div className="table-wrap"><table><thead><tr><th>Field</th><th>Type</th><th>Blank values</th><th>Different values</th></tr></thead><tbody>{profile.columns.map((column) => <tr key={column.name}><td><strong>{column.name}</strong></td><td><span className="type-pill">{column.type}</span></td><td>{column.missing.toLocaleString()}</td><td>{column.distinct.toLocaleString()}</td></tr>)}</tbody></table></div></section><section className="surface-card quality-card"><span className="eyebrow">FILE COMPLETENESS</span><strong className="quality-value">{profile.summary.completeness}%</strong><p>Share of all cells that contain a recorded value. This is a description of this file, not a measure of business performance.</p><div className="meter"><span style={{ width: `${profile.summary.completeness}%` }} /></div><div className="quality-foot"><span>{profile.summary.missing.toLocaleString()} blank cells</span><span>{profile.summary.memory_mb} MB loaded</span></div></section></div><section className="surface-card preview-card"><div className="card-heading"><div><span className="eyebrow">SAMPLE RECORDS</span><h2>First 12 rows</h2><p>Previewing a small sample keeps large files responsive.</p></div></div><div className="table-wrap"><table><thead><tr>{profile.columns.map((column) => <th key={column.name}>{column.name}</th>)}</tr></thead><tbody>{profile.preview.map((row, index) => <tr key={index}>{profile.columns.map((column) => <td key={column.name}>{row[column.name] == null ? <span className="blank-value">Blank</span> : String(row[column.name])}</td>)}</tr>)}</tbody></table></div></section></> : <EmptyState title="Choose a file to review" detail="Select a saved dataset above, or add a new CSV or Excel file." action="Upload a dataset" onAction={() => setPage("Upload dataset")} />}</section>}

          {page === "Document Intelligence" && <DocumentIntelligence industry={user.industry} datasets={datasets} activeDatasetId={activeId} onImported={(id, message) => { void loadWorkspace(id); setPage("Data profiling"); setNotice(message); }} />}

          {page === "Chat Assistant" && <ChatAssistant industry={user.industry} dataset={activeDataset} />}

          {(page === "Data Quality" || page === "Anomaly Detection") && <QualityPage page={page} result={dataQualityForId === activeId ? dataQuality : null} loading={analysisLoading} onUpload={() => setPage("Upload dataset")} />}

          {page === "Feature Intelligence" && <FeatureIntelligence result={dataQualityForId === activeId ? dataQuality : null} loading={analysisLoading} onUpload={() => setPage("Upload dataset")} />}
        </div>
        {quickChat && page !== "Chat Assistant" && <div className="quick-chat-panel"><button className="quick-chat-close" aria-label="Close assistant panel" onClick={() => setQuickChat(false)}>×</button><ChatAssistant compact industry={user.industry} dataset={activeDataset} /></div>}
      </main>
    </div>
  );
}

function QualityPage({ page, result, loading, onUpload }: { page: "Data Quality" | "Anomaly Detection"; result: DataQuality | null; loading: boolean; onUpload: () => void }) {
  if (!result && loading) return <div className="center-state"><div className="loader" /><span>Checking the active dataset…</span></div>;
  if (!result) return <EmptyState title="Choose a dataset first" detail="Upload a data file or choose one from your workspace to see measured findings." action="Upload a dataset" onAction={onUpload} />;
  const isAnomaly = page === "Anomaly Detection";
  return <section className="page-section"><div className="page-title-row"><div><span className="eyebrow">{isAnomaly ? "VALUES TO REVIEW" : "DATA QUALITY"}</span><h1>{isAnomaly ? "Unusual values to check" : "How complete and consistent is this file?"}</h1><p>{isAnomaly ? "These are statistical flags that may be valid in context. They do not prove an error, fraud, or equipment failure." : `Measured findings for ${result.dataset.name}. This summarizes the file itself, not business performance.`}</p></div><span className="pill">{result.dataset.name}</span></div>
    <div className="metric-grid"><Metric label="Overall file score" value={`${result.quality.overall}/100`} note="A disclosed data-quality heuristic" color="blue" /><Metric label="Filled cells" value={`${result.quality.completeness}%`} note="Share of cells with a recorded value" color="teal" /><Metric label="Unique records" value={`${result.quality.uniqueness}%`} note="Based on fully repeated rows" color="violet" /><Metric label="Validity signal" value={`${result.quality.validity}/100`} note="Reduced by possible numeric outliers" color="coral" /></div>
    <section className="surface-card findings-card"><div className="card-heading"><div><span className="eyebrow">OBSERVED EVIDENCE</span><h2>{isAnomaly ? "Unusual values and records" : "Findings that may need a closer look"}</h2></div></div>{result.findings.length ? <div className="table-wrap"><table><thead><tr><th>Finding</th><th>Field</th><th>Rows affected</th><th>Evidence</th><th>Suggested review</th></tr></thead><tbody>{result.findings.map((item, index) => <tr key={`${item.Issue}-${item.Column}-${index}`}><td><span className={`severity-tag severity-${item.Severity.toLowerCase()}`}>{item.Severity}</span><br />{item.Issue}</td><td>{item.Column}</td><td>{item["Affected rows"].toLocaleString()}</td><td>{item.Evidence}</td><td>{item["Suggested action"]}</td></tr>)}</tbody></table></div> : <div className="empty-mini">No configured quality signals were found in this dataset.</div>}</section>
    <details className="method-note"><summary>How DataNex calculates these scores</summary><p>{result.quality.formula}</p><p>These scores are transparent file checks, not a universal quality grade. The consistency value is a neutral baseline when no domain-specific rules are configured. Review each finding with knowledge of how your business records are created.</p></details>
  </section>;
}

function FeatureIntelligence({ result, loading, onUpload }: { result: DataQuality | null; loading: boolean; onUpload: () => void }) {
  if (!result && loading) return <div className="center-state"><div className="loader" /><span>Reviewing the dataset fields…</span></div>;
  if (!result) return <EmptyState title="Choose a dataset first" detail="Upload a file or choose one from your workspace to review its fields." action="Upload a dataset" onAction={onUpload} />;
  return <section className="page-section"><div className="page-title-row"><div><span className="eyebrow">FIELD REVIEW</span><h1>Understand the fields in your data</h1><p>These signals can help you decide which fields need context before analysis. DataNex will not remove fields automatically.</p></div><span className="pill">{result.dataset.name}</span></div><section className="surface-card findings-card"><div className="card-heading"><div><span className="eyebrow">FIELD GUIDE</span><h2>Variation and possible identifiers</h2></div></div><div className="table-wrap"><table><thead><tr><th>Field</th><th>Type</th><th>Different values</th><th>Unique per cent</th><th>Review signal</th></tr></thead><tbody>{result.features.map((item) => <tr key={item.name}><td><strong>{item.name}</strong></td><td>{item.type}</td><td>{item.unique.toLocaleString()}</td><td>{item.cardinality_percent}%</td><td>{item.signals.join(" · ")}</td></tr>)}</tbody></table></div></section><section className="surface-card findings-card"><div className="card-heading"><div><span className="eyebrow">NUMERIC ASSOCIATIONS</span><h2>Fields that move together</h2></div></div>{result.high_correlation_pairs.length ? <div className="table-wrap"><table><thead><tr><th>Field A</th><th>Field B</th><th>Absolute correlation</th><th>What this means</th></tr></thead><tbody>{result.high_correlation_pairs.map((pair) => <tr key={`${pair.field_a}-${pair.field_b}`}><td>{pair.field_a}</td><td>{pair.field_b}</td><td>{pair.absolute_correlation}</td><td>These values were strongly associated in this file. That does not establish cause or business importance.</td></tr>)}</tbody></table></div> : <div className="empty-mini">No numeric pair met the 0.85 review threshold.</div>}{result.correlation_note && <p className="small-note">{result.correlation_note}</p>}</section></section>;
}

function EmptyState({ title, detail, action, onAction }: { title: string; detail: string; action: string; onAction: () => void }) {
  return <div className="empty-state"><div className="empty-mark">DN</div><h2>{title}</h2><p>{detail}</p><button className="button primary" onClick={onAction}>{action}</button></div>;
}

function DatasetTable({ datasets, onOpen }: { datasets: Dataset[]; onOpen: (dataset: Dataset) => void }) {
  return <div className="surface-card table-card"><div className="table-wrap"><table><thead><tr><th>Dataset</th><th>Industry</th><th>Added</th><th>Group</th><th /></tr></thead><tbody>{datasets.map((item) => <tr key={item.id}><td><div className="dataset-name"><span className="file-mark">CSV</span><strong>{item.name}</strong></div></td><td>{item.industry}</td><td>{formatDate(item.created_at)}</td><td>{item.collection_name ?? "Individual file"}</td><td><button className="text-button" onClick={() => onOpen(item)}>Review</button></td></tr>)}</tbody></table></div></div>;
}

export default App;
