import { ChangeEvent, useEffect, useMemo, useRef, useState } from "react";
import { api, Dataset, DocumentField, DocumentRecord, DocumentSchema } from "./api";

type Props = {
  industry: string;
  datasets: Dataset[];
  activeDatasetId: string;
  onImported: (datasetId: string, message: string) => void;
};

const ACCEPTED_DOCUMENTS = ".png,.jpg,.jpeg,.tif,.tiff,.bmp,.pdf";
const MAX_BYTES = 20 * 1024 * 1024;

function displayValue(value: unknown) {
  if (typeof value === "string") return value;
  if (value == null) return "";
  return JSON.stringify(value, null, 2);
}

function editableValue(key: string, value: string): unknown {
  if (key === "line_items" || value.trimStart().startsWith("[") || value.trimStart().startsWith("{")) {
    try { return JSON.parse(value); } catch { return value; }
  }
  return value;
}

function documentTitle(doc: DocumentRecord) {
  return `${doc.document_type.replaceAll("_", " ")} · ${new Date(doc.created_at).toLocaleString()} · ${doc.status}`;
}

export default function DocumentIntelligence({ industry, datasets, activeDatasetId, onImported }: Props) {
  const [schemas, setSchemas] = useState<Record<string, DocumentSchema>>({});
  const [documentType, setDocumentType] = useState("");
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [selected, setSelected] = useState<DocumentRecord | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [sourceUrl, setSourceUrl] = useState("");
  const [localUrl, setLocalUrl] = useState("");
  const [issues, setIssues] = useState<Array<{ severity: string; message: string }>>([]);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraFacing, setCameraFacing] = useState<"environment" | "user">("environment");
  const [cameraError, setCameraError] = useState("");
  const [cameraLoading, setCameraLoading] = useState(false);
  const [cameraStream, setCameraStream] = useState<MediaStream | null>(null);
  const [capturedPhoto, setCapturedPhoto] = useState<File | null>(null);
  const [parentDatasetId, setParentDatasetId] = useState(activeDatasetId);
  const [confirmReview, setConfirmReview] = useState(false);
  const [confirmReject, setConfirmReject] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const cameraSupported = typeof navigator !== "undefined" && !!navigator.mediaDevices?.getUserMedia;

  const schema = schemas[documentType];
  const fields = selected?.extracted?.fields ?? [];
  const terminal = selected?.status === "imported" || selected?.status === "rejected";
  const savedPreviewUrl = useMemo(() => sourceUrl, [sourceUrl]);

  function stopCamera() {
    cameraStream?.getTracks().forEach((track) => track.stop());
    setCameraStream(null);
    setCameraOpen(false);
    setCameraLoading(false);
  }

  async function startCamera(facing = cameraFacing) {
    setCameraError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Live camera access is not available in this browser. Use the camera upload option below.");
      return;
    }
    cameraStream?.getTracks().forEach((track) => track.stop());
    setCameraStream(null);
    setCameraLoading(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: facing }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      });
      setCameraFacing(facing);
      setCameraStream(stream);
      setCameraOpen(true);
      setCapturedPhoto(null);
    } catch (reason) {
      const name = reason instanceof DOMException ? reason.name : "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError") setCameraError("Camera permission was denied. Allow camera access in your browser settings, or upload a photo from your device.");
      else if (name === "NotFoundError" || name === "DevicesNotFoundError") setCameraError("No camera was found. Connect a camera or upload a photo from your device.");
      else if (name === "NotReadableError" || name === "TrackStartError") setCameraError("The camera is in use by another app. Close that app and try again.");
      else if (!window.isSecureContext) setCameraError("Live camera access needs HTTPS or localhost. Open DataNex at localhost, or upload a photo from your device.");
      else setCameraError("The camera could not start. Check browser permissions and try again, or upload a photo instead.");
    } finally {
      setCameraLoading(false);
    }
  }

  useEffect(() => {
    if (!cameraStream || !videoRef.current) return;
    videoRef.current.srcObject = cameraStream;
    void videoRef.current.play().catch(() => setCameraError("Camera preview could not start. Try opening the camera again."));
  }, [cameraStream]);

  useEffect(() => setParentDatasetId(activeDatasetId), [activeDatasetId]);

  useEffect(() => () => {
    cameraStream?.getTracks().forEach((track) => track.stop());
  }, [cameraStream]);

  useEffect(() => {
    let cancelled = false;
    setError("");
    setBusy("loading");
    Promise.all([api.ocrSchemas(industry), api.documents()]).then(([schemaResult, documentResult]) => {
      if (cancelled) return;
      setSchemas(schemaResult.schemas);
      setDocumentType((current) => current in schemaResult.schemas ? current : Object.keys(schemaResult.schemas)[0] ?? "");
      setDocuments(documentResult.documents);
      if (!selectedId && documentResult.documents.length) setSelectedId(documentResult.documents[0].id);
    }).catch((reason) => {
      if (!cancelled) setError(reason instanceof Error ? reason.message : "Could not open Document Intelligence.");
    }).finally(() => { if (!cancelled) setBusy(""); });
    return () => { cancelled = true; };
  }, [industry]);

  useEffect(() => {
    if (!selectedId) {
      setSelected(null);
      setDraft({});
      setIssues([]);
      return;
    }
    let cancelled = false;
    setBusy("loading-document");
    api.document(selectedId).then(({ document }) => {
      if (cancelled) return;
      setSelected(document);
      const nextDraft: Record<string, string> = {};
      for (const field of document.extracted.fields ?? []) nextDraft[field.key] = displayValue(field.value);
      setDraft(nextDraft);
      setIssues(document.issues ?? []);
      setConfirmReview(false);
      setConfirmReject(false);
    }).catch((reason) => {
      if (!cancelled) setError(reason instanceof Error ? reason.message : "Could not open this saved document.");
    }).finally(() => { if (!cancelled) setBusy(""); });
    return () => { cancelled = true; };
  }, [selectedId]);

  useEffect(() => {
    if (!file) { setLocalUrl(""); return; }
    const url = URL.createObjectURL(file);
    setLocalUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!selectedId) { setSourceUrl(""); return; }
    let cancelled = false;
    let url = "";
    api.documentSource(selectedId).then((blob) => {
      if (cancelled) return;
      url = URL.createObjectURL(blob);
      setSourceUrl(url);
    }).catch(() => { if (!cancelled) setSourceUrl(""); });
    return () => { cancelled = true; if (url) URL.revokeObjectURL(url); };
  }, [selectedId]);

  function chooseFile(next: File | null) {
    setFile(next);
    setError("");
    setNotice("");
    setCapturedPhoto(null);
    stopCamera();
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    chooseFile(event.target.files?.[0] ?? null);
    event.target.value = "";
  }

  async function capturePhoto() {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      setCameraError("Wait for the camera preview, then try capturing again.");
      return;
    }
    const canvas = document.createElement("canvas");
    const maxSide = 3000;
    const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const context = canvas.getContext("2d");
    if (!context) { setCameraError("This browser could not prepare the captured photo."); return; }
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob: Blob | null = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!blob) { setCameraError("The photo could not be saved. Try again or upload an image."); return; }
    const photo = new File([blob], `camera-capture-${new Date().toISOString().replaceAll(":", "-")}.jpg`, { type: "image/jpeg" });
    stopCamera();
    setCapturedPhoto(photo);
    setFile(photo);
    setError("");
  }

  async function extract() {
    if (!file || !schema) return;
    if (file.size > MAX_BYTES) { setError("Documents must be 20 MB or smaller. Resize the image and try again."); return; }
    if (file.size === 0) { setError("This file is empty. Choose another image or PDF."); return; }
    setBusy("extract"); setError(""); setNotice(""); setIssues([]);
    try {
      const result = await api.extractDocument(file, industry, documentType);
      const document = result.document;
      setDocuments((current) => [document, ...current.filter((item) => item.id !== document.id)]);
      setSelectedId(document.id);
      setSelected(document);
      setDraft(Object.fromEntries((document.extracted.fields ?? []).map((field) => [field.key, displayValue(field.value)])));
      setIssues(document.issues ?? []);
      setFile(null); setCapturedPhoto(null);
      setNotice("Text was extracted. Check every value against the source before approving or importing it.");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Document extraction failed. Your source dataset was not changed.");
      try { setDocuments((await api.documents()).documents); } catch { /* Keep the original processing message visible. */ }
    } finally { setBusy(""); }
  }

  function payloadFields(): Array<{ key: string; value: unknown }> {
    return fields.map((field) => ({ key: field.key, value: editableValue(field.key, draft[field.key] ?? displayValue(field.value)) }));
  }

  async function saveReview(confirm = false) {
    if (!selected) return null;
    setBusy(confirm ? "approve" : "save"); setError(""); setNotice("");
    try {
      const values = payloadFields();
      const reviewed = await api.reviewDocument(selected.id, values, false);
      setIssues(reviewed.issues);
      if (confirm && reviewed.issues.some((issue) => issue.severity === "error")) {
        setSelected(reviewed.document);
        setError("Resolve the validation issues shown below before approving this document.");
        return null;
      }
      const result = confirm ? await api.reviewDocument(selected.id, values, true) : reviewed;
      setSelected(result.document); setIssues(result.issues);
      setDocuments((current) => current.map((item) => item.id === result.document.id ? result.document : item));
      setNotice(confirm ? "Review approved. Import it as a new dataset version when you are ready." : "Reviewed values saved. The original source remains unchanged.");
      setConfirmReview(false);
      return result.document;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not save the reviewed fields.");
      return null;
    } finally { setBusy(""); }
  }

  async function retry() {
    if (!selected) return;
    setBusy("retry"); setError("");
    try {
      const { document } = await api.retryDocument(selected.id);
      setSelected(document); setDocuments((current) => current.map((item) => item.id === document.id ? document : item));
      setDraft(Object.fromEntries((document.extracted.fields ?? []).map((field) => [field.key, displayValue(field.value)])));
      setNotice("Extraction completed. Review the fields below.");
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Retry failed. The saved source is unchanged."); }
    finally { setBusy(""); }
  }

  async function reject() {
    if (!selected || !confirmReject) return;
    setBusy("reject"); setError("");
    try {
      const { document } = await api.rejectDocument(selected.id, payloadFields());
      setSelected(document); setDocuments((current) => current.map((item) => item.id === document.id ? document : item));
      setConfirmReject(false); setNotice("Document rejected. No dataset was changed.");
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Could not reject the document."); }
    finally { setBusy(""); }
  }

  async function importApproved() {
    if (!selected || selected.status !== "approved") return;
    setBusy("import"); setError("");
    try {
      const result = await api.importDocument(selected.id, parentDatasetId || null);
      setDocuments((current) => current.map((item) => item.id === selected.id ? { ...item, status: "imported", imported_dataset_id: result.dataset.id } : item));
      const { document } = await api.document(selected.id);
      setSelected(document);
      setFile(null);
      onImported(result.dataset.id, `Imported 1 reviewed record as a new dataset version: ${result.dataset.name}. The source dataset was preserved.`);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Import failed. Your source dataset and document are unchanged."); }
    finally { setBusy(""); }
  }

  const isPdf = (name: string) => name.toLowerCase().endsWith(".pdf");

  return <section className="page-section document-page">
    <div className="page-title-row"><div><span className="eyebrow">DOCUMENT INTELLIGENCE</span><h1>Turn business documents into usable records</h1><p>Photograph or upload a document, review the extracted values, then choose whether to add a record to your dataset. DataNex never imports a document automatically.</p></div><span className="pill">{industry}</span></div>
    {industry === "Healthcare" && <div className="alert warning" role="note">Use administrative billing or resource documents only. Do not upload clinical notes, diagnoses, treatment details, or patient identifiers.</div>}
    {error && <div className="alert error" role="alert">{error}<button onClick={() => setError("")}>Dismiss</button></div>}
    {notice && <div className="alert success" role="status">{notice}<button onClick={() => setNotice("")}>Dismiss</button></div>}

    <div className="document-work-grid">
      <section className="surface-card document-intake">
        <div className="card-heading"><div><span className="eyebrow">1 · ADD A SOURCE</span><h2>Capture or upload</h2></div></div>
        <label className="form-control">Document type<select value={documentType} onChange={(event) => setDocumentType(event.target.value)} disabled={!Object.keys(schemas).length}>{Object.entries(schemas).map(([key, value]) => <option key={key} value={key}>{value.label}</option>)}</select></label>
        {schema && <p className="schema-description">{schema.description}</p>}
        <div className="camera-actions">
          <button className="button primary" disabled={cameraLoading} onClick={() => { if (cameraOpen) stopCamera(); else void startCamera(); }}>{cameraLoading ? "Opening camera…" : cameraOpen ? "Close camera" : "Open camera"}</button>
          <label className="button outline file-button">Upload from device<input type="file" accept={ACCEPTED_DOCUMENTS} capture="environment" onChange={onFileChange} /></label>
        </div>
        {cameraError && <div className="alert error camera-message" role="alert">{cameraError}</div>}
        {cameraOpen && <div className="camera-frame">
          <video ref={videoRef} autoPlay muted playsInline aria-label="Live document camera preview" />
          <div className="camera-controls"><button className="button primary" onClick={() => void capturePhoto()}>Capture photo</button><button className="button outline" onClick={() => void startCamera(cameraFacing === "environment" ? "user" : "environment")}>Switch camera</button><button className="button quiet" onClick={() => { stopCamera(); setCapturedPhoto(null); }}>Cancel</button></div>
        </div>}
        {!cameraSupported && <p className="small-note">Live camera is not supported here. Use the device upload option; on mobile it can open your camera.</p>}
        {capturedPhoto && <div className="camera-capture-note"><span>Photo captured and ready for review.</span><button className="text-button" onClick={() => { setFile(null); setCapturedPhoto(null); void startCamera(); }}>Retake photo</button></div>}
        {file && localUrl && <div className="source-preview"><div className="preview-heading"><strong>Source preview</strong><button className="text-button" onClick={() => chooseFile(null)}>Remove</button></div>{isPdf(file.name) ? <iframe src={localUrl} title="Uploaded PDF preview" /> : <img src={localUrl} alt="Document selected for OCR" />}<p>{file.name} · {(file.size / 1024 / 1024).toFixed(2)} MB</p></div>}
        <button className="button primary full" disabled={!file || !schema || !!busy} onClick={() => void extract()}>{busy === "extract" ? "Reading pages and extracting fields…" : "Extract fields for review"}</button>
        <p className="small-note">PNG, JPG, TIFF, BMP or PDF · 20 MB maximum · PDF up to 20 pages. Live camera works on HTTPS or localhost. Only the captured still photo is sent; video is not stored.</p>
      </section>

      <section className="surface-card saved-documents">
        <div className="card-heading"><div><span className="eyebrow">2 · REVIEW SAVED DOCUMENTS</span><h2>Document history</h2></div></div>
        {documents.length ? <label className="form-control">Saved documents<select value={selectedId} onChange={(event) => setSelectedId(event.target.value)}>{documents.map((doc) => <option key={doc.id} value={doc.id}>{documentTitle(doc)}</option>)}</select></label> : <div className="empty-mini">No saved documents yet. After extraction, your source and review history appear here.</div>}
        {selected && <>
          {selected.status === "failed" && <div className="alert error">{selected.extracted?.error ?? "Document extraction failed."}<button className="button outline" disabled={!!busy} onClick={() => void retry()}>{busy === "retry" ? "Retrying…" : "Retry extraction"}</button></div>}
          {savedPreviewUrl && <div className="source-preview saved-preview"><div className="preview-heading"><strong>Saved original · {selected.filename}</strong><span>{selected.extracted?.pages ?? 1} page(s)</span></div>{isPdf(selected.filename) ? <iframe src={savedPreviewUrl} title="Saved source PDF" /> : <img src={savedPreviewUrl} alt="Saved original document" />}</div>}
          {fields.length > 0 && <>
            <div className="review-header"><div><span className="eyebrow">3 · CHECK THE EXTRACTED VALUES</span><h3>Review before use</h3></div><span className={`status-pill status-${selected.status}`}>{selected.status}</span></div>
            <p className="small-note">OCR confidence describes how clearly the text was recognized. It does not guarantee the value is correct. Compare every value with the document.</p>
            <div className="review-fields">{fields.map((field: DocumentField) => {
              const descriptor = schemas[selected.document_type]?.fields.find((item) => item.key === field.key);
              return <label key={field.key} className="review-field"><span>{descriptor?.label ?? field.key.replaceAll("_", " ")}{descriptor?.required && <i>Required</i>}<small>Text match: {Math.round((field.confidence || 0) * 100)}% · {field.status.replaceAll("_", " ")}</small></span>{(field.key === "line_items" || (draft[field.key] ?? "").includes("\n")) ? <textarea rows={4} disabled={terminal} value={draft[field.key] ?? displayValue(field.value)} onChange={(event) => setDraft((current) => ({ ...current, [field.key]: event.target.value }))} /> : <input disabled={terminal} value={draft[field.key] ?? displayValue(field.value)} onChange={(event) => setDraft((current) => ({ ...current, [field.key]: event.target.value }))} />}</label>;
            })}</div>
            {issues.map((issue, index) => <div key={`${issue.message}-${index}`} className={`alert ${issue.severity === "error" ? "error" : "warning"}`}>{issue.message}</div>)}
            {selected.extracted?.raw_text && <details className="recognized-text"><summary>Show recognized text and source positions</summary><p>{selected.extracted.engine ?? "OCR"} · {selected.extracted.pages ?? 1} page(s) · {selected.extracted.elapsed_seconds ?? 0}s</p><pre>{selected.extracted.raw_text}</pre>{selected.extracted.lines?.map((line, index) => <div key={`${line.page}-${index}`} className="ocr-line"><span>Page {line.page}</span><span>{Math.round(line.confidence * 100)}%</span><span>{line.text}</span></div>)}</details>}
            {!terminal && selected.status !== "failed" && <>
              <div className="review-actions"><button className="button outline" disabled={!!busy} onClick={() => void saveReview(false)}>{busy === "save" ? "Saving…" : "Save reviewed fields"}</button><label className="confirm-check"><input type="checkbox" checked={confirmReview} onChange={(event) => setConfirmReview(event.target.checked)} />I checked these values against the original document.</label><button className="button primary" disabled={!confirmReview || !!busy || selected.status === "approved"} onClick={() => void saveReview(true)}>{busy === "approve" ? "Approving…" : selected.status === "approved" ? "Approved" : "Approve review"}</button></div>
              {selected.status === "approved" && <div className="import-panel"><label className="form-control">Add the new record to<select value={parentDatasetId} onChange={(event) => setParentDatasetId(event.target.value)}><option value="">A new document dataset</option>{datasets.filter((item) => item.industry === industry).map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label><p>The selected file will become a new version; previous rows and the original document are preserved.</p><button className="button primary" disabled={!!busy} onClick={() => void importApproved()}>{busy === "import" ? "Creating dataset version…" : "Import reviewed record"}</button></div>}
              <div className="reject-row">{confirmReject ? <><span>Reject this document and keep it out of datasets?</span><button className="button outline" onClick={() => setConfirmReject(false)}>Keep reviewing</button><button className="button danger" disabled={!!busy} onClick={() => void reject()}>{busy === "reject" ? "Rejecting…" : "Confirm reject"}</button></> : <button className="text-button" disabled={!!busy} onClick={() => setConfirmReject(true)}>Reject document</button>}</div>
            </>}
            {selected.status === "imported" && <div className="alert success">This document was imported into dataset {selected.imported_dataset_id?.slice(0, 8)}. It is linked to its source and cannot be imported again.</div>}
          </>}
          {selected.status !== "failed" && fields.length === 0 && <div className="empty-mini">No fields were extracted. Use Retry after checking the scan is upright, sharp, and well lit.</div>}
        </>}
      </section>
    </div>
  </section>;
}
