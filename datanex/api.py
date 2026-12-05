"""Additive FastAPI service for the first React migration slice.

This API deliberately reuses DataNex's existing SQLite account and dataset records.
The Streamlit application remains a supported client of the same local data store.
"""
from __future__ import annotations

import logging
import hashlib
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import pandas as pd
from fastapi import Cookie, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from . import chat, engine, ocr, storage


logger = logging.getLogger("datanex.api")
SESSION_COOKIE = "datanex_api_session"
SESSION_HOURS = 12
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
DOCUMENT_LIMIT = ocr.MAX_DOCUMENT_BYTES
SUPPORTED_INDUSTRIES = {"Retail", "Healthcare", "Manufacturing"}

@asynccontextmanager
async def lifespan(_: FastAPI):
    storage.init_db()
    yield


app = FastAPI(
    title="DataNex API",
    version="0.1.0",
    description="API for the incrementally migrated DataNex workspace.",
    lifespan=lifespan,
)

configured_origins = os.environ.get(
    "DATANEX_FRONTEND_ORIGINS",
    "http://127.0.0.1:5173,http://localhost:5173",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in configured_origins.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-DataNex-Request", "X-Filename"],
)


@app.middleware("http")
async def require_browser_request_header(request: Request, call_next):
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and request.url.path.startswith("/api/"):
        if request.headers.get("x-datanex-request") != "1":
            return JSONResponse(
                status_code=403,
                content={"detail": "Request rejected. Refresh DataNex and try again."},
            )
    return await call_next(request)


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    # Do not log request bodies, filenames, passwords, or dataset values.
    logger.exception("Unhandled API error for %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "DataNex could not complete that request. Please retry."},
    )


def _session_user(token: str | None = Cookie(default=None, alias=SESSION_COOKIE)) -> dict:
    user = storage.resolve_api_session(token or "")
    if user is None:
        raise HTTPException(status_code=401, detail="Your session has expired. Sign in again.")
    return user


def _json_safe(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if hasattr(value, "isoformat") and not isinstance(value, (str, bytes)):
        try:
            return value.isoformat()
        except (TypeError, ValueError):
            pass
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _dataset_summary(record: dict) -> dict:
    return {
        "id": record["id"],
        "name": record["name"],
        "industry": record["industry"],
        "created_at": record["created_at"],
        "parent_id": record.get("parent_id"),
        "description": record.get("description") or "",
        "collection_name": record.get("collection_name"),
    }


def _owned_frame(user_id: int, dataset_id: str) -> tuple[dict, pd.DataFrame]:
    record = storage.get_dataset(user_id, dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found in your workspace.")
    path = Path(record["original_path"]).resolve()
    upload_root = storage.UPLOAD_DIR.resolve()
    if not path.is_relative_to(upload_root):
        logger.error("Dataset file is outside upload storage for dataset %s", dataset_id)
        raise HTTPException(status_code=404, detail="The dataset file is unavailable.")
    try:
        frame = engine.read_dataset(record["name"], path.read_bytes())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="The dataset file is unavailable.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return record, frame


def _frame_profile(frame: pd.DataFrame) -> dict:
    if frame.columns.duplicated().any():
        raise HTTPException(
            status_code=422,
            detail="This file repeats a field name. Rename duplicate column headings and upload it again.",
        )
    columns = []
    for name in frame.columns:
        values = frame[name]
        columns.append({
            "name": str(name),
            "type": str(values.dtype),
            "missing": int(values.isna().sum()),
            "distinct": int(values.nunique(dropna=True)),
        })
    sample = frame.head(12)
    preview = sample.astype(object).where(pd.notna(sample), None).to_dict(orient="records")
    return {
        "summary": engine.profile(frame),
        "columns": columns,
        "preview": _json_safe(preview),
    }


def _profile_payload(record: dict, frame: pd.DataFrame) -> dict:
    return {"dataset": _dataset_summary(record), **_frame_profile(frame)}


def _document_payload(record: dict) -> dict:
    extracted = record.get("extracted", {})
    issues = []
    if extracted.get("fields") and record.get("status") in {"review", "approved"}:
        issues = ocr.validate_review(record["document_type"], record["industry"], extracted)
        identifier = record.get("document_identifier", "")
        if storage.document_identifier_exists(record["user_id"], record["industry"], record["document_type"], identifier, record["id"]):
            issues.append({"severity": "error", "message": "A reviewed document with this identifier already exists in this account."})
    return {
        "id": record["id"],
        "industry": record["industry"],
        "document_type": record["document_type"],
        "filename": record["filename"],
        "status": record["status"],
        "created_at": record["created_at"],
        "updated_at": record["updated_at"],
        "imported_dataset_id": record.get("imported_dataset_id"),
        "document_identifier": record.get("document_identifier", ""),
        "extracted": extracted,
        "issues": issues,
    }


def _review_document_fields(record: dict, submitted: Any) -> tuple[dict, str, list[dict[str, str]]]:
    extracted = record.get("extracted", {})
    fields = extracted.get("fields", [])
    if not isinstance(submitted, list):
        raise HTTPException(status_code=422, detail="Review fields must be a list of field values.")
    schema = ocr.document_types(record["industry"]).get(record["document_type"])
    if not schema:
        raise HTTPException(status_code=422, detail="This saved document type is no longer supported.")
    allowed = {field[0] for field in schema["fields"]}
    if record["document_type"] in {"retail_receipt", "retail_supplier_invoice", "manufacturing_supplier_invoice"}:
        allowed.add("line_items")
    submitted_values = {}
    for item in submitted:
        if not isinstance(item, dict) or not isinstance(item.get("key"), str):
            raise HTTPException(status_code=422, detail="Each reviewed value must include its field name.")
        key = item["key"]
        if key not in allowed:
            raise HTTPException(status_code=422, detail="The review includes a field not defined for this document type.")
        value = item.get("value", "")
        if not isinstance(value, (str, int, float, bool, list, dict)):
            raise HTTPException(status_code=422, detail="A reviewed field has an unsupported value.")
        if isinstance(value, str) and len(value) > 5000:
            raise HTTPException(status_code=422, detail="A reviewed field is too long.")
        submitted_values[key] = value
    updated = {**extracted, "fields": []}
    for original in fields:
        field = dict(original)
        if field["key"] in submitted_values:
            value = submitted_values[field["key"]]
            if value != field.get("value", ""):
                field["status"] = "manually_reviewed"
            field["value"] = value
        updated["fields"].append(field)
    for key, value in submitted_values.items():
        if not any(field.get("key") == key for field in updated["fields"]):
            updated["fields"].append({"key": key, "value": value, "confidence": 0.0, "status": "manually_reviewed", "source": None})
    issues = ocr.validate_review(record["document_type"], record["industry"], updated)
    identifier = next((str(field.get("value", "")).strip() for field in updated["fields"]
                       if field["key"] in {"invoice_number", "receipt_number", "document_id"}), "")
    if storage.document_identifier_exists(record["user_id"], record["industry"], record["document_type"], identifier, record["id"]):
        issues.append({"severity": "error", "message": "A reviewed document with this identifier already exists in this account."})
    return updated, identifier, issues


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "datanex-api"}


def _set_session_cookie(response: Response, token: str) -> None:
    production = os.environ.get("DATANEX_ENV", "development").lower() == "production"
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=SESSION_HOURS * 60 * 60,
        httponly=True,
        secure=production,
        samesite="none" if production else "lax",
        path="/",
    )


@app.post("/api/auth/register", status_code=201)
async def register(payload: dict[str, str], response: Response) -> dict:
    name = payload.get("name", "")
    email = payload.get("email", "")
    password = payload.get("password", "")
    organization = payload.get("organization", "")
    industry = payload.get("industry", "")
    if not all(isinstance(value, str) for value in (name, email, password, organization, industry)):
        raise HTTPException(status_code=422, detail="Complete each account field with text.")
    if len(name) > 120 or len(email) > 254 or len(organization) > 200:
        raise HTTPException(status_code=422, detail="One or more account fields are too long.")
    if industry not in SUPPORTED_INDUSTRIES:
        raise HTTPException(status_code=422, detail="Choose Retail, Healthcare, or Manufacturing.")
    created, message = storage.create_user(name, email, password, organization, industry, "Owner")
    if not created:
        status_code = 409 if "already exists" in message else 422
        raise HTTPException(status_code=status_code, detail=message)
    user = storage.authenticate(email, password)
    if user is None:
        raise HTTPException(status_code=500, detail="Account created, but sign-in could not be started. Please sign in.")
    token = storage.create_api_session(user["id"], SESSION_HOURS)
    if token is None:
        raise HTTPException(status_code=500, detail="Account created, but a session could not be started. Please sign in.")
    _set_session_cookie(response, token)
    return {"user": user}


@app.post("/api/auth/login")
async def login(payload: dict[str, str], response: Response) -> dict:
    email = payload.get("email", "")
    password = payload.get("password", "")
    if not isinstance(email, str) or not isinstance(password, str) or not email or not password:
        raise HTTPException(status_code=422, detail="Enter your email address and password.")
    user = storage.authenticate(email, password)
    if user is None:
        raise HTTPException(status_code=401, detail="The email address or password is incorrect.")
    token = storage.create_api_session(user["id"], SESSION_HOURS)
    if token is None:
        raise HTTPException(status_code=401, detail="This account is unavailable. Try signing in again.")
    _set_session_cookie(response, token)
    return {"user": user}


@app.get("/api/auth/me")
def get_current_user(user: dict = Depends(_session_user)) -> dict:
    return {"user": user}


@app.post("/api/auth/logout")
def logout(response: Response, token: str | None = Cookie(default=None, alias=SESSION_COOKIE)) -> dict:
    storage.revoke_api_session(token or "")
    production = os.environ.get("DATANEX_ENV", "development").lower() == "production"
    response.delete_cookie(SESSION_COOKIE, path="/", httponly=True,
                           secure=production, samesite="none" if production else "lax")
    return {"ok": True}


@app.get("/api/datasets")
def list_user_datasets(user: dict = Depends(_session_user)) -> dict:
    return {"datasets": [_dataset_summary(row) for row in storage.list_datasets(user["id"])]}


@app.get("/api/datasets/{dataset_id}/profile")
def dataset_profile(dataset_id: str, user: dict = Depends(_session_user)) -> dict:
    record, frame = _owned_frame(user["id"], dataset_id)
    return _profile_payload(record, frame)


@app.get("/api/datasets/{dataset_id}/data-quality")
def dataset_data_quality(dataset_id: str, user: dict = Depends(_session_user)) -> dict:
    record, frame = _owned_frame(user["id"], dataset_id)
    if frame.columns.duplicated().any():
        raise HTTPException(status_code=422, detail="This file repeats a field name. Rename duplicate column headings and upload it again.")
    quality = engine.quality(frame)
    findings = engine.issues(frame)
    features = []
    for name in frame.columns:
        values = frame[name]
        unique = int(values.nunique(dropna=True))
        cardinality = unique / max(len(frame), 1)
        signals = []
        if unique <= 1:
            signals.append("Constant feature")
        elif unique == 2:
            signals.append("Low variation")
        if cardinality > .9 and len(frame) > 20:
            signals.append("Possible identifier or high cardinality")
        if str(name).strip().lower() in {"id", "uuid", "index", "patient_id", "customer_id", "machine_id"}:
            signals.append("Identifier-like name; verify role")
        features.append({"name": str(name), "type": str(values.dtype), "unique": unique,
                         "cardinality_percent": round(cardinality * 100, 1),
                         "signals": signals or ["No basic signal"]})
    numeric = list(frame.select_dtypes(include="number").columns)
    pairs = []
    correlation_note = None
    if len(numeric) > 40:
        numeric = numeric[:40]
        correlation_note = "Correlation review is limited to the first 40 numeric fields to keep this page responsive."
    if len(numeric) > 1:
        correlation = frame[numeric].corr().abs()
        for index, first in enumerate(numeric):
            for second in numeric[index + 1:]:
                value = correlation.loc[first, second]
                if pd.notna(value) and float(value) >= .85:
                    pairs.append({"field_a": str(first), "field_b": str(second), "absolute_correlation": round(float(value), 3)})
    finding_rows = findings.where(pd.notna(findings), None).to_dict(orient="records")
    return {"dataset": _dataset_summary(record), "quality": quality,
            "findings": _json_safe(finding_rows), "features": features,
            "high_correlation_pairs": pairs, "correlation_note": correlation_note}


@app.get("/api/chat/conversations")
def list_chat_conversations(user: dict = Depends(_session_user)) -> dict:
    with storage.connect() as db:
        rows = db.execute(
            "SELECT c.id,c.dataset_id,c.industry,c.title,c.created_at,c.updated_at,d.name AS dataset_name "
            "FROM chat_conversations c LEFT JOIN datasets d ON d.id=c.dataset_id "
            "WHERE c.user_id=? ORDER BY c.updated_at DESC LIMIT 50", (user["id"],)
        ).fetchall()
    return {"conversations": [dict(row) for row in rows]}


@app.get("/api/chat/context")
def chat_context(dataset_id: str | None = None, user: dict = Depends(_session_user)) -> dict:
    if not dataset_id:
        return {"industry": user["industry"], "dataset": None,
                **chat.dataset_context(None, user["industry"])}
    record, frame = _owned_frame(user["id"], dataset_id)
    if record["industry"] != user["industry"]:
        raise HTTPException(status_code=403, detail="This dataset does not match your workspace industry.")
    return {"industry": user["industry"], "dataset": _dataset_summary(record),
            **chat.dataset_context(frame, user["industry"])}


@app.get("/api/chat/conversations/{conversation_id}")
def get_chat_conversation(conversation_id: str, user: dict = Depends(_session_user)) -> dict:
    with storage.connect() as db:
        conversation = db.execute(
            "SELECT c.id,c.dataset_id,c.industry,c.title,c.created_at,c.updated_at,d.name AS dataset_name "
            "FROM chat_conversations c LEFT JOIN datasets d ON d.id=c.dataset_id WHERE c.id=? AND c.user_id=?",
            (conversation_id, user["id"]),
        ).fetchone()
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found in your workspace.")
        messages = db.execute(
            "SELECT m.id,m.role,m.content,m.intent,m.source,m.created_at,f.rating FROM chat_messages m "
            "LEFT JOIN chat_feedback f ON f.message_id=m.id WHERE m.conversation_id=? ORDER BY m.id",
            (conversation_id,),
        ).fetchall()
    return {"conversation": dict(conversation), "messages": [dict(row) for row in messages]}


@app.delete("/api/chat/conversations/{conversation_id}")
def delete_chat_conversation(conversation_id: str, user: dict = Depends(_session_user)) -> dict:
    with storage.connect() as db:
        result = db.execute("DELETE FROM chat_conversations WHERE id=? AND user_id=?", (conversation_id, user["id"]))
        if result.rowcount != 1:
            raise HTTPException(status_code=404, detail="Conversation not found in your workspace.")
    return {"ok": True}


@app.post("/api/chat/messages/{message_id}/feedback")
def chat_message_feedback(message_id: int, payload: dict[str, Any], user: dict = Depends(_session_user)) -> dict:
    rating = payload.get("rating")
    if not isinstance(rating, str) or rating not in {"helpful", "not helpful"}:
        raise HTTPException(status_code=422, detail="Choose helpful or not helpful.")
    with storage.connect() as db:
        owned = db.execute("SELECT 1 FROM chat_messages m JOIN chat_conversations c ON c.id=m.conversation_id WHERE m.id=? AND m.role='assistant' AND c.user_id=?",
                            (message_id, user["id"])).fetchone()
        if not owned:
            raise HTTPException(status_code=404, detail="Assistant answer not found in your workspace.")
        db.execute("INSERT INTO chat_feedback(message_id,user_id,rating,created_at) VALUES(?,?,?,?) ON CONFLICT(message_id) DO UPDATE SET rating=excluded.rating,created_at=excluded.created_at",
                   (message_id, user["id"], rating, storage._now()))
    return {"ok": True}


@app.post("/api/chat/answer")
def chat_answer(payload: dict[str, Any], user: dict = Depends(_session_user)) -> dict:
    question = payload.get("question")
    if not isinstance(question, str) or not question.strip() or len(question) > 2000:
        raise HTTPException(status_code=422, detail="Enter a question of 1 to 2,000 characters.")
    dataset_id = payload.get("dataset_id") or None
    conversation_id = payload.get("conversation_id") or None
    record = frame = None
    if dataset_id:
        record, frame = _owned_frame(user["id"], str(dataset_id))
        if record["industry"] != user["industry"]:
            raise HTTPException(status_code=403, detail="This dataset does not match your workspace industry.")
    now = storage._now()
    if conversation_id:
        with storage.connect() as db:
            conversation = db.execute("SELECT * FROM chat_conversations WHERE id=? AND user_id=?", (conversation_id, user["id"])).fetchone()
            if conversation is None:
                raise HTTPException(status_code=404, detail="Conversation not found in your workspace. Start a new conversation.")
            if conversation["dataset_id"] != dataset_id or conversation["industry"] != user["industry"]:
                raise HTTPException(status_code=409, detail="Your workspace context changed. Start a new conversation to use the current industry and dataset.")
            prior = db.execute("SELECT role,content FROM chat_messages WHERE conversation_id=? ORDER BY id DESC LIMIT 8", (conversation_id,)).fetchall()
        history = [dict(item) for item in reversed(prior)]
    else:
        conversation_id = uuid.uuid4().hex
        history = []
        title = " ".join(question.split())[:72]
        with storage.connect() as db:
            db.execute("INSERT INTO chat_conversations(id,user_id,dataset_id,industry,title,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                       (conversation_id, user["id"], dataset_id, user["industry"], title, now, now))
    try:
        result = chat.answer(frame, user["industry"], question.strip(), history)
    except Exception as exc:
        logger.exception("chat_analysis_failed user_id=%s conversation_id=%s", user["id"], conversation_id)
        if not payload.get("conversation_id"):
            with storage.connect() as db:
                db.execute("DELETE FROM chat_conversations WHERE id=? AND user_id=?", (conversation_id, user["id"]))
        raise HTTPException(status_code=422, detail="I could not analyze this question against the active file. Check the data fields or try a more specific question.") from exc
    with storage.connect() as db:
        db.execute("INSERT INTO chat_messages(conversation_id,role,content,intent,source,created_at) VALUES(?,?,?,?,?,?)",
                   (conversation_id, "user", question.strip(), "", "", now))
        assistant_message = db.execute("INSERT INTO chat_messages(conversation_id,role,content,intent,source,created_at) VALUES(?,?,?,?,?,?)",
                                        (conversation_id, "assistant", result["answer"], result["intent"], result["source"], now))
        db.execute("UPDATE chat_conversations SET updated_at=? WHERE id=? AND user_id=?", (now, conversation_id, user["id"]))
    return {"conversation_id": conversation_id, "message_id": assistant_message.lastrowid, "dataset": _dataset_summary(record) if record else None,
            "industry": user["industry"], **result, "created_at": now, "provider": "deterministic"}


@app.post("/api/datasets/upload")
async def upload_dataset(
    request: Request,
    user: dict = Depends(_session_user),
    filename: str = Header(alias="X-Filename", min_length=1, max_length=255),
) -> dict:
    safe_name = Path(unquote(filename).replace("\\", "/")).name.strip()
    suffix = Path(safe_name).suffix.lower()
    if not safe_name or safe_name in {".", ".."} or suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Choose a CSV or Excel file (.csv, .xlsx, or .xls).")

    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > engine.MAX_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"This file is larger than the configured {engine.MAX_FILE_BYTES // (1024 * 1024)} MB upload limit.",
            )
        content.extend(chunk)
    if not content:
        raise HTTPException(status_code=400, detail="The selected file is empty.")
    try:
        frame = await run_in_threadpool(engine.read_dataset, safe_name, bytes(content))
        if frame.shape[1] == 0:
            raise ValueError("The file has no columns. Add a header row and try again.")
        profile_data = await run_in_threadpool(_frame_profile, frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise

    dataset_id = uuid.uuid4().hex
    target = storage.UPLOAD_DIR / f"{dataset_id}{suffix}"
    temporary_path = None
    try:
        storage.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=f".{dataset_id}.", suffix=".upload", dir=storage.UPLOAD_DIR, delete=False) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, target)
        storage.save_dataset(user["id"], dataset_id, safe_name, user["industry"], target)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        raise
    finally:
        content.clear()

    record = storage.get_dataset(user["id"], dataset_id)
    if record is None:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="The upload was saved but could not be opened. Please retry.")
    return {"dataset": _dataset_summary(record), **profile_data}


@app.get("/api/ocr/schemas")
def ocr_schemas(industry: str, user: dict = Depends(_session_user)) -> dict:
    if industry not in SUPPORTED_INDUSTRIES:
        raise HTTPException(status_code=422, detail="Choose Retail, Healthcare, or Manufacturing.")
    schemas = ocr.document_types(industry)
    return {"industry": industry, "schemas": {
        key: {"label": value["label"], "description": value["description"],
              "fields": [{"key": item[0], "label": item[1], "kind": item[2], "required": item[3]}
                         for item in value["fields"]]}
        for key, value in schemas.items()
    }}


@app.get("/api/documents")
def list_user_documents(user: dict = Depends(_session_user)) -> dict:
    return {"documents": [_document_payload(item) for item in storage.list_documents(user["id"])]}


@app.post("/api/documents/extract")
async def extract_document(
    request: Request,
    industry: str,
    document_type: str,
    user: dict = Depends(_session_user),
    filename: str = Header(alias="X-Filename", min_length=1, max_length=255),
) -> dict:
    if industry not in SUPPORTED_INDUSTRIES:
        raise HTTPException(status_code=422, detail="Choose Retail, Healthcare, or Manufacturing.")
    if industry != user["industry"]:
        raise HTTPException(status_code=403, detail="Documents must use the industry assigned to this account.")
    if document_type not in ocr.document_types(industry):
        raise HTTPException(status_code=422, detail="Choose a document type for the selected industry.")
    safe_name = Path(unquote(filename).replace("\\", "/")).name.strip()
    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(status_code=415, detail="Choose a supported image or PDF document.")

    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > DOCUMENT_LIMIT:
            raise HTTPException(status_code=413, detail="Documents must be 20 MB or smaller.")
        content.extend(chunk)
    data = bytes(content)
    content.clear()
    try:
        ocr.validate_upload(safe_name, data)
    except ocr.OCRInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    digest = hashlib.sha256(data).hexdigest()
    if storage.has_document_hash(user["id"], digest):
        raise HTTPException(status_code=409, detail="This document is already saved. Open it from Document History to review or retry it.")

    document_id = uuid.uuid4().hex
    stored_path = None
    try:
        stored_path, actual_digest = await run_in_threadpool(storage.store_document_bytes, user["id"], document_id, safe_name, data)
        await run_in_threadpool(storage.save_document_record, document_id, user["id"], industry, document_type,
                                safe_name, stored_path, actual_digest, "processing")
        try:
            result = await run_in_threadpool(ocr.recognize_document, safe_name, data)
            extracted = await run_in_threadpool(ocr.extract_fields, result["lines"], industry, document_type)
            extracted.update({"raw_text": result["text"], "lines": result["lines"], "pages": result["pages"],
                              "elapsed_seconds": result["elapsed_seconds"], "engine": result["engine"]})
            await run_in_threadpool(storage.update_document_review, user["id"], document_id, "review", extracted)
        except (ocr.OCRInputError, ocr.OCRUnavailableError) as exc:
            await run_in_threadpool(storage.update_document_review, user["id"], document_id, "failed", {"error": str(exc)})
            raise HTTPException(status_code=503 if isinstance(exc, ocr.OCRUnavailableError) else 422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("document_ocr_failed user_id=%s document_id=%s", user["id"], document_id)
        if storage.get_document(user["id"], document_id):
            storage.update_document_review(user["id"], document_id, "failed", {"error": "Document processing failed unexpectedly. Retry from Document History."})
        elif stored_path:
            stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="DataNex could not process the document. The source file is preserved; retry it from Document History.") from exc

    record = storage.get_document(user["id"], document_id)
    if not record:
        raise HTTPException(status_code=500, detail="The document was processed but could not be reopened. Refresh Document History.")
    return {"document": _document_payload(record)}


@app.get("/api/documents/{document_id}")
def get_user_document(document_id: str, user: dict = Depends(_session_user)) -> dict:
    record = storage.get_document(user["id"], document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found in your workspace.")
    return {"document": _document_payload(record)}


@app.get("/api/documents/{document_id}/source")
def get_document_source(document_id: str, user: dict = Depends(_session_user)) -> Response:
    record = storage.get_document(user["id"], document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found in your workspace.")
    try:
        content = storage.read_document_bytes(user["id"], document_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="The saved source file is unavailable.") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="The saved source file is unavailable.") from exc
    suffix = Path(record["filename"]).suffix.lower()
    media = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
             ".tif": "image/tiff", ".tiff": "image/tiff", ".bmp": "image/bmp"}.get(suffix, "application/octet-stream")
    return Response(content=content, media_type=media, headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})


@app.post("/api/documents/{document_id}/retry")
async def retry_document(document_id: str, user: dict = Depends(_session_user)) -> dict:
    record = storage.get_document(user["id"], document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found in your workspace.")
    if record["status"] != "failed":
        raise HTTPException(status_code=409, detail="Only a failed document can be processed again.")
    try:
        content = await run_in_threadpool(storage.read_document_bytes, user["id"], document_id)
        result = await run_in_threadpool(ocr.recognize_document, record["filename"], content)
        extracted = await run_in_threadpool(ocr.extract_fields, result["lines"], record["industry"], record["document_type"])
        extracted.update({"raw_text": result["text"], "lines": result["lines"], "pages": result["pages"],
                          "elapsed_seconds": result["elapsed_seconds"], "engine": result["engine"]})
        storage.update_document_review(user["id"], document_id, "review", extracted)
    except (ocr.OCRInputError, ocr.OCRUnavailableError) as exc:
        storage.update_document_review(user["id"], document_id, "failed", {"error": str(exc)})
        raise HTTPException(status_code=503 if isinstance(exc, ocr.OCRUnavailableError) else 422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("document_ocr_retry_failed user_id=%s document_id=%s", user["id"], document_id)
        raise HTTPException(status_code=500, detail="Retry failed. Your saved source document is unchanged.") from exc
    refreshed = storage.get_document(user["id"], document_id)
    return {"document": _document_payload(refreshed)}


@app.post("/api/documents/{document_id}/review")
def review_document(document_id: str, payload: dict[str, Any], user: dict = Depends(_session_user)) -> dict:
    record = storage.get_document(user["id"], document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found in your workspace.")
    if record["status"] in {"imported", "rejected"}:
        raise HTTPException(status_code=409, detail="This document is already closed and cannot be changed.")
    updated, identifier, issues = _review_document_fields(record, payload.get("fields"))
    has_errors = any(item["severity"] == "error" for item in issues)
    confirmed = payload.get("confirm", False) is True
    if confirmed and has_errors:
        raise HTTPException(status_code=422, detail="Resolve the validation errors before approving this document.")
    status = "approved" if confirmed else "review"
    storage.update_document_review(user["id"], document_id, status, updated, identifier)
    refreshed = storage.get_document(user["id"], document_id)
    return {"document": _document_payload(refreshed), "issues": issues}


@app.post("/api/documents/{document_id}/reject")
def reject_document(document_id: str, payload: dict[str, Any], user: dict = Depends(_session_user)) -> dict:
    record = storage.get_document(user["id"], document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found in your workspace.")
    if record["status"] in {"imported", "rejected"}:
        raise HTTPException(status_code=409, detail="This document is already closed.")
    updated, identifier, _ = _review_document_fields(record, payload.get("fields", []))
    storage.update_document_review(user["id"], document_id, "rejected", updated, identifier)
    return {"document": _document_payload(storage.get_document(user["id"], document_id))}


@app.post("/api/documents/{document_id}/import")
def import_document(document_id: str, payload: dict[str, Any], user: dict = Depends(_session_user)) -> dict:
    record = storage.get_document(user["id"], document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found in your workspace.")
    if record["status"] != "approved":
        raise HTTPException(status_code=409, detail="Save and approve the reviewed fields before importing.")
    extracted = record.get("extracted", {})
    issues = ocr.validate_review(record["document_type"], record["industry"], extracted)
    if storage.document_identifier_exists(user["id"], record["industry"], record["document_type"], record.get("document_identifier", ""), document_id):
        issues.append({"severity": "error", "message": "A document with this identifier already exists in this account."})
    if any(item["severity"] == "error" for item in issues):
        raise HTTPException(status_code=422, detail="The reviewed document no longer passes validation. Reopen the review and correct it.")

    parent_id = payload.get("parent_dataset_id") or None
    parent = None
    frame = None
    if parent_id:
        if not isinstance(parent_id, str):
            raise HTTPException(status_code=422, detail="Choose a valid dataset.")
        parent, frame = _owned_frame(user["id"], parent_id)
        if parent["industry"] != record["industry"]:
            raise HTTPException(status_code=422, detail="Choose a dataset from the same industry.")
        if len(frame) >= engine.MAX_ROWS:
            raise HTTPException(status_code=413, detail=f"This dataset is at the configured {engine.MAX_ROWS:,}-row limit. Import the document as a separate dataset.")
    row = {str(field["key"]): field.get("value", "") for field in extracted.get("fields", [])}
    row.update({"source_document_id": document_id, "source_document_type": record["document_type"],
                "document_imported_at": record["created_at"]})
    imported = pd.DataFrame([row])
    if frame is not None:
        for column in imported.columns:
            if column not in frame.columns:
                frame[column] = pd.NA
        for column in frame.columns:
            if column not in imported.columns:
                imported[column] = pd.NA
        imported = pd.concat([frame, imported[frame.columns]], ignore_index=True)

    dataset_id = uuid.uuid4().hex
    name = f"{Path(parent['name']).stem if parent else record['document_type']} · reviewed document.csv"
    target = storage.UPLOAD_DIR / f"{user['id']}_{dataset_id}.csv"
    temporary_path = None
    try:
        storage.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", prefix=f".{dataset_id}.", suffix=".tmp", dir=storage.UPLOAD_DIR, delete=False) as handle:
            temporary_path = Path(handle.name)
            imported.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        if temporary_path.stat().st_size > engine.MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="The new dataset version would exceed the configured file-size limit. Import it as a separate dataset.")
        os.replace(temporary_path, target)
        storage.save_reviewed_document_import(user["id"], document_id, dataset_id, name, record["industry"], target,
                                               parent_id, extracted, record.get("document_identifier", ""))
    except ValueError as exc:
        if temporary_path:
            temporary_path.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except HTTPException:
        if temporary_path:
            temporary_path.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if temporary_path:
            temporary_path.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        logger.exception("document_import_failed user_id=%s document_id=%s", user["id"], document_id)
        raise HTTPException(status_code=500, detail="Import failed. Your source dataset and document are unchanged.") from exc
    dataset = storage.get_dataset(user["id"], dataset_id)
    return {"dataset": _dataset_summary(dataset), "rows": len(imported), "source_rows": 1}

