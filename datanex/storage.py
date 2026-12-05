from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import hashlib
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone, timedelta
from . import document_security


DATA_DIR = Path(os.environ.get("DATANEX_DATA_DIR", Path(__file__).resolve().parents[1] / "data")).expanduser()
UPLOAD_DIR = DATA_DIR / "uploads"
DOCUMENT_DIR = DATA_DIR / "documents"
DB_PATH = DATA_DIR / "datanex.sqlite3"


@contextmanager
def connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            organization TEXT NOT NULL,
            industry TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS datasets (
            id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            industry TEXT NOT NULL,
            original_path TEXT NOT NULL,
            created_at TEXT NOT NULL,
            parent_id TEXT REFERENCES datasets(id),
            description TEXT DEFAULT '',
            collection_id TEXT
        );
        CREATE TABLE IF NOT EXISTS dataset_collections (
            id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            industry TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
            operation TEXT NOT NULL,
            details TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS password_reset_tokens (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            consumed_at TEXT
        );
        CREATE TABLE IF NOT EXISTS password_reset_requests (
            email_hash TEXT NOT NULL,
            requested_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS api_sessions (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS model_experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
            task TEXT NOT NULL,
            target TEXT NOT NULL,
            algorithm TEXT NOT NULL,
            config_json TEXT NOT NULL,
            metrics_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS column_mappings (
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
            industry TEXT NOT NULL,
            mappings_json TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY(user_id,dataset_id,industry)
        );
        CREATE TABLE IF NOT EXISTS chat_conversations (
            id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            dataset_id TEXT REFERENCES datasets(id) ON DELETE SET NULL,
            industry TEXT NOT NULL,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK(role IN ('user','assistant')),
            content TEXT NOT NULL,
            intent TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chat_user_updated ON chat_conversations(user_id,updated_at);
        CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation ON chat_messages(conversation_id,id);
        CREATE TABLE IF NOT EXISTS chat_feedback (
            message_id INTEGER PRIMARY KEY REFERENCES chat_messages(id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            rating TEXT NOT NULL CHECK(rating IN ('helpful','not helpful')),
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            industry TEXT NOT NULL,
            document_type TEXT NOT NULL,
            filename TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            document_identifier TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            extracted_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            imported_dataset_id TEXT REFERENCES datasets(id) ON DELETE SET NULL,
            UNIQUE(user_id,sha256)
        );
        CREATE INDEX IF NOT EXISTS idx_documents_user_created ON documents(user_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_documents_identifier ON documents(user_id,industry,document_identifier);
        CREATE INDEX IF NOT EXISTS idx_experiments_user_dataset ON model_experiments(user_id,dataset_id,created_at);
        CREATE INDEX IF NOT EXISTS idx_reset_requests_recent ON password_reset_requests(email_hash,requested_at);
        """)
        dataset_columns={row["name"] for row in db.execute("PRAGMA table_info(datasets)").fetchall()}
        if "collection_id" not in dataset_columns:
            db.execute("ALTER TABLE datasets ADD COLUMN collection_id TEXT")
        db.execute("CREATE INDEX IF NOT EXISTS idx_datasets_collection ON datasets(user_id,collection_id,created_at)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_api_sessions_user_expiry ON api_sessions(user_id,expires_at)")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash_password(password: str, salt: bytes | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_bytes(16)
    value = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310_000)
    return value.hex(), salt.hex()


def create_user(name: str, email: str, password: str, organization: str, industry: str, role: str) -> tuple[bool, str]:
    email = email.strip().lower()
    if len(password) < 10:
        return False, "Use a password with at least 10 characters."
    if not name.strip() or "@" not in email or not organization.strip():
        return False, "Enter your name, a valid email address, and an organization."
    hashed, salt = _hash_password(password)
    try:
        with connect() as db:
            db.execute("INSERT INTO users(name,email,password_hash,salt,organization,industry,role,created_at) VALUES(?,?,?,?,?,?,?,?)",
                       (name.strip(), email, hashed, salt, organization.strip(), industry, role, _now()))
        return True, "Account created. Sign in to continue."
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."


def authenticate(email: str, password: str) -> dict | None:
    with connect() as db:
        row = db.execute("SELECT * FROM users WHERE email=? COLLATE NOCASE", (email.strip(),)).fetchone()
    if not row:
        return None
    actual, _ = _hash_password(password, bytes.fromhex(row["salt"]))
    if not hmac.compare_digest(actual, row["password_hash"]):
        return None
    return {key: row[key] for key in ("id", "name", "email", "organization", "industry", "role", "created_at")}


def create_api_session(user_id: int, lifetime_hours: int = 12) -> str | None:
    """Create an opaque API session; only its SHA-256 digest is persisted."""
    if lifetime_hours < 1 or lifetime_hours > 24 * 30:
        raise ValueError("API session lifetime must be between 1 hour and 30 days.")
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    with connect() as db:
        db.execute("DELETE FROM api_sessions WHERE expires_at<=?", (now.isoformat(timespec="seconds"),))
        exists = db.execute("SELECT 1 FROM users WHERE id=?", (user_id,)).fetchone()
        if not exists:
            return None
        db.execute(
            "INSERT INTO api_sessions(token_hash,user_id,created_at,expires_at) VALUES(?,?,?,?)",
            (hashlib.sha256(token.encode()).hexdigest(), user_id,
             now.isoformat(timespec="seconds"),
             (now + timedelta(hours=lifetime_hours)).isoformat(timespec="seconds")),
        )
    return token


def resolve_api_session(token: str) -> dict | None:
    """Return a safe user record for a live session token, deleting expired tokens."""
    if not token or len(token) > 256:
        return None
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with connect() as db:
        row = db.execute(
            "SELECT u.id,u.name,u.email,u.organization,u.industry,u.role,u.created_at,s.expires_at "
            "FROM api_sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=?",
            (token_hash,),
        ).fetchone()
        if not row:
            return None
        if row["expires_at"] <= now:
            db.execute("DELETE FROM api_sessions WHERE token_hash=?", (token_hash,))
            return None
        return {key: row[key] for key in ("id", "name", "email", "organization", "industry", "role", "created_at")}


def revoke_api_session(token: str) -> None:
    if not token or len(token) > 256:
        return
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with connect() as db:
        db.execute("DELETE FROM api_sessions WHERE token_hash=?", (token_hash,))


def request_password_reset(email: str, limit: int = 3) -> tuple[str, str | None]:
    """Rate-limit and create a one-time token. Return status and token only to caller."""
    normalized=email.strip().lower()
    email_hash=hashlib.sha256(normalized.encode()).hexdigest()
    now=datetime.now(timezone.utc)
    cutoff=(now.replace(microsecond=0)-timedelta(hours=1)).isoformat()
    with connect() as db:
        db.execute("DELETE FROM password_reset_requests WHERE requested_at<?",(cutoff,))
        recent=db.execute("SELECT COUNT(*) FROM password_reset_requests WHERE email_hash=? AND requested_at>=?",(email_hash,cutoff)).fetchone()[0]
        if recent>=limit:
            return "rate_limited",None
        db.execute("INSERT INTO password_reset_requests(email_hash,requested_at) VALUES(?,?)",(email_hash,now.isoformat(timespec="seconds")))
        user=db.execute("SELECT id FROM users WHERE email=? COLLATE NOCASE",(normalized,)).fetchone()
        if not user:
            return "accepted",None
        token=secrets.token_urlsafe(32)
        token_hash=hashlib.sha256(token.encode()).hexdigest()
        expires=(now+timedelta(minutes=30)).isoformat(timespec="seconds")
        db.execute("INSERT INTO password_reset_tokens(token_hash,user_id,expires_at,created_at) VALUES(?,?,?,?)",(token_hash,user["id"],expires,now.isoformat(timespec="seconds")))
    return "created",token


def consume_password_reset(token: str, new_password: str) -> tuple[bool,str]:
    if len(new_password)<10:
        return False,"Use a password with at least 10 characters."
    token_hash=hashlib.sha256(token.encode()).hexdigest()
    now=datetime.now(timezone.utc).isoformat(timespec="seconds")
    with connect() as db:
        row=db.execute("SELECT user_id,expires_at,consumed_at FROM password_reset_tokens WHERE token_hash=?",(token_hash,)).fetchone()
        if not row or row["consumed_at"] or row["expires_at"]<=now:
            return False,"This reset link is invalid or expired. Request a new password reset link."
        hashed,salt=_hash_password(new_password)
        changed=db.execute("UPDATE password_reset_tokens SET consumed_at=? WHERE token_hash=? AND consumed_at IS NULL AND expires_at>?",(now,token_hash,now))
        if changed.rowcount!=1:
            return False,"This reset link is invalid or expired. Request a new password reset link."
        db.execute("UPDATE users SET password_hash=?,salt=? WHERE id=?",(hashed,salt,row["user_id"]))
        db.execute("DELETE FROM password_reset_tokens WHERE user_id=? AND token_hash<>?",(row["user_id"],token_hash))
        db.execute("DELETE FROM api_sessions WHERE user_id=?",(row["user_id"],))
    return True,"Password updated. Sign in with your new password."


def update_profile(user_id:int,name:str,organization:str,industry:str,role:str)->tuple[bool,str]:
    if not name.strip() or not organization.strip(): return False,"Name and organization are required."
    with connect() as db:
        db.execute("UPDATE users SET name=?,organization=?,industry=?,role=? WHERE id=?",(name.strip(),organization.strip(),industry,role,user_id))
    return True,"Profile updated."


def change_password(user_id:int,current_password:str,new_password:str)->tuple[bool,str]:
    if len(new_password)<10:return False,"Use a password with at least 10 characters."
    with connect() as db:
        row=db.execute("SELECT password_hash,salt FROM users WHERE id=?",(user_id,)).fetchone()
        if not row:return False,"Account not found."
        actual,_=_hash_password(current_password,bytes.fromhex(row["salt"]))
        if not hmac.compare_digest(actual,row["password_hash"]):return False,"Current password is incorrect."
        hashed,salt=_hash_password(new_password)
        db.execute("UPDATE users SET password_hash=?,salt=? WHERE id=?",(hashed,salt,user_id))
        db.execute("DELETE FROM password_reset_tokens WHERE user_id=?",(user_id,))
        db.execute("DELETE FROM api_sessions WHERE user_id=?",(user_id,))
    return True,"Password changed. Sign in again using your new password."


def save_dataset(user_id: int, dataset_id: str, name: str, industry: str, path: Path, parent_id: str | None = None, description: str = "") -> None:
    with connect() as db:
        db.execute("INSERT INTO datasets(id,user_id,name,industry,original_path,created_at,parent_id,description) VALUES(?,?,?,?,?,?,?,?)",
                   (dataset_id, user_id, name, industry, str(path), _now(), parent_id, description))


def save_dataset_with_audit(user_id: int, dataset_id: str, name: str, industry: str, path: Path,
                            parent_id: str | None, description: str, operation: str, details: str) -> None:
    """Atomically register a derived dataset and its audit event."""
    with connect() as db:
        db.execute("INSERT INTO datasets(id,user_id,name,industry,original_path,created_at,parent_id,description) VALUES(?,?,?,?,?,?,?,?)",
                   (dataset_id, user_id, name, industry, str(path), _now(), parent_id, description))
        db.execute("INSERT INTO audit_log(user_id,dataset_id,operation,details,created_at) VALUES(?,?,?,?,?)",
                   (user_id, dataset_id, operation, details, _now()))


def save_dataset_collection(user_id:int,collection_id:str,name:str,industry:str,items:list[dict])->None:
    """Atomically register a collection's immutable source files and combined analysis file."""
    if len(items)<3:raise ValueError("A related-file collection requires at least two source files and one combined dataset.")
    with connect() as db:
        db.execute("INSERT INTO dataset_collections(id,user_id,name,industry,created_at) VALUES(?,?,?,?,?)",(collection_id,user_id,name.strip(),industry,_now()))
        for item in items:
            db.execute("INSERT INTO datasets(id,user_id,name,industry,original_path,created_at,parent_id,description,collection_id) VALUES(?,?,?,?,?,?,?,?,?)",
                       (item["id"],user_id,item["name"],industry,str(item["path"]),_now(),item.get("parent_id"),item.get("description",""),collection_id))


def list_datasets(user_id: int) -> list[dict]:
    with connect() as db:
        rows = db.execute("SELECT d.*,c.name AS collection_name FROM datasets d LEFT JOIN dataset_collections c ON c.id=d.collection_id WHERE d.user_id=? ORDER BY d.created_at DESC", (user_id,)).fetchall()
    return [dict(r) for r in rows]


def get_dataset(user_id: int, dataset_id: str) -> dict | None:
    with connect() as db:
        row = db.execute("SELECT * FROM datasets WHERE user_id=? AND id=?", (user_id, dataset_id)).fetchone()
    return dict(row) if row else None


def audit(user_id: int, dataset_id: str, operation: str, details: str) -> None:
    with connect() as db:
        db.execute("INSERT INTO audit_log(user_id,dataset_id,operation,details,created_at) VALUES(?,?,?,?,?)",
                   (user_id, dataset_id, operation, details, _now()))


def history(user_id: int, dataset_id: str | None = None) -> list[dict]:
    with connect() as db:
        if dataset_id:
            rows = db.execute("SELECT a.*, d.name FROM audit_log a JOIN datasets d ON d.id=a.dataset_id WHERE a.user_id=? AND a.dataset_id=? ORDER BY a.id DESC", (user_id, dataset_id)).fetchall()
        else:
            rows = db.execute("SELECT a.*, d.name FROM audit_log a JOIN datasets d ON d.id=a.dataset_id WHERE a.user_id=? ORDER BY a.id DESC", (user_id,)).fetchall()
    return [dict(r) for r in rows]


def save_experiment(user_id: int, dataset_id: str, task: str, target: str,
                    algorithm: str, config: dict, metrics: dict) -> None:
    """Persist an evaluation summary only; fitted model objects remain in session memory."""
    with connect() as db:
        db.execute(
            "INSERT INTO model_experiments(user_id,dataset_id,task,target,algorithm,config_json,metrics_json,created_at) VALUES(?,?,?,?,?,?,?,?)",
            (user_id, dataset_id, task, target, algorithm,
             json.dumps(config, ensure_ascii=False, default=str),
             json.dumps(metrics, ensure_ascii=False, default=str), _now()),
        )


def list_experiments(user_id: int, dataset_id: str | None = None) -> list[dict]:
    with connect() as db:
        if dataset_id:
            rows = db.execute(
                "SELECT e.*,d.name AS dataset_name FROM model_experiments e JOIN datasets d ON d.id=e.dataset_id WHERE e.user_id=? AND e.dataset_id=? ORDER BY e.id DESC",
                (user_id, dataset_id),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT e.*,d.name AS dataset_name FROM model_experiments e JOIN datasets d ON d.id=e.dataset_id WHERE e.user_id=? ORDER BY e.id DESC",
                (user_id,),
            ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["config"] = json.loads(item.pop("config_json"))
        item["metrics"] = json.loads(item.pop("metrics_json"))
        result.append(item)
    return result


def get_column_mappings(user_id:int,dataset_id:str,industry:str)->dict:
    with connect() as db:
        row=db.execute("SELECT mappings_json FROM column_mappings WHERE user_id=? AND dataset_id=? AND industry=?",(user_id,dataset_id,industry)).fetchone()
    return json.loads(row["mappings_json"]) if row else {}


def save_column_mappings(user_id:int,dataset_id:str,industry:str,mappings:dict)->None:
    with connect() as db:
        db.execute("INSERT INTO column_mappings(user_id,dataset_id,industry,mappings_json,updated_at) VALUES(?,?,?,?,?) ON CONFLICT(user_id,dataset_id,industry) DO UPDATE SET mappings_json=excluded.mappings_json,updated_at=excluded.updated_at",(user_id,dataset_id,industry,json.dumps(mappings,ensure_ascii=False,default=str),_now()))


def save_document_record(document_id:str,user_id:int,industry:str,document_type:str,filename:str,stored_path:Path,sha256:str,status:str="processing",extracted:dict|None=None)->None:
    extension=Path(filename).suffix.lower()
    protected_extracted=document_security.protect_text(json.dumps(extracted or {},ensure_ascii=False,default=str))
    protected_identifier=document_security.protect_text("")
    with connect() as db:
        db.execute("INSERT INTO documents(id,user_id,industry,document_type,filename,stored_path,sha256,document_identifier,status,extracted_json,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",(document_id,user_id,industry,document_type,f"uploaded_document{extension}",str(stored_path),sha256,protected_identifier,status,protected_extracted,_now(),_now()))


def store_document_bytes(user_id:int,document_id:str,filename:str,content:bytes)->tuple[Path,str]:
    import hashlib
    digest=hashlib.sha256(content).hexdigest()
    folder=DOCUMENT_DIR/str(user_id);folder.mkdir(parents=True,exist_ok=True)
    destination=folder/f"{document_id}.protected"
    destination.write_bytes(document_security.protect_bytes(content))
    return destination,digest


def read_document_bytes(user_id:int,document_id:str)->bytes:
    record=get_document(user_id,document_id)
    if not record:raise FileNotFoundError("Document not found for this account.")
    path=Path(record["stored_path"]).resolve();root=(DOCUMENT_DIR/str(user_id)).resolve()
    if root not in path.parents:raise PermissionError("Document path is outside the account's private document folder.")
    return document_security.unprotect_bytes(path.read_bytes())


def has_document_hash(user_id:int,sha256:str)->bool:
    with connect() as db:
        return db.execute("SELECT 1 FROM documents WHERE user_id=? AND sha256=? LIMIT 1",(user_id,sha256)).fetchone() is not None


def list_documents(user_id:int)->list[dict]:
    with connect() as db:
        rows=db.execute("SELECT id,user_id,industry,document_type,filename,sha256,status,created_at,updated_at,imported_dataset_id FROM documents WHERE user_id=? ORDER BY created_at DESC",(user_id,)).fetchall()
    return [dict(row) for row in rows]


def get_document(user_id:int,document_id:str)->dict|None:
    with connect() as db:
        row=db.execute("SELECT * FROM documents WHERE user_id=? AND id=?",(user_id,document_id)).fetchone()
    if not row:return None
    item=dict(row); item["extracted"]=json.loads(document_security.unprotect_text(item.pop("extracted_json"))); item["document_identifier"]=document_security.unprotect_text(item["document_identifier"]); return item


def document_identifier_exists(user_id:int,industry:str,document_type:str,identifier:str,exclude_id:str|None=None)->bool:
    if not identifier.strip():return False
    query="SELECT document_identifier FROM documents WHERE user_id=? AND industry=? AND document_type=? AND status IN ('review','approved','imported')"
    args=[user_id,industry,document_type]
    if exclude_id:
        query+=" AND id<>?";args.append(exclude_id)
    with connect() as db:rows=db.execute(query,args).fetchall()
    return any(document_security.unprotect_text(row["document_identifier"]).strip().casefold()==identifier.strip().casefold() for row in rows)


def update_document_review(user_id:int,document_id:str,status:str,extracted:dict,document_identifier:str="",imported_dataset_id:str|None=None)->bool:
    if status not in {"review","approved","rejected","imported","failed"}:raise ValueError("Invalid document review status.")
    protected_extracted=document_security.protect_text(json.dumps(extracted,ensure_ascii=False,default=str))
    protected_identifier=document_security.protect_text(document_identifier.strip())
    with connect() as db:
        cursor=db.execute("UPDATE documents SET status=?,extracted_json=?,document_identifier=?,imported_dataset_id=COALESCE(?,imported_dataset_id),updated_at=? WHERE user_id=? AND id=?",(status,protected_extracted,protected_identifier,imported_dataset_id,_now(),user_id,document_id))
    return cursor.rowcount==1


def save_reviewed_document_import(user_id:int,document_id:str,dataset_id:str,name:str,industry:str,path:Path,
                                  parent_id:str|None,extracted:dict,document_identifier:str)->None:
    """Atomically link an approved OCR record to its immutable imported dataset version."""
    protected_extracted=document_security.protect_text(json.dumps(extracted,ensure_ascii=False,default=str))
    protected_identifier=document_security.protect_text(document_identifier.strip())
    with connect() as db:
        document=db.execute("SELECT status FROM documents WHERE user_id=? AND id=?",(user_id,document_id)).fetchone()
        if not document or document["status"] not in {"review","approved"}:
            raise ValueError("This document is not ready to import. Reopen its review and try again.")
        db.execute("INSERT INTO datasets(id,user_id,name,industry,original_path,created_at,parent_id,description) VALUES(?,?,?,?,?,?,?,?)",
                   (dataset_id,user_id,name,industry,str(path),_now(),parent_id,f"Reviewed document import {document_id}"))
        db.execute("INSERT INTO audit_log(user_id,dataset_id,operation,details,created_at) VALUES(?,?,?,?,?)",
                   (user_id,dataset_id,"Imported reviewed document",f"document_id={document_id}",_now()))
        changed=db.execute("UPDATE documents SET status='imported',extracted_json=?,document_identifier=?,imported_dataset_id=?,updated_at=? WHERE user_id=? AND id=? AND status IN ('review','approved')",
                           (protected_extracted,protected_identifier,dataset_id,_now(),user_id,document_id))
        if changed.rowcount!=1:
            raise ValueError("This document was changed before the import completed. Review it again.")
