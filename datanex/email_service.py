"""Environment-configured password reset email delivery (Resend or SMTP)."""
from __future__ import annotations

import os
import smtplib
import ssl
import urllib.request
import urllib.error
from email.message import EmailMessage


class EmailConfigurationError(RuntimeError):
    pass


def development_reset_link_enabled(server_address:str|None=None) -> bool:
    """Allow a visible one-time reset link locally when no mail provider exists.

    This fallback is enabled by default only outside production. Operators can
    explicitly disable it with DATANEX_SHOW_DEV_RESET_LINK=false.
    """
    environment=os.getenv("DATANEX_ENV","development").strip().lower()
    if environment in {"production","prod"}:
        return False
    is_loopback=(server_address or "").strip().lower() in {"127.0.0.1","localhost","::1"}
    if not is_loopback:
        return False
    configured=os.getenv("DATANEX_SHOW_DEV_RESET_LINK")
    if configured is not None:
        return configured.strip().lower() in {"1","true","yes","on"}
    return True


def provider() -> str | None:
    if os.getenv("RESEND_API_KEY") and os.getenv("EMAIL_FROM"):
        return "resend"
    if os.getenv("SMTP_HOST") and os.getenv("SMTP_FROM_EMAIL"):
        return "smtp"
    return None


def validate_production() -> None:
    if os.getenv("DATANEX_ENV", "development").lower() == "production":
        base=os.getenv("APP_BASE_URL", "")
        if not base.startswith("https://"):
            raise EmailConfigurationError("Production requires APP_BASE_URL to use HTTPS.")
        if provider() is None:
            raise EmailConfigurationError("Production requires Resend or SMTP email configuration.")


def send_reset_email(to_email:str, reset_url:str) -> None:
    mode=provider()
    if not mode: raise EmailConfigurationError("Configure Resend or SMTP to send reset emails.")
    subject="Reset your DataNex password"
    text=f"Use this single-use link within 30 minutes to reset your DataNex password:\n\n{reset_url}\n\nIf you did not request this, you can ignore this email."
    if mode=="resend":
        import json
        payload=json.dumps({"from":os.environ["EMAIL_FROM"],"to":[to_email],"subject":subject,"text":text}).encode()
        request=urllib.request.Request("https://api.resend.com/emails",data=payload,headers={"Authorization":f"Bearer {os.environ['RESEND_API_KEY']}","Content-Type":"application/json"},method="POST")
        try:
            with urllib.request.urlopen(request,timeout=15) as response:
                if response.status not in (200,201,202): raise RuntimeError(f"Resend returned HTTP {response.status}")
        except (urllib.error.URLError,TimeoutError) as exc:
            raise RuntimeError("Email provider did not accept the reset message.") from exc
        return
    message=EmailMessage(); message["Subject"]=subject; message["From"]=os.environ["SMTP_FROM_EMAIL"]; message["To"]=to_email; message.set_content(text)
    host=os.environ["SMTP_HOST"]; port=int(os.getenv("SMTP_PORT","587")); use_tls=os.getenv("SMTP_USE_TLS","true").lower() in {"1","true","yes"}
    try:
        with smtplib.SMTP(host,port,timeout=15) as smtp:
            if use_tls: smtp.starttls(context=ssl.create_default_context())
            username=os.getenv("SMTP_USERNAME"); password=os.getenv("SMTP_PASSWORD")
            if username and password: smtp.login(username,password)
            smtp.send_message(message)
    except (OSError,smtplib.SMTPException) as exc:
        raise RuntimeError("Email provider did not accept the reset message.") from exc
