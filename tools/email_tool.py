"""Gmail integration via Google API.

Setup:
1. Go to console.cloud.google.com → create project → enable Gmail API
2. Create OAuth2 credentials (Desktop app) → download as credentials.json
3. Place credentials.json at the path in settings.gmail_credentials_path
4. On first run, Frost opens a browser to authorize → creates token.json automatically
"""
import base64
import email as email_lib
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, List, Optional

from core.logging_setup import get_logger

logger = get_logger(__name__)

_SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
]

try:
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    _GMAIL_AVAILABLE = True
except ImportError:
    _GMAIL_AVAILABLE = False
    logger.warning("Gmail packages not installed — EmailTool will be disabled")


class EmailTool:
    def __init__(
        self,
        credentials_path: str = "credentials.json",
        token_path: str = "token.json",
    ):
        self._service = None
        if not _GMAIL_AVAILABLE:
            return
        self._creds_path = Path(credentials_path)
        self._token_path = Path(token_path)
        self._service = self._build_service()

    def _build_service(self):
        if not _GMAIL_AVAILABLE:
            return None
        creds = None
        if self._token_path.exists():
            try:
                creds = Credentials.from_authorized_user_file(str(self._token_path), _SCOPES)
            except Exception as exc:
                logger.warning("Could not load token: %s", exc)

        if creds and creds.valid:
            pass
        elif creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                self._save_token(creds)
            except Exception as exc:
                logger.error("Token refresh failed: %s", exc)
                return None
        elif self._creds_path.exists():
            try:
                flow = InstalledAppFlow.from_client_secrets_file(str(self._creds_path), _SCOPES)
                creds = flow.run_local_server(port=0)
                self._save_token(creds)
            except Exception as exc:
                logger.error("OAuth flow failed: %s", exc)
                return None
        else:
            logger.warning("No Gmail credentials at %s — email disabled", self._creds_path)
            return None

        try:
            return build("gmail", "v1", credentials=creds)
        except Exception as exc:
            logger.error("Gmail service build failed: %s", exc)
            return None

    def _save_token(self, creds) -> None:
        with open(self._token_path, "w") as f:
            f.write(creds.to_json())

    def list_inbox(self, max_results: int = 10, query: str = "is:unread") -> List[Dict]:
        if not self._service:
            logger.warning("EmailTool: service not available")
            return []
        try:
            result = self._service.users().messages().list(
                userId="me", q=query, maxResults=max_results
            ).execute()
            messages = result.get("messages", [])
            details = []
            for msg in messages:
                raw = self._service.users().messages().get(
                    userId="me", id=msg["id"], format="metadata",
                    metadataHeaders=["Subject", "From", "Date"]
                ).execute()
                headers = {h["name"]: h["value"] for h in raw.get("payload", {}).get("headers", [])}
                details.append({
                    "id": raw["id"],
                    "subject": headers.get("Subject", "(no subject)"),
                    "from": headers.get("From", ""),
                    "date": headers.get("Date", ""),
                    "snippet": raw.get("snippet", ""),
                })
            return details
        except Exception as exc:
            logger.error("list_inbox failed: %s", exc)
            return []

    def send_email(self, to: str, subject: str, body: str) -> bool:
        if not self._service:
            logger.warning("EmailTool: service not available")
            return False
        try:
            msg = MIMEText(body)
            msg["to"] = to
            msg["subject"] = subject
            raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
            self._service.users().messages().send(
                userId="me", body={"raw": raw}
            ).execute()
            logger.info("Email sent to %s: %s", to, subject)
            return True
        except Exception as exc:
            logger.error("send_email failed: %s", exc)
            return False
