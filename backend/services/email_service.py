"""Centralized, safe SMTP delivery for CrowdGuard.

Google account requirements: enable 2-Step Verification, create an App
Password for the sender account, and use that same account in SMTP_USERNAME.
The normal Gmail password must never be used here.
"""

import logging
import os
import smtplib
import socket
import ssl
from email.message import EmailMessage
from email.utils import formatdate
from pathlib import Path


logger = logging.getLogger("crowdguard.email")
_ENV_LOADED = False


def load_root_env() -> None:
    """Load PROJECT_ROOT/.env once without depending on the working directory.

    python-dotenv is not a project dependency, so this intentionally supports
    the simple KEY=VALUE format used by CrowdGuard's root .env file.
    Existing process environment values win over values from the file.
    """
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    root_env = Path(__file__).resolve().parents[2] / ".env"
    if root_env.is_file():
        for raw_line in root_env.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value
    _ENV_LOADED = True


class EmailDeliveryError(Exception):
    """An email failure with a safe client-facing message and HTTP status."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class EmailService:
    def __init__(self):
        load_root_env()

    def _config(self) -> dict:
        values = {
            "host": os.getenv("SMTP_HOST", "").strip(),
            "port": os.getenv("SMTP_PORT", "").strip(),
            "username": os.getenv("SMTP_USERNAME", "").strip(),
            "password": os.getenv("SMTP_PASSWORD", "").replace(" ", "").strip(),
            "from_email": os.getenv("SMTP_FROM_EMAIL", "").strip(),
            "from_name": os.getenv("SMTP_FROM_NAME", "CrowdGuard Safety Intelligence").strip(),
        }
        missing = [name for name in ("host", "port", "username", "password", "from_email") if not values[name]]
        if missing:
            missing_name = {"host": "SMTP_HOST", "port": "SMTP_PORT", "username": "SMTP_USERNAME", "password": "SMTP_PASSWORD", "from_email": "SMTP_FROM_EMAIL"}
            name = missing_name[missing[0]]
            logger.error("SMTP configuration incomplete: missing %s", name)
            raise EmailDeliveryError("Email service is not configured correctly.", 503)
        try:
            values["port"] = int(values["port"])
        except ValueError as exc:
            logger.error("SMTP configuration invalid: SMTP_PORT is not an integer")
            raise EmailDeliveryError("Email service port configuration is invalid.", 503) from exc
        return values

    def status(self) -> dict:
        config = self._config_for_status()
        return {
            "configured": not config["missing"] and config["valid_port"],
            "host": config["host"] or None,
            "port": config["port"] if config["valid_port"] else None,
            "username_configured": bool(config["username"]),
            "password_configured": bool(config["password"]),
            "from_email_configured": bool(config["from_email"]),
        }

    def _config_for_status(self) -> dict:
        load_root_env()
        port = os.getenv("SMTP_PORT", "").strip()
        try:
            parsed_port = int(port)
            valid_port = True
        except ValueError:
            parsed_port = None
            valid_port = False
        values = {
            "host": os.getenv("SMTP_HOST", "").strip(),
            "port": parsed_port,
            "username": os.getenv("SMTP_USERNAME", "").strip(),
            "password": os.getenv("SMTP_PASSWORD", "").replace(" ", "").strip(),
            "from_email": os.getenv("SMTP_FROM_EMAIL", "").strip(),
            "valid_port": valid_port,
        }
        values["missing"] = any(not values[name] for name in ("host", "username", "password", "from_email"))
        return values

    def send_email(self, *, recipient: str, subject: str, body: str, attachment: tuple[bytes, str, str] | None = None, endpoint: str = "unknown", correlation_id: int | None = None) -> None:
        config = self._config()
        message = EmailMessage()
        message["From"] = f"{config['from_name']} <{config['from_email']}>"
        message["To"] = recipient
        message["Subject"] = subject
        message["Date"] = formatdate(localtime=False)
        message.set_content(body)
        if attachment:
            content, filename, subtype = attachment
            message.add_attachment(content, maintype="application", subtype=subtype, filename=filename)

        logger.info("EMAIL SEND START endpoint=%s id=%s recipient_domain=%s host=%s port=%s sender=%s attachment=%s", endpoint, correlation_id, recipient.rsplit("@", 1)[-1], config["host"], config["port"], config["from_email"], bool(attachment))
        auth_started = False
        try:
            with smtplib.SMTP(config["host"], config["port"], timeout=25) as server:
                server.ehlo()
                logger.info("SMTP CONNECTED")
                server.starttls(context=ssl.create_default_context())
                logger.info("TLS STARTED")
                server.ehlo()
                auth_started = True
                server.login(config["username"], config["password"])
                logger.info("AUTH SUCCESS")
                server.send_message(message)
                logger.info("MESSAGE SENT")
        except smtplib.SMTPAuthenticationError as exc:
            logger.error("SMTP authentication failed")
            raise EmailDeliveryError("Email authentication failed. Check the configured Gmail App Password.") from exc
        except smtplib.SMTPServerDisconnected as exc:
            if auth_started:
                logger.error("SMTP authentication failed: server closed the authentication session")
                raise EmailDeliveryError("Email authentication failed. Check the configured Gmail App Password.") from exc
            logger.error("SMTP server disconnected before authentication")
            raise EmailDeliveryError("Unable to connect to the email server.") from exc
        except smtplib.SMTPRecipientsRefused as exc:
            logger.error("SMTP recipients refused: %s", type(exc).__name__)
            raise EmailDeliveryError("The recipient email address was rejected.") from exc
        except socket.timeout as exc:
            logger.error("SMTP connection timed out")
            raise EmailDeliveryError("Email server connection timed out.") from exc
        except (smtplib.SMTPConnectError, ConnectionError, OSError) as exc:
            logger.error("SMTP connection failed: %s", type(exc).__name__)
            raise EmailDeliveryError("Unable to connect to the email server.") from exc
        except smtplib.SMTPException as exc:
            logger.error("SMTP request failed: %s", type(exc).__name__)
            raise EmailDeliveryError("Email server rejected the request.") from exc
        except Exception as exc:
            logger.exception("Email delivery failed: %s", type(exc).__name__)
            raise EmailDeliveryError("Unable to send email.") from exc


email_service = EmailService()
