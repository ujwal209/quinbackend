import asyncio
import logging
import os
import smtplib
from email.message import EmailMessage
from urllib.parse import urlsplit
from dotenv import load_dotenv
import httpx

load_dotenv()

SENDER_EMAIL = os.getenv("EMAIL", "").strip()
APP_PASSWORD = os.getenv("APP_PASSWORD", "").replace(" ", "").strip()
RESEND_API_KEY = os.getenv("RESEND_API_KEY", "").strip()
EMAIL_FROM = os.getenv("EMAIL_FROM", "").strip()
MAIL_RELAY_URL = os.getenv("MAIL_RELAY_URL", "").strip()
MAIL_RELAY_KEY = os.getenv("MAIL_RELAY_KEY", "").strip()
logger = logging.getLogger(__name__)


def _send_smtp_sync(to_email: str, subject: str, plain_body: str, html_body: str) -> bool:
    if not SENDER_EMAIL or not APP_PASSWORD:
        logger.warning("mail_not_configured")
        return False

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = f"Quin AI <{SENDER_EMAIL}>"
    msg["To"] = to_email
    msg.set_content(plain_body)
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=6) as server:
        server.login(SENDER_EMAIL, APP_PASSWORD)
        server.send_message(msg)
    return True


async def send_mail(to_email: str, subject: str, plain_body: str, html_body: str) -> bool:
    try:
        if MAIL_RELAY_URL or MAIL_RELAY_KEY:
            relay = urlsplit(MAIL_RELAY_URL)
            if relay.scheme != "https" or not relay.hostname or len(MAIL_RELAY_KEY) < 32:
                logger.warning("mail_relay_not_configured")
                return False

            async with asyncio.timeout(20):
                async with httpx.AsyncClient(timeout=httpx.Timeout(18, connect=4)) as client:
                    response = await client.post(
                        MAIL_RELAY_URL,
                        headers={"Authorization": f"Bearer {MAIL_RELAY_KEY}"},
                        json={"to": to_email, "subject": subject, "text": plain_body, "html": html_body},
                    )
                    response.raise_for_status()

            result = response.json()
            if isinstance(result, dict) and result.get("accepted") is True:
                return True
            logger.warning("mail_relay_did_not_confirm_acceptance")
            return False

        if RESEND_API_KEY and EMAIL_FROM:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10, connect=4)) as client:
                response = await client.post("https://api.resend.com/emails", headers={
                    "Authorization": "Bearer " + RESEND_API_KEY,
                }, json={"from": EMAIL_FROM, "to": [to_email], "subject": subject, "text": plain_body, "html": html_body})
                response.raise_for_status()
            return True
        async with asyncio.timeout(14):
            return await asyncio.to_thread(_send_smtp_sync, to_email, subject, plain_body, html_body)
    except httpx.HTTPStatusError as exc:
        logger.warning("mail_provider_rejected status=%d", exc.response.status_code)
        return False
    except (TimeoutError, OSError, ValueError, httpx.HTTPError) as exc:
        logger.warning("mail_delivery_failed type=%s", type(exc).__name__)
        return False


async def send_verification_code_email(to_email: str, full_name: str, code: str) -> bool:
    subject = f"{code} is your Quin AI verification code"
    plain = (
        f"Hi {full_name},\n\n"
        f"Your Quin AI email verification code is: {code}\n"
        f"This code expires in 10 minutes.\n\n"
        f"If you didn't request this, you can safely ignore this email."
    )
    html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 480px; margin: 0 auto; padding: 28px; background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px;">
      <h2 style="margin: 0 0 8px; color: #111827; font-size: 22px;">quin<span style="color: #2563EB;">.</span></h2>
      <p style="color: #4b5563; font-size: 15px; line-height: 22px;">Hi {full_name}, use the code below to verify your email address and unlock your study workspace:</p>
      <div style="margin: 24px 0; padding: 18px; background: #f2f0eb; border-radius: 12px; text-align: center;">
        <span style="font-size: 32px; font-weight: 700; letter-spacing: 6px; color: #1A4D8F;">{code}</span>
      </div>
      <p style="color: #6b7280; font-size: 13px;">This code expires in 10 minutes.</p>
    </div>
    """
    return await send_mail(to_email, subject, plain, html)


async def send_password_reset_email(to_email: str, full_name: str, code: str) -> bool:
    subject = f"{code} is your Quin AI password reset code"
    plain = (
        f"Hi {full_name},\n\n"
        f"Use this code to reset your Quin AI password: {code}\n"
        f"This code expires in 10 minutes."
    )
    html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 480px; margin: 0 auto; padding: 28px; background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px;">
      <h2 style="margin: 0 0 8px; color: #111827; font-size: 22px;">quin<span style="color: #2563EB;">.</span></h2>
      <p style="color: #4b5563; font-size: 15px; line-height: 22px;">Hi {full_name}, enter this code in the app to reset your password:</p>
      <div style="margin: 24px 0; padding: 18px; background: #f2f0eb; border-radius: 12px; text-align: center;">
        <span style="font-size: 32px; font-weight: 700; letter-spacing: 6px; color: #2563EB;">{code}</span>
      </div>
      <p style="color: #6b7280; font-size: 13px;">Valid for 10 minutes. Ignore if you didn't request a reset.</p>
    </div>
    """
    return await send_mail(to_email, subject, plain, html)
