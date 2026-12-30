"""Minimal Kalshi Trade API v2 client.

Market data is public. Orders need an API key: create one in your Kalshi
account settings, save the private key file somewhere outside this repo,
and set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH (see .env.example).
"""
import base64
import os
import time
import uuid
from urllib.parse import urlparse

import requests

from pathlib import Path


def _load_dotenv(path=Path(__file__).resolve().parent.parent / ".env"):
    """Read KEY=VALUE lines from the repo's .env (never committed) into the environment."""
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

PROD_URL = "https://api.elections.kalshi.com/trade-api/v2"
DEMO_URL = "https://demo-api.kalshi.co/trade-api/v2"


class KalshiClient:
    def __init__(self, demo=False, key_id=None, private_key_path=None, timeout=20):
        self.base_url = DEMO_URL if demo else PROD_URL
        self.key_id = key_id or os.getenv("KALSHI_API_KEY_ID")
        self.private_key_path = private_key_path or os.getenv("KALSHI_PRIVATE_KEY_PATH")
        self.timeout = timeout
        self._key = None

    # --- authentication -------------------------------------------------
    def _private_key(self):
        if self._key is None:
            if not (self.key_id and self.private_key_path):
                raise SystemExit("Set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH to trade.")
            import re
            from cryptography.hazmat.primitives import serialization
            with open(os.path.expanduser(self.private_key_path), "rb") as f:
                raw = f.read()
            # Kalshi can save the key as a .txt with other text around it; keep just the PEM block.
            block = re.search(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----.+?-----END [A-Z ]*PRIVATE KEY-----",
                              raw, re.S)
            if not block:
                raise SystemExit(f"No private key found in {self.private_key_path}.")
            self._key = serialization.load_pem_private_key(block.group(0), password=None)
        return self._key

    def _auth_headers(self, method, path):
        """Kalshi signs timestamp + METHOD + path (no query string).

        Ed25519 keys sign the message directly; RSA keys use RSA-PSS with SHA-256.
        """
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        ts = str(int(time.time() * 1000))
        full_path = urlparse(self.base_url + path).path
        message = (ts + method + full_path).encode()
        key = self._private_key()
        if isinstance(key, Ed25519PrivateKey):
            sig = key.sign(message)
        else:
            sig = key.sign(
                message,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
                hashes.SHA256(),
            )
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "KALSHI-ACCESS-TIMESTAMP": ts,
        }

    def _request(self, method, path, auth=False, **kwargs):
        headers = self._auth_headers(method, path) if auth else {}
        resp = requests.request(method, self.base_url + path, headers=headers,
                                timeout=self.timeout, **kwargs)
        if resp.status_code >= 400:
            raise RuntimeError(f"Kalshi {method} {path} -> {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    # --- public market data ---------------------------------------------
    def get_event_markets(self, event_ticker):
        data = self._request("GET", "/markets", params={"event_ticker": event_ticker, "limit": 100})
        return data.get("markets", [])

    # --- account ----------------------------------------------------------
    def get_balance(self):
        return self._request("GET", "/portfolio/balance", auth=True)

    def buy(self, ticker, side, count, price):
        """Buy `count` YES or NO contracts at up to `price` dollars each.

        Uses the V2 order endpoint, which quotes everything on the YES side:
        buying YES is a bid at the YES price; buying NO is an ask (selling YES)
        at 1 - NO price. Immediate-or-cancel, so nothing is left resting.
        """
        if side not in ("yes", "no"):
            raise ValueError("side must be 'yes' or 'no'")
        yes_price = price if side == "yes" else 1 - price
        body = {
            "ticker": ticker,
            "client_order_id": str(uuid.uuid4()),
            "side": "bid" if side == "yes" else "ask",
            "count": f"{count:.2f}",
            "price": f"{yes_price:.4f}",
            "time_in_force": "immediate_or_cancel",
            "self_trade_prevention_type": "taker_at_cross",
        }
        return self._request("POST", "/portfolio/events/orders", auth=True, json=body)


def event_ticker(series, day):
    """KXHIGHNY + 2026-12-30 -> KXHIGHNY-26DEC30"""
    return f"{series}-{day:%y%b%d}".upper()
