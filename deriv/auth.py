# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Deriv "Options API" (new generation) auth handshake.

Flow confirmed working in PROJECT_POSTMORTEM.md (#2-#5) against the legacy
in-band-authorize flow, which is a *different, incompatible* API generation
and will not work here:

    POST {base}/trading/v1/options/accounts        -> account_id
    POST {base}/trading/v1/options/accounts/{id}/otp -> single-use WS URL
    connect directly to that WS URL (OTP is embedded in it; no in-band
    "authorize" message like the legacy API needs)

Two undocumented requirements found the hard way in the prior project and
recorded here so they aren't rediscovered by trial and error:
  - the account-creation body needs a "group" field (e.g. "row") that does
    not appear in any published schema/example.
  - the token needs BOTH "Trade" and "Account management" scopes, or account
    creation fails with a scopes error even though the token is otherwise
    valid.

NOTE: the REST base host is not explicitly stated in the postmortem (only
the paths and that api.derivws.com hosts the WS side) - DERIV_REST_BASE_URL
defaults to that same host over HTTPS. Confirmed live: both endpoints wrap
their payload in a `{"data": {...}, "meta": {...}}` envelope (undocumented -
found the same way as the "group" field below, by hitting it live).
"""

from __future__ import annotations

import httpx

from config import Settings


class DerivAuthError(RuntimeError):
    pass


def _headers(settings: Settings) -> dict[str, str]:
    return {
        "Deriv-App-ID": settings.deriv_app_id,
        "Authorization": f"Bearer {settings.deriv_api_token}",
    }


def create_demo_account(settings: Settings, *, timeout: float = 15.0) -> str:
    body = {
        "currency": settings.deriv_account_currency,
        "group": settings.deriv_account_group,
        "account_type": settings.deriv_account_type,
    }
    resp = httpx.post(
        f"{settings.deriv_rest_base_url}/trading/v1/options/accounts",
        headers=_headers(settings),
        json=body,
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise DerivAuthError(f"account creation failed: HTTP {resp.status_code}: {resp.text}")
    body_data = resp.json()
    payload = body_data.get("data", body_data)  # confirmed live: responses wrap the real payload in "data"
    account_id = payload.get("account_id") or payload.get("id")
    if not account_id:
        raise DerivAuthError(f"account creation response had no account_id: {body_data}")
    return str(account_id)


def fetch_ws_url(settings: Settings, account_id: str, *, timeout: float = 15.0) -> str:
    resp = httpx.post(
        f"{settings.deriv_rest_base_url}/trading/v1/options/accounts/{account_id}/otp",
        headers=_headers(settings),
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise DerivAuthError(f"otp request failed: HTTP {resp.status_code}: {resp.text}")
    body_data = resp.json()
    payload = body_data.get("data", body_data)
    ws_url = payload.get("url") or payload.get("ws_url") or payload.get("websocket_url")
    if not ws_url:
        raise DerivAuthError(f"otp response had no websocket url: {body_data}")
    return str(ws_url)


def open_session(settings: Settings) -> str:
    """Return a fresh, single-use WebSocket URL. Call again for every new connection - the OTP is one-shot."""
    settings.require_credentials()
    account_id = create_demo_account(settings)
    return fetch_ws_url(settings, account_id)
