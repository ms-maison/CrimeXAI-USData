from __future__ import annotations

import os
from typing import Protocol

TOKEN_ENV = "SOCRATA_APP_TOKEN"


class _Response(Protocol):
    status_code: int

    def raise_for_status(self) -> None: ...


def auth_headers() -> dict[str, str]:
    token = os.environ.get(TOKEN_ENV)
    return {"X-App-Token": token} if token else {}


def raise_for_status(resp: _Response) -> None:
    if resp.status_code == 403:
        raise PermissionError(
            "Socrata returned 403. The portal blocks some regions (e.g. Vietnam): run "
            "`python -m crime_xai.ingest.curl_commands`, execute the printed commands on a "
            "server elsewhere and copy the files into data/raw."
        )
    resp.raise_for_status()
