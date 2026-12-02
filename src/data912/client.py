"""HTTP GET of a data912 URL, returning the response body as received."""

import urllib.request
from typing import Callable

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) quote-recorder/1.0"  # the default Python agent gets HTTP 403
TIMEOUT_S = 30

Fetch = Callable[[str], bytes]


def fetch_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        return response.read()
