import logging
import os
import random
import time
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = os.environ.get("QUANT_CACHE_DIR", "./_cache")
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

BOT_BLOCK_MARKERS = (
    "/_incapsula_resource",
    "cf-browser-verification",
    "just a moment...",
    "attention required! | cloudflare",
    "turnstile",
    "recaptcha",
    "datadome",
    "perimeterx",
    "access denied",
)


class CrawlerBlockedError(RuntimeError):
    """Raised when a target website responds with an anti-bot or access block."""


class BaseCrawler:
    """Shared HTTP session, retry/backoff, bot-block detection, and checkpointing."""

    def __init__(
        self,
        save_dir: Optional[str | Path] = None,
        timeout: float = 15.0,
        delay_range: tuple[float, float] = (1.0, 3.0),
        max_retries: int = 3,
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.savDir = Path(save_dir) if save_dir is not None else Path(DEFAULT_CACHE_DIR)
        self.timeout = timeout
        self.delay_range = delay_range
        self.headers = {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "image/webp,*/*;q=0.8"
            ),
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "keep-alive",
        }
        if headers:
            self.headers.update(headers)
        self.session = self._build_session(max_retries=max_retries)

    def _build_session(self, max_retries: int = 3) -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=max_retries,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "HEAD"),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update(self.headers)
        return session

    def polite_sleep(self) -> None:
        low, high = self.delay_range
        if high > 0:
            time.sleep(random.uniform(low, high))

    @staticmethod
    def detect_block_reason(response: requests.Response) -> Optional[str]:
        """Return a human-readable block reason if the response is gated or blocked."""
        if response.status_code in (401, 403):
            server = response.headers.get("server", "unknown")
            return f"HTTP {response.status_code} (server={server})"
        if response.status_code == 429:
            return "HTTP 429 rate-limited"
        if response.status_code >= 400:
            return f"HTTP {response.status_code}"

        snippet = (response.text or "")[:10000].lower()
        for marker in BOT_BLOCK_MARKERS:
            if marker in snippet:
                return f"anti-bot challenge detected ({marker})"
        return None

    @staticmethod
    def is_nextjs_spa(html: str) -> bool:
        """Detect Next.js App Router responses where data is hydrated client-side."""
        return "__next_f.push" in html or "/_next/static/" in html

    def fetch(
        self,
        url: str,
        *,
        cookies: Optional[dict[str, str]] = None,
        params: Optional[dict[str, str]] = None,
        headers: Optional[dict[str, str]] = None,
        session: Optional[requests.Session] = None,
    ) -> requests.Response:
        """Perform a GET request with timeout and bot-block detection."""
        client = session or self.session
        resp = client.get(
            url,
            cookies=cookies,
            params=params,
            headers=headers or self.headers,
            timeout=self.timeout,
        )
        reason = self.detect_block_reason(resp)
        if reason is not None:
            raise CrawlerBlockedError(f"Blocked fetching {url}: {reason}")
        return resp

    def save_checkpoint(self, subdir: str, filename: str, df: pd.DataFrame) -> Path:
        """Save a DataFrame checkpoint to CSV, creating parent directories if needed."""
        out_dir = self.savDir / subdir if subdir else self.savDir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        df.to_csv(out_path, index=False)
        logger.info("Saved checkpoint: %s (%d rows)", out_path, len(df))
        return out_path

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "BaseCrawler":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class IndexCrawler(BaseCrawler):
    """Backward-compatible alias/base class for legacy index crawlers."""

    def __init__(
        self,
        indices: Optional[Iterable[str]] = None,
        save_dir: Optional[str | Path] = None,
    ) -> None:
        super().__init__(save_dir=save_dir)
        self.url = ""
        self.indices = list(indices) if indices is not None else []

    def scrape(self) -> list:
        underlying: list = []
        if not self.url:
            return underlying
        for key in self.indices:
            self.fetch(self.url.format(key))
        return underlying
