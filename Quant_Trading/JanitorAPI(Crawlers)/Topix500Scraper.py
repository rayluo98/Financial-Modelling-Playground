"""TOPIX 500 components scraper targeting Investing.com.

2026-12 audit: ``https://www.investing.com/indices/topix-500-components`` returns
Cloudflare HTTP 403 to plain ``requests``. For reliable TOPIX constituent and
weight data, consider the official monthly JPX CSV:
https://www.jpx.co.jp/automation/markets/indices/topix/files/topixweight_j.csv
(TOPIX 500 = Core30 + Large70 + Mid400).
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from bs4 import BeautifulSoup

try:
    from .CrawlerFactory import BaseCrawler, CrawlerBlockedError
except ImportError:
    from CrawlerFactory import BaseCrawler, CrawlerBlockedError

logger = logging.getLogger(__name__)

URL = "https://www.investing.com/indices/topix-500-components"
COLUMNS = ["Name", "Ticker", "Average Vol. (3m)", "Market Cap", "Revenue", "P/E Ratio"]


def parse_topix500_html(html: str) -> Optional[pd.DataFrame]:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if not table:
        logger.warning("Table not found. The page may be rendered via JavaScript or blocked.")
        return None
    data = []
    for row in table.find_all("tr"):
        cells = row.find_all("td")
        if len(cells) < 8:
            continue
        name = cells[0].get_text(strip=True)
        ticker = cells[1].get_text(strip=True)
        avg_vol = cells[5].get_text(strip=True)
        market_cap = cells[6].get_text(strip=True)
        revenue = cells[7].get_text(strip=True)
        pe_ratio = cells[8].get_text(strip=True) if len(cells) > 8 else ""
        data.append([name, ticker, avg_vol, market_cap, revenue, pe_ratio])
    return pd.DataFrame(data, columns=COLUMNS)


def scrape_topix500(timeout: float = 15.0) -> Optional[pd.DataFrame]:
    with BaseCrawler(timeout=timeout) as crawler:
        try:
            resp = crawler.fetch(URL)
        except CrawlerBlockedError as exc:
            logger.error(
                "Investing.com blocked TOPIX 500 request (%s). "
                "Consider switching to the official JPX TOPIX weights CSV.",
                exc,
            )
            return None
        return parse_topix500_html(resp.text)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Scrape TOPIX 500 components from Investing.com.")
    parser.add_argument("--out", default="topix500_components.csv", help="Output CSV path")
    parser.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout in seconds")
    args = parser.parse_args()

    df = scrape_topix500(timeout=args.timeout)
    if df is not None and not df.empty:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        logger.info("Saved %d rows to %s", len(df), out_path)
    else:
        logger.warning("No TOPIX 500 data saved.")


if __name__ == "__main__":
    main()
