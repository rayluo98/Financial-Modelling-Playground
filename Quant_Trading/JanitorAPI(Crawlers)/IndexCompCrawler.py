"""ETF holdings crawler targeting Zacks.com.

NOTE: ETF holdings, constituent weights, and NAV data are being migrated to
the Massive ETF Global API in ``ReferentialData/massiveData.py``.

2026-12 audit: ``https://www.zacks.com/funds/etf/{ticker}/holding`` currently
responds with an Imperva/Incapsula JS challenge stub (``/_Incapsula_Resource``),
so plain ``requests`` scraping cannot retrieve live holdings.
"""

import argparse
import logging
import re
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    from .CrawlerFactory import BaseCrawler, CrawlerBlockedError
except ImportError:
    from CrawlerFactory import BaseCrawler, CrawlerBlockedError

logger = logging.getLogger(__name__)


class IndexCrawler(BaseCrawler):
    URL = "https://www.zacks.com/funds/etf/{}/holding"

    def __init__(
        self,
        _indices: list[str],
        save_dir: Optional[str | Path] = None,
        delay_range: tuple[float, float] = (0.5, 3.0),
    ) -> None:
        super().__init__(save_dir=save_dir, delay_range=delay_range)
        self.indices = _indices
        self.url = self.URL

    def componentWtScrapper(self, txtResponse: str) -> dict[str, dict[str, float]]:
        table_extract = re.findall(
            r'<\\/span><\\/span><\\/a>",(.*?)" alt=\\"View Report\\', txtResponse
        )
        headers = ["Shares", "Pct Weight", "YoY Change"]
        res: dict[str, dict[str, float]] = {}
        for row in table_extract:
            ticker_delimiter_idx = row.rfind("/")
            if ticker_delimiter_idx == -1:
                logger.debug("Couldn't find ticker name in extract: %s", row[:80])
                continue
            ticker = row[ticker_delimiter_idx + 1 :].replace("\\", "")
            table_delimiter_idx = row.find("<")
            cleaned = row[:table_delimiter_idx].replace(",", "")
            row_split = cleaned.split('"')
            if len(row_split) < 2 * len(headers):
                logger.debug("Unexpected row structure for %s: %s", ticker, cleaned[:80])
                continue
            row_extract = {}
            for i, col in enumerate(headers):
                val = row_split[2 * i + 1]
                row_extract[col] = 0.0 if val == "NA" else float(val)
            res[ticker] = row_extract
        return res

    def componentScrapper(self, txtResponse: str) -> list[str]:
        return re.findall(r"etf\\\/(.*?)\\", txtResponse)

    def janitorsCheckpoint(self, savDir: str | Path, fileName: str, df: pd.DataFrame) -> Path:
        self.savDir = Path(savDir)
        return self.save_checkpoint(fileName, f"{fileName}_scraps.csv", df)

    def scrape(self, save: bool = False) -> list[list[str]]:
        underlying: list[list[str]] = []
        for key in self.indices:
            try:
                resp = self.fetch(self.url.format(key))
            except CrawlerBlockedError as exc:
                logger.warning(
                    "Zacks blocked request for %s (%s). Use ReferentialData/massiveData.py for ETF holdings.",
                    key,
                    exc,
                )
                continue
            logger.info("Extracting: %s", resp.url)
            weights_df = pd.DataFrame(self.componentWtScrapper(resp.text)).transpose()
            if save and not weights_df.empty:
                self.janitorsCheckpoint(self.savDir, key, weights_df)
            components = self.componentScrapper(resp.text)
            if not components:
                logger.warning("No ETF components extracted for %s (page layout changed or blocked).", key)
            underlying.append(components)
            self.polite_sleep()
        return underlying


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Crawl Zacks ETF holdings (legacy; prefer Massive ETF Global).")
    parser.add_argument("tickers", nargs="*", default=["SPY", "QQQ"], help="ETF ticker symbols")
    parser.add_argument("--out-dir", default=None, help="Output cache directory")
    parser.add_argument("--save", action="store_true", help="Save parsed weights CSV checkpoints")
    args = parser.parse_args()

    with IndexCrawler(args.tickers, save_dir=args.out_dir) as crawler:
        res = crawler.scrape(save=args.save)
        logger.info("Scraped %d ETF constituent lists.", len(res))


if __name__ == "__main__":
    main()
