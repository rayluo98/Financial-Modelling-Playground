"""Earnings calendar crawler for TradingEconomics.com.

NOTE (2026-12 audit): TradingEconomics migrated /earnings to a Next.js App Router
SPA (``self.__next_f.push``) with no server-rendered ``<table>`` rows. Legacy
HTML parsing is retained for fixtures/backward compatibility, but live pulls now
log a warning and should migrate to the official TradingEconomics API
(https://docs.tradingeconomics.com/) or another structured provider.
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from bs4 import BeautifulSoup as bs

try:
    from .CrawlerFactory import BaseCrawler, CrawlerBlockedError
except ImportError:
    from CrawlerFactory import BaseCrawler, CrawlerBlockedError

logger = logging.getLogger(__name__)


class EarningsCalendarCrawler(BaseCrawler):
    URL = "https://tradingeconomics.com/earnings"
    TABLE_CLASSES = "table table-hover table-condensed table-stripped"
    COLUMNS = [
        "Company",
        "EPS",
        "Consensus",
        "Previous",
        "Revenue_Nominal",
        "Consensus_Nominal",
        "Previous_Nominal",
    ]

    def __init__(
        self,
        _dates: list[str],
        save_dir: Optional[str | Path] = None,
        delay_range: tuple[float, float] = (10.0, 20.0),
    ) -> None:
        super().__init__(save_dir=save_dir, delay_range=delay_range)
        self.dates = _dates
        self.url = self.URL
        self.cookiesJar: Optional[dict[str, str]] = None
        self.dt: Optional[str] = None

    def updateCrawlDate(self, dt: str) -> None:
        self.cookiesJar = {
            "te-custom-range-importance": f"{dt}|{dt}",
            "cal-timezone-offset": "-300",
        }
        self.dt = dt

    def earningsEventScrapper(self, response: bytes | str) -> pd.DataFrame:
        soup = bs(response, "html.parser")
        table_extract = soup.find("table", self.TABLE_CLASSES)
        if table_extract is None:
            html_str = response.decode("utf-8", errors="ignore") if isinstance(response, bytes) else response
            if self.is_nextjs_spa(html_str):
                logger.warning(
                    "TradingEconomics /earnings returned a Next.js SPA without SSR HTML tables; "
                    "plain requests scraping no longer returns earnings rows."
                )
            return pd.DataFrame()

        datasets = []
        for row in table_extract.find_all("tr")[1:]:
            cells = [td for td in row.find_all("td") if td.get_text(strip=True)]
            if len(cells) < len(self.COLUMNS):
                continue
            dataset = {
                "Country": row.get("data-country"),
                "Ticker": row.get("data-symbol"),
                **dict(zip(self.COLUMNS, (td.get_text(strip=True) for td in cells))),
            }
            datasets.append(dataset)
        return pd.DataFrame(datasets)

    def janitorsCheckpoint(self, savDir: str | Path, fileName: str, df: pd.DataFrame) -> Path:
        self.savDir = Path(savDir)
        return self.save_checkpoint("Earnings_Calendar", f"{fileName}_scraps.csv", df)

    def scrape(self) -> list[pd.DataFrame]:
        results: list[pd.DataFrame] = []
        for key in self.dates:
            self.polite_sleep()
            self.updateCrawlDate(key)
            try:
                resp = self.fetch(self.url, cookies=self.cookiesJar)
            except CrawlerBlockedError as exc:
                logger.warning("Skipping %s: %s", key, exc)
                continue
            logger.info("Extracting: %s on %s", resp.url, self.dt)
            goal = self.earningsEventScrapper(resp.content)
            if goal.empty:
                logger.info("No earnings events parsed for %s", self.dt)
                continue
            self.janitorsCheckpoint(self.savDir, f"Earnings_Calendar_{key}", goal)
            results.append(goal)
        return results


def get_all_days_between_dates(start_date: str | pd.Timestamp, end_date: str | pd.Timestamp) -> list[str]:
    """Return inclusive list of YYYY-MM-DD strings between two dates."""
    return pd.date_range(start=start_date, end=end_date, freq="D").strftime("%Y-%m-%d").tolist()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Crawl TradingEconomics earnings calendar.")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("--out-dir", default=None, help="Output cache directory (defaults to QUANT_CACHE_DIR or ./_cache)")
    args = parser.parse_args()

    dt_list = get_all_days_between_dates(args.start, args.end)
    with EarningsCalendarCrawler(dt_list, save_dir=args.out_dir) as crawler:
        results = crawler.scrape()
        logger.info("Completed earnings crawl: %d non-empty days saved.", len(results))


if __name__ == "__main__":
    main()
