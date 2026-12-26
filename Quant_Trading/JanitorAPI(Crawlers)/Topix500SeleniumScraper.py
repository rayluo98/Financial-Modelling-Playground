"""Selenium-based TOPIX 500 components scraper targeting Investing.com.

2026-12 audit: Investing.com is behind Cloudflare (HTTP 403 on plain requests).
Updated for Selenium 4 ``Service`` API and safe ``try/finally: driver.quit()``.
For reliable data without browser automation, see the official JPX TOPIX CSV:
https://www.jpx.co.jp/automation/markets/indices/topix/files/topixweight_j.csv
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

logger = logging.getLogger(__name__)

URL = "https://www.investing.com/indices/topix-500-components"
COLUMNS = ["Name", "Ticker", "Average Vol. (3m)", "Market Cap", "Revenue", "P/E Ratio"]


def _build_chrome_options(headless: bool = True) -> Options:
    chrome_options = Options()
    if headless:
        chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument("--lang=en-US")
    return chrome_options


def scrape_topix500_selenium(
    chromedriver_path: Optional[str] = None,
    headless: bool = True,
    wait_seconds: int = 20,
) -> pd.DataFrame:
    chrome_options = _build_chrome_options(headless=headless)
    if chromedriver_path:
        driver = webdriver.Chrome(service=Service(chromedriver_path), options=chrome_options)
    else:
        driver = webdriver.Chrome(options=chrome_options)

    try:
        driver.get(URL)
        WebDriverWait(driver, wait_seconds).until(
            EC.presence_of_element_located((By.TAG_NAME, "table"))
        )
        time.sleep(2)
        table = driver.find_element(By.TAG_NAME, "table")
        rows = table.find_elements(By.TAG_NAME, "tr")
        data = []
        for i, row in enumerate(rows):
            if i == 0:
                continue
            cells = row.find_elements(By.TAG_NAME, "td")
            if len(cells) < 8:
                continue
            name = cells[0].text
            ticker = cells[1].text
            avg_vol = cells[5].text
            market_cap = cells[6].text
            revenue = cells[7].text
            pe_ratio = cells[8].text if len(cells) > 8 else ""
            data.append([name, ticker, avg_vol, market_cap, revenue, pe_ratio])
        return pd.DataFrame(data, columns=COLUMNS)
    finally:
        driver.quit()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Scrape TOPIX 500 components via Selenium.")
    parser.add_argument("--out", default="topix500_components_selenium.csv", help="Output CSV path")
    parser.add_argument("--chromedriver", default=None, help="Optional explicit path to chromedriver executable")
    parser.add_argument("--headed", action="store_true", help="Run browser in visible mode")
    args = parser.parse_args()

    df = scrape_topix500_selenium(chromedriver_path=args.chromedriver, headless=not args.headed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved %d rows to %s", len(df), out_path)


if __name__ == "__main__":
    main()
