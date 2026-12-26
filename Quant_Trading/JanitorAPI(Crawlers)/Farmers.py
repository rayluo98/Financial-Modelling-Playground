"""Kafka producer loop for TradingEconomics economic calendar events.

Fixes from legacy script:
- Moved KafkaProducer creation and ``while True:`` loop out of module import
  scope into ``run_farmer()`` / ``main()`` so importing this module is safe.
- Fixed parser mismatch (previously fetched ``/calendar`` and parsed it with
  the earnings table scraper).
"""

import argparse
import json
import logging
import time
from typing import Optional

try:
    from .CrawlerFactory import CrawlerBlockedError
    from .EconCalendarCrawler import EconCalendarCrawler
except ImportError:
    from CrawlerFactory import CrawlerBlockedError
    from EconCalendarCrawler import EconCalendarCrawler

logger = logging.getLogger(__name__)

DEFAULT_BOOTSTRAP_SERVERS = ["localhost:9092"]
DEFAULT_TOPIC = "scraping-events"


def create_producer(bootstrap_servers: Optional[list[str]] = None):
    from kafka import KafkaProducer

    servers = bootstrap_servers or DEFAULT_BOOTSTRAP_SERVERS
    return KafkaProducer(
        bootstrap_servers=servers,
        value_serializer=lambda x: json.dumps(x).encode("utf-8"),
    )


def scrape_and_publish(
    producer,
    crawler: EconCalendarCrawler,
    topic: str = DEFAULT_TOPIC,
    date_str: Optional[str] = None,
) -> Optional[dict]:
    if date_str is not None:
        crawler.updateCrawlDate(date_str)
    try:
        response = crawler.fetch(crawler.url, cookies=crawler.cookiesJar)
    except CrawlerBlockedError as exc:
        logger.warning("Failed to fetch %s: %s", crawler.url, exc)
        return None

    df = crawler.macroEventScrapper(response.content)
    scraping_event = {
        "timestamp": int(time.time()),
        "product_url": crawler.url,
        "events": df.to_json(orient="records"),
        "row_count": len(df),
    }
    producer.send(topic, value=scraping_event)
    producer.flush()
    logger.info("Scraping event published to %s (%d rows)", topic, len(df))
    return scraping_event


def run_farmer(
    bootstrap_servers: Optional[list[str]] = None,
    topic: str = DEFAULT_TOPIC,
    interval_seconds: int = 300,
    date_str: Optional[str] = None,
) -> None:
    producer = create_producer(bootstrap_servers=bootstrap_servers)
    with EconCalendarCrawler([], delay_range=(0.0, 0.0)) as crawler:
        try:
            while True:
                scrape_and_publish(producer, crawler, topic=topic, date_str=date_str)
                time.sleep(interval_seconds)
        except KeyboardInterrupt:
            logger.info("Farmer stopped by user.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Publish economic calendar events to Kafka.")
    parser.add_argument("--bootstrap-servers", nargs="+", default=DEFAULT_BOOTSTRAP_SERVERS)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--interval", type=int, default=300, help="Polling interval in seconds")
    parser.add_argument("--date", default=None, help="Optional calendar date (YYYY-MM-DD)")
    args = parser.parse_args()

    run_farmer(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        interval_seconds=args.interval,
        date_str=args.date,
    )


if __name__ == "__main__":
    main()
