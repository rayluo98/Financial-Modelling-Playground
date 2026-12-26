import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

CRAWLERS_DIR = Path(__file__).resolve().parent.parent / "JanitorAPI(Crawlers)"
if str(CRAWLERS_DIR) not in sys.path:
    sys.path.insert(0, str(CRAWLERS_DIR))

from CrawlerFactory import BaseCrawler, CrawlerBlockedError
from EarningsCalendarCrawler import EarningsCalendarCrawler, get_all_days_between_dates
from EconCalendarCrawler import EconCalendarCrawler
from IndexCompCrawler import IndexCrawler
from Topix500Scraper import parse_topix500_html


class TestCrawlers(unittest.TestCase):
    def test_date_range_helper(self) -> None:
        self.assertEqual(
            get_all_days_between_dates("2026-12-01", "2026-12-03"),
            ["2026-12-01", "2026-12-02", "2026-12-03"],
        )

    def test_earnings_calendar_html_fixture(self) -> None:
        html = """
        <table class="table table-hover table-condensed table-stripped">
            <tr><th>Co</th></tr>
            <tr data-country="United States" data-symbol="AAPL:US">
                <td>Apple</td><td>2.10</td><td>2.05</td><td>1.95</td>
                <td>95B</td><td>94B</td><td>90B</td>
            </tr>
        </table>
        """
        crawler = EarningsCalendarCrawler(["2026-12-01"], delay_range=(0, 0))
        df = crawler.earningsEventScrapper(html)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "Country"], "United States")
        self.assertEqual(df.loc[0, "Ticker"], "AAPL:US")
        self.assertEqual(df.loc[0, "EPS"], "2.10")

    def test_econ_calendar_html_fixture(self) -> None:
        html = """
        <table class="table table-hover table-condensed">
            <tr><th>Time</th></tr>
            <tr>
                <td>08:30 AM</td><td>US</td><td>USD</td><td>Non Farm Payrolls</td>
                <td>200K</td><td>180K</td><td>190K</td><td>195K</td>
            </tr>
        </table>
        """
        crawler = EconCalendarCrawler(["2026-12-01"], delay_range=(0, 0))
        df = crawler.macroEventScrapper(html)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "Event"], "Non Farm Payrolls")
        self.assertEqual(df.loc[0, "Actual"], "200K")

    def test_nextjs_spa_returns_empty_dataframe(self) -> None:
        spa_html = '<html><script>self.__next_f.push([1,"..."])</script></html>'
        self.assertTrue(BaseCrawler.is_nextjs_spa(spa_html))
        self.assertTrue(EarningsCalendarCrawler([]).earningsEventScrapper(spa_html).empty)
        self.assertTrue(EconCalendarCrawler([]).macroEventScrapper(spa_html).empty)

    def test_index_comp_crawler_fixtures_and_checkpoint(self) -> None:
        sample = (
            r'etf\/AAPL\  etf\/MSFT\ '
            r'<\/span><\/span><\/a>","1,000","7.21","0.15"<br>\/AAPL\" alt=\"View Report\"'
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            crawler = IndexCrawler(["SPY"], save_dir=tmpdir, delay_range=(0, 0))
            comps = crawler.componentScrapper(sample)
            self.assertEqual(comps, ["AAPL", "MSFT"])
            wts = crawler.componentWtScrapper(sample)
            self.assertIn("AAPL", wts)
            self.assertAlmostEqual(wts["AAPL"]["Pct Weight"], 7.21)

    def test_topix500_html_fixture(self) -> None:
        html = """
        <table>
            <tr><th>Name</th><th>Ticker</th><th>2</th><th>3</th><th>4</th><th>Vol</th><th>MCap</th><th>Rev</th><th>PE</th></tr>
            <tr><td>Toyota</td><td>7203</td><td>x</td><td>x</td><td>x</td><td>10M</td><td>40T</td><td>45T</td><td>10.2</td></tr>
        </table>
        """
        df = parse_topix500_html(html)
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "Ticker"], "7203")

    def test_bot_block_detection(self) -> None:
        resp_403 = MagicMock(status_code=403, headers={"server": "cloudflare"}, text="403")
        self.assertIn("403", BaseCrawler.detect_block_reason(resp_403))

        resp_incapsula = MagicMock(
            status_code=200,
            headers={},
            text='<html><script src="/_Incapsula_Resource?SWJIYLWA=123"></script></html>',
        )
        self.assertIn("anti-bot", BaseCrawler.detect_block_reason(resp_incapsula))

        crawler = BaseCrawler()
        crawler.session = MagicMock()
        crawler.session.get.return_value = resp_403
        with self.assertRaises(CrawlerBlockedError):
            crawler.fetch("https://example.com")

    def test_farmers_imports_cleanly_without_kafka_or_loop(self) -> None:
        spec = importlib.util.spec_from_file_location("Farmers", CRAWLERS_DIR / "Farmers.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(callable(module.run_farmer))
        self.assertTrue(callable(module.scrape_and_publish))


if __name__ == "__main__":
    unittest.main()
