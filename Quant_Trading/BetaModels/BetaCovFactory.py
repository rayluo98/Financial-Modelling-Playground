from abc import abstractmethod

import concurrent
import pandas as pd
from BetaModels.BetaFactory import BetaFactory
import os
import sys
import numpy as np
import time
import datetime as dt
import yfinance as yf
import logging
import itertools
from pathlib import Path
from typing import Optional

from configLoader import StorageConfig
from ReferentialData.dataStore import open_data_store
from ReferentialData.massiveData import MassiveAPI

def estimate_coef(x, y):
    # number of observations/points
    n = np.size(x)

    # mean of x and y vector
    m_x = np.mean(x)
    m_y = np.mean(y)

    # calculating cross-deviation and deviation about x
    SS_xy = np.sum(y*x,axis=0) - n*m_y*m_x
    SS_xx = np.sum(x*x,axis=0) - n*m_x*m_x

    # calculating regression coefficients
    b_1 = SS_xy / SS_xx
    b_0 = m_y - b_1*m_x

    return (b_0, b_1)

class BetaCovFactory(BetaFactory):

    def __init__(self, benchmark, parallel = False):
        self._benchmark = benchmark
        self._beta = None
        self._universe:pd.DataFrame = None
        self._parallel: bool = parallel

    def calculateBeta(self, ticker_universe: pd.DataFrame):
        totalUniverse = ticker_universe.join(self._benchmark, how = "left")
        corr = np.cov(totalUniverse,rowvar=False)
        cols = totalUniverse.columns
        beta = estimate_coef(totalUniverse[[cols[0]]], totalUniverse[[cols[1]]])
        beta_val = beta[1][ticker_universe.columns[0]]
        if self._beta is None:
            self._beta = {}
        if isinstance(self._beta, dict):
            self._beta[ticker_universe.columns[0]] = float(beta_val)
        return beta_val, corr
    
    ### output is betas + correlations (native C++ pairwise masked pass)
    def calcBetaFromUniverse(self, min_obs: int = 2):
        betaPairRes = dict()
        corrPairRes = dict()
        if self._universe is None or self._universe.empty:
            return betaPairRes, corrPairRes
        from C2Py import stats as _stats

        columns = list(self._universe.columns)
        mat = self._universe.to_numpy(dtype=np.float64)
        beta_mat, corr_mat = _stats.pairwise_beta_corr(mat, int(min_obs))
        n = len(columns)
        for i in range(n):
            for j in range(i + 1, n):
                if columns[i] == columns[j]:
                    continue
                keyname = f"{columns[i]},{columns[j]}"
                betaPairRes[keyname] = float(beta_mat[i, j])
                corrPairRes[keyname] = float(corr_mat[i, j])
        return betaPairRes, corrPairRes

    @staticmethod
    def calculatePairBeta(ticker2: pd.DataFrame, ticker1: pd.DataFrame):
        totalUniverse = ticker2.join(ticker1, how = "left")
        corr = np.corrcoef(totalUniverse,rowvar=False)
        cols = totalUniverse.columns
        beta = estimate_coef(totalUniverse[[cols[0]]], totalUniverse[[cols[1]]])
        return beta[1][totalUniverse.columns[0]], corr
    
    def joinUniverse(self, df:pd.DataFrame):
        if self._universe is None:
            self._universe = df
        else:
            self._universe = self._universe.join(df, how = "left")
        return None

    def _loadUniverse(self, df: pd.DataFrame):
        bm_cols = set(self._benchmark.columns) if isinstance(self._benchmark, pd.DataFrame) else set()
        keep_cols = [c for c in df.columns if c not in bm_cols]
        self._universe = df[keep_cols].copy()
        return self._universe
    
    def calculateBetaPairs(self, ticker_universe: Optional[pd.DataFrame] = None, min_obs: int = 2):
        if ticker_universe is not None:
            self._loadUniverse(ticker_universe)
        return self.calcBetaFromUniverse(min_obs=min_obs)

    def fitRMTFactorModel(
        self,
        holding_horizon: int = 10,
        method: str = "clip_bulk",
        ewma_half_life: float = 63.0,
    ):
        """Build an RMT-filtered HRT LinearFactorRiskModel from the loaded universe."""
        if self._universe is None or self._universe.empty:
            raise ValueError("Universe is empty; call joinUniverse or _loadUniverse first.")
        from FactorModeling.estimators import StatisticalRMTFactorEstimator

        est = StatisticalRMTFactorEstimator(
            method=method,  # type: ignore[arg-type]
            ewma_half_life=ewma_half_life,
            holding_horizon=holding_horizon,
        )
        return est.fit(self._universe)

    def getBeta(self):
        return self._beta
    
def main():
    ## Load names to load 
    ## End Date
    end_dt = "2025-01-01"
    ## Start date
    start_dt = "2020-01-01"
    ## Frequency
    freq = "day"
    cfg = StorageConfig.from_env()
    repo_root = Path(__file__).resolve().parent.parent
    histo_dir = repo_root / "Histo"
    sav_dir = cfg.derived_dir / "beta_calibration"
    sav_dir.mkdir(parents=True, exist_ok=True)
    bm_ticker = "^FTW5000"
    _tickers = list(pd.read_csv(histo_dir / "clean_names.csv")["0"])

    ## extract benchmark data 
    yf_res = yf.Ticker(bm_ticker)
    hist = yf_res.history(interval="1D", period="5y").rename(columns={"Close": bm_ticker})
    hist = hist.tz_localize(None)
    bm_data = hist[[bm_ticker]].copy()
    bm_data[bm_ticker] = np.log(bm_data[bm_ticker]) - np.log(bm_data[bm_ticker].shift(1))
    bm_data = bm_data[1:]

    beta_res = {}
    betaFactory = BetaCovFactory(bm_data, parallel=True)

    # Load daily bars via unified MarketDataStore (local Parquet or remote HTTP API)
    bars_df = pd.DataFrame()
    with open_data_store() as store:
        bars_df = store.read_bars(tickers=_tickers, start=start_dt, end=end_dt, timespan=freq)

    bars_by_ticker: dict[str, pd.DataFrame] = {}
    if not bars_df.empty:
        for tkr, grp in bars_df.groupby("ticker"):
            bars_by_ticker[tkr] = grp.sort_values("ts")

    # Fallback to MassiveAPI only for missing tickers
    missing_tickers = [t for t in _tickers if t != bm_ticker and t not in bars_by_ticker]
    if missing_tickers:
        client = MassiveAPI()
        for ticker in missing_tickers:
            raw = client.getData(ticker, 1, freq, start_dt, end_dt)
            if not raw:
                continue
            tmp_df = pd.DataFrame(raw)
            tmp_df["ts"] = pd.to_datetime(tmp_df["timestamp"], unit="ms", utc=True)
            bars_by_ticker[ticker] = tmp_df.sort_values("ts")

    for ticker in _tickers:
        if ticker == bm_ticker or ticker not in bars_by_ticker:
            continue
        temp = bars_by_ticker[ticker].copy()
        temp["ts"] = pd.to_datetime(temp["ts"]).dt.tz_localize(None).dt.normalize()
        temp = temp.set_index("ts")[["close"]].rename(columns={"close": ticker})
        temp[ticker] = np.log(temp[ticker]) - np.log(temp[ticker].shift(1))
        temp = temp[1:]
        beta_res[ticker] = betaFactory.calculateBeta(temp)
        betaFactory.joinUniverse(temp)

    pd.DataFrame(beta_res.items(), columns=["Ticker", "Beta"]).to_csv(sav_dir / f"{bm_ticker}_beta.csv")
    betaPairs, corrPairs = betaFactory.calcBetaFromUniverse()
    pd.DataFrame(betaPairs.items(), columns=["Ticker Pair", "Cross Beta"]).to_csv(sav_dir / "pairwise_beta.csv")
    pd.DataFrame(corrPairs.items(), columns=["Ticker Pair", "Cross Correlation"]).to_csv(sav_dir / "pairwise_corr.csv")
    return pd.DataFrame(beta_res.items(), columns=["Ticker", "Beta"])

if __name__=="__main__":
    logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s: %(message)s',
                        level=logging.INFO,
                        datefmt="%H:%M:%S")
    main()