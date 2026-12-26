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
        return beta[1][ticker_universe.columns[0]], corr
    
    ### output is betas + correlations
    def calcBetaFromUniverse(self)->(dict, dict):
        betaPairRes = dict()
        corrPairRes = dict()
        if self._universe is None:
            return betaPairRes
        columns = self._universe.columns

        idxPairs = [(i, j) for i in range(len(columns)) for j in range(len(columns))]

        def runPairBetas(idxPair, columns, BETA_DICT, CORR_DICT, universe):
            i, j = idxPair
            keyname = ",".join([columns[i], columns[j]])
            if i < j and columns[i] != columns[j] and keyname not in betaPairRes:
                pairBeta, corr = BetaCovFactory.calculatePairBeta(universe[[columns[i]]], universe[[columns[j]]])
                BETA_DICT[keyname] = pairBeta
                CORR_DICT[keyname] = corr[0][1]
            return BETA_DICT, CORR_DICT
        
        if self._parallel:
            func = lambda x: runPairBetas(x, columns, betaPairRes, corrPairRes, self._universe)
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                #result = executor.map(functools.partial(loadHistory , tickers, LE_HISTO, lock))
                executor.map(func, idxPairs)
        else:
            for idxPair in idxPairs:
                betaPairRes = runPairBetas(idxPair, columns, betaPairRes, corrPairRes, self._universe)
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
        # self._universe = df[df.columns != ]
        return None
    
    def calculateBetaPairs(ticker_universe: pd.DataFrame):
        return None

    @abstractmethod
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