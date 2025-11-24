import os
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import ta
from datetime import datetime

from trading_env.utils import split_data_by_date, calculate_returns


class DataIngestion:
    def __init__(self, config: Dict):
        self.config = config
        self.tickers = config.get("tickers", [])
        self.start_date = config.get("start_date", "2020-01-01")
        self.end_date = config.get("end_date", "2024-01-01")
        self.cache_dir = Path(config.get("cache_dir", "data/cache"))
        self.interval = config.get("data_source", {}).get("interval", "1d")
        self.splits = config.get("splits", {"train": 0.7, "val": 0.15, "test": 0.15})
        
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.data_cache = {}
        
    def download_ticker_data(self, ticker: str, force_download: bool = False) -> pd.DataFrame:
        cache_file = self.cache_dir / f"{ticker}_{self.interval}_{self.start_date}_{self.end_date}.csv"
        
        if cache_file.exists() and not force_download:
            print(f"Loading cached data for {ticker}")
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            return df
        
        print(f"Downloading data for {ticker}")
        try:
            ticker_obj = yf.Ticker(ticker)
            df = ticker_obj.history(
                start=self.start_date,
                end=self.end_date,
                interval=self.interval
            )
            
            if df.empty:
                raise ValueError(f"No data downloaded for {ticker}")
            
            df.to_csv(cache_file)
            print(f"Cached data for {ticker} at {cache_file}")
            return df
            
        except Exception as e:
            print(f"Error downloading data for {ticker}: {e}")
            raise
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        if "technical_indicators" not in self.config:
            return df
        
        for indicator_config in self.config["technical_indicators"]:
            name = indicator_config.get("name")
            params = indicator_config.get("params", {})
            
            try:
                if name == "SMA":
                    window = params.get("window", 20)
                    df[f"SMA_{window}"] = ta.trend.sma_indicator(df["Close"], window=window)
                    
                elif name == "EMA":
                    window = params.get("window", 20)
                    df[f"EMA_{window}"] = ta.trend.ema_indicator(df["Close"], window=window)
                    
                elif name == "RSI":
                    window = params.get("window", 14)
                    df["RSI"] = ta.momentum.rsi(df["Close"], window=window)
                    
                elif name == "MACD":
                    window_slow = params.get("window_slow", 26)
                    window_fast = params.get("window_fast", 12)
                    window_sign = params.get("window_sign", 9)
                    
                    macd = ta.trend.MACD(
                        df["Close"],
                        window_slow=window_slow,
                        window_fast=window_fast,
                        window_sign=window_sign
                    )
                    df["MACD"] = macd.macd()
                    df["MACD_signal"] = macd.macd_signal()
                    df["MACD_diff"] = macd.macd_diff()
                    
                elif name == "BBands":
                    window = params.get("window", 20)
                    window_dev = params.get("window_dev", 2)
                    
                    bollinger = ta.volatility.BollingerBands(
                        df["Close"], window=window, window_dev=window_dev
                    )
                    df["BB_high"] = bollinger.bollinger_hband()
                    df["BB_mid"] = bollinger.bollinger_mavg()
                    df["BB_low"] = bollinger.bollinger_lband()
                    df["BB_width"] = bollinger.bollinger_wband()
                    
                elif name == "ATR":
                    window = params.get("window", 14)
                    df["ATR"] = ta.volatility.average_true_range(
                        df["High"], df["Low"], df["Close"], window=window
                    )
                    
            except Exception as e:
                print(f"Warning: Could not compute {name}: {e}")
        
        df = df.dropna()
        return df
    
    def add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        features_config = self.config.get("features", {})
        
        if features_config.get("include_returns", True):
            df["returns"] = calculate_returns(df["Close"])
            df["log_returns"] = np.log(df["Close"] / df["Close"].shift(1)).fillna(0.0)
        
        if features_config.get("include_volume", True) and "Volume" in df.columns:
            df["volume_change"] = df["Volume"].pct_change().fillna(0.0)
        
        df["high_low_pct"] = (df["High"] - df["Low"]) / df["Close"]
        df["close_open_pct"] = (df["Close"] - df["Open"]) / df["Open"]
        
        df = df.dropna()
        return df
    
    def prepare_ticker_data(self, ticker: str, force_download: bool = False) -> pd.DataFrame:
        df = self.download_ticker_data(ticker, force_download)
        df = self.add_technical_indicators(df)
        df = self.add_features(df)
        return df
    
    def get_data(
        self, ticker: str, split: str = "train", force_download: bool = False
    ) -> pd.DataFrame:
        if ticker not in self.data_cache:
            self.data_cache[ticker] = self.prepare_ticker_data(ticker, force_download)
        
        full_data = self.data_cache[ticker]
        
        train_ratio = self.splits.get("train", 0.7)
        val_ratio = self.splits.get("val", 0.15)
        
        train_data, val_data, test_data = split_data_by_date(full_data, train_ratio, val_ratio)
        
        if split == "train":
            return train_data
        elif split == "val" or split == "validation":
            return val_data
        elif split == "test":
            return test_data
        else:
            raise ValueError(f"Unknown split: {split}")
    
    def get_all_data(self, split: str = "train", force_download: bool = False) -> Dict[str, pd.DataFrame]:
        data_dict = {}
        for ticker in self.tickers:
            try:
                data_dict[ticker] = self.get_data(ticker, split, force_download)
            except Exception as e:
                print(f"Failed to get data for {ticker}: {e}")
        return data_dict
    
    def get_feature_columns(self, ticker: Optional[str] = None) -> List[str]:
        if ticker is None and self.tickers:
            ticker = self.tickers[0]
        
        if ticker not in self.data_cache:
            self.get_data(ticker, "train")
        
        df = self.data_cache[ticker]
        
        exclude_cols = ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"]
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        return ["Open", "High", "Low", "Close", "Volume"] + feature_cols
    
    def clear_cache(self):
        self.data_cache = {}
        print("Data cache cleared")
