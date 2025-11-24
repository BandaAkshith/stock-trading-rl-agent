import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trading_env.data_ingestion import DataIngestion


@pytest.fixture
def sample_config():
    return {
        "tickers": ["AAPL"],
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "cache_dir": "data/test_cache",
        "data_source": {"interval": "1d"},
        "splits": {"train": 0.7, "val": 0.15, "test": 0.15},
        "technical_indicators": [
            {"name": "SMA", "params": {"window": 20}},
            {"name": "RSI", "params": {"window": 14}},
        ],
        "features": {
            "include_volume": True,
            "include_returns": True,
        }
    }


@pytest.fixture
def data_ingestion(sample_config):
    return DataIngestion(sample_config)


def test_data_ingestion_init(data_ingestion):
    assert data_ingestion.tickers == ["AAPL"]
    assert data_ingestion.cache_dir.exists()


def test_download_ticker_data(data_ingestion):
    df = data_ingestion.download_ticker_data("AAPL")
    
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert "Close" in df.columns
    assert "Open" in df.columns
    assert "High" in df.columns
    assert "Low" in df.columns
    assert "Volume" in df.columns


def test_add_technical_indicators(data_ingestion):
    df = data_ingestion.download_ticker_data("AAPL")
    df_with_indicators = data_ingestion.add_technical_indicators(df)
    
    assert "SMA_20" in df_with_indicators.columns
    assert "RSI" in df_with_indicators.columns
    assert not df_with_indicators.empty


def test_add_features(data_ingestion):
    df = data_ingestion.download_ticker_data("AAPL")
    df_with_features = data_ingestion.add_features(df)
    
    assert "returns" in df_with_features.columns
    assert "log_returns" in df_with_features.columns


def test_prepare_ticker_data(data_ingestion):
    df = data_ingestion.prepare_ticker_data("AAPL")
    
    assert isinstance(df, pd.DataFrame)
    assert "Close" in df.columns
    assert "SMA_20" in df.columns
    assert "RSI" in df.columns
    assert "returns" in df.columns


def test_get_data_splits(data_ingestion):
    train_data = data_ingestion.get_data("AAPL", split="train")
    val_data = data_ingestion.get_data("AAPL", split="val")
    test_data = data_ingestion.get_data("AAPL", split="test")
    
    assert isinstance(train_data, pd.DataFrame)
    assert isinstance(val_data, pd.DataFrame)
    assert isinstance(test_data, pd.DataFrame)
    
    assert len(train_data) > len(val_data)
    assert len(train_data) > len(test_data)
    
    total_len = len(train_data) + len(val_data) + len(test_data)
    assert abs(len(train_data) / total_len - 0.7) < 0.05


def test_get_feature_columns(data_ingestion):
    features = data_ingestion.get_feature_columns("AAPL")
    
    assert isinstance(features, list)
    assert len(features) > 0
    assert "Close" in features


def test_data_caching(data_ingestion):
    df1 = data_ingestion.download_ticker_data("AAPL")
    df2 = data_ingestion.download_ticker_data("AAPL")
    
    pd.testing.assert_frame_equal(df1, df2)
