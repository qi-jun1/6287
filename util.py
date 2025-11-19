#/usr/

import argparse
import datetime
import numpy as np
import os
import pandas as pd
import re
import scipy
import sys
import pickle
import datetime
from types import SimpleNamespace

util = SimpleNamespace()

precisionError = 1e-8

almostZero = 1e-8

def nan_to_almost_zero(x):
    return almostZero if np.isnan(x) else x

def nan_to_zero(x):
    return 0 if pd.isna(x) else x

def GetLastEquityTradingDate(dates, asOfDate):
    idx = dates.index(asOfDate)
    return dates[idx-1] if idx > 0 else dates[0]

def ComputeSequentialScore(series):
    arr = np.array(series, dtype=float)
    if arr.size < 2:
        return 0.0
    diffs = np.diff(arr)
    return float((diffs > 0).sum()) / diffs.size

def ComputeEvennessScore(series, normalize=True, shrinkage=lambda x: x):
    arr = np.array(series, dtype=float)
    arr = np.clip(arr, 0, None)  # ensure non‐negative
    w = shrinkage(arr)
    total = w.sum()
    n = w.size
    if total == 0 or n < 2:
        return 0.0
    s = w / total
    hhi = np.sum(s**2)
    if normalize:
        return (1 - hhi) / (1 - 1/n)
    return 1 - hhi


_global_trading_dates = None

def set_trading_dates(dates):
    global _global_trading_dates
    _global_trading_dates = dates

def GetLastEquityTradingDates(asOfDate, numDays, dates=None):
    dates = dates or _global_trading_dates
    if dates is None:
        raise ValueError("Trading dates not set. Call util.set_trading_dates(dates) first.")
    idx = dates.index(asOfDate)
    start = max(0, idx - numDays + 1)
    return dates[start:idx+1]

def IsLastEquityTradingDateInWeek(date, dates=None):
    dates = dates or _global_trading_dates
    year, week, _ = date.isocalendar()
    week_dates = [d for d in dates if d.isocalendar()[:2] == (year, week)]
    return bool(week_dates) and date == max(week_dates)

def IsFirstEquityTradingDateInWeek(date, dates):
    year, week, _ = date.isocalendar()
    week_dates = [d for d in dates if d.isocalendar()[:2] == (year, week)]
    if not week_dates:
        return False
    return date == min(week_dates)

def GenerateSMAFeature(series: pd.Series, window: int, colName: str):
    featName = f"MA{window}_{colName}"
    feat = series.rolling(window=window, min_periods=1).mean()
    return feat, featName

def GenerateBIASFeature(series: pd.Series, window: int, colName: str):
    """
    Standard BIAS feature: (series - MA_n) / MA_n
    """
    ma = series.rolling(window=window, min_periods=1).mean()
    bias = (series - ma) / ma
    featName = f"BIAS_{window}_{colName}"
    return bias, featName

def GenerateBIAS2Feature(series: pd.Series, window: int, colName: str):
    ma = series.rolling(window=window, min_periods=1).mean()
    bias2 = series / ma
    featName = f"BIAS2_{window}_{colName}"
    return bias2, featName

def GenerateBollingerFeature(series: pd.Series, window: int, colName: str):
    ma = series.rolling(window=window, min_periods=1).mean()
    std = series.rolling(window=window, min_periods=1).std().fillna(0)
    upper = ma + 2 * std
    lower = ma - 2 * std
    df = pd.DataFrame({
        f"BB_upper_{window}_{colName}": upper,
        f"BB_lower_{window}_{colName}": lower
    }, index=series.index)
    return df, df.columns.tolist()

def GenerateMACDFeature(series: pd.Series, params: tuple):
    short_w, long_w, signal_w = params
    ema_short = series.ewm(span=short_w, adjust=False).mean()
    ema_long  = series.ewm(span=long_w, adjust=False).mean()
    dif = ema_short - ema_long
    dea = dif.ewm(span=signal_w, adjust=False).mean()
    macd = dif - dea
    df = pd.DataFrame({
        "DIF": dif,
        "DEA": dea,
        "MACD": macd
    }, index=series.index)
    return df, df.columns.tolist()

def GenerateCrossFeature(s1: pd.Series, s2: pd.Series, name: str):
    diff = s1 - s2
    prev = diff.shift(1).fillna(0)
    cross = pd.Series(0, index=s1.index)
    cross[(diff > 0) & (prev <= 0)] = 1
    cross[(diff < 0) & (prev >= 0)] = -1
    featName = f"Cross_{name}"
    return cross, featName

def GenerateLineShapeFeature(series: pd.Series, use_linear: bool, name: str):
    slope = series.diff().fillna(0)
    df = slope.to_frame(name=f"slope_{name}")
    return df, df.columns.tolist()

util.GenerateBIASFeature = GenerateBIASFeature
util.GenerateBIAS2Feature = GenerateBIAS2Feature
util.GenerateBollingerFeature = GenerateBollingerFeature
util.GenerateMACDFeature = GenerateMACDFeature
util.GenerateCrossFeature = GenerateCrossFeature
util.GenerateLineShapeFeature = GenerateLineShapeFeature
util.GenerateSMAFeature = GenerateSMAFeature
util.nan_to_zero = nan_to_zero
util.GetLastEquityTradingDate = GetLastEquityTradingDate
util.GetLastEquityTradingDates = GetLastEquityTradingDates
util.ComputeSequentialScore = ComputeSequentialScore
util.ComputeEvennessScore = ComputeEvennessScore
util.IsLastEquityTradingDateInWeek = IsLastEquityTradingDateInWeek
util.IsFirstEquityTradingDateInWeek = IsFirstEquityTradingDateInWeek
util.almostZero = almostZero
util

print("Function Util Complete")