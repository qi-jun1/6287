from collections import namedtuple
import datetime
import numpy as np
import pandas as pd
import pickle
import datetime
from torch import nn
from torch.utils.data import Dataset, DataLoader
import glob
import matplotlib.pyplot as plt


FACTOR_NAME = 'tec_{macd}_c'


def _load_factor_scores(factor_name: str) -> pd.DataFrame:
    """Load factor scores for a given factor from pickle files.

    Each pickle is expected to contain a dictionary mapping factor names to
    tuples of (rank_series, score_series). This function extracts the
    score_series for the requested factor and returns a DataFrame indexed by
    date.
    """
    pickle_files = sorted(
        glob.glob('/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/tmp/score_5_*.pickle')
    )
    dates = []
    score_list = []
    for fn in pickle_files:
        dt_str = fn.split('_')[-1].replace('.pickle', '')
        dt = pd.to_datetime(dt_str)
        dates.append(dt)
        with open(fn, 'rb') as f:
            data = pickle.load(f)
        # data[factor_name] = (rank_series, score_series)
        score_list.append(data[factor_name][1])

    factor_score_df = pd.DataFrame(score_list, index=dates)
    factor_score_df.sort_index(inplace=True)
    return factor_score_df

dateFormatter = (
  lambda x: datetime.datetime.strptime(x, '%Y/%m/%d'),
  lambda x: datetime.datetime.strptime(x, '%Y-%m-%d')
  )

def __ToDate(dateStr):
    for dft in dateFormatter:
        try:
            return dft(dateStr)
        except:
            pass

def backtest_factor(factor_name: str = FACTOR_NAME) -> None:
    """Run backtest for a single factor.

    The original implementation constructed a single long/short portfolio
    using the top and bottom stocks.  This version divides the universe into
    10 groups according to the factor score (from high to low) and evaluates
    the performance of each group separately.
    """
    factor_score_df = _load_factor_scores(factor_name)

    df = pd.read_csv(
        '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/close_last.csv'
    )
    df.set_index(df.columns[0], drop=True, inplace=True)
    dts = [d.rstrip(' ').lstrip(' ') for d in df.index.values]
    dts = [__ToDate(d).date() for d in dts]
    df.index = dts
    close_panel = df
    rebalance_dates = factor_score_df.index

    # 用来存储每个分组在每个再平衡周期的平均收益
    group_rets = pd.DataFrame(
        index=rebalance_dates[:-1], columns=range(1, 11), dtype=float
    )
    ic_list = []
    for i, dt in enumerate(rebalance_dates[:-1]):
        scores = factor_score_df.loc[dt]
        next_dt = rebalance_dates[i + 1]
        rts = close_panel.loc[next_dt.date()] / close_panel.loc[dt.date()] - 1

        common = scores.dropna().index.intersection(rts.dropna().index)

        scores = scores.loc[common]
        rts = rts.loc[common]
        groups = (
            pd.qcut(
                scores.rank(method="first", ascending=False),
                10,
                labels=False,
            )
            + 1
        )

        ic_list.append(scores.corr(rts))

        for g in range(1, 11):
            members = groups[groups == g].index
            group_rets.loc[dt, g] = rts.loc[members].mean()

    # 2) 计算各分组净值并绘图
    navs = (1 + group_rets).cumprod()
 
    final_returns = navs.iloc[-1] - 1

    plt.figure(figsize=(10, 6))
    for g in navs.columns:
        ret = final_returns[g]
        plt.plot(navs.index, navs[g], label=f'{g}: {ret:.2%}')
    plt.title(f'{factor_name} Decile Backtest')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.legend(fontsize='small')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    ls_rets = group_rets[1] - group_rets[10]
    ic_series = pd.Series(ic_list, index=rebalance_dates[:-1])
    ic = ic_series.mean()
    ir = ls_rets.mean() / ls_rets.std()
    icir = ic_series.mean() / ic_series.std()
    print(f"IC: {ic:.4f}, IR: {ir:.4f}, ICIR: {icir:.4f}")

if __name__ == "__main__":
    backtest_factor()
