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



_srcFileDict = {
  'ddx':         '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/ddx.csv',
  'volume':      '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/volume.csv',
  'amount':      '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/amount.csv',
  'open':        '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/open_last.csv',
  'high':        '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/high_last.csv',
  'low':         '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/low_last.csv',
  'close':       '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/close_last.csv',
  'marketValue': '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/market_value.csv',
  'turnover':    '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/turnover.csv',
  'st':          '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/st.csv'}
#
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


def ReadRawDataSets():
    dfs = {}
    lstOfDates = []
    lstOfSymbols = []
    for k, v in _srcFileDict.items():
        print('Reading %s info from %s' % (k, v))
        df = pd.read_csv(v)
        df.set_index(df.columns[0], drop=True,  inplace=True)
        dts = [d.rstrip(' ').lstrip(' ') for d in df.index.values]
        dts = [__ToDate(d).date() for d in dts]
        df.index = dts
        lstOfDates.append(set(dts))
        lstOfSymbols.append(set(df.columns))
        dfs[k] = df
    # dates
    # string to datetime format to avoid 'mistake' in set operations
    # symbols
    # square data to exiting dates here avoid symbol-wise df.loc
    dates = sorted(list(set.intersection(*lstOfDates)))
    symbols = sorted(list(set.intersection(*lstOfSymbols)))
    symbols = list(filter(lambda x: 'BJ' not in x, symbols))
    for k, v in dfs.items():
        dfs[k] = v.loc[dates]
        dfs[k] = dfs[k][symbols]
    return dates, symbols, dfs


# generate equity trading dates as a side work
def WriteEquityDateUtil(dates):
    fileName = '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/equity_trading_dates.py'
    print('date range [%s, %s], total %s days' % (
        dates[0], dates[-1], len(dates)))
    with open(fileName, 'w') as f:
        f.write('__EquityTradingDates = [\n')
        for date in dates[:-1]:
            print('Processing %s' % date)
            y, m, d = date.year, date.month, date.day
            f.write('    datetime.date(%s, %s, %s),\n' % (y, m, d))
        date = dates[-1]
        print('Processing %s' % date)
        y, m, d = date.year, date.month, date.day
        f.write('    datetime.date(%s, %s, %s)\n' % (y, m, d))
        f.write('    ]')


#-----------------------------------------------------------------------------
# dump the dfs as json
# dump the list of symbols as json
#-----------------------------------------------------------------------------

_outDir = '/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/tmp/symbols'
def GetDataBySymbol(dates, symbols, dictOfDfs, dump=False):
    symbolDict = {}
    for symbol in symbols:
        print('Processing %s' % symbol)
        symbolData = {}
        for k, v in dictOfDfs.items():
            # df.loc is extremely time-consuming, use with caution
            #symbolData[k] = v.loc[dates][symbol].values
            symbolData[k] = v[symbol].values
        symbolDf = pd.DataFrame(symbolData)
        symbolDf.index = dates
        symbolDict[symbol] = symbolDf
        if dump:
            fileName = os.path.join(_outDir, '%s.csv' % symbol)
            symbolDf.to_csv(fileName, index=True)
    return symbolDict


def GetDataByDate(dates, symbols, dictOfDfs):
    dateDict = {}
    for date in dates:
        print('Processing %s' % date)
        varData = {}
        for k, v in dictOfDfs.items():
            print('Processing %s' % k)
            varName, df = k, v
            varData[varName] = df.loc[date]
        varData = pd.DataFrame(varData)
        varData.index = symbols
        dateDict[date] = varData
    return dateDict



print('Reading raw data sets from: ')
print(_srcFileDict)
dates, symbols, dfs = ReadRawDataSets()
print('Process equity: ')
dictBySymbol = GetDataBySymbol(dates, symbols, dfs, dump=False)
dictByDate = GetDataByDate(dates, symbols, dfs) 
del dfs

#exec(open(fileName).read())
with open('/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/tmp/dates.pickle','wb') as f:
    pickle.dump(dates, f)

with open('/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/tmp/dictByDate.pickle','wb') as f:
    pickle.dump(dictByDate, f)

with open('/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/tmp/dictBySymbol.pickle','wb') as f:
    pickle.dump(dictBySymbol, f)

print("Step 1 complete")