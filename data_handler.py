import os
from typing import Optional, Dict, List, Any

import pandas as pd
import numpy as np
import yfinance as yf


class DataHandler:
    def __init__(
        self,
        data_dir: str,
        symbols: List[str],
        start_date: Optional[str],
        end_date: Optional[str],
        interval: str = "1m",
        rolling_window: int = 20,
    ):
        self.data_dir = data_dir
        self.symbols = list(symbols)
        self.start_date = pd.Timestamp(start_date, tz='UTC') if start_date is not None else None
        self.end_date = pd.Timestamp(end_date, tz='UTC') if end_date is not None else None
        self.interval = interval 
        self.rolling_window = int(rolling_window)

        self.raw_data: Dict[str, pd.DataFrame] = {}
        self.cleaned_data: Dict[str, pd.DataFrame] = {}
        self.master_index: Optional[pd.DatetimeIndex] = None


        self.curr_time: Optional[pd.Timestamp] = None
        self.latest_price: Dict[str, Optional[float]] = {}
        self.latest_row: Dict[str, Optional[pd.Series]] = {}
        self.rolling_data: Dict[str, Optional[pd.DataFrame]] = {}
        self.curr_universe: List[str] = []

        self._metad_c:Dict[str, Dict[str,Any]] = {}


    def load_data(self) -> None:
        os.makedirs(self.data_dir, exist_ok=True)

        for s in self.symbols:
            file_path = os.path.join(self.data_dir, f"{s}_{self.interval}_aligned.csv")

            if os.path.exists(file_path):
                df = pd.read_csv(file_path, parse_dates=["Date"])
                if "Date" not in df.columns:
                    raise ValueError(f"{s}: CSV missing 'Date' column")

                df["Date"] = pd.to_datetime(df["Date"], utc=True)
                df = df.set_index("Date").sort_index()
            else:

                df = yf.download(
                    s,
                    start=self.start_date.tz_localize(None) if self.start_date is not None else None,
                    end=self.end_date.tz_localize(None) if self.end_date is not None else None,
                    interval=self.interval,
                    auto_adjust=False,
                    progress=False,
                )
                if df.empty:
                    raise ValueError(f"No data for {s} returned")

                if isinstance(df.columns, pd.MultiIndex):
                    df = df.xs(s, axis=1, level=1)  


                if "Adj Close" in df.columns:
                    df = df.drop(columns=["Adj Close"])

                df = df.rename_axis("Date").reset_index()
                df["Date"] = pd.to_datetime(df["Date"], utc=True)
                df.to_csv(file_path, index=False)
                df = df.set_index("Date").sort_index()

            required = {"Open", "High", "Low", "Close", "Volume"}
            cols_present = set(df.columns)
            extra_cols = cols_present - required
            if extra_cols:
                df = df.drop(columns=list(extra_cols), errors="ignore")

            missing = required - set(df.columns)
            if missing:
                raise ValueError(f"{s} missing columns after cleaning: {missing}")

            if df.index.tz is None: 
                df.index = df.index.tz_localize("UTC")
            else: 
                df.index = df.index.tz_convert('UTC')

            if self.start_date is not None or self.end_date is not None:
                start = self.start_date if self.start_date is not None else df.index[0]
                end = self.end_date if self.end_date is not None else df.index[-1]

                # Ensure tz-aware UTC
                if start.tzinfo is None:
                    start = start.tz_localize("UTC")
                else:
                    start = start.tz_convert("UTC")

                if end.tzinfo is None:
                    end = end.tz_localize("UTC")
                else:
                    end = end.tz_convert("UTC")

                df = df.loc[(df.index >= start) & (df.index <= end)]


            if df.empty:
                raise ValueError(f"{s}: no usable data after filtering")
                
            self.raw_data[s] = df



    def ingest_csv(self, csv_path: str, 
                               symbol: str, 
                               date_col: str='Date',
                               tz_localize: Optional[str] = None) -> pd.DataFrame:
        
        df = pd.read_csv(csv_path, parse_dates=[date_col])
        df = df.rename(columns={date_col:'Date'})
        df.set_index('Date').sort_index()

        if tz_localize:
            if df.index.tz is None: 
                df.index = df.index.tz_localize(tz_localize).tz_convert('UTC')
            else: 
                df.index = df.index.tz_convert('UTC')

        else: 
            if df.index.tz is None: 
                df.index.tz_convert('UTC')
            else: 
                df.index.tz_convert('UTC')

        col_name = ['Open', 'Close', 'High', 'Low', 'Volume']

        for c in col_name: 
            if c not in df.columns: 
                df[c] = np.nan
        df = df[col_name]

        self.raw_data[symbol] = df

    

    def reload_data(self, new_universe:Optional[List[str]] = None) -> None: 
        if new_universe is not None: 
            self.symbols = list(new_universe)

        self.raw_data = {}
        self.cleaned_data = {}
        self.master_index = None 
        self._metad_c = {}
        self._clear_bar_state()

        


    def preprocess(self) -> None:
        self.cleaned_data.clear()


        for s, df in self.raw_data.items():
            cdf = df.copy()

            # forward/back fill gaps; you may prefer smarter OHLC handling
            cdf = cdf.ffill().bfill()

            cdf = cdf[~cdf.index.duplicated(keep="last")]

            if cdf.index.tz is None: 
                cdf.index = cdf.index.tz_localize('UTC')
            else: 
                cdf.index = cdf.index.tz_convert('UTC')
            self.cleaned_data[s] = cdf



        master: Optional[pd.DatetimeIndex] = None
        for df in self.cleaned_data.values():
            idx = pd.DatetimeIndex(df.index)
            master = idx if master is None else master.union(idx)

        if master is None or len(master) == 0:
            raise RuntimeError("No data here after the preprocessing")
        self.master_index = pd.DatetimeIndex(master).sort_values()


        for s, df in self.cleaned_data.items():
            self.cleaned_data[s] = df.reindex(self.master_index).ffill().bfill()


        self._clear_bar_state()

    #vwap
    def resample_data(self, freq:str, method: str = 'vwap') -> None: 
        ohlc = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}

        new_dict_pd: Dict[str, pd.DataFrame] = {}
        for s, df in self.cleaned_data.items(): 
            if df.empty: 
                new_dict_pd[s] = df.copy()
                continue

            if method == 'vwap': 
                x  = (df['High'] + df['Low'] + df['Close']) / 3.0
                x_vol = df['Volume'].fillna(0) * x
                df_n = pd.DataFrame({'tpv': x_vol, 'Volume': df['Volume'].fillna(0), 'Open': df['Open'], "High": df["High"], "Low": df["Low"], "Close": df["Close"]})
                out = df_n.resample(freq, label="right", closed="right").agg({"tpv": "sum", "Volume": "sum", "Open": "first", "High": "max", "Low": "min", "Close": "last"})
                out["vwap"] = out["tpv"] / out["Volume"].replace(0, np.nan)
                out = out.drop(columns=["tpv"])
            else:
                out = df.resample(freq, label="right", closed="right").agg(ohlc)

            out = out.dropna(how="all")

    
            if out.index.tz is None:
                out.index = out.index.tz_localize("UTC")
            else:
                out.index = out.index.tz_convert("UTC")
            new_dict_pd[s] = out

        self.cleaned_data = new_dict_pd

        master: Optional[pd.DatetimeIndex] = None
        for df in self.cleaned_data.values(): 
            i = pd.DatetimeIndex(df.index)
            master = i if master is None else master.union(i)
        self.master_index = pd.DatetimeIndex(master).sort_values()


        for s, df in self.cleaned_data.items():
            self.cleaned_data[s] = df.reindex(self.master_index).ffill().bfill()




    def update_time_index(self, curr_time: pd.Timestamp) -> None:
        self.curr_time = pd.Timestamp(curr_time)



    def update_data(self, curr_time: pd.Timestamp) -> None:
        self.update_time_index(curr_time)

        self._clear_bar_state()

        for s in self.symbols:
            df = self.cleaned_data.get(s)
            if df is None or df.empty:
                self.latest_price[s] = None
                self.latest_row[s] = None
                self.rolling_data[s] = None
                continue

            # find row <= curr_time (pad)
            loc = df.index.get_indexer([self.curr_time], method="pad")
            if loc[0] == -1:
                # no data at or before curr_time
                self.latest_price[s] = None
                self.latest_row[s] = None
                self.rolling_data[s] = None
                continue

            i = int(loc[0])
            row = df.iloc[i]
            self.latest_row[s] = row
            px = row.get("Close", np.nan)
            self.latest_price[s] = float(px) if pd.notna(px) else None


            start_i = max(0, i - self.rolling_window + 1)
            self.rolling_data[s] = df.iloc[start_i : i + 1]


            if self.latest_price[s] is not None and self.latest_price[s] > 0:
                self.curr_universe.append(s)



    def _clear_bar_state(self) -> None:
        self.latest_price = {}
        self.latest_row = {}
        self.rolling_data = {}
        self.curr_universe = []


    def get_latest_price(self, symbol: str) -> Optional[float]:
        return self.latest_price.get(symbol)




    def get_latest_data(
        self, symbol: str, window: Optional[int] = None) -> Optional[pd.DataFrame]:

        if window is None or window == self.rolling_window:
            return self.rolling_data.get(symbol)

        df = self.cleaned_data.get(symbol)
        if df is None or self.curr_time is None:
            return None

        loc = df.index.get_indexer([self.curr_time], method="pad")
        if loc[0] == -1:
            return None
        i = int(loc[0])
        start_i = max(0, i - int(window) + 1)
        return df.iloc[start_i : i + 1]



    def get_latest_row(self, symbol: str) -> Optional[pd.Series]:
        return self.latest_row.get(symbol)
    


    def get_all_latest(self) -> Dict[str, Optional[pd.Series]]:
        return {s: self.latest_row.get(s) for s in self.curr_universe}
    


    def get_raw_data(self, symbol: str) -> Optional[pd.DataFrame]:
        return self.cleaned_data.get(symbol)
    


    def get_universe(self) -> List[str]:

        return list(self.curr_universe)



    def get_volume(self, symbol: str) -> Optional[float]:
        row = self.latest_row.get(symbol)
        if row is None:
            return None
        v = row.get("Volume", np.nan)
        return float(v) if pd.notna(v) else None

    def is_symbol_live(self, symbol: str) -> bool:
        return symbol in self.curr_universe

    def is_trading_day(self, curr_time: pd.Timestamp) -> bool:

        if self.master_index is None or len(self.master_index) == 0:
            return False
        loc = self.master_index.get_indexer([pd.Timestamp(curr_time)], method="pad")
        return loc[0] != -1

    def has_data(self, symbol: str, curr_time: pd.Timestamp) -> bool:
        df = self.cleaned_data.get(symbol)
        if df is None or df.empty:
            return False
        loc = df.index.get_indexer([pd.Timestamp(curr_time)], method="pad")
        return loc[0] != -1
    


    def resample_data(self, rule: str) -> None:
        agg = {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
        new_clean: Dict[str, pd.DataFrame] = {}
        for s, df in self.cleaned_data.items():
            rdf = (
                df.resample(rule, label="right", closed="right")
                .agg(agg)
                .dropna(how="all")
            )
            new_clean[s] = rdf
        self.cleaned_data = new_clean

        master: Optional[pd.DatetimeIndex] = None
        for df in self.cleaned_data.values():
            idx = pd.DatetimeIndex(df.index)
            master = idx if master is None else master.union(idx)
        self.master_index = pd.DatetimeIndex(master).sort_values()

        for s, df in self.cleaned_data.items():
            self.cleaned_data[s] = df.reindex(self.master_index).ffill().bfill()

    
    #New Utilities 

    def to_parq(self, symbol: str, file_path: str) ->None: 
        df = self.cleaned_data.get(symbol)
        if df is None: 
            raise KeyError(f"No data for {symbol}")
        abs_path = os.path.abspath(file_path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        df.to_parquet(abs_path)



    def save_parq(self, out_dir: str) -> Dict[str, str]: 
        os.makedirs(out_dir,exist_ok= True)
        saved_dict = {}
        for symbol, df in self.cleaned_data.items(): 
            file_pth = os.path.join(out_dir, f"{symbol}.parquet")
            df.to_parquet(file_pth)
            saved_dict[symbol] = file_pth

        return file_pth
    


    def load_parq(self, file_pth: str, symbol: Optional[str] = None) -> pd.DataFrame: 
        df = pd.read_parquet(file_pth)
        if df.index.tz is None: 
            df.index = df.index.tz_localize('UTC')
        else: 
            df.index = df.index.tz_localize("UTC")

        if symbol is not None: 
            self.raw_data[symbol] = df
        return df 
    

    def checksum(): 
        pass

    def desc_data(self, symbol: str) -> Dict[str, Any]:
        df = self.cleaned_data.get(symbol)
        col_name = ['Open', 'Close', 'High', 'Low', 'Volume']

        if df is None or df.empty: 
            return {"symbol":symbol, "rows": 0}
        
        res_dict = Dict[str, Any] = {}
        res_dict['symbol'] = symbol
        res_dict['rows'] = int(len(df))
        res_dict['start'] = str(df.index[0])
        res_dict['end'] = str(df.index[-1])
        res_dict['nan_cts'] = {c:int(df[c].isna.sum()) for c in col_name if c in df.columns}
        
        if 'Close' in df.columns: 
            s = df['Close'].dropna()
            res_dict['c_mean'] = float(s.mean())
            res_dict['c_std'] = float(s.std())
            res_dict['c_min'] = float(s.min())
            res_dict['c_max'] = float(s.max())

        return res_dict
    


    def get_metadata(self, symbol: str) -> Dict[str, Any]: 

        if symbol in self._metad_c:
            return self._metad_c[symbol]
        
        df = self.cleaned_data.get(symbol)

        if df is None or df.empty: 
            meta = {'symbol' : symbol, 'start_date': None, 'end_date': None, 'status': 'no_data'}
            self._metad_c[symbol] = meta

        start = df.index[0]
        end = df.index[-1]
        now = pd.Timestamp.now(tz='UTC')
        status = 'active' if (now-end).days <=90 else 'delist'
        meta = {'symbol' : symbol, 'start_date':str(start), 'end_date': str(end), 'status': status}
        self._metad_c[symbol] = meta
        return meta
    

    def meta_data_table(self) -> pd.DataFrame: 
        r = []
        for symbol in self.cleaned_data.keys(): 
            m = self.get_metadata(symbol)
            r.append({'symbol': symbol, "start_date":m['start_date'], 'end_date': m['end_date'], 'status': m['status']})

        df = pd.DataFrame(r).set_index('symbol')
        return df
    

    def meta_data_save(self, file_pth: str) -> None: 
        meta_table = self.meta_data_table()
        os.makedirs(os.path.dirname(os.path.abspath(file_pth)), exist_ok=True)
        meta_table.to_csv(file_pth)



    def load_symbol_ls(self, file_pth: str) -> List[str]: 
        df = pd.read_csv(file_pth, header=None)
        symbols = df.iloc[:, 0].astype(str).to_list()
        self.symbols = symbols
        return symbols
    

    def update_universe(self, new_symbols: List[str], load_process: bool) -> None: 
        self.symbols = list(new_symbols)
        self.reload_data(new_uni = self.symbols)
        if load_process: 
            self.load_data()
            self.preprocess()




    ##############################################################
    #Validation CSV

    def _expected_idx(self, start: pd.Timestamp, end: pd.Timestamp, freq:str) -> pd.DatetimeIndex: 
        df = pd.date_range(start=start, end=end, freq=freq, tz='UTC')

        return df 
    

    def validate_symbol(self, symbol:str, exp_freq:Optional[str] = None, z_thresh:float = 10.0, allowed_miss_pct: float = 0.01) -> Dict[str, Any]:

        col_name = ['Open', 'Close', 'High', 'Low', 'Volume']
        df = self.cleaned_data.get(symbol)
        if df is None or df.empty: 
            return {"symbol": symbol,'pass': False, "status": "no_data"} 
        
        res_dict: Dict[str, Any] = {}
        res_dict['symbol'] = symbol
        res_dict['rows'] = int(len(df))
        res_dict['start'] = str(df.index[0])
        res_dict['end'] = str(df.index[-1])


        if exp_freq is not None: 
            exp_idx = self._expected_idx(start=df.index[0], end = df.index[-1], freq = exp_freq)
            miss = len(exp_idx) - len(exp_idx.intersection(df.index))
            miss_pct = miss / len(exp_idx)
            total_exp = len(exp_idx) if len(exp_idx) > 0 else 1 

            res_dict['expected_freq'] = total_exp
            res_dict['missing_cnt'] = miss
            res_dict['mising_pct'] =  miss_pct

        else: 
            del_ls = df.index.to_series().diff().dropna().map(lambda x: x.total_seconds())
            med = del_ls.median() if not del_ls.empty else 0
            big_gaps = del_ls[del_ls > (3*med)] if med > 0 else pd.Series([], dtype= float)
            res_dict['median_sec'] = int(med)
            res_dict['big_gps_cnt'] = int(big_gaps.count())
            res_dict['missing_pct'] = float(big_gaps.count()/ max(1, len(df)))

            #outliers
            returns = df['Close'].pct_change().dropna()
            if len(returns) < 20: 
                res_dict['outliers'] = 0

            else:
                mu = returns.rolling(window = 100, min_periods=10).mean()
                sigma = returns.rolling(window = 100, min_periods=10).std().replace(0, np.nan)
                z = ((returns - mu) / sigma).abs(). dropna()
                res_dict['outliers'] = int(z > z_thresh).sum()

            res_dict['nan_cnt'] = {col: int(df[col].isna().sum()) for col in col_name if col in df.columns}
            res_dict['pass'] = res_dict['missing_pct'] <= float(allowed_miss_pct)
            return res_dict
        

    def validate_all(self, exp_freq:Optional[str] = None, z_thresh:float = 10.0, allowed_miss_pct: float = 0.01) -> pd.DataFrame:

        out_dict = {}
        for s in sorted(self.cleaned_data.keys()):
            out_dict[s] = self.validate_symbol(s, exp_freq, z_thresh, allowed_miss_pct)
        return out_dict
    

    def resample(self, freq:str, method: str = 'vwap') -> Dict[str, pd.DataFrame]: 
        ohlc = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}

        new_dict_pd: Dict[str, pd.DataFrame] = {}
        for s, df in self.cleaned_data.items(): 
            if df.empty: 
                new_dict_pd[s] = df.copy()
                continue

            if method == 'vwap': 
                x  = (df['High'] + df['Low'] + df['Close']) / 3.0
                x_vol = df['Volume'].fillna(0) * x
                df_n = pd.DataFrame({'tpv': x_vol, 'Volume': df['Volume'].fillna(0), 'Open': df['Open'], "High": df["High"], "Low": df["Low"], "Close": df["Close"]})
                out = df_n.resample(freq, label="right", closed="right").agg({"tpv": "sum", "Volume": "sum", "Open": "first", "High": "max", "Low": "min", "Close": "last"})
                out["vwap"] = out["tpv"] / out["Volume"].replace(0, np.nan)
                out = out.drop(columns=["tpv"])
            else:
                out = df.resample(freq, label="right", closed="right").agg(ohlc)

            out = out.dropna(how="all")

    
            if out.index.tz is None:
                out.index = out.index.tz_localize("UTC")
            else:
                out.index = out.index.tz_convert("UTC")
            new_dict_pd[s] = out

        return new_dict_pd
    

    def comp_resample_V(self, symbol: str, vendor_daily: pd.DataFrame, rule:str = '1D', method:str = 'vwap', rtol: float = 1e-5, atol: float = 1e-8) -> Dict[str, Any]: 
        col_name = ['Open', 'Close', 'High', 'Low']

        res_df = self.resample(freq = rule, method= method).get(symbol)
        if res_df is None or res_df.empty or vendor_daily is None or vendor_daily.empty: 
            return {'ok': False, 'status': 'no_data'}
        
        v_df = vendor_daily.copy()
        if isinstance(v_df.index, pd.DatetimeIndex): 
            if v_df.index.tz is None: 
                v_df.index = v_df.index.tz_localize('UTC')
            else: 
                v_df.index = v_df.index.tz_convert('UTC')

        com = res_df.index.intersection(v_df.index)
        if len(com) == 0:
            return {'ok': False, 'status': 'no_common_dates'}
        
        mismatch = {}
        ex_rows = {}
        for col in col_name: 
            r = res_df.loc[com, col].astype(float)
            v = v_df.loc[com, col].astype(float)
            neq = ~(np.isclose(r.values,v.values, rtol=rtol, atol=atol, equal_nan=False))
            mismatch[col] = int(neq.sum())
            if int(neq.sum()) > 0:
                first = np.where(neq)[0][0]
                idx = com[first]
                ex_rows[col] = {'date':str(idx), 'resample': float(r.loc[first]), 'vendor': float(v.loc[first])}

        total_mismatch = sum(mismatch.values())
        dicti = {'ok': total_mismatch == 0,'mismatch': mismatch, 'example_rows': ex_rows}

        return dicti
    
    def dump_cleaned_csv(self, out_dir: str) -> List[str]:
        os.makedirs(out_dir, exist_ok=True)
        written = []
        for s, df in self.cleaned_data.items():
            fp = os.path.join(out_dir, f"{s}_{self.interval}_cleaned.csv")
            df.to_csv(fp)
            written.append(fp)
        return written