import numpy as np 
import pandas as pd 
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from data_handler import DataHandler

class Strategy(): 
    def __init__(self, params=None, warmup_bars=100, seed=42):
        self.params = dict(params or {}) 
        self.warmup_bars = int(warmup_bars)
        self.seed = seed

        self._start_complete = False
        self.global_warmup_time = None

        self.universe = ['GOOGL', 'AMZN']
        self.pairs = [('GOOGL', 'AMZN')]

        self.beta = None
        self.position = 0
        self._last_entry_time = None
        self._last_exit_time = None
        self._prev_z = None
        self._beta_kf = None
        self._P_kf = None
        self._entry_side = 0



    def _estimate_half_life(self, x: pd.Series) -> float:
        x = x.dropna()

        if len(x) < 3:
            return float('inf')
        dx = x.diff().dropna()
        x_lag = x.shift(1).dropna()
        common = dx.index.intersection(x_lag.index)

        if len(common) < 3:
            return float('inf')
        y = dx.loc[common].values
        X = sm.add_constant(x_lag.loc[common].values)


        try:
            res = sm.OLS(y, X).fit()
            phi = res.params[-1]


            if phi >= 0:
                return float('inf')
            hl = -1.0 / phi
            return float(hl)
        except Exception:
            return float('inf')



    def start(self, data_handler: DataHandler) -> None: 
        if not getattr(data_handler, 'cleaned_data', None):
            raise KeyError("DataHandler.data_loader is Empty. Premature call of Strategy")

        earliest_usable_times = {}
        for s in self.universe:
            df = data_handler.get_raw_data(s)

            if df is not None and len(df) >= self.warmup_bars:
                earliest_usable_times[s] = df.index[self.warmup_bars - 1]

        self.global_warmup_time = max(earliest_usable_times.values()) if earliest_usable_times else None

        t1, t2 = self.pairs[0]
        df1 = data_handler.get_raw_data(t1)
        df2 = data_handler.get_raw_data(t2)

        dep = str(self.params.get("dep", "t2")).lower()

        if df1 is not None and df2 is not None:
            s1 = df1["Close"].dropna()
            s2 = df2["Close"].dropna()

            if dep == "t1":
                X = sm.add_constant(s2)
                model = sm.OLS(s1, X).fit()

            else:
                X = sm.add_constant(s1)
                model = sm.OLS(s2, X).fit()
            self.beta = float(model.params[1])

        self._start_complete = True




    def warmup_complete(self, curr_time: pd.Timestamp) -> bool: 
        return self._start_complete and (
            self.global_warmup_time is None or curr_time >= self.global_warmup_time
        )



    def sim_ou_spread(self,data_handler, n=2000, 
                          dt=1/390, 
                          mu=0.0,
                            theta=5.0, 
                          sigma=0.01, 
                          seed=42):
        index = data_handler.master_index
        n = len(index)
        np.random.seed(seed)
        X = np.zeros(n)
        for i in range(1, n): 
            dW = np.random.normal(scale=np.sqrt(dt))
            X[i] = X[i-1] + theta * (mu-X[i-1]) * dt + sigma * dW

        return pd.Series(X, index=index, name="Spread")
    


    def generate_signal(self, curr_time, data_handler):
        if not self.warmup_complete(curr_time) or self.beta is None:
            return {}

        t1, t2 = self.pairs[0]

        lookback = int(self.params.get("lookback", 100))
        df1 = data_handler.get_latest_data(t1, window=lookback)
        df2 = data_handler.get_latest_data(t2, window=lookback)

        if df1 is None or df2 is None:
            return {}

        series1 = df1["Close"]
        series2 = df2["Close"]

        use_rolling = bool(self.params.get("rolling_beta", True))
        roll_lb = int(self.params.get("beta_lookback", max(50, lookback)))


        if use_rolling and len(series1) >= roll_lb and len(series2) >= roll_lb:
            x_win = series1.iloc[-roll_lb:]
            y_win = series2.iloc[-roll_lb:]


            try:
                if str(self.params.get("dep", "t2")).lower() == "t1":
                    X = sm.add_constant(y_win)
                    model = sm.OLS(x_win, X, hasconst=True).fit()
                else:
                    X = sm.add_constant(x_win)
                    model = sm.OLS(y_win, X, hasconst=True).fit()
                beta_now = float(model.params.iloc[1]) if len(model.params) >= 2 else self.beta

                if np.isfinite(beta_now) and beta_now != 0:
                    self.beta = beta_now
            except Exception:
                pass

        if bool(self.params.get("use_kalman_beta", False)):
            Q = float(self.params.get("kf_Q", 1e-6))
            R = float(self.params.get("kf_R", 1e-3))

            if str(self.params.get("dep", "t2")).lower() == "t1":
                x_t = float(series2.iloc[-1])
                y_t = float(series1.iloc[-1])
            else:
                x_t = float(series1.iloc[-1])
                y_t = float(series2.iloc[-1])

            if np.isfinite(x_t) and np.isfinite(y_t) and x_t != 0.0:
                beta_pred = self._beta_kf if self._beta_kf is not None else float(self.beta if self.beta is not None else 1.0)
                P_pred = (self._P_kf if self._P_kf is not None else 1.0) + Q
                H = x_t
                S = H * P_pred * H + R


                if S <= 0:
                    S = R
                K = (P_pred * H) / S
                resid = y_t - H * beta_pred
                beta_upd = beta_pred + K * resid
                P_upd = (1.0 - K * H) * P_pred

                if np.isfinite(beta_upd) and P_upd >= 0:
                    self._beta_kf = float(beta_upd)
                    self._P_kf = float(P_upd)
                    self.beta = float(beta_upd)



        if str(self.params.get("dep", "t2")).lower() == "t1":
            spread = series1 - self.beta * series2
        else:
            spread = series2 - self.beta * series1

        mean = spread.mean()
        std = spread.std()

        if std == 0 or np.isnan(std):
            return {}


        zscore = (spread.iloc[-1] - mean) / std

        entry_z = float(self.params.get("entry_z", 2.0))
        exit_z = float(self.params.get("exit_z", 0.5))
        cost_z = float(self.params.get("cost_z", 0.5))
        min_hold_bars = int(self.params.get("min_hold_bars", 30))
        min_reentry_bars = int(self.params.get("min_reentry_bars", 30))
        pair_gross = float(self.params.get("pair_gross", 0.3))
        max_hold_bars = int(self.params.get("max_hold_bars", 0))
        tp_z = float(self.params.get("tp_z", 0.2))
        sl_z = float(self.params.get("sl_z", 3.5))



        trade_start = str(self.params.get("trade_start", "10:00"))
        trade_end = str(self.params.get("trade_end", "15:30"))

        try:
            et = curr_time.tz_convert("America/New_York")
            in_window = (et.strftime("%H:%M") >= trade_start) and (et.strftime("%H:%M") <= trade_end)
        except Exception:
            in_window = True



        min_spread_std = float(self.params.get("min_spread_std", 1e-6))
        min_corr = float(self.params.get("min_corr", 0.5))
        min_hl = int(self.params.get("min_half_life", 5))
        max_hl = int(self.params.get("max_half_life", 600))



        s1v = series1.dropna().values
        s2v = series2.dropna().values
        n_common = min(len(s1v), len(s2v))

        if n_common >= 2:
            a = s1v[-n_common:]
            b = s2v[-n_common:]
            if np.std(a) > 0 and np.std(b) > 0:
                corr = float(np.corrcoef(a, b)[0, 1])
            else:
                corr = np.nan
        else:
            corr = np.nan
        hl = self._estimate_half_life(spread)
        try:
            adf_p = adfuller(spread.dropna().values, maxlag=1, autolag=None)[1]
        except Exception:
            adf_p = 0.5

        filters_ok = (
            std >= min_spread_std and
            (not np.isnan(corr)) and corr >= min_corr and
            min_hl <= hl <= max_hl and
            adf_p <= float(self.params.get("adf_p_max", 0.2))
        )

        signals = {}


        if self.position == 0:  
            if not in_window:
                self._prev_z = zscore
                return {}
            if not filters_ok:
                self._prev_z = zscore
                return {}

            if self._last_exit_time is not None:
                t1_df = data_handler.get_latest_data(t1, window=max(lookback, min_reentry_bars+1))
                if t1_df is not None and len(t1_df.index) > 0 and self._last_exit_time in t1_df.index:
                    bars_since_exit = t1_df.index.get_loc(curr_time) - t1_df.index.get_loc(self._last_exit_time)
                    if bars_since_exit < min_reentry_bars:
                        self._prev_z = zscore
                        return {}

            k = max(0.0, min(1.0, pair_gross))
            denom = (1.0 + abs(self.beta)) if self.beta is not None else 2.0
            w1_long = k * (abs(self.beta) / denom)
            w2_long = k * (1.0 / denom)

            enter_short = False
            enter_long = False
            ent_hi = entry_z + cost_z
            ent_lo = -(entry_z + cost_z)

            if self._prev_z is None:
                enter_short = zscore > ent_hi
                enter_long = zscore < ent_lo
            else:
                enter_short = (self._prev_z <= ent_hi) and (zscore > ent_hi)
                enter_long = (self._prev_z >= ent_lo) and (zscore < ent_lo)

            if enter_short and self.position == 0:
                self.position = -1
                self._last_entry_time = curr_time
                self._entry_side = -1
                signals[t1] = {"target_weight": +w1_long}
                signals[t2] = {"target_weight": -w2_long}

            elif enter_long and self.position == 0:
                self.position = 1
                self._last_entry_time = curr_time
                self._entry_side = +1
                signals[t1] = {"target_weight": -w1_long}
                signals[t2] = {"target_weight": +w2_long}

        elif self.position != 0:
            if self._last_entry_time is not None:
                t1_df = data_handler.get_latest_data(t1, window=max(lookback, max(min_hold_bars, max_hold_bars)+1))


                if t1_df is not None and len(t1_df.index) > 0:
                    idx_now = t1_df.index.get_loc(curr_time) if curr_time in t1_df.index else len(t1_df.index)-1
                    idx_ent = t1_df.index.get_loc(self._last_entry_time) if self._last_entry_time in t1_df.index else 0
                    bars_since = max(0, idx_now - idx_ent)
                    tp_hit = (abs(zscore) <= tp_z and bars_since >= min_hold_bars)
                    sl_hit = ((self._entry_side == +1 and zscore <= -sl_z) or (self._entry_side == -1 and zscore >= +sl_z))
                    time_stop = (max_hold_bars > 0 and bars_since >= max_hold_bars)
                    exit_cond = (abs(zscore) < exit_z and bars_since >= min_hold_bars) or time_stop or tp_hit or sl_hit

                    if exit_cond:
                        self.position = 0
                        self._last_exit_time = curr_time
                        self._entry_side = 0
                        signals[t1] = {"target_weight": 0.0}
                        signals[t2] = {"target_weight": 0.0}
                else:
                    self.position = 0
                    self._last_exit_time = curr_time
                    self._entry_side = 0
                    signals[t1] = {"target_weight": 0.0}
                    signals[t2] = {"target_weight": 0.0}

        self._prev_z = zscore
        return signals


    def on_end(self):
        print("Pairs Trading Strategy run complete.")
