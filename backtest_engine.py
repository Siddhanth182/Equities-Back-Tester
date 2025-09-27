import numpy as np 
import pandas as pd 
from data_handler import DataHandler
from strategy import Strategy
from portfolio_manager import Portfolio
from execution import ExecutionHandler
import uuid 
from typing import Optional, Any, Dict, List, Tuple


class BacktestEngine:
    def __init__(self,
                 data_handler: DataHandler,
                 strategy: Strategy,
                 portfolio_manager: Portfolio,
                 execution_handler: ExecutionHandler,
                 start_date: Optional[str]= None ,
                 end_date: Optional[str] = None,
                 progress_every: int = 500):
        self.data_handler = data_handler
        self.strategy = strategy
        self.portfolio_manager = portfolio_manager
        self.execution_handler = execution_handler

        self.start = pd.Timestamp(start_date, tz="UTC") if start_date is not None else None
        self.end   = pd.Timestamp(end_date, tz="UTC") if end_date is not None else None

        self.progress_every = int(progress_every)

        self.order_log:List[Dict[str, Any]] = []
        self.trades_log: List[Dict[str, Any]] = []
        self.equity_log: List[Dict[str, Any]] = []
        self._peak_nav: Optional[float] = None

    

    def run(self) -> Dict[str, Any]: 
        self._validate_inputs()

        if hasattr(self.strategy, 'start'): 
            self.strategy.start(self.data_handler)

        idx = self._slice_master_idx(self.data_handler.master_index, self.start, self.end)

        for i, ts in enumerate(idx): 
            # self.data_handler.update_time_index(ts)
            #CODE CHANGE
            self.data_handler.update_data(ts)
            signals = self._safe_generate_signals(ts)
            self.portfolio_manager.take_signals(signals, ts, self.data_handler)
            orders = self.portfolio_manager.generate_orders(ts, self.data_handler)

            for o in orders: 
                o.setdefault('order_id',str(uuid.uuid4()))
                o.setdefault('time', ts)

            self.order_log.extend([dict(o) for o in orders])
            trades = self.execution_handler.fill_orders(orders, ts, self.data_handler)
            self.portfolio_manager.apply_fills(trades, ts)
            self.trades_log.extend([dict(t) for  t in trades])
            snap = self._snapshot_equity(ts)
            self.equity_log.append(snap)

            if self.progress_every and (i % self.progress_every == 0): 
                self._print_progress(i, len(idx), snap)

        return self._finalize_results()



    def _validate_inputs(self) -> None: 
        if not hasattr(self.data_handler,'master_index') or self.data_handler.master_index is None: 
            raise RuntimeError("DataHandler.master_index not built as yet or is None")
        
        if len(self.data_handler.master_index) == 0: 
            raise RuntimeError("DataHandler master_index empty - no data to run backtest on")
        
        if not hasattr(self.portfolio_manager, 'initial_cash'): 
            raise RuntimeError('Portfolio missing initial invested cash. Portfolio value is currently 0')
        

        

    def _slice_master_idx(self, idx:pd.DatetimeIndex, start: Optional[pd.Timestamp], end: Optional[pd.Timestamp]) -> pd.DatetimeIndex:
        if start is None or end is None: 
            return idx
        start = start or idx[0]
        end = end or idx[-1]

        return idx[(idx >= start) & (idx <= end)]
    

    
    def _safe_generate_signals(self, curr_time: pd.Timestamp) -> Dict[str, Any]:
        if hasattr(self.strategy, 'generate_signal'): 
            signal = self.strategy.generate_signal(curr_time, self.data_handler)
            if isinstance(signal, dict):
                return signal
        return {}


    def _snapshot_equity(self, curr_time: pd.Timestamp) -> Dict[str, Any]:
        universe = self.data_handler.get_universe() or []
        prices = {s: self.data_handler.get_latest_price(s) for s in universe}
        prices = {s: p for s, p in prices.items() if p is not None and p > 0}

        pos = getattr(self.portfolio_manager, 'positions', {}) or {}
        cash = getattr(self.portfolio_manager, "cash", 0.0) or 0.0

        # Current Position Value 
        pos_val = 0.0

        # Current Cash + Position Value

        # Total capital out in the Market
        gross_exposure = 0.0

        # How much of your money is exposed to the market[Risk Measure]
        net_exposure = 0.0

        for s, qty in pos.items(): 
            if s in prices: 
                pr = prices[s]
                if  pr is None: 
                    continue
                value = float(qty) * float(pr)
                pos_val += value
                gross_exposure += abs(value)
                net_exposure += value

        nav = cash + pos_val

        # Drawdown: 
        if self._peak_nav is None: 
            self._peak_nav = nav
        else: 
            self._peak_nav = max(self._peak_nav, nav)

        dd = 0.0 if self._peak_nav == 0 else (self._peak_nav - nav) / self._peak_nav

        snap_shot = {
            'time': curr_time,
            'cash': cash, 
            'position_value': pos_val,
            'net_asset_value': nav,
            'gross_exposure': gross_exposure,
            'net_exposure': net_exposure,
            'drawdown': dd
        }

        return snap_shot
    
    def _print_progress(self, i: int, n: int, snap: Dict[str, Any]) -> None: 
        pct = 100.0 * i/ max(1, n-1)
        nav = snap.get('net_asset_value', 0.0)
        dd = snap.get('drawdown', 0.0)
        # higher precision DD to reveal small changes
        print(f"[{i:>7}/{n}] {pct:5.1f}%  NAV={nav:,.2f}  DD={dd:6.4%}")



    def _finalize_results(self) -> Dict[str, Any]:
        orders_df = pd.DataFrame(self.order_log) if self.order_log else pd.DataFrame()
        trades_df = pd.DataFrame(self.trades_log) if self.trades_log else pd.DataFrame()
        equity_df = pd.DataFrame(self.equity_log) if self.equity_log else pd.DataFrame()


        order_cols = ['order_id',"time","symbol","side","qty","type","limit_price",'price']
        trade_cols = ['time', 'order_id', 'symbol', 'side', 'qty', 'price', 'fees']
        equity_cols = ['time', 'cash', 'position_value', 'net_asset_value', 'gross_exposure', 'net_exposure', 'drawdown']

        orders_df = self._normalise_df(orders_df, order_cols, default = {'type': 'MKT','limit_price': None, 'price': None})
        trades_df = self._normalise_df(trades_df, trade_cols, default={'fees': 0.0})
        equity_df = self._normalise_df(equity_df, equity_cols)


        # for c in ("qty",):
        #     if c in orders_df.columns and not orders_df.empty:
        #         orders_df[c] = pd.to_numeric(orders_df[c], errors="coerce").fillna(0).astype(int)
        # for c in ("price", "limit_price"):
        #     if c in orders_df.columns and not orders_df.empty:
        #         orders_df[c] = pd.to_numeric(orders_df[c], errors="coerce")
        # if not trades_df.empty:
        #     for c in ("qty",):
        #         trades_df[c] = pd.to_numeric(trades_df[c], errors="coerce").fillna(0).astype(int)
        #     for c in ("price", "fees"):
        #         trades_df[c] = pd.to_numeric(trades_df[c], errors="coerce").fillna(0.0)


        if 'time' in orders_df.columns and not orders_df.empty:
            orders_df = orders_df.sort_values('time').reset_index(drop=True)
        if 'time' in trades_df.columns and not trades_df.empty:
            trades_df = trades_df.sort_values('time').reset_index(drop=True)
        if 'time' in equity_df.columns and not equity_df.empty:
            equity_df = equity_df.sort_values('time').reset_index(drop=True).set_index('time')  


        performance = self._compute_performance(equity_df)
        # Diagnostics
        diagnostics = {}
        try:
            if not trades_df.empty:
                trades_df['notional'] = trades_df['qty'].astype(float) * trades_df['price'].astype(float)
                total_turnover = float(trades_df['notional'].abs().sum())
                avg_nav = float(equity_df['net_asset_value'].astype(float).mean()) if not equity_df.empty else 1.0
                diagnostics['turnover_nav'] = float(total_turnover / max(1e-8, avg_nav))
                diagnostics['trades'] = int(len(trades_df))
                diagnostics['avg_trade_notional'] = float(trades_df['notional'].abs().mean())
        except Exception:
            pass

        results = {'performance': performance, 
                   'orders': orders_df,
                   'trades': trades_df,
                   'equity': equity_df,
                   'diagnostics': diagnostics}

        return results
    
    def _normalise_df(self, df: pd.DataFrame, columns: List[str], default: Optional[Dict[str, Any]]=None) -> pd.DataFrame:
        default = default or {}
        if df is None or df.empty: 
            output = pd.DataFrame(columns = columns)
            return output
        for c in columns: 
            if c not in df.columns: 
                df[c] = default.get(c, None)


        extra_cols = [c for c in df.columns if c not in columns]
        df = df[columns + extra_cols]
        return df
    

    def _compute_performance(self, equity_df: pd.DataFrame) -> Dict[str, Any]:
        if equity_df is None or len(equity_df) == 0:
            return {}

        nav = equity_df["net_asset_value"].astype(float)
        daily_nav = nav.resample("1D").last().dropna()
        daily_ret = daily_nav.pct_change().dropna()

        mean = daily_ret.mean()
        std  = daily_ret.std(ddof=1)
        sharpe = 0.0 if std == 0 else (mean / std) * np.sqrt(252*390)
        # sharpe = 0.0 if std == 0 else (mean / std) * np.sqrt(252*390)

        peak = daily_nav.cummax()
        dd_series = daily_nav / peak - 1.0
        max_dd = dd_series.min() if len(dd_series) else 0.0

        total_return = (daily_nav.iloc[-1] / daily_nav.iloc[0] - 1.0) if len(daily_nav) > 1 else 0.0

        return {
            "bars": int(len(equity_df)),
            "days": int(len(daily_nav)),
            "total_return": float(total_return),
            "sharpe_ratio": float(sharpe),
            "max_drawdown": float(max_dd),
        }



    
        








                















    







