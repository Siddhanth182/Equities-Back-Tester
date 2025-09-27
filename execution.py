import random
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
from data_handler import DataHandler


class ExecutionHandler: 
    def __init__(self,
                 slippage_bps=2.0, 
                 spread_bps=2.0,
                 vol_coeff=0.5,
                 impact_coeff=0.1, 
                 adv_window=20, 
                 latency_bars=0, 
                 max_participation=0.1, 
                 allow_partial=False, 
                 rng_seed=42,
                 fees_per_share=0.0,
                 fees_bps=0.1):
        self.slippage_bps = float(slippage_bps)
        self.spread_bps = float(spread_bps)
        self.vol_coeff = float(vol_coeff)
        self.impact_coeff = float(impact_coeff)
        self.adv_window = int(adv_window)
        self.latency_bars = int(latency_bars)
        self.max_participation = None if max_participation is None else float(max_participation)
        self.allow_partial = bool(allow_partial)
        self.rng = np.random.RandomState(rng_seed)
        self.fees_per_share = float(fees_per_share)
        self.fees_bps = float(fees_bps)



    def _latency_price(self, symbol: str, curr_time: pd.Timestamp, data_handler: DataHandler) -> float:
        if self.latency_bars <=0: 
            return data_handler.get_latest_price(symbol)
        
        df = data_handler.get_latest_data(symbol, window=self.latency_bars+1)
        if df is None or len(df) < self.latency_bars + 1:
            return data_handler.get_latest_price(symbol)
        
        idx = max(0, len(df) - self.latency_bars - 1)
        return float(df['Close'].iloc[idx])



    def _recent_vol(self, symbol: str, data_handler: DataHandler, window: int) -> float: 
        df = data_handler.get_latest_data(symbol, window=window)
        if df is None or len(df) < window:
            return 0.0
        return float(np.std(df['Close'].pct_change()) or 0.0)
    



    def _adv(self, symbol: str, data_handler: DataHandler, window: int) -> Optional[float]:
        df = data_handler.get_latest_data(symbol, window=window)
        if df is None or len(df) < window:
            return None 
        adv = float(df['Volume'].tail(window).mean() or 0.0)
        return adv if adv > 0 else None
    


    def _fill_price(self, side:str , ref_pr,symbol: str, qtf_fill: int, data_handler: DataHandler) -> float: 
        half_spread:float = (self.spread_bps * 0.5)/ 1e4
        base_slip:float = self.slippage_bps / 1e4
        jitter:float = self.rng.uniform(-0.2, 0.2) * half_spread
        vol_slip: float= self.vol_coeff * self._recent_vol(symbol, data_handler, max(10, self.adv_window))

        impact: float = 0.0
        adv = self._adv(symbol, data_handler, self.adv_window)

        if adv and adv>0: 
            part = min(1.0, float(qtf_fill)/ float(adv))
            impact = self .impact_coeff * np.sqrt(part)
        
        slip_total: float = max(0.0, base_slip + vol_slip + impact + half_spread + jitter)

        if side == "BUY": 
            exec_pr = ref_pr * (1.0 + slip_total)
        else: 
            exec_pr = ref_pr * max(1e-8, (1.0 - slip_total))

        return max(1e-8, float(exec_pr))
    

    

    def _cap_by_participation(self, symbol: str, qty_req:int, data_handler:DataHandler) -> Tuple[int, Optional[int]]:
        adv = self._adv(symbol, data_handler, self.adv_window)
        if adv is None or adv <=0 or self.max_participation is None: 
            return int(qty_req), None 
        
        cap = max(1, int(self.max_participation * adv))
        if self.allow_partial: 
            return int(min(qty_req, cap)), int(cap)
        
        return (int(qty_req), int(cap)) if qty_req <= cap else (0, int(cap))
    

    def _fees(self, qty_fill: int, exec_price: float)-> float:
        notional = float(qty_fill) * float(exec_price)
        return float(self.fees_per_share * qty_fill + (self.fees_bps / 1e4) * notional)

    
    def fill_orders(self, orders: List[Dict[str, Any]], curr_time: pd.Timestamp, data_handler: DataHandler)-> List[Dict[str, Any]]:
        trades: List[Dict[str, Any]] = []

        if not orders:
            return trades
        
        for o in orders: 
            if not isinstance(o, dict): 
                continue

            s: Optional[str] = o.get("symbol")
            qty_req: int = int(o.get('qty'))
            side: str = str(o.get('side', '')).upper()
            if side not in ('BUY', 'SELL') or qty_req <=0 or s is None: 
                continue
            


            #check metadata
            meta: Dict[str, Any] = data_handler.get_metadata(s)
            if meta.get('status') !='active': 
                continue
            

            ref_pr: Optional[float] = self._latency_price(s, curr_time, data_handler)
            if ref_pr is None or ref_pr <=0: 
                continue


            o_type: str = str(o.get('type', 'MKT')).upper()
            if o_type == 'LMT': 
                limit_val = o.get('limit_price', None)
                if limit_val is None: 
                    continue
                try:
                    limit_val = float(limit_val)

                except(TypeError, ValueError):
                    continue

                if side == 'BUY' and ref_pr > limit_val:
                    continue

                if side == 'SELL' and ref_pr < limit_val: 
                    continue


            qty_fill, _cap = self._cap_by_participation(s, qty_req, data_handler)
            if qty_fill == 0: 
                continue

            exec_price: float = self._fill_price(side, ref_pr,s,qty_fill, data_handler)
            fees: float = self._fees(qty_fill, exec_price)

            trades.append({
                'order_id': o['order_id'],
                'time': curr_time,
                'symbol': s,
                'side': side,
                'qty': int(qty_fill),
                'price': float(exec_price),
                'fees': float(fees)
            })
        return trades
    

    def execute_orders(self, symbol: str, orders:List[Dict[str, Any]], data_handler: DataHandler, curr_time:pd.Timestamp) -> List[Dict[str, Any]]:
        sym_orders = [o for o in (orders or []) if o.get('symbol') == symbol]
        return self.fill_orders(sym_orders, curr_time, data_handler)
    


    



               
    





