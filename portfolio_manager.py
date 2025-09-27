import numpy as np 
import pandas as pd 
from collections import defaultdict
import math
import uuid
from typing import List , Dict, Optional, Any
from data_handler import DataHandler
from risk import historical_var, parametric_var, expected_shortfall

class Portfolio(): 
    def __init__(self, 
                 initial_cash = 100_000.0, 
                 max_leverage = 1.0, 
                 max_pos_weight = 0.15, 
                 min_cash_pct = 0.00, 
                 lot_size = 1,
                 rebalance_band = 0.03,
                 min_trade_notional = 500.0):

    
        self.initial_cash = float(initial_cash)
        self.max_leverage = float(max_leverage)
        self.max_pos_weight= float(max_pos_weight)
        self.min_cash_pct = float(min_cash_pct)
        self.lot_size = int(lot_size)
        self.rebalance_band = float(rebalance_band)
        self.min_trade_notional = float(min_trade_notional)


        self.cash = float(self.initial_cash)
        self.positions = defaultdict(int)
        self.avg_prices = defaultdict(float)
        self.target_weights = {}

        #HAVE TO BE REMOVED
        self.last_orders = []
        self.last_trades = []


        self.order_log: List[Dict] = []
        self.trade_log: List[Dict] = []
    

    
    def reset(self): 
        self.cash = float(self.initial_cash)
        self.positions.clear()
        self.avg_prices.clear()
        self.target_weights = {}

        #HAVE TO BE REMOVED
        self.last_orders = []
        self.last_trades = []

        self.order_log = []
        self.trade_log = []


    
    def take_signals(self, signals: Dict, curr_time: pd.Timestamp, data_handler: DataHandler) -> None: 
        # universe = data_handler.get_universe() or []
        universe = [s for s in data_handler.get_universe() if data_handler.is_symbol_live(s)]
        prices = {s: data_handler.get_latest_price(s) for s in universe}
        prices = {s: p for s, p in prices.items() if p is not None and p > 0}

        filtered_symb_ls = []
        for s in prices.keys(): 
            meta = data_handler.get_metadata(s)
            if meta['status'] == 'active': 
                filtered_symb_ls.append(s)

        raw = {s: float(signals.get(s, {}).get('target_weight', 0.0)) for s in filtered_symb_ls}

        capped = {s:max(-self.max_pos_weight, min(self.max_pos_weight, w)) for s, w in raw.items()} 

        gross = sum(abs(w) for w in capped.values())
        scale = 1.0 if gross==0 else min(1.0, self.max_leverage / gross)
        scaled = {s: w * scale for s, w in capped.items()}

        if self.min_cash_pct > 0.0 and self.min_cash_pct< 1.0: 
            scaled= {s: w*(1.0-self.min_cash_pct) for s, w in scaled.items()}

        self.target_weights = scaled


    def generate_orders(self, curr_time: pd.Timestamp, data_handler: DataHandler) -> List[Dict]: 
        # universe = data_handler.get_universe() or []
        universe = [s for s in data_handler.get_universe() if data_handler.is_symbol_live(s)]
        prices = {s: data_handler.get_latest_price(s) for s in universe}
        prices = {s: p for s, p in prices.items() if p is not None and p > 0}

        portfolio_val = self.get_portfolio_value(curr_time, data_handler)

        desired_shares: Dict[str, int] = {}
        for s, w in self.target_weights.items(): 
            if s not in prices: 
                continue
            # apply no-trade band around current weight
            current_dollar = (self.positions.get(s, 0) * prices[s])
            current_weight = 0.0 if portfolio_val == 0 else current_dollar / portfolio_val
            if abs(w - current_weight) < self.rebalance_band:
                continue
            target_dollar = portfolio_val * w
            sh = target_dollar /prices[s]
            sh = int(math.floor(sh/self.lot_size+0.5)) * self.lot_size
            desired_shares[s] = sh


        orders = []
        for s, tgt in desired_shares.items():
            cur = self.positions.get(s, 0)
            delta = tgt-cur
            if delta == 0: 
                continue
            side = 'BUY' if delta > 0 else 'SELL'
            qty = abs(int(delta))
            # skip tiny trades by notional to avoid churn
            if s in prices:
                if (qty * float(prices[s])) < self.min_trade_notional:
                    continue
            orders.append({
                "order_id": str(uuid.uuid4()),
                "time": curr_time,
                "symbol": s,
                "side": side,
                "qty": qty,
                "type": "MKT",            
                "limit_price": None
            })


        for s in list(self.positions.keys()):
            if (s not in self.target_weights or data_handler.get_metadata(s)['status'] !='active' and  self.positions[s] !=0 and s in prices): 
                cur = self.positions[s]
                side = 'SELL' if cur > 0 else 'BUY'
                orders.append({
                     "order_id": str(uuid.uuid4()),
                    "time": curr_time,
                    "symbol": s,
                    "side": side,
                    "qty": abs(int(cur)),
                    "type": "MKT",
                    "limit_price": None
                })

        self.order_log.extend(orders)
        return orders
    

    def apply_fills(self, trades: List[Dict], current_time:pd.Timestamp) -> None:
        if not trades:
            return 
        
        #HAVE TO BE REMOVED
        # self.last_trades = trades or []

        for t in trades:
            s = t["symbol"]
            side = t["side"].upper()
            qty = int(t["qty"])
            fill = float(t["price"])
            fee = float(t.get("fees", 0.0))

            if qty <= 0 or fill <= 0:
                continue


            notional = qty * fill

            if side == "BUY":
                self.cash -= (notional + fee)
                new_pos = self.positions[s] + qty


                if self.positions[s] >= 0: 
                    total_cost = self.avg_prices[s] * max(self.positions[s], 0) + notional
                    total_sh = max(self.positions[s], 0) + qty
                    self.avg_prices[s] = (total_cost / total_sh) if total_sh > 0 else 0.0

                self.positions[s] = new_pos

            elif side == "SELL":
                self.cash += (notional - fee)
                new_pos = self.positions[s] - qty
                
                if new_pos < 0:
                    self.avg_prices[s] = fill
                self.positions[s] = new_pos

            t = dict(t)
            self.trade_log.append(t)






    def get_portfolio_value(self, curr_time: pd.Timestamp, data_handler: DataHandler) -> float:

        val = self.cash
        for s, sh in self.positions.items():
            price = data_handler.get_latest_price(s)
            if price is None or price <= 0: 
                continue
            val += sh * price
        return float(val)
    



    def get_returns_series(self, data_handler: DataHandler) -> pd.Series:

        values = []
        idx = []
        for t in data_handler.master_index: 
            v = self.get_portfolio_value(t, data_handler)
            values.append(v)
            idx.append(t)   
        s = pd.Series(values, index=idx)

        return s.pct_change().dropna()
    

    def risk_report(self, data_handler: DataHandler, alpha: float = 0.05) -> Dict[str, float]:
        returns = self.get_returns_series(data_handler)
        return {
            'VaR_Historical': historical_var(returns, alpha = alpha), 
            'ES_Historical': expected_shortfall(returns, alpha=alpha)
        }

    def get_target_weights(self) -> Dict[str, float]:
        return dict(self.target_weights)
    

    def get_positions(self) -> Dict[str, int]:
        return dict(self.positions)

    def get_cash(self) -> float:
        return float(self.cash)



