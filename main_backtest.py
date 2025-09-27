import pandas as pd
from data_handler import DataHandler
from strategy import Strategy
from portfolio_manager import Portfolio
from execution import ExecutionHandler
from backtest_engine import BacktestEngine

def main():
    dh = DataHandler(
        data_dir="data",
        symbols=["GOOGL", "AMZN"], 
        start_date="2024-09-03",
        end_date="2025-08-29",
        interval="1m"
    )

    df = pd.read_csv("/Users/anuradharau/BackTester Improved/Back_Tester/data/aligned_5stocks_1m.csv", parse_dates=["date"])
    df = df.rename(columns={"date": "Date"}).set_index("Date")


    for symbol in ["GOOGL", "AMZN"]:
        close_series = df[symbol]

        subdf = pd.DataFrame(index=df.index)
        subdf["Open"] = close_series
        subdf["High"] = close_series
        subdf["Low"] = close_series
        subdf["Close"] = close_series 
  
        subdf["Volume"] = 1_000_000.0
        dh.raw_data[symbol] = subdf

    dh.preprocess()

    strat = Strategy(params={
        "warmup_bars": 60,
        "lookback": 200,
        "entry_z": 2.0,
        "exit_z": 0.8, 
        "rolling_beta": True,
        "beta_lookback": 200,
        "min_hold_bars": 30,
        "use_syn": True
    })


    port = Portfolio(
        initial_cash=100_000.0,
        max_leverage=1.0,
        max_pos_weight=0.15,
        min_cash_pct=0.0,
        lot_size=1,
        rebalance_band=0.04,
        min_trade_notional=1000.0
    )


    execs = ExecutionHandler(
        slippage_bps=0.0,
        spread_bps=0.0,
        vol_coeff=0.0,
        impact_coeff=0.0,
        adv_window=20,
        latency_bars=1,
        max_participation=None,
        allow_partial=True,
        fees_per_share=0.0,
        fees_bps=0.0
    )


    engine = BacktestEngine(
        data_handler=dh,
        strategy=strat,
        portfolio_manager=port,
        execution_handler=execs,
        start_date="2024-09-03",
        end_date="2025-08-29",
        progress_every=250
    )

    results = engine.run()

    perf = results["performance"]
    print("\n=== Performance Summary ===")
    for k, v in perf.items():
        print(f"{k:>15}: {v}")
    print("===========================\n")

    results["orders"].to_csv("orders.csv", index=False)
    results["trades"].to_csv("trades.csv", index=False)
    results["equity"].to_csv("equity.csv")

if __name__ == "__main__":
    main()
