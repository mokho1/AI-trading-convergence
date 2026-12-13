## AI Trading Convergence and Portfolio Downside Risk
This project tests whether a trading convergence score learned from 20 simulated AI agents improves one-day 95% Value at Risk (VaR) forecasts and hedging decisions for a five-ETF portfolio.

## Reproduce the results
Run [backtest_hedge_clean.ipynb](./backtest_hedge_clean.ipynb) in Google Colab. It uses the saved models and simulation outputs, so you can skip training and simulation.
1. Download and extract the repository. Upload the complete project folder to Google Drive as MyDrive/MATH583_finalProject, keeping the original folder structure.
2. Open the notebook in Colab and select **Runtime → Run all**. Approve Google Drive access when prompted.
3. Review the VaR breach rates, quantile loss, portfolio drawdowns, and returns after trading costs.
The default risk budget is 0.01 (1%). To reproduce Figure 3 from the paper, set RISK_BUDGET = 0.015 (1.5%) before running all cells.
## Expected results
Across 976 paired forecasts from January 2023 through November 2026, the baseline recorded 77 breaches (7.89%) and the convergence-aware model recorded 43 (4.41%). The effect on portfolio drawdowns varied by hedging rule.
