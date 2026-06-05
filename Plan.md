Product Requirement Document (PRD) & Research Spec
1. Executive Summary & Core Objectives
The objective is to build a high-performance, mathematically rigorous Statistical Arbitrage (Pairs Trading) Backtester in Python. The system will ingest raw intraday equity data, identify stable cointegrated relationships, model their mean-reverting dynamics using stochastic calculus, and execute an event-driven backtest that strictly accounts for market frictions and statistical biases.
Core Metrics & Performance Targets
Computational Speed: Vectorized event-driven engine capable of replaying ≥10,000,000 tick events in under 4 seconds.
Statistical Rigor: Zero data-snooping/look-ahead bias; explicit multiple-testing corrections across all searched parameters.
Execution Realism: Integrated market friction models (slippage, borrow costs, tiered commissions) to eliminate phantom profits.
2. Quantitative Research & Mathematical Framework
The strategy relies on finding pairs of assets whose linear combination forms a stationary, mean-reverting spread.
Phase A: Pair Identification & Cointegration Testing
Instead of arbitrarily picking pairs, you will implement a two-step statistical screening pipeline:
Engle-Granger Two-Step Method:
For two stock price series X 
t
​	
  and Y 
t
​	
 , estimate the long-term equilibrium relationship via OLS regression:
Y 
t
​	
 =βX 
t
​	
 +α+ϵ 
t
​	
 
Extract the residuals (the spread): ϵ 
t
​	
 =Y 
t
​	
 −βX 
t
​	
 −α.
Stationarity Verification:
Run an Augmented Dickey-Fuller (ADF) test on the residuals ϵ 
t
​	
 .
Retain pairs only if the null hypothesis of a unit root is rejected at the p<0.05 significance level.
Phase B: Modeling Spread Dynamics (The Ornstein-Uhlenbeck Process)
Once a stationary spread is identified, model its continuous-time mean-reversion behavior using an Ornstein-Uhlenbeck (OU) stochastic differential equation:
dX 
t
​	
 =θ(μ−X 
t
​	
 )dt+σdW 
t
​	
 
Where:
θ is the speed of mean reversion.
μ is the long-term mean of the spread.
σ is the historical volatility.
dW 
t
​	
  is a standard Brownian motion increment.
Parameter Estimation & Strategy Optimization
Using Maximum Likelihood Estimation (MLE) via statsmodels or direct analytical optimization, fit the discrete-time equivalent of the OU process (AR(1) model) to your historical training data to extract these parameters.
Half-Life of Mean Reversion (t 
1/2
​	
 ): Calculate this explicitly to determine your average holding period and ensure you aren't trapped in stagnant trades:
t 
1/2
​	
 = 
θ
ln(2)
​	
 
Optimal Entry/Exit Signals: Derive trading thresholds based on the spread's historical volatility z-scores. Rather than guessing "enter at ±2 standard deviations," use the derived θ and σ to analytically optimize entry and exit levels that maximize the expected profit per unit of time.
3. System Architecture & Engineering Specifications
To convince an interviewer your backtest is robust, you must separate it into a distinct Research Pipeline and an Execution Sandbox.
[ Raw Intraday Tick Data ]
           │
           ▼
┌──────────────────────────────────────┐
│  Research Pipeline (In-Sample)       │
│  - Engle-Granger Cointegration       │
│  - MLE Fitting of OU Parameters      │
└──────────────────────────────────────┘
           │
           ▼ (Outputs: Cointegrated Pairs & Trading Thresholds)
┌──────────────────────────────────────┐
│  Vectorized Event-Driven Simulator   │ ◄── Out-of-Sample Walk-Forward
└──────────────────────────────────────┘
           │
           ├──► Market Friction Engine (Slippage, Borrow, Commissions)
           └──► Risk Management Module (Stop-loss, Dynamic Rebalancing)
Component A: The Vectorized Event-Driven Backtester
A pure row-by-row for-loop in Python over 10M rows will take minutes and kill your iteration speed. A pure vectorized matrix operation (pandas .shift()) will introduce look-ahead bias if your execution logic relies on path-dependent state (e.g., trailing stops or position sizing).
The Solution: Build a hybridized, vectorized event-driven loop utilizing NumPy arrays. Pre-compute all mathematical signals and state-independent indicators across the entire time series array at once. Then, pass these pre-computed primitive arrays into a lightweight execution loop optimized with Numba (JIT compilation to C-level machine code) or heavily vectorized array masks to handle path-dependent execution states.
Component B: Microstructure & Execution Realism
Phantom alpha dies when it hits real-world costs. Your backtester must explicitly implement:
Linear Slippage & Bid-Ask Spread Modeling: Assume executions happen at the adverse side of the spread, or pass a penalty function scaling with the size of your trade relative to average daily volume (ADV).
Short-Selling Costs (Locate & Borrow Fees): StatArb requires shorting one leg of the pair. Account for annualized borrow rates (e.g., 2% to 15% for hard-to-borrow names) accrued daily.
Tiered Commissions: Implement realistic broker execution charges (e.g., $0.005 per share) rather than assuming free trading.
4. Addressing Statistical Flaws (The "Alpha" Killer)
This section is what separates a student project from a institutional-grade quant system. You must prove you actively defended against data mining.
1. Data Snooping & The Multiple Testing Problem
If you test 500 different parameter combinations (different entry z-scores, exit points, stop-losses), some configurations will look incredibly profitable purely by random chance.
The Fix: Apply the Bonferroni Correction or the Benjamini-Hochberg False Discovery Rate (FDR) procedure. If your target significance level is α=0.05 and you test N=500 strategy configurations, your adjusted alpha threshold for accepting a strategy configuration drops to:
α 
adj
​	
 = 
500
0.05
​	
 =0.0001
Only signals meeting this adjusted confidence interval are retained.
2. Walk-Forward (Out-of-Sample) Validation
To eliminate overfitting, use a rolling Walk-Forward Efficiency framework:
In-Sample (Train): Fit your cointegration matrices and OU parameters on a 1-year rolling window.
Out-of-Sample (Test): Run the backtest on the subsequent 3-month window using only the parameters derived from the prior train window. Forward-shift the windows and repeat.
5. Implementation Roadmap (4-Week Plan)
Week 1: Data Pipeline & Cointegration Screening
Deliverables: Robust ingestion of high-frequency intraday data, data cleaning routines (handling missing ticks, corporate actions, alignment), and statistical screening.
Tasks: Build the automated Engle-Granger pipeline using statsmodels. Generate a matrix of cointegrated stock pairs from your raw equity universes.
Week 2: Stochastic Modeling (OU Fitting)
Deliverables: Maximum Likelihood Estimation script for modeling spreads.
Tasks: Implement the mathematical conversion of the continuous-time OU process into an analytical MLE solver. Output the mean-reversion speed (θ), long-term mean (μ), and calculate half-lives for all passing pairs.
Week 3: High-Performance Engine Construction
Deliverables: High-speed vectorized/JIT-compiled backtesting engine.
Tasks: Write the state-independent signal vectorization layer. Integrate the execution logic loop, implementing strict path-dependent transaction tracking, cash balances, short accounting, and execution penalties (slippage/commissions).
Week 4: Multi-Testing Adjustments & Performance Analytics
Deliverables: Statistical correction suite and institutional risk metrics reporting.
Tasks: Run multi-parameter sweeps across your pairs. Apply the Bonferroni correction to prune false positive parameters. Calculate your comprehensive post-friction performance metrics: Out-of-Sample Sharpe Ratio, Sortino Ratio, Maximum Drawdown, and Strategy Decay curves.
6. Interview Strategy: How to Out-Quant Your Interviewer
When discussing this project with top-tier Quant Researchers, they will try to find where you cut corners. Be ready to deploy these defenses:
How did you prevent look-ahead bias in your Z-score calculations?
The Answer: "I avoided calculating rolling z-scores using the entire dataset's standard deviation. Instead, the mean and standard deviation used to normalize the spread at time t were strictly derived ex-ante from the parameter estimation in the previous in-sample training window, completely preventing data leakage from the future."
What happens to your cointegrated pairs during a market crash (regime shift)?
The Answer: "Historical cointegration frequently breaks down during market crises due to systemic deleveraging or idiosyncratic structural changes. To mitigate this risk, I implemented an automated tracking filter: if a pair's spread deviates past a certain extreme threshold (e.g., ±5 standard deviations) or fails a rolling ADF test over a short lookback, the backtester flags a regime break, halts new entries, and gracefully liquidates the position to minimize drawdown."
Why did you choose the Engle-Granger method over the Johansen test?
The Answer: "The Engle-Granger method is highly efficient and intuitive for asset pairs (two-variable systems). If I were expanding the strategy to multi-asset baskets or index-arbitrage where simultaneous cointegration across three or more assets is required, I would pivot to the Johansen test, as it allows for multiple cointegrating vectors and avoids the arbitrary choice of which asset to use as the dependent variable in the initial OLS step."