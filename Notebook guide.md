# Notebook guide

The notebook builds a strategic asset allocation (SAA) across five ETFs. It then fits a hidden Markov model (HMM) with an adaptation of the OACI-EM method proposed by "A. Allain, F. Kogelbauer, Anchored Identification of Market Regimes for Dynamic Asset Allocation", (https://arxiv.org/abs/2611.41189) to identify four market regimes with economically interpretable labels across monthly refits. The resulting regime scores inform return views, which Black–Litterman combines with a prior implied by the strategic portfolio to guide monthly tactical adjustments around the SAA weights.

## 1\. Data

The investable universe consists of SPY for US equities, SHY for short-term US Treasuries, IEF for intermediate-term US Treasuries, TLT for long-term US Treasuries, and IAU for gold. In particular, the notebook downloads adjusted closing prices for the ETFs and market indicators from Yahoo Finance and macroeconomic series from FRED. It uses SPY dates and the NYSE calendar to build a common trading index, keeps completed sessions, checks SPY for gaps, and computes daily simple ETF returns. A month enters the signal calendar once its last scheduled trading session is present in the data. The risk-free return accrues from the previous session's annualized three-month Treasury rate over the calendar days between sessions.

## 2\. Strategic asset allocation and the Markowitz efficient frontier

The notebook estimates annualized means and the covariance matrix from complete daily returns across the five ETFs in the strategic training sample. It uses these estimates to trace the constrained Markowitz efficient frontier, from the minimum-variance portfolio to the highest expected return available under the weight limits: each ETF has a minimum weight of 1%. SPY has a maximum of 60%, and each other ETF has a maximum of 25%. The SAA is the fully invested, long-only portfolio that maximizes mean–variance utility with risk aversion of 2.5.

## 3\. Backtest of the static portfolios

Starting in January 2019, the notebook simulates the SAA, a 60/40 benchmark with 60% in SPY and 40% in IEF, and a portfolio with equal weights across all five ETFs. Each starts invested at its target weights with a net asset value (NAV) of 1 at the last close before the backtest. The weights drift with daily returns and reset to their targets on the shared monthly execution calendar. The simulation charges asset-specific costs on the amounts bought and sold.

## 4\. Hidden Markov model



### 4.1 Input features



The monthly feature history starts at the first month with a complete set of observations. Each monthly observation is sampled at the last trading session of the month. A later month with missing features raises an error, which preserves the monthly spacing assumed by the HMM.

|Feature|Construction|
|-|-|
|US equity return|Monthly percentage return on the S\&P 500 Total Return Index (^SP500TR) by default. SPY is the ETF used for the equity position in the portfolio.|
|Change in the VIX|Percentage change in the VIX between month-end trading closes.|
|Change in the Baa spread|Monthly change in the FRED Baa corporate bond spread over the 10-year Treasury (BAA10Y), measured in percentage points.|
|Treasury return|Monthly percentage return on adjusted IEF prices by default.|
|Equity–Treasury correlation|The 63-session rolling correlation between daily equity log returns and a daily Treasury return proxy based on changes in the 10-year Treasury yield (DGS10). The value is sampled at month-end.|
|Change in breakeven inflation|Monthly change in the five-year breakeven inflation rate (T5YIE), measured in percentage points.|

On each trading day, FRED inputs use the latest observation dated that day or earlier. When the same-day observation is missing, the most recent earlier value carries forward. This alignment treats the observation date as the availability date.

The Treasury proxy uses a fixed duration of 7 to convert a rise in the 10-year yield into an estimated price decline. It adds carry based on the previous yield and the number of calendar days elapsed. This gives the model two complementary inputs. IEF's monthly return measures how the 7–10-year Treasury exposure performed. The rolling correlation captures how equities moved alongside the estimated bond-price response to changes in the 10-year yield.
The four states are:

* Deflationary Crisis. Equities weaken as volatility and credit spreads rise. Treasuries hold up, the equity–bond correlation is lower than usual, and breakeven inflation falls.
* Inflationary Bear. Equities and Treasuries both weaken as volatility and breakeven inflation rise. The equity–bond correlation is higher than usual, consistent with the two assets moving together.
* Expansion. Equities perform strongly, while volatility eases and credit spreads narrow.
* Fragile. Equities perform well even as volatility and credit spreads rise, pointing to financial stress beneath a resilient equity market.

Each state has a template describing the expected direction of its standardized features. A positive or negative sign indicates a feature expected to be above or below its recent norm. A zero leaves that coordinate without a template direction in the mean update and in the score adjustment.

Each feature is standardized against an exponentially weighted mean and standard deviation computed through the previous month. The notebook uses a 60-month span and requires 12 prior observations. The standard deviation is floored at $10^{-8}$, and standardized values are clipped to $\[-4,4]$ to limit the influence of extreme observations. The lagged statistics, exponential weighting, and clipping follow the approach in Allain and Kogelbauer’s *Anchored Identification of Market Regimes for Dynamic Asset Allocation*.



### 4.2 HMM training



A fresh fit starts by grouping the months into four clusters using K-means on the standardized features. K-means tries ten initial starting points and keeps the best clustering. The cluster centroids are the initial mean vectors. A one-to-one assignment pairs the centroids with the four regimes by minimizing the total squared Euclidean distance to the template vectors, with coordinates set to half the template signs. This follows the paper's approach of assigning economic labels at initialization. The state scale $\\tau\_k$ starts at 1 for each state and at 2 for Deflationary Crisis, giving that state a wider initial distribution. The initial state distribution assigns 0.25 to each state.

Historical anchors label selected months as examples of particular regimes. An anchor is eligible once its month is in the training window and at least 12 months have elapsed by the end of that window. During fitting, a hard anchor preserves the original log density of the designated state and sets the other states' log weights to negative infinity. A soft anchor adds a bonus to the designated state's log density and adjusts it toward a smoothed state probability of 90%, subject to a cap and an iteration limit. This procedure follows the HMM anchor treatment in Appendix F of the paper. The historical dates are listed in Table I.7.

The HMM evaluates the log emission density for every combination of month and state. The default emission distribution is multivariate Student-t with six degrees of freedom. Its diagonal scale for feature $j$ in state $k$ is $\\max(\\tau\_k v\_j, 10^{-3})$. The vector $v$ gives the relative dispersion across features, shared by all regimes, and $\\tau\_k$ controls the overall scale of regime $k$.

The forward pass calculates the filtered probability $P(z\_t=k\\mid x\_1,\\ldots,x\_t)$ for each month and state. It works in log space and uses the log-sum-exp identity to avoid numerical underflow. The forward–backward pass uses the entire training sequence to calculate the smoothed probability $P(z\_t=k\\mid x\_1,\\ldots,x\_T)$. This lets the fit use information from later months *within the training window* to interpret earlier months.

The model is estimated by iterating the expectation and parameter-update steps.

1. The expectation step uses the anchor-adjusted densities to compute smoothed state probabilities and expected counts for transitions between consecutive months.
2. The transition matrix $A$ is updated with those counts and the row-wise Dirichlet prior from Appendix B.2 of the paper. The initial state distribution is updated from the smoothed probabilities of the first observation.
3. The emission update estimates the regime means $\\mu\_k$, the state scales $\\tau\_k$, and the shared shape $v$. In the Student-$t$ model, observations far from a regime's center receive less weight. Active template coordinates are centered at ±0.50 standardized units to represent a moderate departure from recent norms. A shrinkage weight of 25 gives the template meaningful influence when a regime has limited effective data, while allowing the estimated mean to become more data-driven as evidence accumulates. These values are design choices for the six-feature model. The scale updates pool states where necessary so that Deflationary Crisis has a scale at least as large as every other state, following the paper. The fit then applies two bounds to the standardized Crisis means. The equity mean is at most $-0.50$, and the VIX-change mean is at least $+0.25$.

The fit stops when the log likelihood changes by less than $10^{-4}$ between iterations and the soft-anchor bonuses stay fixed, or when it reaches 200 iterations.

### 4.3 Monthly refits and forward views

Once at least 96 standardized months are available, the HMM refits each month on an expanding window that includes the month just completed. It starts from the last converged fit when one is available and selects the anchors eligible for the current training window. Otherwise it starts with a fresh initialization.

After each fit, the notebook filters the training history. For each month, it adjusts the four filtered probabilities according to how that month's features align with the regime templates, using a score adjustment strength of 0.4. The adjusted scores sum to 1. The notebook calculates an eight-month-span exponential moving average of the scores, including the current score, and blends 35% of the current score with 65% of its moving average. The adjustment and blend follow the scoring approach in the paper. The notebook applies them after estimation to build the trading signal. Multiplying the latest blended score by the transition matrix $A$ projects it one month ahead. The resulting four-component signal is recorded as $p\_{\\mathrm{BL}}$.

For each ETF, the notebook compounds daily returns between two consecutive monthly execution closes. The first execution day's return belongs to the previous allocation. The return for the new allocation starts on the following trading day and includes the day of the next execution.

A ridge regression estimates the next holding-period return of each ETF using all eligible historical pairs. The predictors are the four components of $p\_{\\mathrm{BL}}$ originally recorded at the first month's signal. The outcomes are the five ETF returns realized over the holding period that follows. A pair is eligible when its originating HMM fit converged, the holding period has ended by the current signal date, and all five returns are finite. The current score is then used to predict each ETF's return relative to its historical mean over those pairs. The link between a signal and its subsequent return follows the paper's timing idea. The notebook implements this relationship with ridge regression.

## 5\. Black–Litterman and the tactical backtest

At each eligible signal date, the notebook estimates a monthly covariance matrix $\\Sigma\_H$ for the five ETFs. It takes the latest 756 complete daily return observations, approximately three trading years, computes their covariance matrix, and multiplies it by 21 to approximate a monthly horizon.

The starting point is the implied return vector $\\Pi\_H = \\delta\\Sigma\_H w\_{\\mathrm{SAA}}$. Given the monthly covariance and the risk-aversion parameter $\\delta$, these expected returns make the SAA weights optimal under the mean–variance objective. Black–Litterman treats $\\Pi\_H$ as the prior mean, with prior uncertainty covariance $0.01\\Sigma\_H$.

Each asset gets an absolute return view. The view equals the asset's prior return plus 0.75 times the ridge forecast's deviation from its historical mean. Since each view refers to a single asset, the view matrix $P$ is the identity. Confidence is one minus the normalized entropy of $p\_{\\mathrm{BL}}$, bounded below by 0.10. A more concentrated regime score gives the views more weight. The view uncertainty matrix $\\Omega$ is diagonal, reflecting the assumption of uncorrelated view errors. Lower confidence increases the entries of $\\Omega$.

Black–Litterman combines the prior and the views to produce the posterior expected returns $\\mu\_{\\mathrm{BL},H}$ and the posterior covariance of uncertainty about those expected returns. The tactical optimizer uses $\\mu\_{\\mathrm{BL},H}$ for expected returns and the historical monthly covariance $\\Sigma\_H$ for portfolio risk. It maximizes mean–variance utility subject to full investment, long-only weights, and an asset-by-asset limit of 10 percentage points above or below the SAA weight. If the HMM fails to converge, the next scheduled rebalance targets the SAA weights.

When DO\_VALIDATION is enabled, the notebook compares a grid of template shrinkage strengths using a monthly walk-forward replay before 2019. It checks convergence, the economic meaning of the regime profiles, and net performance relative to a strategic portfolio estimated before the validation window. The final backtest uses the selected setting and can reuse its pre-2019 fitted models and archived scores.

The tactical backtest starts in January 2019 with the portfolio already invested at the SAA weights. The signal calculated on the last trading session of the month is executed at the close of the next trading session. The execution day's return accrues to the previous holdings. After deducting trading costs at that close, the simulator switches to the tactical target weights, which apply from the following session. The same execution calendar and cost model are used for the static portfolios.

## 6\. Results

The following results are obtained from the historical backtest implemented in the accompanying notebook. All portfolio returns are net of transaction costs.

### Portfolio performance

|Portfolio|CAGR|Volatility|Max DD|Sharpe|
|-|-:|-:|-:|-:|
|Equally weighted|6.48%|7.69%|-18.62%|0.4882|
|60/40|10.10%|11.48%|-21.19%|0.6513|
|SAA|11.21%|11.42%|-22.50%|0.7416|
|SAA+HMM|12.17%|11.18%|-20.56%|0.8323|

Volatility and Sharpe are annualized. Maximum drawdown is reported as a negative percentage.

### COVID crash and 2022

|Stress period|Portfolio|Return|Max drawdown|Recovery (days)|
|-|-|-:|-:|-:|
|COVID crash|Equally weighted|-3.40%|-9.47%|27|
|COVID crash|60/40|-18.43%|-18.66%|74|
|COVID crash|SAA|-14.13%|-16.66%|63|
|COVID crash|SAA+HMM|-11.26%|-14.91%|37|
|2022|Equally weighted|-14.00%|-18.55%|629|
|2022|60/40|-16.59%|-20.86%|496|
|2022|SAA|-16.96%|-22.41%|503|
|2022|SAA+HMM|-15.33%|-20.47%|503|

Recovery is measured in calendar days from the drawdown trough to the recovery of the prior peak.

### Regime consistency with feature templates

The analysis covers January 2014 to November 2026, starting with the first converged HMM refit. Each month is classified using the converged refit that includes it, and anchor months are excluded from the profiles.

**Deflationary Crisis** shows the most consistent financial profile. The S&P 500, VIX, and BAA spread have the expected mean signs in all four blocks. Treasury returns and equity–bond correlation align less consistently, particularly in 2022–2025.

**Expansion** shows modest alignment. Template adjustment improves the mean alignment of its features in the first two blocks. 

**Fragile** shows the expected equity strength, but VIX and BAA spread changes have the opposite mean signs in the first three blocks, even after template adjustment. This weakens its interpretation as equity strength accompanied by financial stress.

**Inflationary Bear** is absent from the first two blocks and occurs only once in each of the last two. Breakeven inflation moves in the expected direction in one of those two months, leaving too few observations to assess the consistency of the regime.


This project is intended for educational and research purposes only and does not constitute investment advice. Historical backtest results are not indicative of future performance.
