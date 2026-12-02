# Group 16 Hedging Competition Strategy — Detailed Technical Guide

**Course:** Computational Finance 2025/2026 — Calibration and Hedging Lab (Politecnico di Milano, Group 16)  
**Reference Implementation:** [`Federico/codice/`](Federico/codice/) (Version **v2.1**, 2 December)  
**Selected Strategy:** `S4_statica_delta_vega` — *Phased Opportunistic Static Opposite Collar + Continuous Over-Hedge Wing Trimming + Dynamic Residual Vega + Smile-Consistent Daily Delta Hedge*  
**Competition Objective:** Minimize the mean squared daily P&L across the hedging horizon:

$$\text{MSE} = \frac{1}{T}\sum_{t=1}^{T}\text{P\&L}_t^2 \quad [\text{USD}^2]$$

---

## Table of Contents

1. [Competition Problem & Contract Specification](#1-competition-problem--contract-specification)
2. [Economic Intuition & Four-Layer Architecture](#2-economic-intuition--four-layer-architecture)
3. [Data Pipeline, Fixing Calendar & Time Conventions](#3-data-pipeline-fixing-calendar--time-conventions)
4. [Implied Volatility & $C^1$-Smooth Smile Calibration](#4-implied-volatility--c1-smooth-smile-calibration)
5. [Joint Dynamics, Basket Pricing & Monte Carlo Validation](#5-joint-dynamics-basket-pricing--monte-carlo-validation)
6. [Smile-Consistent Greeks](#6-smile-consistent-greeks)
7. [Detailed Mechanics of Strategy `S4`](#7-detailed-mechanics-of-strategy-s4)
8. [Portfolio Accounting & Exact 5-Component P&L Attribution](#8-portfolio-accounting--exact-5-component-pl-attribution)
9. [Empirical Performance, Ablations & Cross-Regime Robustness](#9-empirical-performance-ablations--cross-regime-robustness)
10. [Out-of-Sample Test Readiness (`Oct 2022`), Codebase Map & Reproduction](#10-out-of-sample-test-readiness-oct-2022-codebase-map--reproduction)

---

## 1. Competition Problem & Contract Specification

### 1.1 Product Term Sheet (Annex A & Annex B of `HedgingLab.pdf`)

Acting as a market maker, we **sell** an OTC **zero-cost Asian collar** on ICE Brent Crude Oil futures to a client. Because the client is short $\text{Put}(K_{\text{put}})$ and long $\text{Call}(K_{\text{call}})$, **the market maker's position is:**

$$\text{Market Maker Payoff at } T = N_{\text{bbl}}\,\Big[\max(K_{\text{put}} - A,\,0) - \max(A - K_{\text{call}},\,0)\Big]$$

i.e. **Long Asian Put($K_{\text{put}}$)** and **Short Asian Call($K_{\text{call}}$)**, where:

| Contract Feature | Training Collar (`TRAIN`) | Pseudo-OOS Check (`PSEUDO_OOS`) | Out-of-Sample Test (`TEST`) |
|---|---|---|---|
| **Emission Date ($t_0$)** | `2020-01-06` | `2020-01-06` | `2021-04-06` |
| **Notional ($N_{\text{bbl}}$)** | 1,000,000 bbl | 1,000,000 bbl | 1,000,000 bbl |
| **ICE Contract Lot Size** | 1,000 bbl / contract | 1,000 bbl / contract | 1,000 bbl / contract |
| **Averaging Month** | February 2021 | December 2020 | October 2022 |
| **Leg 1 (Front-Month, $\tau_1$)** | `COJ21` (Apr21) | `COG21` (Feb21) | `COZ22` (Dec22) |
| **Leg 2 (Next-Nearby, $\tau_2$)** | `COK21` (May21) | `COH21` (Mar21) | `COF23` (Jan23) |
| **Fixing Split ($n_1 / n_2$, Total $N$)** | `19 / 1` ($N = 20$) | `16 / 6` ($N = 22$, opt-exp roll) | `20 / 1` ($N = 21$) |
| **Weights ($w_1, w_2$)** | `0.950 / 0.050` | `0.727 / 0.273` | `0.952 / 0.048` |
| **Call Strike ($K_{\text{call}}$, fixed)** | `78.00` USD/bbl | `79.00` USD/bbl (same moneyness) | `78.00` USD/bbl |
| **Put Strike ($K_{\text{put}}$, zero-cost)** | `44.2223` USD/bbl | `44.5243` USD/bbl | Solved at `2021-04-06` |
| **Initial Leg Premium** | `1.0913` USD/bbl (\$1.09M) | `0.9117` USD/bbl (\$0.91M) | Solved at `2021-04-06` |
| **Backtest Horizon** | 297 trading days (to `2021-02-26`) | 257 trading days (to `2020-12-31`) | `2021-04-06` to `2022-10-31` |

### 1.2 Reference Average & Roll Rule

The reference value $A$ is the arithmetic average of daily futures settlement prices across all $N$ business days $t_1 < \dots < t_N$ in the averaging month:

$$A = \frac{1}{N}\sum_{k=1}^{N} f\!\left(t_k, \tau_{\text{leg}(k)}\right) = w_1 A_1 + w_2 A_2, \qquad A_1 = \frac{1}{n_1}\sum_{k \in \mathcal{K}_1} f(t_k, \tau_1), \qquad A_2 = \frac{1}{n_2}\sum_{k \in \mathcal{K}_2} f(t_k, \tau_2)$$

Under **Annex B** (and confirmed in the 10 November Q&A):
- An ICE Brent futures contract expires on the **last business day of the second month preceding delivery** (`COJ21` expires `2021-02-26`; `COZ22` expires `2022-10-31`).
- The front-month contract fixes up to and including the **second-to-last fixing day on or before its expiry**; from the next fixing day onward, the reference rolls to the next-nearby contract.
- Consequently:
  - In **Feb 2021**, `COJ21` fixes on `1–25 Feb` (19 business days) and `COK21` fixes on `26 Feb` (1 business day).
  - In **Oct 2022**, `COZ22` fixes on `3–28 Oct` (20 business days) and `COF23` fixes on `31 Oct` (1 business day).
- Because every fixing in $\mathcal{K}_1$ occurs **strictly before** every fixing in $\mathcal{K}_2$, cross-leg covariance depends only on variance accumulated up to the $\tau_1$-fixing date (`Note Hedging.pdf`, Lemma 1).

### 1.3 Market Microstructure & Ranking Metric

- **Tradable Hedge Instruments:** Leg 1 and Leg 2 futures plus any listed options on those contracts, restricted to integer multiples of **1,000 bbl** (1 ICE contract).
- **Execution Costs:** Buying occurs at the ask and selling at the bid; since positions are marked at settlement/mid, every trade of size $|\Delta q|$ incurs a transaction cost of $|\Delta q| \cdot \text{spread} / 2$.
- **Futures-Style Margining:** Both ICE Brent futures and listed Brent futures options are marked to market daily with variation margin flowing directly into the cash account $B_t$. No initial option premium is paid or received upfront; margin funding costs are neglected per assignment rules.
- **Cash Financing:** Cash $B_t$ earns/pays the overnight SOFR rate on an `ACT/360` basis.
- **Quadratic Penalty ($\text{MSE} = \frac{1}{T}\sum_t \text{P\&L}_t^2$):** Day 0 (initial hedge transaction costs) is included in the sum. Squaring daily P&L heavily penalizes **outlier days**: a single \$200k loss day contributes $4 \times 10^{10}$ to $\sum \text{P\&L}_t^2$, equivalent to **400 days** of \$10k P&L. Every design choice in `S4` is engineered to eliminate large single-day P&L spikes—whether from unhedged volatility shocks, smile-delta mismatches, or concentrated Day-0 spread payments.

---

## 2. Economic Intuition & Four-Layer Architecture

### 2.1 Risk Anatomy of a Short Collar

On `2020-01-06` ($F_1 = \$61.40$, $F_2 = \$61.05$, ATM vol $= 24.51\%$), the market maker's initial collar Greeks are:
- $\Delta_1 = -250{,}275\text{ bbl}$, $\Delta_2 = -13{,}181\text{ bbl}$
- $\Gamma_1 = -16{,}561\text{ bbl/(\$/bbl)}$, $\Gamma_2 = -46\text{ bbl/(\$/bbl)}$
- $\mathcal{V}_{\text{put}} = +119{,}541\text{ \$/vol pt}$ (long put wing around \$44.22)
- $\mathcal{V}_{\text{call}} = -161{,}128\text{ \$/vol pt}$ (short call wing around \$78.00)
- $\mathcal{V}_{\text{net}} = -41{,}587\text{ \$/vol pt}$

This dual-wing structure explains why simpler strategies hit hard performance ceilings:

1. **Pure Delta Hedging (`S1` — MSE $3.41 \times 10^{10}$, RMS \$184.6k):** Eliminates first-order linear price risk, but leaves 100% of vega, skew, vanna, and gamma open. During the March–April 2020 oil crash (Brent dropping from \$61 to \$25 while implied vol spiked above 90%), unhedged volatility and convexity swings caused single-day P&Ls up to **\$1.50M**.
2. **Delta + Single Dynamic Option (`S2` — MSE $2.00 \times 10^{9}$, RMS \$44.7k):** Neutralizing net parallel vega ($\mathcal{V}_{\text{put}} + \mathcal{V}_{\text{call}}$) with a single option cuts MSE by 94%, but fails to replicate the **two-wing profile**:
   - Near the middle of the collar, $\mathcal{V}_{\text{net}} \approx 0$ even though the book is simultaneously long +\$120k/pt vega at \$44 and short −\$161k/pt vega at \$78.
   - Any change in **smile skew** (put vol moving differently from call vol) or **spot-vol correlation (vanna)** creates unhedged P&L.
   - As Brent moves from \$61 down to \$25 and back to \$65, the single dynamic option must constantly flip size and roll strikes, burning **\$730k** in option bid-ask spreads.

### 2.2 How `S4` Neutralizes the Full Risk Surface

Strategy `S4` neutralizes level vega, skew, vanna, volga, gamma, and theta simultaneously by organizing the hedge into **four coordinated layers**:

```mermaid
flowchart TD
    A["Market Maker Book: Long Asian Put(K_put) / Short Asian Call(78), 1,000,000 bbl"] --> L1
    L1["Layer 1: Phased Opportunistic Static Opposite Collar on Front Contract (COJ21 / COZ22) - Short Put wing + Long Call wing, vega-matched, adaptive k* = 3-12 days, accelerated on tight spreads"]
    L1 --> L2["Layer 2: Full-Lifecycle Static Wing Management - Continuous over-hedge trimming (>15% excess vega), 5-day phased exit (ttm < 14d), time-value expiry rule (0 USD exit), zero phantom vega on penny options"]
    L2 --> L3["Layer 3: Dynamic Residual Vega Hedge on Second Contract (COK21 / COF23) - 1 liquid OTM option anchored to dominant wing, deferred during ramp-up, 5% band and 10 USD switch hysteresis"]
    L3 --> L4["Layer 4: Daily Smile-Consistent Futures Delta Hedge on Both Legs - Sticky-moneyness option deltas, 0-lot deadband, integer 1,000 bbl ICE lots"]
```

By selling listed front-month puts around $K_{\text{put}}$ and buying listed front-month calls around $K_{\text{call}}$ (scaled to match each collar leg's vega), Layer 1 cancels **both wings' vega, skew, gamma, and theta** in a single spread expenditure—reducing `S4` MSE to **$1.96 \times 10^8\text{ USD}^2$** (RMS daily P&L of **\$14.0k**, or **1.40 ¢/bbl**), a **99.94%** MSE reduction vs. unhedged and **99.42%** vs. delta-only.

---

## 3. Data Pipeline, Fixing Calendar & Time Conventions

### 3.1 Data Loading & Integrity Verification (`data.py`)

`load_market_data(cfg)` ingests the option chain parquet (`unpivoted_bid_offer_train_clean.parquet` for training) and the Excel futures history (`COJ21_COZ22_historical_series.xlsx`):

1. **Automated Sanity Checks (`_check_raw`):** Rejects duplicate `(date, option_ticker)` rows, crossed quotes (`ask < bid`) on either options or futures, or multiple option expiries for the same underlying contract.
2. **Post-Option-Expiry Futures Merging (`_add_futures_fixings`):** ICE Brent options expire 3 business days before the underlying futures contract (e.g., `COJ21` options expire `2021-02-23`, while `COJ21` futures fix through `2021-02-25` and expire `2021-02-26`). Missing post-option-expiry futures rows are appended from the Excel sheet (`cfg.futures_sheet`), with strict settlement equality (`np.allclose`) asserted across all overlapping dates.
3. **Quote Fields:** Option mid is `(bid + ask) / 2` and spread is computed explicitly as `ask - bid` (ignoring raw `option_spread` columns).
4. **SOFR Curve:** Daily overnight SOFR rates are converted from percent to decimals (`sofr_rate / 100.0`) and forward/back-filled on any missing trading day.

### 3.2 Business-Day Volatility Time (`weekend_weight = 0.0`)

A major refinement introduced in **v2** (`config.py → ModelConfig.weekend_weight = 0.0`, `fixing_calendar.py → year_frac`) separates **volatility time** from **interest/discounting time**:

- **Volatility & Pricing Time ($\theta_k$ and option `ttm`):** Measured strictly in **business days divided by 252**:
  $$\text{year\_frac}(s, e) = \frac{\text{busdays}(s, e)}{252.0}$$
  Because ICE Brent does not trade over weekends, variance does not accrue on Saturday and Sunday. Under calendar-day time (`ACT/365`), every Monday exhibits a 3-day jump in time decay (theta) relative to a 1-day Tuesday–Friday step, creating artificial Monday P&L spikes—especially near the averaging month when gamma and theta are largest. Switching to business-day volatility time removes Monday theta artifacts while leaving $K_{\text{put}}$ virtually unchanged (`44.22` USD/bbl).
- **Interest & OTC Discounting Time:** Cash interest and the OTC collar discount factor $D(t, T)$ continue to use calendar days on the money-market **`ACT/360`** convention, matching SOFR market practice.

---

## 4. Implied Volatility & $C^1$-Smooth Smile Calibration

### 4.1 Undiscounted Black-76 & Zero Early-Exercise Premium (`vol.py`)

ICE Brent futures options are American-style, yet **futures-style margined**: buyers do not post an upfront cash premium; instead, the option's mark-to-market change is settled daily in cash via variation margin. As proved by **Asay (1982)** and **Lieu (1990)**, with zero upfront financing cost ($r = 0$) and martingale futures prices under $\mathbb{Q}$, Jensen's inequality implies that the continuation value of a European option always strictly exceeds immediate intrinsic exercise:

$$\mathbb{E}^{\mathbb{Q}}\!\big[(F_T - K)^+ \mid \mathcal{F}_t\big] \ge \big(\mathbb{E}^{\mathbb{Q}}[F_T \mid \mathcal{F}_t] - K\big)^+ = (F_t - K)^+$$

Therefore, **early exercise is never optimal**, the early-exercise premium is **identically zero**, and American futures-style options price identically to **undiscounted Black-76 ($r = 0$)**:

$$C(F, K, T, \sigma) = F\Phi(d_1) - K\Phi(d_2), \qquad P(F, K, T, \sigma) = K\Phi(-d_2) - F\Phi(-d_1)$$

$$d_1 = \frac{\ln(F/K) + \frac{1}{2}\sigma^2 T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}, \qquad \mathcal{V}_{\text{Black76}} = \frac{\partial C}{\partial \sigma} = F\phi(d_1)\sqrt{T}$$

Because Black-76 price is strictly monotonic in $\sigma > 0$, implied volatility (`implied_vol`) is inverted across the entire dataset simultaneously via **vectorized 80-step bisection** on $[10^{-4}, 5.0]$, achieving accuracy well below $10^{-10}$. Quotes violating no-arbitrage bounds ($\text{intrinsic} < \text{price} < F$ for calls, $< K$ for puts) or sticking to bracket boundaries return `NaN`.

### 4.2 Settlement-Price Calibration & Liquidity Filters

- **Settlement-Price Calibration (`smile_price = "settle"`):** Another key **v2** upgrade. Listed hedge options are marked to market daily using **exchange settlement prices** (for variation margin). Calibrating the daily smile to `settle` implied volatilities (falling back to quote `mid` only where settlement is missing or non-invertible) ensures that the OTC collar and the listed hedge options are marked on the **exact same volatility surface**, eliminating bid-ask midpoint bounce noise from daily P&L.
- **Scale-Invariant Liquidity Filters (`IVFilters`):** Applied sequentially so thresholds remain valid across 2020 (\$20–\$65) and 2022 (\$80–\$120+) price regimes:

| # | Filter Rule | Threshold | Rationale |
|---|---|---|---|
| 1 | Quoted market | `bid.notna() & ask.notna() & bid > 0` | Excludes unquoted or one-sided quotes |
| 2 | Out-of-the-money only | Puts $K < F$, Calls $K \ge F$ | OTM options carry the highest liquidity and avoid ITM staleness |
| 3 | Minimum maturity | `ttm_days >= 5` | Avoids expiry pin-risk and erratic near-zero-vega IVs |
| 4 | Penny-option floor | `mid >= 0.10` USD/bbl | Below \$0.10, minimum tick size (\$0.01) dominates implied vol |
| 5 | Relative spread cap | `(ask - bid) / mid <= 0.60` | Removes illiquid wide-spread strikes (matches prof's `ExampleHedging.m`) |
| 6 | Plausible IV range | `0.01 <= iv <= 3.00` | Rejects data errors and extreme numerical artifacts |

### 4.3 Daily Smile Fitting, Fallbacks & $C^1$-Smooth Wing Extrapolation

For each trading day $t$ and each contract leg $i \in \{1, 2\}$, implied volatility is fitted as a function of **log-moneyness** $x = \ln(K / F_i(t))$:

1. **PCHIP Interpolation (`smile_method = "pchip"`):** Piecewise Cubic Hermite Interpolating Polynomial (`scipy.interpolate.PchipInterpolator`) over all filtered quotes (with duplicate strikes averaged). PCHIP passes through every market quote without cubic-spline overshoot and preserves local monotonicity. In leave-one-out cross-validation on interior strikes, PCHIP averages **0.2 vol pts** error vs. **0.7 vol pts** for a vega-weighted quadratic parabola.
2. **Three-Tier Fallback Hierarchy (`calibrate_smiles`):** When a leg has fewer than `smile_min_points = 3` liquid quotes (e.g., `COJ21` in February 2021 as options near expiry and drop below \$0.10), the model:
   - First borrows the **other leg's same-day smile** in log-moneyness (the two adjacent Brent contracts have nearly identical ATM vol and skew);
   - If neither leg has $\ge 3$ liquid quotes, carries forward the **previous day's smile**.
3. **$C^1$-Smooth `tanh`-Damped Wing Extrapolation (`wing_decay = 0.05`):**
   Hard flat clamping outside $[x_{\min}, x_{\max}]$ creates a **discontinuous slope** $\partial\sigma/\partial x$ at the boundary knots. During extreme crashes (e.g., 9 March 2020 when no strikes below \$45 were quoted), a collar strike sitting slightly outside $x_{\min}$ receives zero smile slope while an adjacent static hedge strike sitting on $x_{\min}$ receives a one-sided slope—creating tens of thousands of barrels of phantom delta mismatch.

   Instead, `Smile.vol_x` smoothly damps the boundary slopes $s_{\text{lo}}, s_{\text{hi}}$ (estimated via $10^{-4}$ finite differences and clamped to $[-0.5, 0.5]$) using a hyperbolic tangent with decay scale $\delta = 0.05$:

   $$\sigma(x) = \begin{cases} \max\!\left(\sigma(x_{\min}) + s_{\text{lo}}\,\delta\,\tanh\!\left(\dfrac{x - x_{\min}}{\delta}\right),\; 0.01\right), & x < x_{\min} \\[10pt] \sigma_{\text{PCHIP}}(x), & x_{\min} \le x \le x_{\max} \\[10pt] \max\!\left(\sigma(x_{\max}) + s_{\text{hi}}\,\delta\,\tanh\!\left(\dfrac{x - x_{\max}}{\delta}\right),\; 0.01\right), & x > x_{\max} \end{cases}$$

   This guarantees exact **$C^1$ continuity** across $x_{\min}$ and $x_{\max}$ while bounding asymptotic extrapolation drift to at most $\pm 0.5 \times 0.05 = \pm 2.5$ vol points from the edge quote.

---

## 5. Joint Dynamics, Basket Pricing & Monte Carlo Validation

### 5.1 Bivariate Lognormal Dynamics & Causal EWMA Correlation (`corr.py`)

Following `Note Hedging.pdf` (Section 1), the two futures legs follow driftless correlated geometric Brownian motions under the risk-neutral measure $\mathbb{Q}$:

$$\frac{df(u, \tau_1)}{f(u, \tau_1)} = \sigma_1\,dW_1(u), \qquad \frac{df(u, \tau_2)}{f(u, \tau_2)} = \sigma_2\,dW_2(u), \qquad d\langle W_1, W_2\rangle_u = \rho\,du$$

The instantaneous correlation $\rho(t)$ is re-estimated every day using a **strictly causal RiskMetrics EWMA** ($\lambda = 0.94$) on daily log-returns $r_i(t) = \ln(F_i(t)/F_i(t-1))$:

$$\text{cov}_t = \lambda\,\text{cov}_{t-1} + (1-\lambda)\,r_{1,t} r_{2,t}, \qquad v_{i,t} = \lambda\,v_{i,t-1} + (1-\lambda)\,r_{i,t}^2, \qquad \rho_t = \text{clip}\!\left(\frac{\text{cov}_t}{\sqrt{v_{1,t} v_{2,t}}},\, -0.999999,\, 0.999999\right)$$

- Until `corr_min_obs = 10` return pairs have accumulated, a prior `rho_prior = 0.99` is used (zero lookahead).
- With $\lambda = 0.94$, observations older than ~1 month carry minimal weight, allowing rapid adaptation to regime changes. In the training sample, adjacent Brent contracts move almost in lockstep ($\rho \approx 0.9997$).

### 5.2 Closed-Form Two-Moment Lognormal Matching (`pricer.py → price_mm`)

On any valuation date $t$, fixings with $t_k \le t$ are already realized (their settlement prices are known). Splitting the arithmetic average $A$ into its realized and remaining stochastic parts:

$$A = \frac{S}{N} + U, \qquad S = \sum_{t_k \le t} f\!\left(t_k, \tau_{\text{leg}(k)}\right), \qquad U = \frac{1}{N}\sum_{t_k > t} f\!\left(t_k, \tau_{\text{leg}(k)}\right)$$

An option on $A$ with strike $K$ reduces to an option on $U$ with **effective strike** $K' = K - S/N$:

$$(A - K)^+ = (U - K')^+, \qquad (K - A)^+ = (K' - U)^+$$

1. **Exact First and Second Moments of $U$:** Since each futures price is a $\mathbb{Q}$-martingale and $\text{Cov}(\ln f_k, \ln f_l) = \rho_{kl}\sigma_{\text{leg}(k)}\sigma_{\text{leg}(l)}\min(\theta_k, \theta_l)$ (with $\rho_{kl} = 1$ on the same leg and $\rho(t)$ across legs, per Lemma 1 of `Note Hedging.pdf`):

   $$m = \mathbb{E}^{\mathbb{Q}}[U \mid \mathcal{F}_t] = \frac{1}{N}\sum_{t_k > t} f_{\text{leg}(k)}(t)$$

   $$\mathbb{E}^{\mathbb{Q}}[U^2 \mid \mathcal{F}_t] = \frac{1}{N^2}\sum_{t_k > t}\sum_{t_l > t} f_{\text{leg}(k)}(t)\,f_{\text{leg}(l)}(t)\exp\!\Big(\rho_{kl}\,\sigma_{\text{leg}(k)}\,\sigma_{\text{leg}(l)}\,\min(\theta_k, \theta_l)\Big)$$

2. **Sticky-Moneyness Smile Lookup:** Matching Section 4.2 of `Note Hedging.pdf`, the leg volatilities $\sigma_1, \sigma_2$ are read off each leg's calibrated smile at the **effective basket log-moneyness**:

   $$x = \ln\!\left(\frac{K'}{m}\right) \qquad \Longleftrightarrow \qquad K_i = f_i(t)\frac{K'}{m}$$

   Before the averaging window begins ($S = 0$), $K' = K$ and $m = F_{\text{avg}} = w_1 f_1 + w_2 f_2$, recovering Eq. (5) of `Note Hedging.pdf` identically, while generalizing cleanly once fixings begin locking in.

3. **Lognormal Fit & OTC Discounting:** Matching $U$ to a lognormal random variable with the same mean $m$ and variance gives total log-variance $v = \ln(\mathbb{E}[U^2]/m^2)$. Because the OTC collar settles in cash at payment date $T$ (last fixing date, `payment_lag_bdays = 0`), its price is discounted using SOFR on `ACT/360`:

   $$D(t, T) = \exp\!\left(-r_{\text{SOFR}}(t)\,\frac{\max((T - t)_{\text{days}},\,0)}{360}\right)$$

   $$C(t; K) = D(t, T)\big[m\Phi(d_1) - K'\Phi(d_2)\big], \qquad P(t; K) = D(t, T)\big[K'\Phi(-d_2) - m\Phi(-d_1)\big]$$

   $$d_1 = \frac{\ln(m / K') + \frac{1}{2}v}{\sqrt{v}}, \qquad d_2 = d_1 - \sqrt{v}$$

4. **Boundary Edge Cases:**
   - No remaining fixings ($\text{len}(\theta) = 0$): exact discounted terminal payoff $D(t, T)\max(\pm(S/N - K), 0)$.
   - $K' \le 0$ (realized average already guarantees call exercise): $\text{Call} = D(t, T)(m - K')$, $\text{Put} = 0$.
   - $v \le 10^{-14}$: exact discounted intrinsic value.

5. **Zero-Cost Strike Solver (`solve_k_put`):** On emission date $t_0$, `brentq` solves $h(K) = P(t_0; K) - C(t_0; K_{\text{call}}) = 0$ to tolerance $10^{-10}$, recomputing the mapped log-moneyness and smile volatilities at every trial $K$ (Section 7 of `Note Hedging.pdf`). On `TRAIN` (`2020-01-06`), this yields **$K_{\text{put}} = 44.2223\text{ USD/bbl}$** with $\text{Call}(78) = \text{Put}(44.2223) = 1.0913\text{ USD/bbl}$.

### 5.3 Dual Monte Carlo Validation (`price_mc`, `mc_vanilla_convergence`)

To verify the pricing engine with zero approximation bias, `pricer.py` implements an exact bivariate lognormal Monte Carlo simulator jumping directly across the unique future fixing dates (no time-discretization error), equipped with **antithetic variates** and an **optimal-$\beta$ geometric-average control variate** (extending Kemna & Vorst 1990 to partial-averaging two-leg baskets):

1. **Plain-Vanilla Convergence Test (v2.1, Assignment Point 4 Hint):** Setting $n_1 = 1, n_2 = 0$ (or vice versa) with $D = 1$ collapses the basket engine to single-contract Black-76. Running `mc_vanilla_convergence` (control variate turned off, since it would be exact by construction with 1 fixing) across both legs (`COJ21`, `COK21`), 4 maturities (`0.25, 0.5, 1.0` yr + actual fixing date), 3 moneyness levels (`0.8, 1.0, 1.2`), and $1\text{k} \to 256\text{k}$ paths yields at 256k paths:
   - **Maximum absolute error:** `1.11 ¢/bbl`
   - **Maximum $|\text{error}| / \text{SE}$:** `0.68` (well inside $\pm 1.96$)
   - Standard error decays strictly as $1/\sqrt{M}$.
2. **Moment Matching vs. Exact Monte Carlo on the Full Basket (200,000 paths + CV):** Tested across three dates—emission (`2020-01-06`), mid-life (`2020-07-31`), and inside the averaging month (`2021-02-08`):
   - At **emission (`2020-01-06`)**: max difference across all 7 strikes is **`0.008 ¢/bbl`** (e.g., Call 78: MM `1.09129` vs. MC `1.09130`, Put 44.22: MM `1.09129` vs. MC `1.09123`).
   - Across **all 17 date/strike checks** (including deep inside the averaging window on `2021-02-08`): max absolute difference is **`0.163 ¢/bbl`**.

This confirms that moment matching is virtually exact while being orders of magnitude faster and noise-free for finite-difference Greeks.

---

## 6. Smile-Consistent Greeks

### 6.1 Collar Greeks (`greeks.py → collar_greeks`)

Computed daily via central finite differences ("bump and reprice") on `price_mm` across the full notional $N_{\text{bbl}}$:

- **Leg Deltas & Gammas ($i \in \{1, 2\}$, relative bump $h = 10^{-3} F_i$):**
  $$\Delta_i = \frac{V(F_i + h) - V(F_i - h)}{2h} \quad [\text{bbl}], \qquad \Gamma_i = \frac{V(F_i + h) - 2V(F_i) + V(F_i - h)}{h^2} \quad [\text{bbl/(\$/bbl)}]$$
  Because smiles are parameterized in log-moneyness $x = \ln(K'/m)$, bumping $F_i$ shifts the entire smile horizontally with the futures price (**sticky moneyness**), capturing both Black-76 delta and the skew/vanna adjustment $\mathcal{V} \cdot (\partial\sigma / \partial F_i)$.
- **Leg & Net Vegas (parallel bump $\Delta\sigma = \pm 0.01$, i.e. 1 vol point):**
  $$\mathcal{V}_{\text{put}} = N_{\text{bbl}}\frac{P(\sigma + 0.01) - P(\sigma - 0.01)}{2}, \qquad \mathcal{V}_{\text{call}} = -N_{\text{bbl}}\frac{C(\sigma + 0.01) - C(\sigma - 0.01)}{2}, \qquad \mathcal{V} = \mathcal{V}_{\text{put}} + \mathcal{V}_{\text{call}}$$

### 6.2 Smile-Consistent Listed Option Delta (`greeks.py → option_delta_smile`)

This is **the single most critical quantitative detail in the entire strategy**. Because the collar's delta is computed under sticky-moneyness smile dynamics, any listed option held in the hedge book must have its delta computed under the **exact same sticky-moneyness convention**:

$$\Delta_{\text{smile}}(F, K, T, \sigma) = \frac{P_{\text{B76}}\!\big(F+h,\, K,\, T,\, \sigma + \Delta\sigma_+\big) - P_{\text{B76}}\!\big(F-h,\, K,\, T,\, \sigma + \Delta\sigma_-\big)}{2h}$$

where $h = 10^{-3} F$ and $\Delta\sigma_{\pm} = \hat{\sigma}(K, F \pm h) - \hat{\sigma}(K, F)$ shifts the option's own market implied volatility $\sigma$ by the local smile slope.

- **Why this matters:** In Brent crude oil, the volatility smile has a steep negative skew (downside puts trade much higher IV than calls). When futures drop, sticky-moneyness raises the IV at fixed strike $K$. Standard Black-76 sticky-strike delta ($\Phi(d_1)$ or $\Phi(d_1) - 1$) ignores this skew term on the listed hedge options while the collar's bump-and-reprice delta includes it—leaving a massive unhedged shadow delta.
- **Empirical impact:** Turning off `option_delta_smile` explodes `S4` MSE by **21.5×** (from **$1.96 \times 10^8$** to **$4.21 \times 10^9\text{ USD}^2$**) and degrades `S2` by **2.9×** ($2.00 \times 10^9 \to 5.74 \times 10^9$).

---

## 7. Detailed Mechanics of Strategy `S4`

### 7.1 Strategy Comparison Table (`strategy.py`)

All five benchmarked strategies share the same pricing, smile calibration, and backtest engine, differing strictly through `HedgeStrategy` parameters:

| Parameter | `S0` Unhedged | `S1` Delta | `S2` Delta+Vega | `S3` Static+Delta | **`S4` Static+Delta+Vega (`BEST`)** |
|---|---|---|---|---|---|
| `hedge_delta` | `False` | `True` | `True` | `True` | **`True`** |
| `delta_band_lots` | `0` | `0` | `0` | `0` | **`0`** |
| `static_hedge` | `False` | `False` | `False` | `True` | **`True`** |
| `static_leg` | — | — | — | `0` (front) | **`0` (front)** |
| `static_scale` | — | — | — | `"notional"` (1M) | **`"collar_vega"` (1.0×)** |
| `static_phase_days` | — | — | — | `10` (fixed) | **`0` (adaptive $k^* \in [3, 12]$)** |
| `static_opportunistic` | — | — | — | `False` | **`True`** |
| `static_defer_dynamic` | — | — | — | `False` | **`True`** |
| `static_trim_days` | — | — | — | `0` (off) | **`10_000` (full life)** |
| `static_close_days` | — | — | — | `10` | **`10`** |
| `static_exit_days` | — | — | — | `1` (single day) | **`5` (phased exit)** |
| `static_let_expire` | — | — | — | `True` | **`True`** |
| `vega_mode` | `"none"` | `"none"` | `"single"` (Leg 2) | `"none"` | **`"single"` (Leg 2)** |
| `vega_reference` | — | — | `"dominant"` | — | **`"dominant"`** |
| `vega_band` | — | — | `0.05` (5%) | — | **`0.05` (5%)** |
| `option_switch_distance` | — | — | `10.0` USD | — | **`10.0` USD** |
| `option_delta_smile` | — | — | `True` | `True` | **`True`** |

---

### 7.2 Layer 1 — Phased, Opportunistic Static Opposite Collar (`static_leg = 0`)

#### A. Strike Selection & Linear Bracketing (`_static_portfolio`)
On emission date $t_0$, `S4` queries all tradable options on the front contract (`COJ21` in training, `COZ22` in test) passing `bid > 0`, `rel_spread <= 0.60`, and `ttm_days >= 20`:
- To offset the **Long Asian Put($K_{\text{put}}$)**, it **sells front-month Puts** bracketing $K_{\text{put}}$.
- To offset the **Short Asian Call($K_{\text{call}}$)**, it **buys front-month Calls** bracketing $K_{\text{call}}$.
- If target strike $K$ lies strictly between two quoted strikes $K_a < K < K_b$, linear weights $1 - w$ on $K_a$ and $w = (K - K_a)/(K_b - K_a)$ on $K_b$ are assigned. If $K$ lies outside the quoted range, 100% is assigned to the nearest quoted strike.

#### B. Vega-Matched Sizing (`static_scale = "collar_vega"`, `static_vega_mult = 1.0`)
Because an arithmetic average has slightly lower variance than a single terminal fixing, 1,000,000 bbl of European options has slightly *more* vega than 1,000,000 bbl of the Asian collar. Instead of blindly trading 1M bbl per wing (as in `S3`), each wing is scaled by:

$$\text{scale}_{\text{wing}} = -\frac{\mathcal{V}_{\text{collar, wing}}(t_0)}{\sum_{r \in \text{wing}} \text{sign} \cdot N_{\text{bbl}} \cdot w_r \cdot \mathcal{V}_{\text{opt}}(r)}$$

and rounded to integer 1,000 bbl lots. On `TRAIN` (`2020-01-06`), this produces the exact static portfolio (**1,831,000 bbl** gross):

| Listed Option (`COJ21`) | Side | Strike | Weight | Target Qty | Settle | Spread | IV | Role |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `COJ1P 45.00 Comdty` | Short | \$45.00 | 100% | **−889,000 bbl** | \$1.30 | \$0.40 | 28.30% | Matches $\mathcal{V}_{\text{put}} = +\$119.5\text{k/pt}$ (no strike $< 45$ quoted) |
| `COJ1C 75.00 Comdty` | Long | \$75.00 | 40% | **+377,000 bbl** | \$1.63 | \$0.35 | 21.13% | 40% of $K_{\text{call}} = 78$, matches $\mathcal{V}_{\text{call}} = -\$161.1\text{k/pt}$ |
| `COJ1C 80.00 Comdty` | Long | \$80.00 | 60% | **+565,000 bbl** | \$0.95 | \$0.24 | 20.92% | 60% of $K_{\text{call}} = 78$, matches $\mathcal{V}_{\text{call}} = -\$161.1\text{k/pt}$ |

#### C. Volatility-Adaptive Entry Phasing (`_adaptive_phase_days`, `static_phase_days = 0`)
Entering 1.83M bbl of options in a single day ($k = 1$) creates a massive Day-0 cost spike (≈\$310k, contributing $\sim 10^{11}$ to $\sum \text{P\&L}_t^2$, more than doubling the entire year's MSE to $4.50 \times 10^8$). Conversely, phasing too slowly ($k = 40$–$60$) leaves the collar unhedged if a volatility shock hits immediately after emission (as happened on `2 Mar 2020`).

Spreading entry linearly over $k$ days creates an analytical trade-off under the quadratic objective:
- Sum of squared spread costs across $k$ equal slices: $k \cdot (C_{\text{tot}}/k)^2 = C_{\text{tot}}^2 / k$
- Expected sum of squared unhedged vega P&L during the linear ramp-up: $\sum_{j=0}^{k-1} \left(\frac{k-1-j}{k}\right)^2 \sigma_{\text{vega}}^2 \approx \frac{k}{3}\sigma_{\text{vega}}^2$

Minimizing $f(k) = C_{\text{tot}}^2 / k + \frac{k}{3}\sigma_{\text{vega}}^2$ yields the closed-form, strictly causal Day-0 optimum:

$$k^* = \text{clip}\!\left(\text{round}\!\left(\sqrt{3}\,\frac{C_{\text{tot}}}{\sigma_{\text{vega}}}\right),\; 3,\; 12\right)$$

using **only Day-0 information**:
- $C_{\text{tot}} = \sum_{o \in \text{static}} |\text{target}_o| \cdot \frac{\text{spread}_o(t_0)}{2}$
- $\sigma_{\text{vega}} = \max\!\left(0.5 \cdot \max(|\mathcal{V}_{\text{put}, 0}|, |\mathcal{V}_{\text{call}, 0}|) \cdot 0.85\,\frac{100\,\sigma_{\text{ATM}, 0}}{\sqrt{252}},\; 1.0\right)$

In calm markets (`Jan 2020`, `Apr 2021`), this automatically selects **$k^* = 5$ days**; in crisis volatility (`Mar/Apr 2020`), it tightens automatically to **3–4 days**.

#### D. Opportunistic Spread-Aware Execution (`static_opportunistic = True`)
Added in **v2**: bid-ask spreads on individual Brent options fluctuate sharply from day to day (for instance, `COJ1P 45` tightened from \$0.40 on Day 0 to \$0.10 shortly after). During ramp-up days $t < k^* - 1$, each static leg computes a baseline linear schedule $\text{sched}_t = \text{round}_{1000}(\text{target} \cdot (t+1) / k^*)$ and checks today's quoted spread $\text{sp}_t$ against its Day-0 spread $\text{sp}_0$:

$$\text{mult}_t = \text{clip}\!\left(\frac{\text{sp}_0}{\max(\text{sp}_t,\, 10^{-6})},\; 1.0,\; 2.0\right), \qquad \text{want}_t = q_{t-1} + \frac{\text{target}}{k^*}\,\text{mult}_t$$

$$\text{step}_t = \text{round}_{1000}\!\Big(\text{clip}\!\big(\text{want}_t,\; \min(\text{sched}_t, \text{target}),\; \max(\text{sched}_t, \text{target})\big)\Big)$$

- When spreads are **tighter** than Day 0, execution accelerates up to **2×** the daily slice;
- When spreads are **wider**, it executes only the scheduled slice (never falling behind schedule);
- On the final ramp-up day ($t = k^* - 1$), any remaining balance is completed.
- *(Note: as documented in `CHANGES_v2.md`, opportunistic execution improves `TRAIN` by −6%, `Dec 2020` by −12%, and `Jan 2021` by −21%, though it can cost ~+10% in rare cases where spreads widen right after a fast buy; it can be toggled via `static_opportunistic = False`.)*

#### E. Deferred Dynamic Hedge During Ramp-Up (`static_defer_dynamic = True`)
For days $t < k^*$, the Layer-3 dynamic option is suppressed (`defer_dyn = True`). Otherwise, the dynamic option would open a large temporary vega hedge on Day 0 only to immediately unwind it 2–4 days later as the static wings finish building—paying two unnecessary spreads.

---

### 7.3 Layer 2 — Full-Lifecycle Static Wing Management

Once the static portfolio is built ($t \ge k^*$), four rules manage the mismatch between **European** static options and the **Asian** collar throughout its life and into expiry:

1. **Continuous Over-Hedge Wing Trimming (`static_trim_days = 10_000`):**
   Expanded in **v2** from the last 75 days to the **entire life** of the collar. As time progresses—and especially as the averaging window approaches or the underlying drifts—the Asian collar's vega on a wing shrinks faster than the European static wing's vega. Without trimming, the static wing becomes over-hedged, forcing the Layer-3 dynamic option on Leg 2 (`May21`) to open an **opposite-sign calendar spread** (creating basis risk and extra spread cost).
   
   Every day after ramp-up, each wing (Put wing vs. $\mathcal{V}_{\text{put}}$; Call wing vs. $\mathcal{V}_{\text{call}}$) is checked:
   $$\text{excess} = |\mathcal{V}_{\text{wing}}| - |\mathcal{V}_{\text{collar, wing}}| > \max\!\big(0.15\,|\mathcal{V}_{\text{collar, wing}}|,\; 0.002\,N_{\text{bbl}}\big)$$
   - The `0.002 * notional` floor (\$2,000/vol pt on 1M bbl) prevents triggering trades on deep-ITM or deep-OTM wings whose residual vega is negligible.
   - Only options with `time_val > spread` (meaning genuine time value remains) are trimmed, proportionally toward $|\mathcal{V}_{\text{collar, wing}}| / |\mathcal{V}_{\text{wing}}|$, capped at **25% of original target per day** (minimum 1 lot) to avoid single-day spread spikes.

2. **Phased Early Exit Before Expiry (`static_close_days = 10`, `static_exit_days = 5`):**
   Front-month options expire 3 business days before the end of the averaging month. If a static option still has material time value (`time_val > spread`) as it enters the exit window ($\text{ttm}_{\text{days}} < 10 + 5 - 1 = 14$), its remaining position is wound down linearly over 5 days:
   $$\text{tgt\_exit} = \text{round}_{1000}\!\left(\text{target} \cdot \max\!\left(\frac{\text{ttm}_{\text{days}} - 9}{5},\; 0\right)\right)$$
   rather than dumping the whole position in a single day at `ttm_days = 10`.

3. **Time-Value Expiry Rule (`static_let_expire = True`):**
   Near expiry ($\text{ttm}_{\text{days}} < 10$, or inside the exit window), if an option's **time value** satisfies:
   $$\text{time\_val} = \max(\text{price} - \text{intrinsic},\, 0) \le \text{spread}$$
   then paying half the bid-ask spread to close it costs more than the residual optionality risk. The option is flagged `letting_expire = True` and held to expiry, where its intrinsic payoff settles automatically in variation margin at **\$0 closing spread**.
   - Critically, because this test uses **time value** rather than raw option price, it handles **both** deep-OTM options (e.g., `COJ21` puts & calls in Feb 2021 when Brent settled near \$62) **and deep-ITM options** (e.g., if Brent rallies well above \$78 in 2022, leaving `COZ22` 75/80 Calls deep in the money with zero time value!).

4. **Zero Phantom Vega Suppression:**
   Whenever a static option is flagged `letting_expire`, OR whenever `time_val <= 0.02` with `ttm_days < 25`:
   - Its vega contribution to `static_vega` is forced to **`0.0`** (preventing the dynamic hedge from reacting to noisy implied vols backed out of \$0.01 tick floors);
   - Its delta contribution is forced to **pure intrinsic** (`0` if OTM, `+qty` for ITM calls, `-qty` for ITM puts).

---

### 7.4 Layer 3 — Dynamic Residual Vega Hedge (`vega_mode = "single"`, Leg 2)

After accounting for `static_vega` from Layer 1/2, the residual net vega $\mathcal{V}_{\text{res}} = \mathcal{V}_{\text{collar}} + \mathcal{V}_{\text{static}}$ is hedged using **one liquid listed option on the second-nearby contract** (Leg 2: `COK21` in training, `COF23` in test), whose options remain alive **past the end of the averaging month**:

1. **Candidate Universe (`_hedge_option_candidates`):** Leg 2 options with `bid > 0`, `rel_spread <= 0.60`, and `ttm_days >= 20`. New selections are restricted to **OTM** strikes (`cand[cand.otm]`), while an existing option that drifts ITM is retained (an ITM option has the exact same vega as its OTM twin, and switching would pay two bid-ask spreads).
2. **Dominant-Wing Strike Anchoring (`vega_reference = "dominant"`):** The reference strike $K_{\text{ref}}$ tracks whichever collar wing currently carries more absolute vega:
   $$K_{\text{ref}} = \begin{cases} K_{\text{call}}, & |\mathcal{V}_{\text{call}}| > |\mathcal{V}_{\text{put}}| \\ K_{\text{put}}, & \text{otherwise} \end{cases}$$
3. **Strike-Switch Hysteresis (`option_switch_distance = 10.0`):** An active dynamic option is replaced **only if** (a) it drops out of the tradable universe, or (b) another liquid OTM strike is at least **\$10.00/bbl closer** to $K_{\text{ref}}$.
4. **Quantity Rebalancing with Deadband (`vega_band = 0.05`):** Target quantity is $\psi^* = \text{round}_{1000}(-\mathcal{V}_{\text{res}} / \mathcal{V}_{\text{opt, 1 bbl}})$. A trade executes only when today's spread is finite and:
   $$|\psi^* - \psi| > 0.05\,|\psi^*| + 0.5\text{ lot}$$
   cutting dynamic option trades nearly in half compared to `vega_band = 0` (156 vs. 278 trades) with negligible impact on MSE.
5. **Continuous Mark-to-Model Fallback (`_option_quote`):** If a held option temporarily disappears from daily exchange quotes (common for far strikes during large moves), it is marked continuously using Black-76 on the leg's calibrated smile rather than freezing at a stale price—preventing pent-up multi-week moves from hitting P&L in a single jump when the strike reappears.

---

### 7.5 Layer 4 — Daily Smile-Consistent Futures Delta Hedge (`delta_band_lots = 0`)

At the end of every trading day $t$ (except the final fixing day, when all positions are closed), total residual delta on each leg is neutralized using the corresponding futures contract:

$$q_i^*(t) = \text{round}_{1000}\!\Big(-\big(\Delta_{\text{collar}, i}(t) + \Delta_{\text{options}, i}(t)\big)\Big), \qquad i \in \{1, 2\}$$

where $\Delta_{\text{options}, i}(t)$ aggregates the sticky-moneyness deltas (`option_delta_smile`) of all active static options on Leg 1 and the dynamic option on Leg 2. Because Brent futures spreads are tiny (\$0.01–\$0.02/bbl), **`delta_band_lots = 0`** (daily rebalancing with zero deadband) strictly minimizes MSE.

On the **final fixing date** (`is_last = True`), all remaining futures and options are closed (paying half-spread on any open non-expired contracts) and the collar settles at its exact realized payoff.

---

## 8. Portfolio Accounting & Exact 5-Component P&L Attribution

### 8.1 Daily Mark-to-Market Evolution (`backtest.py → run_backtest`)

At the close of each trading day $t = 0, 1, \dots, T-1$:

1. **Cash Account Update (for $t \ge 1$):**
   $$B_t = B_{t-1}\left(1 + r_{\text{SOFR}}(t-1)\frac{\Delta t_{\text{cal}}}{360}\right) + \sum_{i=1}^{2} q_i(t-1)\big(F_i(t) - F_i(t-1)\big) + \sum_{j \in \text{opts}} \psi_j(t-1)\big(P_j(t) - P_j(t-1)\big) - \text{Cost}_t$$
   Because both futures and listed options are futures-style margined, their post-settlement value is identically zero—all their P&L is captured immediately in $B_t$.
2. **Portfolio Value & Daily P&L:**
   $$\Pi_t = V_{\text{collar}}(t) + B_t, \qquad \text{P\&L}_t = \Pi_t - \Pi_{t-1}$$
   with $\Pi_{-1} = 0$. Since the collar is zero-cost at emission ($V_{\text{collar}}(0) \approx 0$), Day-0 P&L equals $-\text{Cost}_0$.

### 8.2 Exact 5-Component P&L Decomposition

Every day's P&L decomposes **additively to machine precision** ($\text{P\&L}_t = \text{prezzo} + \text{volatilità} + \text{tempo} + \text{interessi} + \text{costi}$, verified by unit tests):

| Component | Exact Formula | What It Measures |
|---|---|---|
| `pnl_prezzo` | $\Delta V_{\text{price}} + \text{VM}_{\text{fut}} + \text{VM}_{\text{opt, price}}$ | Collar move from $\Delta F$ (at yesterday's smiles) + futures VM + smile-consistent option move from $\Delta F$ |
| `pnl_volatilita` | $\Delta V_{\text{vol}} + (\text{VM}_{\text{opt}} - \text{VM}_{\text{opt, price}})$ | Collar move from smile update + residual option P&L (option vega, skew, **and option theta**) |
| `pnl_tempo` | $\Delta V - \Delta V_{\text{price}} - \Delta V_{\text{vol}}$ | Collar time decay (theta), fixing lock-ins, and discount/correlation shifts |
| `pnl_interessi` | $B_{t-1} \cdot r_{\text{SOFR}}(t-1) \cdot \Delta t_{\text{cal}} / 360$ | Overnight SOFR interest on cash balance |
| `pnl_costi` | $-\text{Cost}_t$ | Negative half bid-ask spread paid on all futures and option trades |

### 8.3 Empirical P&L Attribution on `TRAIN` (`Feb 2021`, 297 Days)

| Strategy | `pnl_prezzo` RMS | `pnl_volatilita` RMS | `pnl_tempo` RMS | `pnl_interessi` RMS | `pnl_costi` RMS | **Total `pnl` RMS** | **MSE ($\text{USD}^2$)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S0` No hedge | \$438,909 | \$159,951 | \$17,557 | \$0 | \$0 | **\$574,998** | $3.31 \times 10^{11}$ |
| `S1` Delta (futures) | \$46,806 | \$159,951 | \$17,557 | \$52 | \$823 | **\$184,554** | $3.41 \times 10^{10}$ |
| `S2` Delta + 1 dyn opt | \$11,158 | \$41,293 | \$17,557 | \$66 | \$5,885 | **\$44,686** | $2.00 \times 10^{9}$ |
| `S3` Static + delta | \$5,076 | \$20,425 | \$17,557 | \$67 | \$6,281 | **\$14,814** | $2.19 \times 10^{8}$ |
| **`S4` Static + delta + vega** | **\$4,175** | **\$17,165** | **\$17,557** | **\$65** | **\$8,348** | **\$14,005** | **$1.96 \times 10^{8}$** |

> **Key Attribution Insight — Theta Cancellation:** Notice that in `S4`, total daily P&L RMS (**\$14,005**) is *smaller* than both `pnl_tempo` RMS (\$17,557, cumulative −\$4.15M) and `pnl_volatilita` RMS (\$17,165, cumulative +\$3.65M). This happens because `pnl_tempo` isolates the **collar's theta**, while the **opposite-sign theta of the static listed options** sits inside `pnl_volatilita` ($\text{VM}_{\text{opt}} - \text{VM}_{\text{opt, price}}$). Across the 297 days, the collar's theta and the static opposite collar's theta cancel almost dollar-for-dollar, collapsing net daily residual variance.

---

## 9. Empirical Performance, Ablations & Cross-Regime Robustness

All numbers below reflect the latest **v2.1** codebase (`Federico/output/train_feb2021/risultati.json`, `Federico/output/prova_dic2020/risultati.json`, and `Federico/CHANGES_v2.md`).

### 9.1 Training Collar (`Feb 2021`, `COJ21`/`COK21`, 297 Days)

Emission `2020-01-06`: $K_{\text{put}} = 44.22\text{ USD/bbl}$, $\text{Call}(78) = \text{Put}(44.22) = 1.091\text{ USD/bbl}$, realized average = \$62.20/bbl (collar expired worthless, $V_T = 0$).

| Strategy | MSE ($\text{USD}^2$) | MSE / bbl² | Daily RMS P&L | Max $\|\text{P\&L}\|$ | Total Costs | Final $\Pi_T$ | Fut / Opt Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S0` No hedge | $3.31 \times 10^{11}$ | 0.33062 | \$575.0k | \$3,972k | \$0 | \$0 | 0 / 0 |
| `S1` Delta with futures | $3.41 \times 10^{10}$ | 0.03406 | \$184.6k | \$1,497k | \$105.0k | +\$462.6k | 435 / 0 |
| `S2` Delta + vega (1 option) | $2.00 \times 10^{9}$ | 0.00200 | \$44.7k | \$337k | \$730.5k | −\$1,012.3k | 548 / 87 |
| `S3` Static opposite collar + delta | $2.19 \times 10^{8}$ | 0.00022 | \$14.8k | \$85k | \$348.9k | −\$374.9k | 404 / 30 |
| **`S4` Static + delta + vega (`BEST`)** | **$1.96 \times 10^{8}$** | **0.00020** | **\$14.0k** | **\$97k** | **\$492.9k** | **−\$643.5k** | **427 / 156** |

- `S4` reduces MSE by **−99.94%** vs. `S0`, **−99.42%** vs. `S1`, and **−90.18%** vs. `S2`.

### 9.2 Pseudo-OOS Check (`Dec 2020`, `COG21`/`COH21`, 257 Days)

An unseen collar inside the training window (never tuned on): emission `2020-01-06`, $K_{\text{call}} = 79.00$, $K_{\text{put}} = 44.52\text{ USD/bbl}$, premium = \$0.912/bbl, realized average = \$50.24/bbl.

| Strategy | MSE ($\text{USD}^2$) | Daily RMS P&L | Max $\|\text{P\&L}\|$ | Total Costs | Final $\Pi_T$ | Fut / Opt Trades |
|---|---:|---:|---:|---:|---:|---:|
| `S0` No hedge | $4.70 \times 10^{11}$ | \$685.8k | \$4,399k | \$0 | \$0 | 0 / 0 |
| `S1` Delta with futures | $4.42 \times 10^{10}$ | \$210.2k | \$1,823k | \$92.3k | +\$1,323.5k | 462 / 0 |
| `S2` Delta + vega (1 option) | $1.93 \times 10^{9}$ | \$44.0k | \$380k | \$579.3k | −\$687.2k | 472 / 81 |
| `S3` Static opposite collar + delta | $5.04 \times 10^{8}$ | \$22.4k | \$160k | \$364.7k | −\$295.4k | 464 / 31 |
| **`S4` Static + delta + vega (`BEST`)** | **$2.01 \times 10^{8}$** | **\$14.2k** | **\$65k** | **\$422.0k** | **−\$561.2k** | **457 / 149** |

Notice how `S3` degrades sharply on `Dec 2020` ($5.04 \times 10^8$, because `16/6` roll creates larger Asian-vs-European vega mismatch), whereas **`S4` maintains $2.01 \times 10^8$**—virtually identical to its training MSE!

### 9.3 Ten-Collar Cross-Regime Robustness (`CHANGES_v2.md`)

Every v2 enhancement (settlement smiles, business-day vol time, opportunistic ramp-up, full-life trimming) was accepted **only if it improved or matched the prior v1 baseline across all 5 development collars**, and then validated on **5 additional untouched collars**:

| Test Set | Collar / Emission Regime | Prior Version (26 Nov) | **v2.1 (`S4`)** | Change |
|---|---|---:|---:|---:|
| *Dev 1* | Training (`Feb 2021`, emitted `6 Jan 2020`) | $2.18 \times 10^8$ | **$1.96 \times 10^8$** | **−10.1%** |
| *Dev 2* | Pseudo-OOS (`Dec 2020`, emitted `6 Jan 2020`) | $2.51 \times 10^8$ | **$2.01 \times 10^8$** | **−19.9%** |
| *Dev 3* | `Dec 2020`, re-emitted `2 Mar 2020` (pre-crash shock) | $2.91 \times 10^8$ | **$2.65 \times 10^8$** | **−8.9%** |
| *Dev 4* | `Dec 2020`, re-emitted `1 Apr 2020` (peak crisis vol) | $4.23 \times 10^8$ | **$3.71 \times 10^8$** | **−12.3%** |
| *Dev 5* | `Dec 2020`, re-emitted `1 Jun 2020` (post-crash rally) | $3.07 \times 10^8$ | **$2.81 \times 10^8$** | **−8.5%** |
| *Holdout 6* | `Dec 2020`, emitted `3 Feb 2020` | $8.59 \times 10^8$ | **$8.33 \times 10^8$** | **−3.0%** |
| *Holdout 7* | `Dec 2020`, emitted `4 May 2020` | $4.86 \times 10^8$ | $5.39 \times 10^8$ | +10.9% |
| *Holdout 8* | `Dec 2020`, emitted `1 Jul 2020` | $1.88 \times 10^8$ | **$1.71 \times 10^8$** | **−9.0%** |
| *Holdout 9* | `Dec 2020`, emitted `3 Aug 2020` | $1.15 \times 10^8$ | $1.23 \times 10^8$ | +7.0% |
| *Holdout 10* | `Jan 2021` (`Mar21/Apr21`), emitted `6 Jan 2020` | $1.82 \times 10^8$ | **$1.29 \times 10^8$** | **−29.1%** |

`S4` v2.1 wins on **8 of 10 collars** (averaging ~−6% further MSE reduction on the five untouched holdouts).

### 9.4 Sensitivity & Ablation Studies (`train_feb2021/risultati.json`)

#### Structural Ablations (`VARIANTS` & Smile Model)
| Ablation (single change vs. `S4` baseline $1.96 \times 10^8$) | MSE ($\text{USD}^2$) | Factor vs. `S4` | Takeaway |
|---|---:|---:|---|
| **`S4` Baseline (PCHIP, smile delta, front static, vega-scaled)** | **$1.96 \times 10^8$** | **1.00×** | Chosen configuration |
| Pure Black-76 sticky-strike option delta (`option_delta_smile=False`) | $4.21 \times 10^9$ | **21.47×** | Smile-consistent option delta is non-negotiable |
| Static collar placed on Leg 2 `May21` (`static_leg=1`) | $1.13 \times 10^9$ | **5.75×** | Front-month options match expiry/gamma/skew far better |
| Quadratic parabola smile instead of PCHIP (`smile_method="quadratic"`) | $5.94 \times 10^8$ | **3.03×** | PCHIP eliminates wing interpolation error ($K_{\text{put}}$ shifts to 43.64) |
| Static collar fixed at 1M bbl notional (`static_scale="notional"`) | $1.78 \times 10^8$ | 0.91× | Slightly better on `TRAIN`, but over-hedges & underperforms on wider roll collars (`PSEUDO_OOS`) |

#### Parameter Sweeps (Low Overfitting Sensitivity)
- **Delta Deadband (`S1`):** `0 lots` ($3.41 \times 10^{10}$, \$105k cost) $\to$ `5 lots` ($3.44 \times 10^{10}$) $\to$ `10 lots` ($3.46 \times 10^{10}$) $\to$ `50 lots` ($4.04 \times 10^{10}$) $\to$ `100 lots` ($4.50 \times 10^{10}$). Strictly optimal at **0 lots**.
- **Vega Deadband (`S4`):** Flat plateau between `0.00` ($1.95 \times 10^8$, 278 trades), **`0.05` ($1.96 \times 10^8$, 156 trades)**, and `0.10` ($1.96 \times 10^8$, 121 trades), rising gently at `0.25` ($2.02 \times 10^8$) and `0.50` ($2.30 \times 10^8$).
- **Static Vega Multiplier (`static_vega_mult`):** `0.7` ($3.89 \times 10^8$) $\to$ `0.8` ($2.97 \times 10^8$) $\to$ `0.9` ($2.30 \times 10^8$) $\to$ **`1.0` ($1.96 \times 10^8$)** $\to$ `1.1` ($1.89 \times 10^8$, +\$88k costs) $\to$ `1.2` ($2.12 \times 10^8$). Physically anchored at **1.0×** without curve-fitting.
- **Entry Phasing (`static_phase_days`):** On `TRAIN`, $k=1$ gives $4.50 \times 10^8$, **$k=5$ ($k^*$) gives $1.96 \times 10^8$**, $k=10$ gives $1.86 \times 10^8$, and $k=60$ degrades to $3.41 \times 10^8$. Crucially, on the `2 Mar 2020` pre-crash emission, fixed slow phasing explodes ($k=10 \to 3.47 \times 10^9$; $k=20 \to 7.18 \times 10^9$; $k=60 \to 1.46 \times 10^{10}$), whereas adaptive $k^*$ holds it to **$2.65 \times 10^8$**.

#### Ideas Tested and Explicitly Discarded (`CHANGES_v2.md`)
- Selecting the put/call twin with lower spread for static legs (worse on most collars);
- Picking static strikes by lowest spread-per-vega (introduces strike/skew mismatch);
- Placing the dynamic vega option ATM or on the front contract `Apr21` (only helped `TRAIN`, failed OOS);
- Adding a dedicated **gamma layer** with shorter-dated listed options (`Feb21`/`Mar21`): in Jan–Mar 2020, shorter maturities carried only ~1.2× the gamma-per-vega of `Apr21`, meaning gamma neutralization would require notionals several times larger than the entire static hedge, blowing up spread costs.

---

## 10. Out-of-Sample Test Readiness (`Oct 2022`), Codebase Map & Reproduction

### 10.1 October 2022 Test Collar Configuration (`config.py → TEST`)

The entire pipeline depends strictly on an immutable `CollarConfig` dataclass—**zero code changes** are needed to run the out-of-sample test once the professors release the test parquet:

- **Emission Date:** `2021-04-06` (already present in the training parquet: $F_1(\text{COZ22}) = \$58.77$, $F_2(\text{COF23}) = \$58.63$, both wings cleanly bracketed by liquid `COZ22` strikes)
- **Averaging Window:** October 2022 (`20` fixings on `COZ22`, `1` fixing on `COF23` on `2022-10-31`)
- **Call Strike:** `K_call = 78.00` USD/bbl; `K_put` solved automatically on `2021-04-06`
- **2022 Rally Protection:** Because Brent rallied well above \$78 during 2022, `S4`'s **time-value expiry rule** (`time_val <= spread`), **continuous wing trimming** (with the \$2k/pt material floor), and **zero phantom vega suppression** are specifically designed to handle deep-ITM `COZ22` Calls cleanly without unnecessary liquidation spreads or noisy late-life option churn.

### 10.2 Codebase Map (`Federico/codice/`)

| File | Purpose |
|---|---|
| [`config.py`](Federico/codice/config.py) | `IVFilters`, `ModelConfig`, and `CollarConfig` definitions (`TRAIN`, `PSEUDO_OOS`, `TEST`). |
| [`data.py`](Federico/codice/data.py) | Parquet + Excel loading, post-expiry futures merging, SOFR alignment, integrity checks. |
| [`fixing_calendar.py`](Federico/codice/fixing_calendar.py) | ICE Brent contract parsing, expiry dates, Annex B roll schedule, business-day `year_frac`. |
| [`vol.py`](Federico/codice/vol.py) | Undiscounted Black-76, vectorized bisection IV, liquidity filtering, $C^1$ PCHIP/quadratic smiles. |
| [`corr.py`](Federico/codice/corr.py) | Strictly causal RiskMetrics EWMA correlation ($\lambda = 0.94$). |
| [`pricer.py`](Federico/codice/pricer.py) | Two-moment lognormal matching (`price_mm`), exact MC with CV (`price_mc`), `solve_k_put`, `mc_vanilla_convergence`. |
| [`greeks.py`](Federico/codice/greeks.py) | Bump-and-reprice collar Greeks (`collar_greeks`) and sticky-moneyness option delta (`option_delta_smile`). |
| [`strategy.py`](Federico/codice/strategy.py) | Declarative `HedgeStrategy` configs (`S0`–`S4`, `BEST = S4`, `VARIANTS`). |
| [`backtest.py`](Federico/codice/backtest.py) | Strategy-independent `prepare()` and daily simulation engine `run_backtest()` with 5-component attribution. |
| [`report_plots.py`](Federico/codice/report_plots.py) | Generates all English publication-ready charts in `Federico/output/`. |
| [`main.py`](Federico/codice/main.py) | CLI entry point for training/pseudo-OOS (`python main.py`) and test (`python main.py --test`). |
| [`tests/`](Federico/codice/tests/) | 44 automated pytest checks covering calendar, IV inversion, $C^1$ wings, MC convergence, accounting identity, lot sizing, and hedging efficacy. |

### 10.3 Running the Replication Package

```bash
cd Federico/codice
python -m venv ../.venv
source ../.venv/bin/activate
pip install -r requirements.txt

# 1. Verify all 44 automated unit and regression tests (~10s)
python -m pytest -q tests

# 2. Run training (Feb 2021) + pseudo-OOS (Dec 2020) + sensitivity/MC validation + charts (~1-2 min)
python main.py

# 3. Run the October 2022 out-of-sample test collar
#    (place test parquet in Federico/dati/ and verify TEST.data_file in config.py)
python main.py --test
```
