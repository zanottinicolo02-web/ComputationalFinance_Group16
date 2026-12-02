# Hedging Strategy Guide: Intuition (`S1`–`S4`) & Technical Breakdown of `S4`

**Project:** Computational Finance 2025/2026 — Calibration and Hedging Lab (Group 16)  
**Reference Code:** [`Federico/codice/`](Federico/codice/) (Version **v2.1**, 2 December)

### Framing the Problem
As the market maker, we sell a zero-cost Asian collar to the client, so our position is:
- **Long Asian Put** at $K_{\text{put}} \approx 44.22\text{ USD/bbl}$
- **Short Asian Call** at $K_{\text{call}} = 78.00\text{ USD/bbl}$
- On **$1{,}000{,}000\text{ bbl}$** of the arithmetic average of Brent futures over the averaging month (`Feb 2021` in training: 95% `Apr21` / `COJ21` + 5% `May21` / `COK21`; `Oct 2022` in test: 95.2% `Dec22` / `COZ22` + 4.8% `Jan23` / `COF23`).

The competition ranks strategies by **mean squared daily P&L**:

$$\text{MSE} = \frac{1}{T}\sum_{t=1}^{T}\text{P\&L}_t^2 \quad [\text{USD}^2]$$

Because daily P&L is **squared** (including Day-0 initial trading costs), **a single bad day hurts disproportionately**: one \$200k loss day contributes $4 \times 10^{10}$ to $\sum \text{P\&L}_t^2$, the same as **400 days** of \$10k P&L. Every step from `S1` to `S4`—and every single rule inside `S4`—is built to eliminate big single-day P&L spikes, whether caused by market shocks or by concentrated transaction costs.

---

## Part 1: Intuitive Progression from `S1` to `S4`

*(For reference, `S0` Unhedged has Training MSE = $3.31 \times 10^{11}\ \text{USD}^2$, daily RMS P&L = **\$575k**, worst day = **\$3.97M**.)*

### `S1` — Delta Hedge with Futures
- **Training Performance:** MSE = **$3.41 \times 10^{10}\ \text{USD}^2$** | Daily RMS P&L = **\$185k** | Worst day = **\$1.50M** | Costs = **\$105k**.
- **Instruments used:** Only **`Apr21` and `May21` futures**, rebalanced daily in integer 1,000 bbl lots.
- **What you hedge:** **First-order directional price risk ($\Delta_1, \Delta_2$)**. If Brent moves slightly up or down and implied volatility stays unchanged, futures gains/losses offset the collar's move.
- **What you do NOT hedge:** **All volatility and nonlinear curvature risks:**
  - **Vega** (moves in the level of implied volatility),
  - **Skew & vanna** (implied volatility tilting differently at \$44 vs. \$78 as oil moves),
  - **Gamma** (convexity: on large oil moves, the collar's delta bends away from your linear futures position),
  - **Theta** (time decay).
- **Why you must improve:** Futures have zero vega and zero gamma. When COVID hit in March 2020 and implied volatility exploded from 24% to >90%, `S1` absorbed the entire volatility and convexity shock unhedged.

---

### `S2` — Delta + Dynamic Vega with One Option
- **Training Performance:** MSE = **$2.00 \times 10^{9}\ \text{USD}^2$** | Daily RMS P&L = **\$45k** | Worst day = **\$337k** | Costs = **\$730k**.
- **Instruments used:** **`Apr21` & `May21` futures** + **one liquid OTM listed option on `May21`**, dynamically resized whenever target quantity changes by >5% and anchored near whichever collar wing (`K_put` or `K_call`) currently has larger vega.
- **What you hedge:** Both leg deltas ($\Delta_1, \Delta_2$) **plus net parallel vega** ($\mathcal{V}_{\text{put}} + \mathcal{V}_{\text{call}}$). Using `May21` ensures the option stays alive through the end of the averaging month.
- **What you do NOT hedge:**
  1. **Two-wing skew & vanna risk:** Near the middle of the collar, you are simultaneously **long ~\$120k/pt vega at \$44** and **short ~\$161k/pt vega at \$78**. Net vega looks small (-\$41k/pt), so `S2` holds only a small option—yet if downside put vol spikes while upside call vol drops (a skew twist), you suffer a large unhedged loss.
  2. **Opposite-sign gamma & theta:** A single option at one strike cannot be short convexity at \$44 and long convexity at \$78 simultaneously.
  3. **Maturity basis:** Hedging a 95% `Apr21` exposure with a `May21` option leaves `Apr21`–`May21` vol-curve basis risk.
  4. **Heavy dynamic spread churn:** As Brent crashes from \$61 to \$25 and rallies back to \$65, net vega flips sign and swings wildly; constantly resizing and rolling that single option burns **\$730k** in bid-ask spreads (the highest transaction cost of all strategies).
- **Why you must improve:** Even though `S2` cuts MSE by 94% vs. `S1`, it fights a two-wing product with a one-wing instrument and pays massive recurring option spreads.

---

### `S3` — Static Opposite Collar + Delta
- **Training Performance:** MSE = **$2.19 \times 10^{8}\ \text{USD}^2$** | Daily RMS P&L = **\$14.8k** | Worst day = **\$85k** | Costs = **\$349k**.  
- **Unseen `Dec 2020` Check:** MSE = **$5.04 \times 10^{8}\ \text{USD}^2$** | Daily RMS P&L = **\$22.4k** *(notice the jump!)*.
- **Instruments used:** **`Apr21` & `May21` futures** + a **static "opposite collar" on `Apr21`** built over 10 days: **short 1M bbl of `Apr21` Puts** around $K_{\text{put}}$ and **long 1M bbl of `Apr21` Calls** around $K_{\text{call}}$.
- **What you hedge:** Almost the **entire risk surface in one shot:**
  - **Both wings' vega separately** $\implies$ cancels **parallel vega, smile skew, and vanna**,
  - **Both wings' gamma** (short gamma at \$44 offsets our long put gamma; long gamma at \$78 offsets our short call gamma),
  - **Theta** (the static options' time decay cancels the collar's time decay almost dollar-for-dollar),
  - **Deltas** (futures neutralize the small remaining linear delta).
  - Because the option position is *static*, you pay the option bid-ask spread basically **once** rather than churning all year.
- **What you do NOT hedge:**
  1. **Asian vs. European mismatch:** An Asian average over a full month has lower variance than a single expiry price, so 1M bbl of European options **over-hedges vega**. That mismatch widens dramatically as the averaging month approaches—and is even worse when more fixings fall on Leg 2 (exposing `S3` on `Dec 2020`, where MSE jumps to $5.04 \times 10^8$).
  2. **No residual vega hedge:** Once the static wings drift out of sync with the collar—or get closed 10 days before expiry—nothing hedges the remaining vega.
  3. **Rigid 10-day ramp-up risk:** A fixed 10-day entry leaves the book exposed if a volatility shock hits right after emission.
- **Why you must improve:** `S3` proves the power of replicating both wings statically, but it is "fire-and-forget" and becomes brittle when the Asian-vs-European gap widens or a crash hits during entry.

---

### `S4` — Phased Static Opposite Collar + Lifecycle Management + Dynamic Residual Vega + Smile Delta (`BEST`)
- **Training Performance:** MSE = **$1.96 \times 10^{8}\ \text{USD}^2$** | Daily RMS P&L = **\$14.0k** | Worst day = **\$97k** | Costs = **\$493k**.  
- **Unseen `Dec 2020` Check:** MSE = **$2.01 \times 10^{8}\ \text{USD}^2$** | Daily RMS P&L = **\$14.2k** *(rock-solid generalization!)*.
- **Instruments used:** **Vega-matched static opposite collar on Leg 1 (`Apr21`)** + **one dynamic OTM option on Leg 2 (`May21`)** + **both futures (`Apr21` & `May21`)**.
- **What you hedge:** Everything `S3` hedges (deltas, two-wing vega, skew, vanna, gamma, theta) **plus** the residual Asian-vs-European vega mismatch across the entire life of the collar, entry/exit spread spikes, and expiry/deep-ITM edge cases.
- **What remains unhedged (the irreducible floor):** Small residual Asian-vs-European **gamma/basis** (too small to justify extra option spreads—a short-dated gamma hedge layer was analyzed and rejected because shorter options have only ~1.2× the gamma-per-vega of `Apr21`, requiring prohibitive notional), 1,000 bbl lot rounding, and unavoidable bid-ask costs.

### Summary: Which Layers and Features Are Active Across `S1`–`S4`?

Foundational conventions are shared across strategies so comparisons are apples-to-apples, while the lifecycle and execution refinements are active **only in `S4`** ([`strategy.py`](Federico/codice/strategy.py)):

| Feature / Layer | `S1` Delta | `S2` Delta+Vega | `S3` Static+Delta | **`S4` (`BEST`)** |
|---|:---:|:---:|:---:|:---:|
| **Shared modeling** (settle smiles, `/252` vol time, `tanh` wings) | ON | ON | ON | **ON** |
| **Daily dual-leg futures delta** (`delta_band_lots = 0`) | ON | ON | ON | **ON** |
| **Smile-consistent option delta** (`option_delta_smile = True`) | — | ON | ON | **ON** |
| **Dynamic Leg-2 vega** (`dominant` anchor, `5%` band, `$10` switch) | — | ON | — | **ON** |
| **Static opposite collar on Leg 1** + `let_expire` rule | — | — | ON (`1M` bbl, `10d` fixed) | **ON** |
| **Vega-matched static sizing** (`collar_vega`, 1.0×) | — | — | OFF | **ON only in `S4`** |
| **Adaptive entry phasing ($k^* \in [3, 12]$)** | — | — | OFF | **ON only in `S4`** |
| **Opportunistic spread-aware ramp-up** | — | — | OFF | **ON only in `S4`** |
| **Defer dynamic vega during ramp-up** | — | — | — | **ON only in `S4`** |
| **Continuous over-hedge wing trimming** (`trim_days = 10,000`) | — | — | OFF | **ON only in `S4`** |
| **5-day phased early exit** (`exit_days = 5`) | — | — | OFF (`1d`) | **ON only in `S4`** |

---

## Part 2: Technical Details of `S4` — Layer by Layer

For every single component in `S4`, below is **what it is**, **what it does**, **why it is added**, and **what advantage it contributes**.

---

### Layer 1 — Phased, Opportunistic Static Opposite Collar (Front Contract)

#### 1.1 Front-Contract Static Opposite Collar
- **What it is:** A static portfolio of listed options on **Leg 1** (`static_leg = 0`: `Apr21`/`COJ21` in training, `Dec22`/`COZ22` in test), taking the exact opposite side of our OTC collar (short listed puts near $K_{\text{put}}$, long listed calls near $K_{\text{call}}$).
- **What it does:** On emission date $t_0$ (`_static_portfolio`), selects tradable Leg-1 puts and calls passing liquidity filters (`bid > 0`, `rel_spread <= 0.60`, `ttm_days >= 20`) to form the core static hedge.
- **Why it is added:** 95% of the collar's fixings reference the front contract, so front-month options match the collar's maturity, gamma, theta, and smile skew far more closely than second-month options.
- **Advantage contributed:** Anchors the hedge to the exact risk surface of the collar. Placing the static collar on Leg 2 (`May21`) instead makes MSE **5.75× worse** ($1.13 \times 10^9$ vs. $1.96 \times 10^8$).

#### 1.2 Linear Strike Bracketing
- **What it is:** The strike-selection rule inside `_static_portfolio` for mapping non-listed OTC strikes ($K_{\text{put}} = 44.22$, $K_{\text{call}} = 78.00$) onto listed ICE Brent strikes.
- **What it does:** If target strike $K$ lies strictly between two liquid quoted strikes $K_a < K < K_b$, it splits notional linearly with weight $1 - w$ on $K_a$ and $w = (K - K_a)/(K_b - K_a)$ on $K_b$ (e.g., `Call 78` $\to$ 40% `Call 75` + 60% `Call 80`). If $K$ lies outside the quoted range, it assigns 100% to the nearest quoted strike (on `TRAIN`, no strike below 45 is quoted on Day 0, so 100% of the put wing goes to `Put 45`).
- **Why it is added:** Exact OTC strikes rarely exist on the exchange; picking a single neighboring strike biases strike exposure and skew.
- **Advantage contributed:** Closely replicates the collar's local payoff, vega, and skew across both wings using only liquid listed strikes.

#### 1.3 Vega-Matched Wing Sizing
- **What it is:** Scaling rule `static_scale = "collar_vega"` with `static_vega_mult = 1.0`.
- **What it does:** Instead of trading a flat 1,000,000 bbl per wing (like `S3`), it computes each wing's scaling factor on Day 0:
  $$\text{scale}_{\text{wing}} = -\frac{\mathcal{V}_{\text{collar, wing}}(t_0)}{\sum_{r \in \text{wing}} \text{sign} \cdot N_{\text{bbl}} \cdot w_r \cdot \mathcal{V}_{\text{opt}}(r)}$$
  and rounds to 1,000 bbl lots. On `TRAIN`, this sets the target static book to **−889,000 bbl `Put 45`**, **+377,000 bbl `Call 75`**, and **+565,000 bbl `Call 80`** (1,831,000 bbl gross instead of 2,000,000 bbl).
- **Why it is added:** An arithmetic average has lower variance than a single terminal fixing, so 1M bbl of European options starts out over-hedging the collar's vega.
- **Advantage contributed:** Starts each wing strictly vega-neutral, avoids paying upfront spread on excess notional, and generalizes dramatically better to collars with heavier Leg-2 rolls (e.g., `Dec 2020`).

#### 1.4 Volatility-Adaptive Entry Phasing ($k^*$)
- **What it is:** Causal Day-0 ramp-up schedule (`static_phase_days = 0` $\to$ `_adaptive_phase_days`, bounded to $k^* \in [3, 12]$ days).
- **What it does:** Instead of entering the entire 1.83M bbl static book on Day 0 (or over a fixed arbitrary horizon), it computes the Day-0 total half-spread cost $C_{\text{tot}}$ and an estimate of daily unhedged vega risk $\sigma_{\text{vega}}$ (from Day-0 collar leg vega and Day-0 ATM vol), and chooses:
  $$k^* = \text{clip}\!\left(\text{round}\!\left(\sqrt{3}\,\frac{C_{\text{tot}}}{\sigma_{\text{vega}}}\right),\; 3,\; 12\right)$$
  spreading the baseline purchase linearly over $k^*$ trading days (`TRAIN`: $k^* = 5$ days; `Mar/Apr 2020` crisis emissions: $k^* = 3$–$4$ days).
- **Why it is added:** Under the quadratic metric, paying ~\$310k in spreads on Day 0 ($k = 1$) creates a massive Day-0 squared spike that **more than doubles full-year MSE** ($4.50 \times 10^8$ vs. $1.96 \times 10^8$). Conversely, phasing too slowly ($k = 20$–$60$) leaves the book exposed if a volatility shock hits right after emission (`2 Mar 2020`: $k = 40$ explodes to $1.13 \times 10^{10}$!).
- **Advantage contributed:** Analytically minimizes $C_{\text{tot}}^2 / k + \frac{k}{3}\sigma_{\text{vega}}^2$ using only Day-0 information—smoothing Day-0 spread costs in calm markets while automatically accelerating entry in volatile markets (holding `2 Mar 2020` to **$2.65 \times 10^8$**).

#### 1.5 Opportunistic Spread-Aware Execution
- **What it is:** Spread-sensitive acceleration rule `static_opportunistic = True` active during entry days $t < k^* - 1$.
- **What it does:** Each ramp-up day, it compares each static option's current spread $\text{sp}_t$ against its Day-0 spread $\text{sp}_0$ via $\text{mult}_t = \text{clip}(\text{sp}_0 / \text{sp}_t,\, 1.0,\, 2.0)$ and sets target $\text{want}_t = q_{t-1} + (\text{target} / k^*)\cdot \text{mult}_t$, clipped between the baseline linear schedule $\text{sched}_t$ and the full `target`. On tight-spread days it buys up to **2×** the daily slice; on wide-spread days it sticks to the baseline schedule (never falling behind); on day $k^*-1$ it finishes any remaining balance.
- **Why it is added:** ICE Brent option spreads fluctuate wildly day-to-day (e.g., `Put 45 Apr21` tightened from \$0.40 on Day 0 to \$0.10 shortly after).
- **Advantage contributed:** Captures temporary liquidity windows to build the static hedge cheaper, reducing MSE by **−6%** on `TRAIN`, **−12%** on `Dec 2020`, and **−21%** on `Jan 2021`. *(Honest trade-off: on rare emissions where spreads jump right after a fast buy it can cost ~+10%, so it is kept as an explicit parameter.)*

#### 1.6 Deferred Dynamic Hedge During Ramp-Up
- **What it is:** Coordination flag `static_defer_dynamic = True`.
- **What it does:** Suppresses Layer-3 dynamic vega trades during days $t < k^*$ while Layer 1 is still phasing in.
- **Why it is added:** While the static collar is only 20%–80% built on Days 0–3, residual vega looks artificially large. Without this flag, Layer 3 would immediately buy a huge temporary `May21` option on Day 0 only to dump it 3 days later once Layer 1 finishes.
- **Advantage contributed:** Eliminates an unnecessary week-1 round-trip option spread.

---

### Layer 2 — Full-Lifecycle Static Wing Management

#### 2.1 Continuous Over-Hedge Wing Trimming
- **What it is:** Wing-level rebalancing rule `static_trim_days = 10_000` (active across the **entire life** after ramp-up, $t \ge k^*$).
- **What it does:** Every day, it compares each static wing's total vega $|\mathcal{V}_{\text{wing}}|$ against the corresponding collar wing's vega $|\mathcal{V}_{\text{collar, wing}}|$. If the static wing is over-hedged by more than both 15% and a \$2,000/pt materiality floor:
  $$|\mathcal{V}_{\text{wing}}| - |\mathcal{V}_{\text{collar, wing}}| > \max\!\big(0.15\,|\mathcal{V}_{\text{collar, wing}}|,\; 0.002\,N_{\text{bbl}}\big)$$
  then for every wing option still carrying genuine time value (`time_val > spread`), it trims the position proportionally toward $|\mathcal{V}_{\text{collar, wing}}| / |\mathcal{V}_{\text{wing}}|$, capped at **25% of original target per day** (min 1 lot).
- **Why it is added:** As the averaging window approaches (or futures drift), Asian collar vega shrinks faster than European option vega. Leaving an oversized static wing untouched forces Layer 3 (`May21`) to open an **opposite-sign** option to cancel the excess—creating a risky `Apr21` vs. `May21` **calendar spread** and extra spread costs. Meanwhile, the \$2k/pt floor ensures we never waste spreads trimming deep-ITM/OTM wings with tiny residual vega.
- **Advantage contributed:** Directly eliminates static over-hedging at the source without creating calendar-spread basis risk or single-day liquidation spikes (thanks to the 25%/day cap).

#### 2.2 Phased Early Exit Before Expiry
- **What it is:** Gradual unwind schedule defined by `static_close_days = 10` and `static_exit_days = 5`.
- **What it does:** Once a static option enters the exit window (`ttm_days < 10 + 5 - 1 = 14`) and still has meaningful time value (`time_val > spread`), its remaining position is ramped down linearly over 5 days toward zero: $\text{tgt\_exit} = \text{round}_{1000}(\text{target} \cdot \max((\text{ttm\_days} - 9)/5,\, 0))$.
- **Why it is added:** Front-month options expire 3 business days before the averaging month ends and suffer thin liquidity and pin risk in their last 10 days. Liquidating a large live position all in one day at `ttm_days = 10` causes a squared closing-spread spike.
- **Advantage contributed:** Smooths closing transaction costs over 5 days under the quadratic objective while avoiding last-week liquidity/pin risk.

#### 2.3 Time-Value Expiry Rule
- **What it is:** Zero-cost expiry rule `static_let_expire = True`.
- **What it does:** Near expiry (`ttm_days < 14`), it computes each option's **time value** $\text{time\_val} = \max(\text{price} - \text{intrinsic},\, 0)$. Whenever $\text{time\_val} \le \text{spread}$, it skips closing the option, flags `letting_expire = True` (once `ttm_days < 10`), and holds it to expiry, where its intrinsic value settles automatically via variation margin at **\$0 closing spread**.
- **Why it is added:** Paying half the bid-ask spread to close an option with almost no remaining time value costs *more* than the residual optionality risk.
- **Advantage contributed:** Eliminates needless closing spreads on expiring options—and because it checks **time value** rather than raw price, it protects **both** deep-OTM options (`Feb 2021`) **and deep-ITM options** (essential for the `Oct 2022` test if Brent rallies well above \$78 and `COZ22` 75/80 Calls expire deep ITM!).

#### 2.4 Zero Phantom Vega Suppression
- **What it is:** Expiry-noise filter inside the daily static loop (`letting_expire` or `time_val <= 0.02` with `ttm_days < 25`).
- **What it does:** Whenever an expiring static option meets that condition, its vega contribution to `static_vega` is forced to **`0.0`**, and its delta contribution is forced to **pure intrinsic** (`0` if OTM, `+qty` for ITM call, `−qty` for ITM put).
- **Why it is added:** Near expiry, options stuck at a \$0.01 minimum exchange tick can invert to wild, noisy implied volatilities and fake vega, tricking Layer 3 into trading against tick-floor noise.
- **Advantage contributed:** Keeps the dynamic vega and delta hedges clean and stable during the final month.

---

### Layer 3 — Dynamic Residual Vega Hedge (Second Contract)

#### 3.1 Single Liquid Option on the Second-Nearby Contract
- **What it is:** Dynamic vega sleeve `vega_mode = "single"` trading **Leg 2** (`May21`/`COK21` in training, `Jan23`/`COF23` in test), filtered by `bid > 0`, `option_max_rel_spread = 0.60`, and `option_min_ttm_days = 20`.
- **What it does:** Targets the net residual vega left over after Layer 1/2: $\mathcal{V}_{\text{res}} = \mathcal{V}_{\text{collar}} + \mathcal{V}_{\text{static}}$, sizing $\psi^* = \text{round}_{1000}(-\mathcal{V}_{\text{res}} / \mathcal{V}_{\text{opt, 1 bbl}})$.
- **Why it is added:** Unlike Leg-1 options (which expire before the last fixing date), Leg-2 options stay liquid and alive **past the end of the averaging month**, seamlessly covering Asian-vs-European vega residuals all the way to settlement.
- **Advantage contributed:** Closes the residual vega gap that makes `S3` brittle on wider-roll collars (cutting `Dec 2020` MSE by **60%**, from $5.04 \times 10^8$ down to **$2.01 \times 10^8$**).

#### 3.2 Dominant-Wing Strike Anchoring & OTM Entry
- **What it is:** Strike reference rule `vega_reference = "dominant"` with OTM filtering (`cand[cand.otm]`) for new selections.
- **What it does:** Sets the target reference strike $K_{\text{ref}}$ to `K_call` if $|\mathcal{V}_{\text{call}}| > |\mathcal{V}_{\text{put}}|$, otherwise `K_put`, and picks the closest liquid OTM strike on Leg 2.
- **Why it is added:** Anchoring the residual hedge near whichever collar wing currently drives the risk aligns its skew/vanna exposure with the active wing, while entering OTM ensures tight bid-ask spreads.
- **Advantage contributed:** Better local smile tracking and lower spreads than an ATM or fixed-strike dynamic option.

#### 3.3 Hold-if-ITM Policy & \$10 Strike-Switch Hysteresis
- **What it is:** Anti-churn switching rule `option_switch_distance = 10.0` USD plus ITM retention in `_hedge_option_candidates`.
- **What it does:** Keeps an already-held option even if market moves push it ITM (as long as it remains tradable), and switches to a new OTM strike **only** if the current option drops out of the tradable set or another liquid OTM strike is at least **\$10.00/bbl closer** to $K_{\text{ref}}$.
- **Why it is added:** An ITM option has the exact same vega as its OTM twin; rolling strikes on every \$5 oil move would burn **two** bid-ask spreads (close old + open new) for minimal benefit.
- **Advantage contributed:** Prevents relentless strike-rolling churn during volatile price swings.

#### 3.4 5% Quantity Rebalancing Deadband
- **What it is:** No-trade buffer `vega_band = 0.05` (plus `0.5 lot` = 500 bbl rounding margin).
- **What it does:** Rebalances the dynamic option quantity only when today's spread is finite and $|\psi^* - \psi| > 0.05\,|\psi^*| + 500$.
- **Why it is added:** Trading small 1%–3% daily vega tweaks pays bid-ask spread for negligible variance reduction.
- **Advantage contributed:** Cuts total option trades nearly in half (**156** vs. **278** trades at `vega_band = 0`) while keeping MSE virtually unchanged ($1.96 \times 10^8$ vs. $1.95 \times 10^8$).

#### 3.5 Continuous Smile Mark-to-Model Fallback
- **What it is:** Missing-quote valuation logic inside `_option_quote`.
- **What it does:** If a held option temporarily disappears from daily exchange quotes (common for far strikes during big market moves), it marks the option continuously using Black-76 evaluated on that day's calibrated smile and known expiry date (and settles at exact intrinsic if expired).
- **Why it is added:** Freezing a missing option at its last quoted price lets weeks of price movement accumulate silently and then explode into a single giant P&L jump when quotes resume.
- **Advantage contributed:** Eliminates artificial jump-to-market P&L spikes on illiquid far-wing strikes.

---

### Layer 4 — Daily Smile-Consistent Futures Delta Hedge

#### 4.1 Smile-Consistent Listed Option Delta *(Most Critical Lever)*
- **What it is:** Option delta calculation `option_delta_smile = True` (`greeks.py → option_delta_smile`).
- **What it does:** Instead of textbook Black-76 sticky-strike delta ($\Phi(d_1)$ or $\Phi(d_1) - 1$), it bumps $F \to F \pm h$ ($h = 10^{-3} F$) and reprices each listed hedge option while shifting its market IV along the calibrated smile ($\sigma + \hat{\sigma}(K, F \pm h) - \hat{\sigma}(K, F)$), taking the central finite difference.
- **Why it is added:** The collar's bump-and-reprice delta is computed under **sticky-moneyness** (including the skew-delta term $\mathcal{V}\frac{\partial\sigma}{\partial F}$). Using plain Black-76 delta on 1.83M bbl of listed options ignores that exact skew term on the hedge side, leaving a huge unhedged shadow delta whenever Brent moves.
- **Advantage contributed:** Cuts `S4` MSE by **21.5×** (turning off `option_delta_smile` explodes MSE from **$1.96 \times 10^8$** to **$4.21 \times 10^9$**!).

#### 4.2 Daily Dual-Leg Futures Rebalancing with Zero Deadband
- **What it is:** Daily futures hedging (`hedge_delta = True`, `delta_band_lots = 0`) on both `Apr21` and `May21`.
- **What it does:** Every trading day (except the final fixing date, when all positions close), sets futures holdings on each leg to:
  $$q_i^*(t) = \text{round}_{1000}\!\Big(-\big(\Delta_{\text{collar}, i}(t) + \Delta_{\text{options}, i}(t)\big)\Big), \qquad i \in \{1, 2\}$$
- **Why it is added:** ICE Brent futures spreads are tiny (\$0.01–\$0.02/bbl). Leaving even 5–10 lots of residual delta open exposes the portfolio to far more squared price-risk P&L than the pennies saved in futures spreads.
- **Advantage contributed:** Strictly minimizes MSE across all tested delta bands (`0` to `100` lots), driving `pnl_prezzo` RMS down to just **\$4.2k/day**.

---

### Supporting v2 Consistency Upgrades (Direct Inputs to `S4`)

Three modeling conventions in **v2** directly clean up `S4`'s daily mark-to-market P&L (cutting `S4` MSE from $2.18 \times 10^8$ to **$1.96 \times 10^8$** on `TRAIN` and from $2.51 \times 10^8$ to **$2.01 \times 10^8$** on `Dec 2020`):

| Upgrade | What It Is & What It Does | Why Added & Advantage Contributed |
|---|---|---|
| **Settlement-Price Smiles** (`smile_price = "settle"`) | Calibrates daily smiles from exchange option **settlement** prices (falling back to bid/ask mid only if missing/invalid). | Listed hedge options are variation-margined daily at settlement prices; calibrating the collar on the exact same prices eliminates artificial bid-ask midpoint bounce between collar and hedges. |
| **Business-Day Vol Time** (`weekend_weight = 0.0`) | Measures volatility/pricing time in business days divided by 252 (`year_frac`) so weekends accrue zero variance (while cash interest and OTC discounting stay calendar `ACT/360`). | Eliminates artificial 3-day Monday theta jumps in the collar (largest near the averaging window), leaving $K_{\text{put}}$ unchanged. |
| **$C^1$-Smooth `tanh` Wing Extrapolation** (`wing_decay = 0.05`) | Outside quoted strikes $[x_{\min}, x_{\max}]$, smoothly damps edge smile slopes (clamped to $[-0.5, 0.5]$) via $\tanh((x - x_{\text{edge}})/0.05)$ instead of hard flat clamping. | Hard clamping creates a slope discontinuity (delta kink) at boundary strikes during extreme crashes (like 9 Mar 2020 when no strikes $< 45$ were quoted); `tanh` guarantees $C^1$ continuity while capping asymptotic wing drift to $\pm 2.5$ vol pts. |
