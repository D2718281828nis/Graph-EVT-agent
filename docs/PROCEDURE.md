# The procedure: ten steps, the tools behind them, and "when" and "where" on a graph

Since 0.3.0, Graph-EVT-agent computes everything through one procedure.
- A **procedure** is a list of tool calls: a `ProcedureSpec`.
- A **tool** is a registered, deterministic function with a parameter schema: a `Tool` in a `ToolRegistry`.
- The **agent** (`ProcedureAgent`) does five things:
  1. checks the spec against the registry;
  2. hashes it (SHA-256 of its canonical JSON) before any data is read;
  3. runs the calls in order;
  4. records each call in a trace;
  5. refuses to run if the spec was changed after it was frozen.

An LLM may *propose* a spec (`SpecAdvisor`) from the tool schema and the background only. It never produces a number.

The same ten steps run in all three worked examples ([`examples/`](../examples)). Only the parameters and the unit of a
point differ.

| | Brain (Siena scalp EEG) | Engine (C-MAPSS FD001) | Market (S&P 500) |
|---|---|---|---|
| Event | seizure | approach to failure | day of extreme loss |
| Point | 1 second | 1 flight cycle | 1 trading day |
| Units (nodes) | 23 EEG channels | 14 sensors, 6 modules | 470 stocks, 11 sectors |
| Background | first 3600 points | first 60 cycles | first 500 days |
| Preset | `presets.brain_scalp_eeg` | `presets.engine_cmapss` | `presets.market_sp500` |

Each point is a step of the series, so a rule like "10 points in a row" means the same thing in every system. Seconds
appear only when a result is reported for a person.

---

## Step 0 · Specification and input

`input.inspect` gives the shape, the sampling unit and missing values. `data.range`, `data.rows`, `data.slice`,
`data.bundle` and the other `data.*` tools only pick and arrange data; they compute nothing.

The spec is written before the test part is read. The rule of the dissertation is: **pre-register, then run, and
report what comes out, including negative results.** `ProcedureAgent.run(data, expected_hash=...)` refuses to run if
the spec hash differs from the registered one.

## Step 1 · Indicators

An indicator maps a window of the raw signal to one number per point and unit.

**Signal preparation** (`signal.bandpass`, `signal.ar_fit`, `signal.ar_innovations`).
- A zero-phase Butterworth band-pass (with an optional notch) is applied, followed by decimation. For long records the
  filter is applied in chunks with padding, so memory stays flat.
- AR innovations $e_t = x_t - \sum_{k=1}^{p}\phi_k x_{t-k}$ remove the predictable part. The coefficients $\phi$ are
  fitted on the background only.

**Wavelet band energy** (`indicator.wavelet_energy`).
- DWT with `db2` to level $L$; the frame energy of detail level $j$ is
  $E_j(t) = \log \sum_{n \in \text{frame } t} d_{j,n}^2$.
- In EEG at 128 Hz after decimation, levels 3, 4 and 5 are the 8–16, 4–8 and 2–4 Hz bands.

**Rhythm peak** (`indicator.log_spectrum`, `indicator.rhythm_peak`).
- The log power spectrum of each frame is computed, and a 1/f line is fitted outside the bands.
- The peak of the residual inside a band (θ, α, β) is the indicator.
- This catches a rhythm that appears without a change in total energy.

**DFA** (`indicator.dfa`).
- The input is the profile $Y(k)=\sum_{i\le k}(e_i-\bar e)$ of the innovations in a sliding window.
- For each scale $s$, $F(s)$ is the RMS of $Y$ around a linear fit in boxes of size $s$.
- The indicators are $\log F$ at the smallest scale and the slope $\alpha$ of $\log F(s)$ on $\log s$.
- A seizure changes the scaling of the signal, not only its amplitude.

**Kuramoto synchrony** (`indicator.kuramoto_order`).
- A Morlet wavelet at the band's centre frequencies gives the phase $\theta_k(t)$ of each channel.
- The order parameter of a group $G$ of channels is $R_G(t) = \big|\,|G|^{-1}\sum_{k\in G} e^{i\theta_k(t)}\big|$,
  averaged over frames.
- $R \to 1$ means the group is phase-locked. Groups are the left and right hemispheres in EEG.

**Mahalanobis distance** (`indicator.mahalanobis`).
- $d_t = \sqrt{(x_t-\mu)^\top \hat\Sigma^{-1}(x_t-\mu)}$, where $\mu$ and $\hat\Sigma$ come from the background.
- $\hat\Sigma$ is shrunk by Ledoit–Wolf, which is required when the background is short.
- $\hat\Sigma^{-1}$ is a weighted graph of partial correlations, so $d_t$ reads the whole sensor graph at once.
- With `contributions=True` the per-sensor terms $(x_t-\mu)_i\,[\hat\Sigma^{-1}(x_t-\mu)]_i$ are returned too.

**Common mode** (`indicator.common_mode`).
- $L_t = -\frac1N\sum_i r_{i,t}$, the loss of the equally weighted market.
- More generally, it is the projection on the first mode of the units.

## Step 2 · Clean background

`background.artifact_mask` marks background points where too many units are out of range. A point is marked when
more than `cap` of the units deviate by more than `k_mad` MADs. The mask is widened by `widen` points. Thresholds are
then fitted on clean background points only.

A threshold fitted on artifacts is too high and hides real events. A threshold fitted on a background that already
contains events is also too high.

## Step 3 · Scale

Every indicator is put on the same scale before the units are combined.

- `scale.robust_z`: $z = (x - \operatorname{med}_B x)/(1.4826\,\operatorname{MAD}_B x)$ over background rows $B$, either
  one-sided or two-sided.
- `scale.standard_z`: the same with mean and sd. It is used for engine sensors, whose background is short and
  smooth.
- `scale.recent_past`: $z_t - \tilde z_t$, where $\tilde z_t$ is the median of the previous `span` points, taken in
  blocks of `block` points and lagged by one block.
  - It removes slow drift (sleep stages, a change of montage), so only sudden departures remain.
  - Its window is in points, so it is the same in any system.

## Step 4 · Smoothing and aggregation over the graph

- `smooth.trailing_mean` averages the last $w$ points. It is causal, so the alarm time is not moved earlier by the
  future. In EEG, $w$ = 10 and 30 points.
- `aggregate.over_units` gives one series per indicator family from the units. The options are the median, a
  quantile, the mean of the top $k$, the mean or the max.
- This is the **graph-level readout**: "when" is a property of the whole graph, so the units are summarised before
  the threshold.

## Step 5 · EVT threshold

**Block maxima / GEV** (`threshold.gev_block`).
- The background series is cut into blocks of $b$ points; their maxima $M_j$ are fitted with
  $G(m)=\exp\{-[1+\xi(m-\mu)/\sigma]^{-1/\xi}\}$ (multi-start ML).
- The threshold is the $\gamma$-quantile $u = G^{-1}(\gamma)$.
- With $m$ series watched at once, each series gets $\gamma_1=\gamma^{1/m}$ (Šidák, `threshold.sidak`). The chance that
  *any* background block crosses its threshold stays $1-\gamma$.

**Peaks over threshold / GPD** (`threshold.pot`).
- Above the background quantile $u_0 = Q(u_q)$, the excesses $y = x-u_0$ follow
  $H(y)=1-(1+\xi y/\sigma)^{-1/\xi}$.
- The threshold is $u = u_0 + \frac{\sigma}{\xi}\Big[\Big(\frac{1-u_q}{1-\gamma}\Big)^{\xi}-1\Big]$.
- If the fit fails, the tool falls back to the empirical quantile and says so.

Choose by the indicator. Slowly varying indicators (DFA, smoothed energy, a drifting engine) use block maxima.
Fast, nearly independent indicators (daily returns) use POT.

## Step 6 · Event rule

- `events.any_above`: a point is above if any of the watched series is above its threshold.
- `events.runs`: an event needs $r$ consecutive points above, so one noisy point cannot alarm. Events closer than
  `gap` points are merged.
  - For iid background points, the chance of a run of $r$ among $n$ points is `calibration.run_probability`.
- `events.alarms`: the first point of each run, for a block-wise indicator such as an engine's.
- `events.exceedances` and `events.decluster`: single exceedances (r = 1) and their clusters at a gap. The extremal
  index $\theta$ = clusters / exceedances is reported.
- `events.rescue`: events of a secondary path kept only where the primary path is silent. In EEG the secondary path is
  Kuramoto synchrony, which catches a seizure that shows as phase-locking without an energy change.

## Step 7 · Calibration

Run steps 5–6 again over a grid of γ (`presets.GAMMAS` = 0.90 … 0.9999) and compare the observed rate with the
nominal one:
- the engine: the share of engines with a false alarm on healthy cycles 31–60;
- the market: the number of extreme days in the test part against $(1-\gamma)\times$ days
  (`calibration.exceedance_curve`);
- the brain: false events per hour against the bound from the run probability.

A γ curve that follows its nominal line means the threshold means what it says. One that does not is reported as
is: the background was not stationary enough.

## Step 8 · "Where", per unit

Each measure is computed per unit, without a graph, at the event found in step 6.

- **Latency** (`where.latency`): the first point at which the unit crosses its own GEV threshold for `run` blocks in
  a row, relative to the event's start or end.
- **Footprint** (`where.footprint`): the share of the event window in which the unit is above its own threshold
  (`where.thresholds`).
- **Residual z** (`where.residual_z`):
  - regress the unit's change on the common mode over the background, $\Delta v_i = \beta_i \Delta \bar v + \varepsilon_i$;
  - report the residual in units of $\operatorname{sd}(\varepsilon_i)$;
  - this separates "this unit moved" from "everything moved".
- **Agreement** (`where.agreement`, `where.sign_test`):
  - Spearman ρ between footprint and residual z, per event;
  - a sign test of ρ > 0 over events.
  - Agreement shows that two independent readings of "where" point to the same units. It shows **consistency, not
    correctness**.

## Step 9 · "Where" on the graph

- **Graphs.**
  - `graph.scalp`: the 10–20 neighbours within a distance.
  - `graph.groups`: modules or sectors, linked along a known path.
  - `graph.build`: Pearson, Spearman, partial correlation, Granger or mutual information on the background only. It
    refuses partial correlation and Granger when there are fewer points than units.
- **Cascade** (`where.cascade`):
  - order the units by latency;
  - the **sources** are units that cross no later than all their neighbours;
  - the **first** are the units with the minimal latency;
  - with groups, the earliest group is reported.
- **Ranking** (`where.rank_sources`): the transparent score of 0.1–0.2 ($P(s)$ from onset lead, peak and neighbour
  support).
- **Learned models** (`model.gnn_gat`, `model.occlusion`): a GNN or GAT on the graph, **always fitted together with
  the same model on the empty graph**. Occlusion of a node or module gives its importance.
- **Value of the graph** (`graph.value`). The graph is kept only if all three conditions hold (fixed in advance):
  - (a) the mean gain over the empty graph is > 0;
  - (b) the gain is > 0 on every seed;
  - (c) the Nadeau–Bengio corrected *t*-test over folds gives p < α.

## Step 10 · Report and trace

`ProcedureResult` holds the outputs, the workspace, the trace of every call and the spec hash. `evidence()` gives
the numbers in a form the reviewer agents can check: `agents.verify_numbers` flags any number in a text that is not in
the evidence. Each worked example writes `results/result.json` and `results/check.json` (expected against reproduced).

---

## 11. How the graph approach solves "when" and "where"

A monitored system is a graph $G=(V,E)$. The nodes $V$ are the units: EEG channels, engine sensors or stocks. The
edges $E$ are a **hypothesis** about how a disturbance spreads, built before the test from physics (scalp distance,
the gas path, sector membership) or from the background (dependence). An extreme event is a state of the graph that the
background makes rare.

### 11.1 "When" is a readout of the whole graph

All the "when" indicators read every node, through one of four forms:

| Readout | Formula | Where it is used |
|---|---|---|
| Median over nodes of a per-node indicator | $\operatorname{med}_{i\in V} z_i(t)$ | brain: 8 families × 23 channels |
| Mahalanobis distance | $\lVert \hat\Sigma^{-1/2}(x_t-\mu)\rVert$, $\hat\Sigma^{-1}$ = partial-correlation graph | engine |
| Common mode | $-\frac1{\lvert V\rvert}\sum_i r_{i,t}$ | market |
| Synchrony of a node group | $R_G(t)$ | brain (rescue path) |

A graph-level readout is robust to one bad unit: the median ignores a broken electrode. It is also sensitive to an
event that is small in each unit but shared by many.

### 11.2 "Where" is a readout of single nodes, from simple to rich

1. **Graph-free node measures** (step 8): latency, footprint and residual z. They need no edges, so they are the
   baseline any graph method must beat.
2. **Cascade along the edges**: the order of recruitment, and sources that precede their neighbours.
3. **Transparent ranking** (`rank_sources`): $P(s)$ from lead, peak and support of neighbours.
4. **Learned GNN/GAT**, with the empty-graph control and the rule of §9.

Each level is used only if it adds something over the one before it. Every level must beat the empty graph.

### 11.3 What the three examples show

| | Brain | Engine | Market |
|---|---|---|---|
| "When" | cohort: 38 of 38 seizures, 8.94 false events per hour, median delay +9 points; PN13-3: hit at +9 | 100/100 engines alarmed before failure, median lead 98 cycles | 7 extreme days against 1.5 expected; clustered, θ = 0.86 |
| Graph-free "where", consistency | ρ > 0 in 29 of 35 seizures | ρ > 0 in 99 of 100 engines, median 0.62 | ρ > 0 in 4 of 4 episodes, sign test p = 0.0625 |
| "Where" against an independent label | side of the focus: graph ranking 10 of 22, synchrony 8 of 20 (chance) | FD003 fault label: GNN occlusion 87 of 100 against 56 for the majority; cascade 52 | no label exists |
| Value of the graph (rule (a)–(c)) | 3 graphs on region folds: empty 0.880, functional 0.890, kNN 0.890, structural 0.864. On held-out-seizure folds all are below empty (0.638). The full test of 8 edge hypotheses was run on sEEG; none was confirmed | none of 8 edge hypotheses confirmed; GAT AUPRC empty 0.943, physical 0.939 | none confirmed; partial correlation and Granger not applicable (T < N) |

**Reading.**
- "When" is solved in all three systems by a graph-level readout with an EVT threshold.
- "Where" is consistent in all three: two independent node readings agree.
- "Where" is correct, against an independent label, only for the engine.
- No edge hypothesis has yet beaten the empty graph under the pre-registered rule. The graph is a lens for reading
  the nodes, not yet a source of predictive power.

### 11.4 What the numbers do not say

- A rare observation is not necessarily a pathology.
- An edge is not a causal link.
- Agreement of two "where" measures shows a consistent answer, not a correct one.
- The first node to cross its threshold need not be the physical source: it may only be the closest sensor.
- On one scalp-EEG record, a left-sided answer is an illustration, not evidence.
