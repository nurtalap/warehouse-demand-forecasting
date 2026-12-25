# Stage 1 — Problem Scoping and Project Specification

**Project:** ML FINAL PROJECT | **Status:** Stage 1 completed; implementation pending  
**Working title:** Explainable Time-Series Demand Forecasting and Cost-Aware Warehouse Inventory Optimization System  
**Version:** 1.0 — 2026-12-25  
**Purpose:** Canonical handoff for subsequent stages, GitHub documentation, the written report, presentation, and project recovery.

## 0. How to use this specification

This document consolidates the Stage 1 discussion and decisions. A future developer or AI assistant should use it as the base specification, preserve confirmed requirements, distinguish proposals from decisions, and resolve open choices before generating data or training models. No model, dataset, benchmark results or real-world financial improvement has yet been produced. The examples and dashboard figures below are illustrative only. This document recovers the agreed **design**, not numerical training results; exact numerical reproduction will require the later data-generation code, saved configuration, seeds, data splits, code versions, dependency lockfiles, predictions and experiment artifacts.

### Confirmed decisions

- Industry: retail and supply chain; central warehouse supplying multiple stores.
- End user: inventory manager; human retains decision authority.
- Goal: combine strong academic results, an ML engineering portfolio project, and a practical business-oriented MVP.
- Data: realistic synthetic data. Walmart M5 may be a structural reference, not a required dataset or empirical validation source.
- Problem: demand forecasting, stockout prevention and overstock prevention, with finite warehouse capacity.
- Output: business recommendations based on predictions, not just a forecasting notebook.
- Architecture: end-to-end ML system with MLOps. Initial development time budget: **1–3 days**.
- Compare several ML models; do not choose the winner before experiments. Explainability is mandatory.
- Include financial risk, asymmetric costs, probabilistic/quantile forecasting and cost-aware inventory decisions.
- Never fabricate improved post-optimization data or claim real-world effectiveness from synthetic evidence.
- Final interface: Streamlit decision-support dashboard.

### Proposed design (not yet fixed)

- Daily multi-horizon forecasts; 14 days as an initial candidate. Forecast horizon must cover the relevant supplier lead time plus inventory review interval when using periodic review.
- Compare point forecasts and quantile forecasts, and optionally direct risk classification against risk derived from forecasts.
- Use simple interpretable baselines plus more powerful nonlinear models, with SHAP or equivalent explanations where needed.
- Use Newsvendor-style preliminary quantile targets and a separate capacity-constrained optimizer.
- Scope advanced multi-supplier procurement, store allocation and full deployment as stretch goals given the deadline.

## 1. Business problem and relevance

A central warehouse replenishes inventory from suppliers and fulfills orders from multiple retail stores. Demand changes over time; products have different costs, physical sizes, sales patterns and profitability. The warehouse has finite space and the inventory manager needs to balance three interconnected challenges.

| Challenge | Cause | Economic and operational consequences |
|---|---|---|
| Understock / stockout | Available inventory cannot satisfy demand, especially in high-demand periods | Lost potential contribution margin if sales are permanently lost; unfulfilled store orders; lower service level; emergency procurement costs |
| Overstock / slow-moving stock | Inventory exceeds demand, especially during low-demand periods | Storage and handling costs; tied-up working capital; possible expiry, obsolescence or markdowns; reduced available space |
| Limited warehouse capacity | Products compete for finite physical storage | Space allocated to one product is unavailable to other products; independent replenishment recommendations may be infeasible |

The owner's ideal is for goods to spend relatively little time in storage while remaining available for anticipated demand spikes. The relevant concept is inventory turnover. Faster turnover can reduce capital tied up and holding costs, free warehouse capacity and reduce deterioration. However, extreme inventory minimization increases vulnerability to supplier delays and unexpected demand, and frequent replenishment may increase order and transport costs. Holding more stock may be justified before holidays, supplier disruptions or seasonal peaks.

**Business objective:** optimize availability, profitability and inventory efficiency together, rather than simply maximize turnover or minimize stock. Find inventory levels that change dynamically with demand, uncertainty, supplier lead time, cost structure and capacity.

Conceptually, stockout costs tend to decrease with greater inventory and holding costs tend to increase. The preferred inventory level balances their expected economic consequences. This conceptual relationship is not an experimental result; actual cost curves depend on assumptions and data.

## 2. Project aim, objectives and research questions

**Aim:** develop an explainable end-to-end ML decision-support system that predicts demand, estimates demand uncertainty and inventory-related financial risks, and recommends economically justified replenishment quantities and timing under capacity constraints.

The manager should be able to answer:

1. What demand is expected, for which product and period?
2. How uncertain is that demand?
3. What is the financial risk of ordering too little or too much?
4. What product should be reordered, when and in what quantity?
5. Why did the system reach its prediction and recommendation?

Technical objectives:

- Generate realistic, reproducible synthetic retail/warehouse data with coherent event and financial relationships.
- Forecast demand across products and potentially stores; estimate quantiles.
- Compare multiple models and establish meaningful naive/transparent baselines.
- Identify stockout/overstock risks with a forecast-based method, optionally a direct classifier.
- Quantify potential lost contribution margin, holding cost, inventory value and other relevant costs.
- Enforce physical capacity and inventory-flow constraints in decisions.
- Explain individual predictions, overall model behavior, financial consequences and optimization decisions.
- Compare inventory strategies in a controlled simulation with a common test demand path.
- Build a reproducible ML pipeline, experiment tracking, model monitoring and retraining logic.
- Expose decisions and explanations through Streamlit.

Research questions (to test, not assert):
- Can an inherently interpretable model achieve competitive demand forecasting performance compared with more complex models?
- Is the best model by conventional error metrics also the best by asymmetric error cost and simulated operating cost?
- Does cost-aware quantile selection combined with constrained inventory decisions improve simulated cost/service outcomes relative to a conventional inventory policy?
- What trade-offs arise among forecast accuracy, cost, service level, storage utilization, complexity and explainability?

## 3. Business structure and system boundary

```mermaid
flowchart TD
  S[Supplier or suppliers] -->|Replenishment with lead time| W[Central warehouse with finite capacity]
  W --> A[Retail store A]
  W --> B[Retail store B]
  W --> C[Retail store C]
  A -->|Demand and orders| D[Demand and inventory data]
  B --> D
  C --> D
  D --> M[ML forecasting and decision support]
  M -->|Recommendations for human review| W
```

The number of stores in the diagram is illustrative. The warehouse makes decisions across SKUs. Store-specific demand may be predicted and aggregated if the hierarchy is included. A central warehouse stockout means insufficient supply to meet store orders; it is not automatically a lost end-consumer sale. Define whether orders are backlogged or permanently lost and how store buffers affect warehouse demand before interpreting financial losses.

Core scope: central warehouse replenishment under uncertain demand, finite capacity, cost risk and explainability. Multiple suppliers, supplier selection, transport routing, detailed store allocation and production deployment may be deferred. The system recommends actions rather than automatically executing them.

## 4. Data direction and ML formulation

**Synthetic data is confirmed.** A Walmart M5-style structure may inform sales/calendar/price tables. Do not imply that our synthetic series are actual Walmart sales or that the public M5 results validate this project.

Candidate data fields (Stage 2 must define the schema, distributions and units):
- Date, store ID, SKU ID, product/category, warehouse ID where needed.
- Unconstrained latent demand, customer/store orders, actual fulfilled quantity/sales, lost sales or backlog, opening/closing inventory, inbound orders, delivery dates and lead times.
- Purchase/selling price, variable contribution costs, holding cost per unit/time, ordering and transportation costs if modeled, product volume, optional shelf life and disposal or salvage value.
- Calendar, weekday, seasonal/holiday events, promotions and known prices.
- Lagged demand or observed sales, rolling statistics, product/store attributes, trend and available exogenous features.
- Supplier lead times/delays, warehouse capacity, outstanding purchase orders, optional inventory at the store.

Distinguish latent demand from observed sales: sales can be censored by stockouts. In simulation, retain true demand for evaluation, but only use information available at prediction time as model inputs. Do not use future realized inventory, sales, realized demand, lead-time outcomes or other leaked targets. Price/promotions/holidays can be future inputs only if known when the forecast is issued. Maintain consistent units and chronological event ordering.

### Forecasting task

- Time series: daily ordered observations.
- Multiple series: SKU or SKU-store combinations, potentially hierarchical.
- Multiple explanatory variables: historical demand plus known temporal and exogenous features.
- Multi-horizon: predict several future days; exact horizon TBD (14 days proposed).
- Probabilistic: predict several quantiles, ideally of cumulative demand over the appropriate replenishment protection period; quantiles of daily demand cannot simply be summed to obtain the same quantile of lead-time demand without additional dependence assumptions.

Candidate point forecasting target: future demand in units. Quantile target: conditional demand quantiles. Risk labels, if used, must have a documented horizon, inventory policy and definition of understock/normal/overstock. They cannot leak future data into inputs. Risk estimates can instead come from forecast distributions and inventory position.

Point forecast example: 150 units. Quantile forecast example: P10=110, P50=150, P90=210 units over a defined period. These are hypothetical. Use quantile ranges to represent uncertainty, check coverage and quantile crossing.

### Models to compare (final selection in modeling stage)

| Candidate | Type | Interpretability | Intended role |
|---|---|---|---|
| Naive / seasonal naive | Statistical forecast | Very high | Required baseline candidate |
| SARIMAX | Classical time series | Parameters interpretable under model assumptions | Optional comparator |
| Linear regression with lag features | Regression | High (conditional coefficient interpretation) | Transparent baseline |
| Shallow decision tree | Regression | High; traceable paths | Optional nonlinear baseline |
| GAM / Explainable Boosting Machine (EBM) | Additive nonlinear ML | Inherent feature contribution functions | Interpretable nonlinear candidate |
| Random Forest | Tree ensemble with lag features | Post-hoc explanations | Optional |
| LightGBM | Gradient boosting with lag features | SHAP or equivalent | Main competitive candidate |
| XGBoost / CatBoost | Gradient boosting with lag features | Post-hoc explanation | Alternative candidate |
| LSTM | Sequential deep learning | Less transparent; attribution needed | Stretch goal |

Do not train every candidate merely for breadth. Compare multiple feasible families; a recommended minimum is seasonal naive, a transparent model such as linear regression or EBM, and boosted trees with explanations. Point and quantile implementation choices may differ; document loss functions and model support. Pick the final model only after comparing measured accuracy, economic error, interpretability, stability, and practicality.

Use chronological training, validation and holdout test windows, not random row splits. Use rolling-origin validation if feasible. Tune models/thresholds using training and validation only; test once after choices. Feature calculations and preprocessing must be causal and fit only on applicable training data.

## 5. Economics and financial risk

| Variable | Meaning |
|---|---|
| Selling price P | Revenue per fulfilled unit |
| Purchase cost C | Acquisition cost per unit |
| Unit contribution margin m | Selling price minus relevant variable costs; P−C in the simplest case |
| Holding cost h | Currency per unit per day (or explicitly chosen period) |
| Ordering cost | Fixed/variable cost per order where applicable |
| Transportation cost | Delivery/transport cost if included |
| Inventory value | Capital tied up in inventory at acquisition cost |
| Opportunity cost | Optional cost of tied-up capital; avoid counting it twice if holding cost includes it |
| Overstock cost C_o | Marginal economic cost of one excess unit over the decision horizon, including relevant holding/markdown/disposal costs net of salvage where applicable |
| Understock cost C_u | Marginal cost of one unit of unmet demand, including lost contribution margin or backlog/expedite penalty as appropriate |

For permanently lost sales, simplified potential lost contribution margin:

$$L_{stockout}=\max(D-Q,0)\,m$$

D = demand, Q = available supply over the relevant period; account for receipts and timing in the simulator. For backorders, use documented delay/cancellation costs rather than automatically counting every unmet unit as a permanent lost sale.

$$C_{holding}=\overline{I}\,h\,t$$

$$K_{inventory}=\sum_i I_i C_i$$

Inventory value represents capital tied up, not a realized loss. Holding costs may already include the carrying charge on that capital.

### Asymmetric forecast error loss

$$L(y,\hat y)=C_u\max(y-\hat y,0)+C_o\max(\hat y-y,0)$$

Costs can vary by product and that period's economics. Aggregate costs over evaluated observations, and optionally report normalized cost per demand unit or per SKU-day. This is a cost-weighted forecast error proxy, not realized warehouse profit; calculate actual strategy costs via the inventory simulator.

Example: actual demand=100, forecast=80, underprediction cost=$10/unit, overprediction cost=$3/unit. Absolute error=20; estimated underprediction error cost=$200. Forecasting 120 instead has the same absolute error but estimated cost=$60.

### Cost-sensitive classification (optional)

Standard macro F1 treats classes equally; standard weighted F1 weights by sample support. A business-weighted F1 is a custom metric:

$$F1_{business}=\frac{\sum_k w_k F1_k}{\sum_k w_k}$$

Example weights for understock, normal and overstock are 5, 1, 3; class F1s 0.80, 0.95, 0.85 yield 0.8333. These are illustrative and not final weights.

A cost matrix is more direct. Rows are actual classes and columns predicted classes; the cost should reflect the downstream action, product economics and severity.

| Actual / Predicted | Understock | Normal | Overstock |
|---|---:|---:|---:|
| Understock | 0 | 50 | 100 |
| Normal | 20 | 0 | 15 |
| Overstock | 80 | 30 | 0 |

$$C_{classification}=\sum_{i,j}N_{ij}C_{ij}$$

Here N is the confusion matrix and C the cost matrix. The table is hypothetical; do not adopt these cost numbers without calibration. A false negative for stockout can cause lost sales; false positive can cause unnecessary replenishment. Cost-sensitive evaluation complements rather than replaces precision/recall and business simulation.

## 6. Cost-aware quantile selection and inventory optimization

### Newsvendor critical fractile

Under a simplified single-period model with linear marginal shortage and excess costs, uncertain demand, and no shared capacity constraint:

$$\tau_i^*=\frac{C_{u,i}}{C_{u,i}+C_{o,i}},\qquad S_i^*=F_{D_i}^{-1}(\tau_i^*)$$

S is the preliminary order-up-to inventory target (not automatically the number of units to order). Forecast the appropriate protection-period demand distribution. Understock cost larger than overstock cost gives a higher target quantile; equal costs yield the median.

| Example product | Understock cost | Overstock cost | Target quantile |
|---|---:|---:|---:|
| A | 5 | 10 | 33.3% |
| B | 10 | 10 | 50% |
| C | 15 | 5 | 75% |
| D | 20 | 2 | 90.9% |
| Perishable food (illustration) | 4 | 8 | 33.3% |
| Household goods (illustration) | 10 | 5 | 66.7% |
| High-margin electronics (illustration) | 80 | 20 | 80% |
| Critical parts (illustration) | 100 | 5 | 95.2% |

Train quantile models with a grid covering requested target probabilities (or another calibrated conditional distribution method); interpolation/monotonicity and tail coverage must be assessed. Do not imply that few quantiles provide arbitrary calibrated probabilities without justification.

For a periodic review policy, protection period is often lead time + review interval; e.g., 5-day lead time and 2-day review implies 7 days of protection. Actual policies and horizon to be specified. Quantile-based target already embeds uncertainty protection; do not blindly add another safety stock on top of it.

A simple preliminary replenishment rule is:

$$IP_i=I_{onhand,i}+I_{onorder,i}-B_i$$
$$q_i^{pre}=\max(0,S_i^*-IP_i)$$

IP is inventory position; B is relevant backorders. Actual arrival dates matter and on-order goods may not arrive within the protection period. Respect order multiples, warehouse receipt timing, outstanding commitments and any relevant lead-time constraints.

### Capacity-constrained optimization

Independent targets may be infeasible collectively. For each relevant time/receipt state, enforce:

$$\sum_{i=1}^{N}v_i I_{i,t}\leq V_{max}$$

v_i is physical volume per unit (or an explicitly selected pallet-space measure); I_i,t is physical inventory at time t. Confirm when capacity is measured, e.g., before and after receipt and dispatch, not merely on final daily closing stock.

Objective: minimize expected total relevant inventory cost subject to physical capacity, nonnegative quantities, feasible inventory flow, lead times and a desired service level (define target/service constraint in Stage 2/optimization). Costs may include holding, shortage, procurement/ordering and transport where modeled. Alternatively maximize simulated contribution/profit consistently; do not double-count lost margin as an expense when calculating actual revenue-based profit.

Examples:
- Product A: 200 in stock, forecast demand 350 over 7 days, expected deficit 150 absent receipts; replenish.
- Product B: 500 in stock, forecast demand 100, projected residual 400 absent other movements; reduce purchasing.
- Illustrative transparent order calculation: demand 150, inventory 120, no pending deliveries, deterministic forecast plus separately specified safety stock 20 -> order 50, if feasible. This example is not a quantile-plus-buffer rule and is not a final algorithm.

Decision output: what/when/how much to order, projected risk/cost, capacity implications, and reason. Store allocation beyond central replenishment is optional. Manager approves or overrides.

## 7. Explainability is a hard requirement

Three explanation levels:
1. **Prediction:** why the forecast changed (recent sales, holiday, promotion, price, seasonality, etc.).
2. **Financial:** how shortage/excess estimates translate into financial risk.
3. **Decision:** why a particular quantile, replenishment quantity/timing, and capacity allocation were selected; identify binding constraints.

Use inherently interpretable models where feasible (coefficients, shallow decision paths, additive feature contribution curves), plus post-hoc methods for ensembles (SHAP global and local explanations, feature importance, PDP if useful). SHAP decomposes a prediction relative to a reference/baseline; it does not establish causality or make boosting inherently transparent. Correlated features/lagged variables may share attribution, and explanations depend on background data. Explain selected quantile models as well as point predictions.

Hypothetical SHAP-style explanation in units: baseline 100 + holiday 30 + recent demand growth 20 + promotion 15 − price increase 10 − seasonality 5 = final 150. No actual SHAP computation has been run.

Example financial explanation: demand 150, on-hand 120, no arrivals, expected shortfall 30, contribution margin 8/unit -> potential lost contribution margin 240 if all shortfall is permanently lost. Explain decision math separately from demand attribution.

Compare inherent interpretability vs post-hoc explanation, complexity, local/global explanation consistency, stability for similar inputs, fidelity to model and practical readability. If quantitative stability/fidelity are reported, define perturbations, sample, measure and acceptance criteria in later stages. Feature importance/SHAP are methods, not themselves numerical evaluation metrics.

## 8. Evaluation plan

Keep forecasting, classification, economic proxy, operations simulation and system measurements separate.

### Point forecasting

Let y be actual demand, y_hat forecasts, n count of evaluated forecasts. Report units, horizons and aggregation level.
| Metric | Definition / purpose | Goal |
|---|---|---|
| WAPE (proposed primary) | 100 * sum(abs(y−y_hat))/sum(abs(y)); requires positive total actual demand | lower |
| MAE | mean(abs(y−y_hat)), in units | lower |
| RMSE | sqrt(mean((y−y_hat)^2)), penalizes large errors | lower |
| MASE | MAE divided by in-sample naive/seasonal-naive MAE for chosen seasonality, when denominator nonzero | lower; below 1 beats scaling baseline |
| Mean forecast bias | mean(y_hat−y), positive overforecast, negative underforecast | near zero |
| Asymmetric Cost Loss | mean or sum of cost-weighted under/overprediction | lower |

Report errors by SKU/category, demand segment and horizon where feasible. WAPE can be dominated by high-volume products, so complement it with scaled and disaggregated metrics. Record zero-demand denominator handling. MASE scaling is computed from training data and aggregated with a documented method across series.

### Probabilistic forecasting

$$L_\tau(y,\hat q)=\tau\max(y-\hat q,0)+(1-\tau)\max(\hat q-y,0)$$

- Pinball loss: evaluate each predicted quantile and aggregate consistently.
- Quantile calibration: proportion of observations at or below predicted quantile; near target tau (subject to discrete-demand ties).
- Prediction interval coverage: fraction of actual observations inside interval [q_low,q_high]; compare to nominal probability q_high−q_low.
- Mean interval width: average (q_high−q_low); assess together with coverage.
- Check quantile ordering/crossing.

### Risk classification (if implemented)

Binary stockout: TP=correct warning, FP=unnecessary warning, FN=missed stockout, TN=correct no-warning. Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2PR/(P+R). For understock/normal/overstock, use per-class precision/recall/F1 and macro F1 (unweighted mean of class F1), confusion matrix, optional cost-weighted metrics above. Use documented label thresholds, class balance, zero-division handling and evaluation horizon. Compare direct classifier to forecast-derived risk if feasible.

### Business and financial metrics

| Metric | Proposed calculation | Direction / trade-off |
|---|---|---|
| Stockout rate | Stockout SKU-days / observed SKU-days; define stockout event | lower |
| Fill rate | Fulfilled demand / total demand (define immediate vs eventual fulfillment) | higher |
| Lost sales units | Permanently unmet demand units; report delayed/backordered units separately if relevant | lower |
| Cycle service level | Replenishment cycles without stockout / cycles | higher |
| Average inventory | Mean physical inventory across selected dates | optimize |
| Inventory turnover | Period COGS / average inventory value | optimize |
| Days inventory outstanding | Average inventory value / period COGS * period days | optimize |
| Warehouse capacity utilization | Occupied physical volume / available volume, report average and peak | optimize; no infeasibility |
| Slow-moving inventory ratio | Value flagged slow-moving / total inventory value; define threshold | lower |
| Lost contribution margin | Lost demand * per-unit margin | lower |
| Holding cost | Sum of inventory × unit holding cost per period | lower |
| Frozen capital/inventory value | Sum of inventory × purchase cost | optimize |
| Ordering cost | Count × fixed order cost plus variable components if applicable | lower subject to service |
| Transportation cost | Documented shipment/quantity costs | lower subject to service |
| Total relevant inventory cost | Holding + shortage + relevant ordering/transport/other costs without double-counting | lower |
| Simulated operating profit | Actual fulfilled sales revenue − COGS − relevant operating costs | higher |

Use identical currency, periods, pricing and definitions across strategies; exclude sunk costs consistently. Do not equate inventory value with loss. Simulated lost margin may be reported independently from actual simulated profit rather than deducted again if sales were already lost.

### MLOps / system metrics

Data validation and missingness, feature/demand drift, delayed-ground-truth performance drift, inference latency, model version, pipeline job success, repeatability. Decide concrete monitoring thresholds, retraining cadence/triggers and tooling later; retrain using new available labels only and validate before promotion. Comparison tables should report experiment context and model explanations.

## 9. Honest simulation and reproducibility protocol

**Never generate a favorable post-optimization dataset.** Generate exogenous demand (including shocks), planned prices/promotions and supplier conditions independently of compared policies. Use common fixed holdout scenarios, initial inventory and constraints. Both strategies receive equivalent information available at each decision time.

```mermaid
flowchart TD
  D[Fixed holdout demand and exogenous scenario] --> B[Traditional inventory policy]
  D --> M[ML cost-aware policy]
  B --> S1[Inventory simulator]
  M --> S2[Same inventory simulator and rules]
  S1 --> E[Compare actual simulated outcomes]
  S2 --> E
```

A traditional baseline can be a fixed reorder point with documented safety stock/order-up-to rules; use reasonable validation tuning for a fair comparison rather than intentionally weak policies. Stronger forecast-only or cost-unaware policies may be useful ablations.

Inventory simulation must compute (not independently invent) opening stock, timely receipts, fulfillment, unmet demand/backorders, closing stock, aging if modeled, orders placed, capital and costs. Ensure consistent event ordering and capacity constraints. Use the same behavior for both strategies. Do not train/tune on holdout outcomes. If feasible, evaluate multiple recorded seeds/stress scenarios (normal demand, spikes, low demand, supplier delay) and report variability. No guarantee the proposed policy wins; report negative findings honestly.

Reproduction checklist for subsequent stages:
- Save generation script and configuration (random seeds; dates; SKU/store/supplier counts; distributions, seasonal/promotional effects, noise/shocks, costs, sizes, lead-time and capacity logic).
- Save generated raw datasets, schema/data dictionary, data quality reports, reproducible processing code and dataset hashes.
- Record calendar-based train/validation/test cutoffs, feature availability dates, forecast issue dates, horizons, target definitions and label criteria.
- Record software/dependency versions, code commit, model hyperparameters, random states, experiment IDs, trained artifacts, fitted transformations, prediction files and metric definitions.
- Save simulator code/config, baseline and optimized policy settings, identical test scenario IDs/seeds, initial stock, cost definitions, decision logs, inventory trajectories and test outputs.
- Save explanation artifacts/background dataset definitions, dashboard inputs and screenshots, and monitoring/retraining configuration.
- Keep human-approved decisions and proposed assumptions in a change log. Exact results cannot be reproduced until these artifacts exist.

Business claims: model accuracy and risk/cost estimates can be measured on synthetic data; comparative improvements are valid only under tested simulator assumptions. Real-world performance/financial benefit requires validation on actual warehouse data. No investment or financial outcome guarantee is implied.

## 10. Proposed system architecture and Streamlit output

```mermaid
flowchart TD
  A[Data generation and ingestion] --> B[Data validation and feature pipeline]
  B --> C[Train and evaluate multiple models]
  C --> R[Versioned model registry]
  R --> P[Point and quantile inference]
  P --> X[Prediction explanations]
  P --> F[Financial risks and cost-optimal quantiles]
  F --> O[Constrained optimization]
  X --> U[Streamlit dashboard]
  O --> U
  O --> S[Controlled simulation evaluation]
  S --> U
  P --> M[Monitoring and drift detection]
  M --> C
```

Production concept: collect warehouse and store history, validate, compute only available features, version/train, forecast on a scheduled cadence, compute risk/cost-aware targets, optimize feasible replenishment, publish explanations and dashboard, monitor and retrain conditionally. Human review remains a control point. The precise stack (storage, scheduler, experiment tracker, registry, alert/retrain system) is open; build a lightweight MVP first, and distinguish implemented from conceptual components in the defense.

### Final Streamlit dashboard: six sections

| Section | Intended output |
|---|---|
| Warehouse overview | Inventory value, capacity utilization, stockout-risk SKU count, fill rate, low/slow-moving stock, filters by date/product/store if relevant |
| Demand forecasting | Historical demand, projected daily demand, point/quantile forecasts, uncertainty bands, selectable product and horizon, cost-optimal quantile |
| Financial risk assessment | Stockout/overstock risk by SKU, expected risk/lost margin, holding cost, frozen capital, ranking of costly risks |
| Inventory recommendations | Product, on-hand and pending stock, selected target, proposed order quantity and date, action, projected capacity, reason/constraints |
| Explainable AI | Global and per-prediction feature explanations (intrinsic or SHAP), financial calculation, quantile justification, decision rationale |
| Model and business performance | Model comparison, point/quantile/classification metrics if applicable, controlled baseline vs ML simulation, cost/service/turnover, monitoring and retraining status |

Mock dashboard values (illustrations, not results): utilization 78%, inventory value 245,000 currency units, 12 stockout-risk products, fill rate 96.4%. Illustrative recommendation table: A current stock 120 / order 80; B 500 / order 0; C 150 / order 0. Show actual values only after the pipeline produces them; display units, dates, model version and simulated-data status.

End-user experience: **what to order, when, how much, why, and its expected risks/costs.**

## 11. Originality, exam mapping and deliverables

Proposed originality (not a proven scientific novelty claim): combine multi-series demand forecasting, probabilistic forecasting, cost-sensitive evaluation, product-specific Newsvendor target quantiles, financial risks, capacity-constrained optimization, explainability and an end-to-end MLOps pipeline. Related work will determine how original this integration is relative to existing tools/research. The academic and business value is moving beyond accuracy to interpretable, economically meaningful decisions.

Based on the uploaded Final_Exam_Requirements_ML.pdf, the final assessment is a Machine Learning System Design project defense and Q&A. The presentation must cover problem statement, relevance, originality, related literature, methodology, results, visualizations, and conclusions. Architecture and production data flow are mandatory; explain how the user/business translates model outputs into actions. Provide clean, documented reproducible GitHub code, with notebooks running start-to-finish. Written PDF report is 8–10 pages, including diagrams and system description; GitHub link on report page 2. Submit presentation (PDF/PPTX), report (PDF), GitHub link through Teams. Schedule/time limit to be confirmed per instructor. Do not claim that Stage 1 already contains empirical results or a completed literature review.

Expected implementation artifacts: synthetic data generator/dataset, EDA/features, model experiments, point and quantile predictions/explanations, financial risk calculation, optimization policy, controlled simulator/comparison, MLOps workflow, Streamlit dashboard, documentation, presentation and report.

## 12. Roadmap, remaining decisions and Stage 1 exit criteria

| Stage | Work | Status |
|---|---|---|
| 1 | Problem scoping, relevance, objectives, conceptual methodology, evaluation and user output | Completed |
| 2 | Synthetic data design and generation | Next |
| 3 | EDA and feature engineering | Pending |
| 4 | Modeling, experiments and explainability | Pending |
| 5 | Evaluation and financial risk analysis | Pending |
| 6 | ML system architecture and MLOps implementation | Pending |
| 7 | Optimization engine and dashboard | Pending |
| 8 | GitHub, written report and defense presentation | Pending |

Stages are planning groups, not a rigid sequence; simulator decision logic must exist before reporting comparative business results. Given 1–3 days, prioritize a reproducible core forecasting/quantile pipeline, simple but valid inventory simulation and capacity-aware decisions, transparent explanations and dashboard. Treat advanced algorithms and infrastructure as stretch goals.

Unresolved choices for Stage 2 and later (do not silently treat as confirmed):
- Number of stores, suppliers, SKUs, categories, warehouse(s); time span and data frequency.
- Whether stores carry inventory or only submit orders; permanently lost vs backordered demand; demand visibility under stockouts.
- Product sizes, shelf life, purchase/sale prices, variable margin, order/transport costs, holding/shortage costs, cost units.
- Warehouse capacity unit (volume, pallets or another physical constraint), capacity timing and initial stock.
- Supplier reliability, lead-time distributions, ordering cadence/order multiples and constraints.
- Demand seasonality, promotions/holidays, trends, noise, spikes, disruptions and dependencies.
- Forecast granularity, lead-time/protection-period quantile approach, forecast horizon, quantile grid and calibration.
- Exact model shortlist, feature definitions, split dates, hyperparameters, risk labeling and whether separate classification is worth implementing.
- Economic objective/target service level, risk thresholds, optimizer and baseline replenishment policy; simulation duration/seeds; uncertainty evaluation.
- MLOps stack, monitoring criteria, retraining policy, dashboard implementation details; literature and sources.

**Stage 1 exit:** problem, user, scope, data direction, forecasting formulation, mandatory model comparison and explainability, economic methodology, simulation integrity, evaluation categories, architecture and deliverable expectations are documented. Proceed to Stage 2 — Synthetic Data Design and Generation, starting with the unresolved business assumptions.

**Core principle:** predict demand, quantify uncertainty, evaluate financial risks, optimize feasible inventory decisions, explain recommendations and validate outcomes honestly.
