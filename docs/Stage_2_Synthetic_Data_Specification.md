# Stage 2 — Synthetic Data Design, Generation and Data Architecture

**Project:** ML FINAL PROJECT  
**Working title:** Explainable Time-Series Demand Forecasting and Cost-Aware Warehouse Inventory Optimization System  
**Version:** 1.0 — 2026-12-25  
**Status:** Business requirements and source architecture documented; data generation, ingestion and validation have not yet been implemented.  
**Companion:** Stage_1_Problem_Scoping.md (Stage 1 principles remain in force; Stage 2 decisions supersede earlier provisional scale and scope).

## 0. Purpose and recovery instructions

This is the canonical Stage 2 handoff. Its purpose is to preserve the decisions, source relationships, proposed schemas, generation logic, data governance, and downstream ML workflow so that another implementation can recover the same intended design.

The project is primarily an **ML and ML system design project**, not a complete ERP, accounting platform, warehouse management platform or detailed physical warehouse simulator. Use realistic business relationships but simplify unnecessary operational logic. The most important modeling complexity should be in demand behavior, time-series forecasting, quantiles, explainability, and cost-aware decisions.

All business data will be synthetic unless a specific external reference is explicitly identified. This file contains no generated data and makes no claim of measured runtime, accuracy or financial improvement. To reproduce actual experimental results later, save code versions, exact configuration, seeds, data hashes, split dates, model parameters and evaluation artifacts.

### Decision status

- **Confirmed:** 1 central warehouse, 10 purchasers, 8 domestic suppliers, 100 SKUs, four equally represented product categories, Almaty/Kazakhstan context, KZT, three years of data; heterogeneous source exports; raw data lake, standardization and data warehouse; manual input, rare OCR cases, governance; central-warehouse-only inventory simulation; required demand factors; Stage 2 sections A–H as detailed below.
- **Proposed defaults:** physical warehouse dimensions and effective storage calculations, exact dates, purchaser-category assortment mapping, schema names and file formats, generation distributions, data volumes, software stack, baseline policy details. These are configurable, not real business measurements.
- **Section I — generation/validation:** the proposed integrity rules are carried forward as recommended implementation requirements. The user asked about source volume and relationships rather than explicitly voting yes to each of the ten remaining items. Do not misrepresent them as individually approved.
- **Scale:** original full-volume and reduced-volume estimates are both recorded. No hard row count is required; retain meaningful history and simplify unnecessary record granularity. Do not pad data to reach an estimate. The original scale remains feasible in principle, but confirm the generation profile/configuration before execution.
- **Not yet implemented:** generator, source files, actual lake/warehouse, feature engineering, trained models, OCR, simulator validation, dashboards, deployment.

## 1. Business environment (confirmed and proposed)

| Attribute | Value / decision |
|---|---|
| Business | B2B central retail/FMCG distribution warehouse supplying purchasers |
| Country / city | Kazakhstan, Almaty |
| Currency | KZT |
| Warehouses | 1 |
| Purchasers | 10 retail stores; five profiles, two stores per profile |
| Suppliers | 8 domestic suppliers; initially roughly two candidates per category |
| Products | 100 unique SKUs |
| Categories | Beverages, Perishable food, Household goods, Personal care (25 each) |
| Historical duration | 3 years |
| Historical frequency | Daily forecasting grain plus timestamped operational records |
| Date range | Proposed 2023-01-01 through 2025-12-31 inclusive (three completed calendar years; 1,096 days, including leap year 2024). Exact dates remain configurable. |
| Modeling target | Warehouse demand from purchasers, not individual end-consumer sales |
| Inventory scope | Track stock at central warehouse only; no store-level stock simulator |
| System user | Inventory manager; recommendations require human oversight |
| Final interface | Streamlit decision support |
| Primary focus | Multiple ML models, time-series/quantile forecasting, explainability, economic evaluation and MLOps |

### Purchaser profiles (confirmed)

| IDs | Size | Location type | Proposed demand behavior |
|---|---|---|---|
| S01, S02 | Large | City center | High demand volume |
| S03, S04 | Large | Residential district | Greater food/household demand |
| S05, S06 | Medium | Business district | Weekday-driven orders |
| S07, S08 | Medium | Residential district | More stable demand |
| S09, S10 | Small | Outskirts | Lower and more intermittent orders |

Stores sharing a profile must not have identical demand. Assign store-specific scale, seasonality, scheduling, variability and product preference parameters.

### Purchaser assortment (proposed mapping, subject to configuration)

Not all purchasers carry all products. Use a bridge table with eligible purchaser-product pairs. For simplicity each selected category can contain all 25 SKUs initially.

| Purchaser | Beverages | Perishable food | Household goods | Personal care |
|---|---|---|---|---|
| S01 | Yes | Yes | Yes | Yes |
| S02 | Yes | Yes | Yes | Yes |
| S03 | Yes | Yes | Yes | Yes |
| S04 | Yes | Yes | Yes | No |
| S05 | Yes | Yes | No | No |
| S06 | Yes | No | No | Yes |
| S07 | No | Yes | Yes | Yes |
| S08 | No | No | Yes | Yes |
| S09 | Yes | Yes | No | No |
| S10 | No | No | Yes | Yes |

This mapping yields 28 purchaser-category pairs and **700 eligible purchaser-SKU pairs**, if every selected category contains 25 eligible SKUs. With the proposed 1,096-day range, the dense eligible daily demand panel would contain 767,200 rows. These are corrected calculations; previous conversational record estimates were approximate. Non-assorted products are not demand-zero observations. An eligible day without an order can be zero, but only if source completeness and ingestion status establish that no record is missing.

### Product categories (confirmed)

| Category | SKUs | Example goods | Synthetic demand and risk characteristics |
|---|---:|---|---|
| Beverages | 25 | Bottled water, juice, soft drinks | Strong temperature/summer effects; volume and seasonal storage pressure |
| Perishable food | 25 | Milk, yogurt, cheese, other short-shelf-life products | Frequency and weekly/holiday patterns; batch expiration risk |
| Household goods | 25 | Detergent, cleaning supplies | Periodic buying, promotions, slow-moving stock |
| Personal care | 25 | Shampoo, soap, toothpaste | Relatively stable demand, product preferences, promotions |

Section B decisions: include differentiated shelf life and batch-level expiry tracking for perishables; do not simulate detailed individual dimensions/weights, packaging hierarchy or introductions/discontinuations. **Simplified unit storage volume in m³ remains necessary** for capacity, inventory placement and product-level space use. Use category-specific ranges and record actual assigned unit volume in product master. All 100 SKUs remain present throughout history (subject to purchaser assortments).

## 2. Warehouse geometry and reserved Stage 3 slotting idea

User requested a rectangular warehouse divided into **12 spatial sections (4 columns × 3 rows)** with **one combined entrance/exit**, randomized initial product locations, and later heatmaps and relocation recommendations based on picking frequency and ABC–XYZ. No dedicated storage zones by product category, no section-specific holding costs, no loading/unloading capacity restrictions.

Proposed dimensions/capacity, not measured physical properties:

| Parameter | Value |
|---|---:|
| Length × width | 40 m × 30 m |
| Gross floor area | 1,200 m² |
| Section grid | 4 × 3 |
| Section footprint | 10 m × 10 m = 100 m² |
| Usable storage ratio | 60% |
| Effective storage height | 3 m |
| Effective volume per section | 180 m³ |
| Effective total capacity | 2,160 m³ |

Reserve the remaining footprint for aisles/access in this conceptual model; do not claim detailed engineering or actual building layout validation. Exact placement of door coordinate and distance metric must be stored in configuration. Use the following reproducible proposed convention if adopted: x from 0 to 40 m, y from 0 to 30 m, door at (10,0), sections numbered by row from the far edge at y=25 to the near edge at y=5 and by x centers 5,15,25,35. Distances may use a clearly labeled Manhattan or aisle-aware proxy; no actual path planning required. The conceptual one-door model is a simulation abstraction, not a recommendation about building safety or physical exits.

```text
             Far wall
         +-----+-----+-----+-----+
         | Z01 | Z02 | Z03 | Z04 |
         +-----+-----+-----+-----+
         | Z05 | Z06 | Z07 | Z08 |
         +-----+-----+-----+-----+
         | Z09 | Z10 | Z11 | Z12 |
         +-----+--^--+-----+-----+
                  |
        one simulated entry/exit
```

The diagram is schematic; configuration coordinates, not this drawn door position, define distances. Initialize placement randomly with a fixed seed **subject to section capacities and physical inventory feasibility**. Each movement/location history must be attributed to valid zone IDs. A product may have multiple lots/locations if needed; record actual location for each pick and allocation. If location assignment changes, preserve effective dates and movement records. Track occupancy at relevant before/after receipt and dispatch states. Do not invent excess capacity.

Perishable food requires storage compatibility in reality. Since separate refrigerated category zones and costs were rejected, use a documented conceptual simplification (e.g., uniform temperature-compatible storage assumed for simulated perishables, or explicitly restrict chosen products to compatible short-shelf-life goods); do not silently imply that real milk/yogurt can safely be stored in arbitrary ambient locations. Expiry tracking still applies; no additional damaged/returned goods events unless the user changes scope.

**Reserve the following for Stage 3 — Feature Engineering and Analysis:**
- Calculate pickup/order-line frequency, picks per period, outbound quantity, annual consumption value, variability and zone activity.
- Generate 4×3 warehouse heatmaps from actual event aggregates; no Grad-CAM required. Grad-CAM is an image-model attribution technique, not a tool for aggregating spatial pick counts.
- ABC classification by annual consumption value (units × consistently defined unit cost/value); XYZ by demand variability/predictability (e.g., coefficient of variation with explicit zero-mean handling and sensitivity to trend/seasonality).
- ABC importance is not identical to pick frequency. Combine ABC–XYZ, observed pick counts, product volume/compatibility and distance rather than using ABC alone.
- Recommend relocation of frequently picked goods toward the simulated entrance/exit while enforcing capacity, compatibility and feasibility.
- Compare frequency-weighted distance, average trip proxy, section utilization and relocation costs if included. An illustrative objective is sum_i(f_i × d_i), with f_i expected pick count and d_i proxy distance. Account for locations and assignment capacity; do not confuse simple reordering with proven route optimization.
- No additional ML model required for slotting; descriptive/feature extraction plus assignment rules or constrained optimization are sufficient. Do not generate artificially improved heatmaps or fake savings; calculate from the same observed activity and hypothetical feasible reassignment.

Stage 2 must produce the location/zone, product volume, movement date, SKU, quantities, batch and pick_count information needed for this later analysis; do not implement slotting yet.

## 3. Demand generation — primary modeling complexity (Section C)

### Confirmed factors

- Weekly, monthly and annual seasonality.
- Different increasing, declining and stable trends.
- Purchaser-specific demand for each product.
- Heterogeneous product-category assortments (not every purchaser orders every SKU).
- Intermittency and zero-order periods, including some events/situations.
- Price, discounts and promotions affect demand; different elasticities.
- Approximately 5–6 recurring Kazakhstan holidays plus 1–2 distinct special events per year, and weather effects across seasons.
- January post-holiday slowdown as a realistic regional pattern, with heterogeneous product effects.
- Occasional unexpected demand spikes and drops.
- No standalone direct inflation or exchange-rate feature; price is the relevant financial demand driver.

### External reference and January slowdown

Kazakhstan Bureau of National Statistics reports support a substantial December-to-January change in aggregate nominal retail turnover:

| Month | Turnover (billion KZT) |
|---|---:|
| December 2023 | 2,441.1 |
| January 2024 | 1,174.3 |
| December 2024 | 2,959.4 |
| January 2025 | 1,316.8 |

December figures were estimated by subtracting January–November cumulative values from January–December totals (different release vintages may be revised). These are national retail totals in nominal KZT, not Almaty warehouse order quantities or SKU-specific elasticity estimates. They justify exploring a December peak and January slowdown but **do not justify imposing a 50%+ decline on each SKU**. Vary the amplitude across categories and purchasers, and label any chosen coefficients synthetic assumptions.

Official releases consulted:
- 2023 Jan–Nov: https://stat.gov.kz/ru/industries/economy/local-market/publications/5250/
- 2023 Jan–Dec: https://stat.gov.kz/ru/news/o-sostoyanii-roznichnoy-torgovli-v-respublike-kazakhstan-v-yanvare-dekabre-2023-goda/
- Jan 2024: https://stat.gov.kz/ru/industries/labor-and-income/stat-ags/publications/117672/
- 2024 Jan–Nov: https://stat.gov.kz/ru/industries/economy/local-market/publications/196816/
- 2024 Jan–Dec: https://stat.gov.kz/ru/industries/economy/local-market/publications/287505/
- Jan 2025: https://stat.gov.kz/ru/industries/economy/local-market/publications/280882/
- Monthly time series directory: https://stat.gov.kz/en/industries/economy/local-market/dynamic-tables/

Proposed recurring holidays: New Year (Jan 1–2), International Women's Day (Mar 8), Nauryz (Mar 21–23), Qurban Ait (year-dependent lunar date), Capital Day (Jul 6), Independence Day (Dec 16). Verify historical dates and observed holidays for each selected year before generating calendar data. Official calendar reference: https://www.gov.kz/article/33969?lang=en (2026 edition; do not reuse its Qurban Ait date for other years). Holiday types repeat, but specific dates/multi-day observance may change. Pre-holiday purchasing and post-holiday lull may be stronger than demand on the holiday itself. Proposed effects (food/beverages around Nauryz and Qurban Ait, personal care near Women's Day, beverages in summer, etc.) are synthetic, not empirical causal estimates.

Include 1–2 Almaty/Kazakhstan-related special events per year (3–6 in a three-year run). If actual events are named, verify event date/location from reliable sources; if synthetic festival, weather shock or other special event is used, label it explicitly synthetic. Exact historical events not yet selected. Use realistic Almaty-inspired seasonal temperature/weather variation and distinguish observed weather from known-at-forecast-time weather forecasts. Do not expose future actual weather or unforeseen future shocks to the model. Optional late-data scenarios test operational robustness.

### Generation mechanism (proposal)

For eligible purchaser s and SKU i on day t:

$$\lambda_{i,s,t}=B_{i,s}\,T_{i,s,t}\,S_{i,s,t}\,H_{i,s,t}\,P_{i,s,t}\,W_{i,s,t}\,E_{i,s,t}$$

- B: base demand (category, product and purchaser factors).
- T: trend.
- S: seasonal factors (weekly, monthly, annual interaction where appropriate).
- H: holiday windows.
- P: relative price, promotion and discount effects.
- W: weather.
- E: special events, shocks or temporary disruptions.

Use positive/normalized multiplicative factors or a log-link; make weekly/monthly/annual effects not redundant or identically exploitable. One possible integer specification is Negative Binomial count demand with category/product-specific overdispersion; an order-occurrence process (Bernoulli/hurdle) can create intermittent orders, followed by positive quantity sampling. Exact distributions, parameter ranges, price elasticity, correlation, seed and noise levels must be specified in the implementation. Include valid zero days and heterogeneity. Do not expose latent simulator parameters, true future demand or realized future shocks as model inputs.

Examples of business patterns: temperature-sensitive beverages, stable but holiday-sensitive perishables, periodic household orders, promotion-driven personal care. Include independent residual noise and occasional trend shifts; avoid copying one simple curve across all series or forcing the ML model to win.

Generate latent requested demand independently of inventory policy. Purchaser orders represent B2B order requests; no individual consumers required. Distinguish requested demand, actual fulfillment and permanently lost/backlogged quantities. Keep request-level histories observable where business assumptions allow. A lost/fulfilled sales record is not a substitute for uncensored demand.

## 4. Inventory, procurement, logistics and financial rules (Sections D–F)

### Inventory operations

- Central warehouse only, with one balance per product/location/batch as applicable; daily product snapshot may be a derived summary.
- Daily inventory review.
- Historical traditional reorder-point policy, with occasional plausible mistakes that create understock/overstock; exact cadence, thresholds, order-up-to and mistake probabilities must be declared.
- Both permanently lost demand and backorders (assistant interpretation disclosed and consistent with earlier choice; configure explicit fractions/rules). A backlog must remain until fulfilled/cancelled; distinguish current requested demand from old backlog so no demand double-count.
- No additional damaged or returned goods events; keep necessary batch expiration logic because it was confirmed separately. Record expiry removals with timestamps and costs; no negative stock.
- Preserve assigned batch, expiry and zone information. FIFO/FEFO for perishables is a proposed sensible rule, not yet finalized.
- Historical stockout/overstock arise from policy decisions, demand and receipts, not independently generated snapshot values.
- Capacity check applies to actual received/remaining goods. Define handling of receipts exceeding available capacity (delay, reject or feasible partial receipt); document choice without silently violating the constraint.
- Picking frequency should be actual order fulfillment or retrieval events, not merely daily rows. Aggregate `pick_count` if exporting daily movements.

Illustrative inventory reconciliation for each period: closing stock = opening stock + received - fulfilled outbound - expired/other approved removals. Track backorders, outstanding purchase orders and arrival times separately. Include initial inventory in configuration and preserve entity-level nonnegative inventory.

### Suppliers and logistics (confirmed latest choices)

| Parameter | Decision |
|---|---|
| Suppliers | 8, domestic only |
| Supplier-product eligibility | Multiple potential suppliers per product |
| Lead times/reliability | Different across suppliers; stochastic delays |
| Minimum order quantities | Supplier/product-specific |
| Partial and failed deliveries | Include |
| Shipment delays | Include |
| Shipment-size-dependent unloading/transport duration | No; keep durations simple |
| Transportation cost | Varies by supplier/location/shipment volume |
| Physical loading/unloading capacity | No detailed constraint |
| Timestamps | Order, dispatch, expected/actual arrival, unloading start/end, receipt |

Avoid making all suppliers offer all products unless configured. Orders/receipts link to a valid supplier-product relationship. Failed delivery means no inventory receipt; partially delivered quantity reconciles to order quantity and outstanding/cancelled remainder. Lead times must not be negative; actual delivery outcomes may not be used as known-future ML inputs.

### Financial characteristics (approved)

- Purchase prices and selling prices change over time; effective dates and currencies recorded.
- Product-specific contribution margins, storage holding costs, marginal understock/overstock costs; allow seasonality in risks.
- Ordering and transport costs; no detailed labor/electricity accounting; no volume discounts.
- Supplier and purchaser payment terms differ; occasional payment delay; no partial prepayment and no full receivables/payables ledger.
- Selected invoice/payment records tied to genuine operations; record quantities, unit price, totals and statuses.
- Frozen capital = quantity × acquisition unit value or a documented accounting approximation; it is not itself a realized expense.
- Lost contribution margin for *permanently lost* demand; backorders use applicable delay/cancellation costs unless they become permanent lost sales.
- Holding and shortage costs must correspond to stated time horizon. Avoid double counting capital costs or lost margin in realized-profit calculations.
- Stage 1 cost-aware forecast loss, quantile/critical-fractile method, constrained inventory optimization and controlled financial comparison remain the evaluation framework, not results of this generation stage.

## 5. Prioritized heterogeneous source inventory

The generator produces source-system exports from the same underlying operational simulation. They are distinct files/formats, not independent unlinked fake tables and not one cleaned ML dataset.

| Priority | Source family | Principal raw entities | Format / arrival |
|---|---|---|---|
| Essential 1 | Product master | Products, simplified unit volume, category, shelf life | CSV; on change |
| Essential 2 | Purchaser master | Purchaser profiles, eligible assortments | Excel; on change |
| Essential 3 | Purchaser orders | Order headers/lines, requests, fulfillment or linked fulfillment IDs | CSV; daily/transaction |
| Essential 4 | Prices and finance | Price changes, costs, invoices/payments | Excel/CSV; on change/event |
| Essential 5 | Warehouse | Zones, inventory snapshots, movements, batch/location, pick count | JSON/CSV; per event/daily |
| Essential 6 | External data | Calendar, weather, special events | JSON; daily/event |
| Supporting 7 | Supplier management | Profiles, supplier-product bridge, price terms, MOQ, lead-time and reliability | Excel/JSON; on change |
| Supporting 8 | Procurement and shipments | Purchase order/lines, shipment/lines, unloading, receipts | JSON/CSV; per order/shipment |
| Demonstration 9 | Exceptional documents | Four PDF/scanned-image cases with missing structured records | PDF/PNG; rare events |
| Demonstration 10 | Manual inputs | Corrections/approvals and unexpected-event updates | JSON; on demand |

Original expanded design separated prices, promotions, warehouse movements, shipments, finance and masters into approximately 17 source datasets; the 10 source-family version groups related tables/files without losing required relationships. Retain promotions as source-level planned price/calendar information (not future realized effects). Header/line tables may be separate exports even within one source family. One workbook can contain multiple sheets.

### Estimated source volume and implementation scale (not measured)

Earlier original estimate: ~1.2–1.6 million rows, 150–400 MB raw, 300–800 MB including processed/reference artifacts, 3–15 min execution of a completed generator, CPU-only. Reduced estimate: ~250–465k records, 30–80 MB raw structured, 1–3 MB for documents, ~61–178 MB total across raw/reference/processed/warehouse, 1–5 min execution. These are planning approximations affected by record granularity, JSON/Excel formatting, data types, compression, logging and hardware. Prior time budgets for writing and validating a generator were rough, not guarantees or measured timings.

Recommended storage reduction: keep useful history but avoid unnecessary individual consumer events, repeated unchanged prices, redundant duplicate physical tables and detailed ERP transactions. Store event-based orders and price changes; reconstruct dense eligible daily series in the warehouse. Use monthly file partitioning for high-volume sources. Actual counts, file sizes, peak RAM and runtime must be measured and included in a manifest once code runs. Do not generate extra fake records solely to reach an estimate.

## 6. Relational design and database schemas

Use shared, stable synthetic IDs across independent source exports. All IDs are invented, not real customer/vendor identities. PK=primary key; FK=foreign key. The following is a schema contract/proposal; normalize types, date/time format and FK consistency at implementation. Monetary values in KZT; quantities in units; volumes in m³; timestamps in one documented local timezone (Almaty, stored consistently); effective date records use non-overlapping validity windows.

### Master and relationship tables

| Table / grain | PK | Key fields / foreign keys |
|---|---|---|
| products: one per SKU | product_id | product_name, category, unit_volume_m3, shelf_life_days (nullable), storage_compatibility, base cost parameters |
| purchasers: one per store | purchaser_id | profile_type, size, location_type, timezone |
| purchaser_assortments: eligible pair | purchaser_id + product_id | FKs to purchasers/products, effective_from/to if needed |
| suppliers: one per supplier | supplier_id | synthetic name, domestic location, expected_lead_time_days, reliability scenario, payment_terms |
| supplier_products: eligible relationship | supplier_id + product_id | FKs, purchase_price/effective dates or price history link, MOQ, lead-time override |
| warehouse_zones: one per section | zone_id | warehouse_id=WH01, row, col, center_x_m, center_y_m, capacity_m3, distance_to_exit_m |
| product_batches: one per lot | batch_id | product_id FK, shipment_item_id FK (or initial stock reference), accepted qty, received_at, expiry_date nullable |

### Transaction and operational tables

| Table / grain | PK | Key fields / foreign keys |
|---|---|---|
| purchase_orders: one header | purchase_order_id | supplier_id FK, order_at, expected_delivery_at, status |
| purchase_order_items: one line | purchase_order_item_id | purchase_order_id FK, product_id FK, ordered_qty, unit_purchase_price_kzt |
| shipments: one shipment | shipment_id | purchase_order_id FK, dispatch_at, expected_arrival_at, actual_arrival_at, unloading_start/end, transport_cost_kzt, status, delay_reason |
| shipment_items: one receipt line | shipment_item_id | shipment_id FK, purchase_order_item_id FK, received_qty, shortage_qty, cancellation/remaining status |
| purchaser_orders: one header | sales_order_id | purchaser_id FK, requested_at, status |
| purchaser_order_items: one line | sales_order_item_id | sales_order_id FK, product_id FK, requested_qty, selling_price, discount, promotion_id nullable, outstanding/unfulfilled quantities |
| fulfillments: one fulfillment line/event | fulfillment_id | sales_order_item_id FK, fulfilled_at, fulfilled_qty, lost/backordered linkage as needed |
| stock_movements: one event or documented daily aggregate | movement_id | timestamp/date, product_id FK, zone_id FK, batch_id FK where relevant, movement_type, qty, source transaction ID, pick_count |
| inventory_snapshots: one SKU-day or SKU-zone-day (state grain explicitly) | snapshot_date + product_id (+ zone_id if finer grain) | opening, received, outbound, expired, closing, reserved/backlog, inventory value, capacity use as applicable |
| procurement/shipment combined export | separate original keys retained | Optional consolidated view/export of order and receipt information; do not lose one-to-many relationships |

### Finance, sources and exceptional cases

| Table / grain | PK | Key fields / foreign keys |
|---|---|---|
| price_history: one effective change | price_record_id | product_id FK, supplier/purchaser reference if relevant, price_type, valid_from/to, unit_price_kzt |
| promotions: one event/SKU/purchaser scope | promotion_id | valid dates, discount_type/value, eligible products/purchasers or bridge; planned fields only at issue time |
| cost_parameters: product/effective period | cost_id | product_id FK, holding_cost per day, shortage/overstock assumptions, order/transport cost rules, effective dates |
| invoices: one invoice | invoice_id | invoice_type (supplier/customer), purchase_order_id OR sales_order_id, amount_kzt, issue_at, payment_due_at |
| payments: one payment | payment_id | invoice_id FK, paid_at, amount_kzt, status |
| calendar_weather: one date/location record (or separate calendar and weather) | date + location_id | weekday/month, holiday ID/type and windows, planned events, temperature, precipitation, observation time |
| special_events: one event | event_id | event_type/name, start/end, location, known_at, expected vs realized fields, synthetic/reference flag |
| document_manifest: one document | document_id | file path, type, source entity/record key, received_at, metadata, extraction/review status |
| manual_corrections: one request | correction_id | target entity/key, author, timestamp, old/new values, reason, approval_status, approved_by/at |

The final warehouse may use separate dimensions/facts rather than this operational normalization. For invoice linkage, enforce exactly one of eligible source order types, or separate inbound/outbound invoice tables. For stock movements, choose explicit FK columns (e.g., shipment_item_id, fulfillment_id, expiry event) with exactly one appropriate source, rather than an unverifiable generic ID.

### Relationships and grain

- Supplier **1:N** supplier_product; product **1:N** supplier_product (supplier-product M:N).
- Purchaser **1:N** purchaser_assortment; product **1:N** purchaser_assortment (purchaser-product M:N).
- Supplier **1:N** purchase_orders, purchase order **1:N** purchase_order_items and **1:N** shipments; each shipment **1:N** shipment_items; purchase_order_item may have **1:N** received shipment items.
- Purchaser **1:N** purchaser_orders; order **1:N** purchaser_order_items; order line **1:N** fulfillments/backorder events.
- Product, zone and batch each relate **1:N** to movement records at defined grains. Receipts and fulfillments must reconcile to stock movements; expiry is a valid removal.
- Purchase/sales orders **1:N** invoices as needed; invoice **1:N** payments (scope may create a single payment in most cases).
- Product **1:N** price records, cost records and optional promotion links.
- Calendar, purchaser and eligible product join to create demand feature grain; effective-time joins prevent mixing historical and future values.

```mermaid
erDiagram
  SUPPLIERS ||--o{ SUPPLIER_PRODUCTS : offers
  PRODUCTS ||--o{ SUPPLIER_PRODUCTS : supplied
  PURCHASERS ||--o{ PURCHASER_ASSORTMENTS : carries
  PRODUCTS ||--o{ PURCHASER_ASSORTMENTS : eligible
  SUPPLIERS ||--o{ PURCHASE_ORDERS : receives
  PURCHASE_ORDERS ||--|{ PURCHASE_ORDER_ITEMS : contains
  PRODUCTS ||--o{ PURCHASE_ORDER_ITEMS : ordered
  PURCHASE_ORDERS ||--o{ SHIPMENTS : dispatches
  SHIPMENTS ||--o{ SHIPMENT_ITEMS : contains
  PURCHASE_ORDER_ITEMS ||--o{ SHIPMENT_ITEMS : receipts
  PURCHASERS ||--o{ PURCHASER_ORDERS : places
  PURCHASER_ORDERS ||--|{ PURCHASER_ORDER_ITEMS : contains
  PRODUCTS ||--o{ PURCHASER_ORDER_ITEMS : requested
  PURCHASER_ORDER_ITEMS ||--o{ FULFILLMENTS : fulfills
  PRODUCTS ||--o{ STOCK_MOVEMENTS : moves
  WAREHOUSE_ZONES ||--o{ STOCK_MOVEMENTS : located
  SHIPMENT_ITEMS ||--o{ STOCK_MOVEMENTS : inbound
  FULFILLMENTS ||--o{ STOCK_MOVEMENTS : outbound
  PRODUCTS ||--o{ PRODUCT_BATCHES : lots
  PRODUCT_BATCHES o|--o{ STOCK_MOVEMENTS : batch
  PURCHASE_ORDERS o|--o{ INVOICES : supplier_invoice
  PURCHASER_ORDERS o|--o{ INVOICES : purchaser_invoice
  INVOICES ||--o{ PAYMENTS : paid
  PRODUCTS ||--o{ PRICE_HISTORY : priced
```

Example (illustrative only): PO001 / POI001 orders 500 units PR001 from SUP01; SH001 / SHI001 receives 500; MV001 adds 500 units to Z04. S01 places SO001 / SOI001 for 80 and F001 fulfills 80; MV002 removes 80. Closing balance 420 if opening was zero and no other movement occurred. Invoice and payment IDs link to corresponding orders without independently inventing their amounts. Exceptions such as partial receipt or backlog have explicit quantities/statuses; retain traceability.

## 7. Exceptional documents, OCR and manual input (Section G)

Exactly **four exceptional document events across three years** are sufficient. PDF/PNG are reserved for situations where no structured digital record is initially available. Proposed examples:
1. Supplier invoice (PDF only).
2. Delivery note (scanned PDF).
3. Goods acceptance report (PNG).
4. Inventory correction report (PDF or PNG).

The four type/format allocations are suggestions; exact dates/records to choose. Each must originate from a real event **within the simulation**, with its corresponding electronic record withheld from raw structured sources until extraction/manual review. Preserve canonical reference values privately for test scoring. Avoid duplicates if a late electronic record arrives; reconcile by stable source document/business keys.

Pipeline:
1. Receive original file, store unchanged with document ID, source metadata, timestamp, content hash.
2. Extract PDF text if available or OCR scanned PDF/PNG; retain raw extraction, confidence and parser version.
3. Parse fields (record IDs, dates, product/quantity/price, invoice/shipment metadata), validate schema, FK and totals.
4. Flag uncertain or conflicting fields for human approval/correction; do not auto-commit low-confidence records.
5. Upsert approved record using stable keys, preserve original and prior versions, reason/actor/timestamps.
6. Audit source document, extraction, approval and downstream changes; quarantine invalid/incomplete documents.
7. Verify extracted values against the hidden clean reference without exposing it as operational input.

Manual inputs support new records, corrections and exceptional event descriptions. Enforce same validation and audit as ingestion; do not overwrite original raw records. Use synthetic employee IDs. Approval required before correction or uncertain OCR is promoted to trusted data.

## 8. Data lake → Data Warehouse → ML architecture

User's initial Stage 2 vision: different business systems produce heterogeneous data by type, size and frequency; raw data is preserved in a Data Lake; formatting/integration is performed through a processing/warehouse pipeline; manual and document extraction are supported; governance covers normal and force majeure situations.

```mermaid
flowchart TD
  S[Operational source simulator: suppliers, orders, inventory, finance, logistics, external data] --> R[Original CSV, JSON, Excel and rare PDF/PNG]
  R --> B[Bronze raw Data Lake: immutable, versioned files and metadata]
  U[Manual input / OCR ingestion] --> B
  B --> V[Validation, parsing, schema conversion, deduplication, quarantine]
  V --> C[Silver: standardized and integrated records, preferably Parquet]
  C --> D[Gold Data Warehouse: conformed dimensions, fact tables and analytical views]
  D --> F[Point-in-time ML feature tables]
  D --> A[Financial analytics and warehouse heatmaps]
  F --> M[Forecast training, quantiles, XAI, monitoring]
  M --> O[Cost-aware inventory optimization]
  A --> UI[Streamlit]
  O --> UI
  G[Governance: lineage, quality, versions, approvals, audit, recovery] -.-> B
  G -.-> V
  G -.-> C
  G -.-> D
  G -.-> F
  Q[Restricted clean reference and fixed scenario truth] --> T[Pipeline validation and controlled evaluation only]
```

A Medallion-style Bronze/Silver/Gold design is proposed; Data Lake stores original source formats and standardized files; Data Warehouse exposes curated structured SQL tables and views. Avoid claiming every raw file is already clean or ML-ready. The raw generation package is the first deliverable; ingestion, warehouse construction, transformation and feature engineering are subsequent project milestones.

Proposed folder structure (normalize as needed; preserve separate source families):

```text
project/
  config/                  # seed, dates, scale profile, scenario and generation parameters
  src/generation/          # generator and operational simulator
  source_systems/           # generated exports before ingestion, immutable source copy
    products/
    purchasers/
    suppliers/
    purchaser_orders/year=2023/month=01/
    warehouse/
    procurement_shipments/
    prices_finance/
    external_data/
    documents/
    manual_inputs/
  reference_restricted/    # clean ground truth, withheld records, injection truth, holdout scenario
  data_lake/
    bronze/                # raw ingestion copies; partitioned by source/date/version
    silver/                # validated tables / Parquet, quarantine separated
  warehouse/               # Gold DB, schema, analytical views
  reports/                 # data dictionary, ERD, validation, counts/hashes
  tests/                   # referential integrity, chronology, reproducibility checks
```

Raw source exports may be delivered separately from an empty target lake so the user can demonstrate ingestion; do not silently prepopulate clean Gold tables. Continuous arrival after the 3-year history is proposed as a replay of fixed withheld/new scenario data, with chronological as-of timestamps and labels released after observation; no feedback manipulation to produce desirable metrics.

### Gold warehouse (proposed star schema)

Dimensions: `dim_products`, `dim_purchasers`, `dim_suppliers`, `dim_date`, `dim_warehouse_zones`, `dim_events`; preserve purchaser assortments and supplier-product bridges, and use effective-dated attributes when needed.

Facts: `fact_demand` (requested quantity), `fact_sales` (fulfilled/revenue), `fact_inventory` (snapshots), `fact_stock_movements`, `fact_procurement`, `fact_shipments`, `fact_finance`, `fact_price_history`, `fact_weather`. Separate header/line grains or documented aggregated facts; never join many-to-many transactional facts in a way that duplicates revenue, inventory or costs.

ML table grain: one row per date × purchaser × eligible product, with point-in-time features and target. Example columns: date, purchaser_id, product_id, category, demand_lag_7, rolling_mean_28 shifted, known_price, planned_promotion, holiday, available weather forecast/lag, target_requested_demand. Keep eligibility and missing-source indicators, not false zeros. Aggregate purchaser forecasts to warehouse SKU demand and reconcile if using hierarchical forecasts. Lead-time cumulative demand uncertainty requires a distribution of sums, not blindly summing per-day quantiles.

Roles:
- Demand forecasting: prior order requests, time features, prices, calendar, promotions, available weather, known events.
- Supply risk: supplier delivery history and known planned receipts/lead times.
- Financial analytics: prices, margins, holding, order and transport costs.
- Inventory decisions: forecasts/quantiles, on-hand, outstanding orders/backlogs, capacity, marginal costs.
- Warehouse slotting: pick counts, volume, location, ABC/XYZ.
- Governance: source metadata, checks, document/correction logs; simulation truth is excluded from inference/training inputs.

## 9. Governance and exceptional situations (Section H — approved)

Simulate controlled errors after generating logically consistent canonical business data. Keep the clean version in a restricted validation location.

| Concern | Required behavior |
|---|---|
| Quality | Introduce small reproducible rates of missing values, duplicates, inconsistent date formats and units, invalid/mismatched IDs; document injection strategy and seed |
| Arrival problems | Late/unavailable records and a few corrupted files; distinguish missing arrival from genuine zero |
| Integrity | Referential keys, quantities, receipt/fulfillment linkage, price and invoice arithmetic, capacity checks |
| Security | Synthetic non-personal data, restricted clean truth, role/approval concept for corrections; no real credentials |
| Lineage | Source file/record IDs, ingestion timestamp, version, hashes, transformation run and downstream references |
| Audit | Ingestion/validation/correction logs, OCR confidence and approval decisions |
| Versioning/recovery | Immutable originals; reprocess/retry idempotently, recover from failed ingestion and versioned outputs |
| Quarantine | Isolate invalid records with error codes and raw references, preserve evidence, reconcile after fix rather than silently discard |
| Force majeure | Simulate genuine events affecting demand/supplier/logistics, distinguish real unusual behavior from wrong data |
| ML governance | Training cutoffs, point-in-time features, data versions, monitoring/drift and reproducible retraining |

A valid demand spike is not automatically an error. Never indiscriminately remove large demand values. Missingness, duplicate injection, corrupt records and exceptional events have separate labels in a restricted reference. Raw errors are intentional validation cases, not evidence that canonical relationships are broken. Keep lightweight checks in Python/SQL, not a full enterprise governance platform.

## 10. Generation order, validation and reproducibility (Section I — proposed protocol)

1. Freeze configuration: dates, seed(s), master scale, categories, assortment, supplier links, warehouse geometry, costs, initial quantities, demand process and source arrival/error rules.
2. Generate master/bridge data, stable IDs and section capacities; random feasible initial placement.
3. Generate historical calendar, weather and event records, planned price changes and promotions.
4. Generate latent/eligible purchaser-SKU demand independently of the inventory policy, including heterogeneous seasonality and exceptional events.
5. Simulate traditional daily review/reorder policy with occasional defined mistakes, procurement/arrivals/delays/partial or failed deliveries, inventory/expiry/locations, fulfillment and lost/backlogged demand. Define within-day event order and decision-time information.
6. Calculate movement, daily inventory snapshots, receipt/fulfillment, costs/invoice/payment records jointly.
7. Create four exceptional documents with withheld structured counterparts; prepare manual correction cases.
8. Export source-system files; introduce controlled raw quality problems, mixed formats, and arrival delays only after forming clean consistent reference events.
9. Validate and package: code/config, reproducible source exports, restricted clean truth, schema/data dictionary, ERD, manifests, quality and reconciliation report. Keep holdout demand and stress scenarios fixed independently of final strategy.
10. Ingest raw files to the Bronze lake, validate/standardize into Silver, load Gold warehouse, produce causal ML features and later compare policies under identical demand/exogenous scenarios.

Validation checks:
- Exactly configured warehouses, purchasers, suppliers, SKUs and four category counts; bridges valid; expected time range/leap days.
- Unique PKs and complete FKs in canonical tables. Corrupted raw records deliberately fail expected checks, then quarantine/repair.
- Nonnegative integer requested/received/fulfilled quantities, consistent units, status, chronological event ordering, valid prices and margins under declared assumptions.
- Receipt quantities do not exceed authorized orders without documented exceptions; outbound stock cannot exceed available stock. Inventory balance and batch expiry reconcile exactly.
- Total and section physical volume within capacity at modeled event states.
- Purchaser eligibility and daily panel completeness; distinguish absent orders from missing records and non-assortments.
- Invoice amounts reconcile to actual modeled billable quantities/prices and applicable costs; payments reconcile to invoice statuses; no fake profits.
- Seasonality, trend, price/promotion/weather responses, category/purchaser heterogeneity, intermittent order frequency and shock occurrence verified by EDA-style checks against the configured simulator assumptions (not real-world accuracy).
- Document fields match intended underlying cases; missing electronic counterparts recover only via approved ingestion; audit logs and hashes are consistent.
- Reproducibility: same seed/config/code/dependency versions produce same content (except explicitly documented metadata timestamps), row counts and checksums. Record generation execution time and output sizes instead of relying on estimates.
- No future data leakage in model inputs: chronological splits, lag transformations, fit preprocessing on train, historical "as-of" object versions, planned versus realized external conditions.

Save generator script, README, exact config and seeds, dependency versions, schema/units, dates and valid keys, clean/reference and raw manifests with sha256, validation report and expected defect inventory. Store separate holdout scenario truth and injection truth outside normal model inputs. Document intentional simplifications and every change to confirmed decisions. Use tests and fixed inputs for regression checks after corrections.

## 11. Lightweight technology stack (proposal)

| Task | Candidate |
|---|---|
| Generation | Python, NumPy, Pandas; optional Faker with reproducible seed |
| Raw Lake | Local filesystem or Google Drive/file storage |
| Transformation | Python/Pandas and SQL |
| Silver | Parquet |
| Gold DB | DuckDB recommended for low setup overhead; PostgreSQL optional |
| Document extraction | PDF text parser for digital files; Tesseract OCR for scans/PNG; human review |
| Governance | Python schema/rule checks, quarantine tables/files, metadata and audit tables |
| Orchestration | Python pipeline scripts and scheduler/replay |
| ML tracking | MLflow or lightweight versioned experiments |
| UI | Streamlit |

Exact dependencies, versions and platform remain decisions for implementation. CPU is sufficient in principle for initial generation; actual resource measurements required. No GPU is required for basic data construction. Do not spend most of the project setting up infrastructure at expense of ML design.

## 12. Main project workflow and next-stage handoff

- Stage 1 — problem scoping: stockout/overstock, capacity, financial risk, interpretable forecasting and decision support.
- Stage 2 — synthetic data specification and source generation: this document. **Planning documented; generation pending.**
- Data ingestion/warehouse: turn heterogeneous source exports into reliable, governed analytical data before ML feature creation (may be within Stage 2 implementation or at beginning of next stage).
- Stage 3 — EDA and features: seasonality, trends, pricing, promoted days and external effects; causal lags/rolling statistics, SKU/purchaser attributes; warehouse heatmap, pick frequency, ABC–XYZ and placement recommendations.
- Stage 4 — compare several forecasting models, point and quantile methods, cost-sensitive loss, optional risk classification; intrinsic/post-hoc explanations.
- Stage 5 — measure ML metrics and economic/operational outcomes on controlled identical test scenarios; compare naive/traditional vs ML policy; never fabricate after-optimization data.
- Stage 6 — ML system architecture, experiment tracking, data/model versioning, monitoring/drift, retraining workflow.
- Stage 7 — inventory replenishment optimizer, capacity-aware slotting recommendations and Streamlit dashboard showing predictions, uncertainty, financial risks, recommendations, explanations, heatmap, monitoring and actual simulated comparisons.
- Stage 8 — reproducible GitHub repository, PDF report and presentation according to uploaded exam criteria.

### Open choices before implementation

- Exact date range, source-export volume profile (full vs reduced), seed(s), practical environment/time budget.
- Numeric demand parameters, count distribution, price elasticity, noise, trend categories, seasonal multipliers, purchaser assortment validation.
- Verified holiday/event dates, synthetic weather distributions and special-event scenarios; actual historical data references not yet fetched beyond the cited retail/calendar context.
- Warehouse physical compatibility assumptions for perishables, zone location assignment rule, door coordinates and distance proxy.
- Actual per-product volume, purchase/sale prices, cost parameters/shelf lives, supplier MOQ/reliability/lead-time ranges, initial inventory, historical baseline policy/mistake rate, handling backlog vs lost sales and overloaded arrivals.
- Exact defect rates, file partitions and update cadence, four document event IDs and manual correction cases.
- Exact schema/types, normalization/aggregation choices, stack versions, validation tolerances and replay scenario horizon.
- Final model list, horizons, quantile grid, metrics thresholds and optimization method remain later-stage decisions.

Stage 2 planning exit condition: clear business scale and demand behavior; linked source schema; chronological generation and integrity plan; raw→lake→warehouse process; OCR/manual governance; future slotting features; honest simulation protocol. Implementation exit requires actual generated sources, checked manifests and reproducible code, not this specification alone.

**Core project process:** generate related operational raw data → ingest and govern it → transform and integrate to a warehouse → extract interpretable features → forecast demand and uncertainty → estimate financial risk → optimize replenishment and recommend placement → explain outputs → evaluate honestly and monitor the ML system.
