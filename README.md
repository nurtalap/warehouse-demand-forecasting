# Warehouse Demand Forecasting

**Explainable time-series demand forecasting and cost-aware warehouse inventory optimization**

Academic ML system design project for a synthetic central warehouse in Kazakhstan. The system forecasts daily and cumulative requested demand over a 14-day horizon across 100 SKUs, with point and P10/P50/P90 uncertainty estimates.

## Project status

| Stage | Work | Status |
|---|---|---|
| 1 | Problem scoping and project specification | Completed |
| 2 | Synthetic data ingestion, validation and engineering | Completed; documented unresolved quality exceptions |
| 3 | Exploratory analysis and feature engineering | Completed |
| 4 | Modeling, experiments and explainability | Completed |
| 5 | Held-out evaluation and financial risk analysis | Completed |
| 6 | Versioned inference, MLOps and deployment extension | Code prepared; actual Colab release and Docker run pending |
| 7 | Inventory optimization and dashboard integration | Planned |
| 8 | Final documentation and defense | Planned |

## Results

The winning configuration is CatBoost (E7_E6_30F), using 30 features selected through 18 point-model configurations. Results are for synthetic data, not a real warehouse.

| Metric | Validation daily | Validation cumulative | Test daily | Test cumulative |
|---|---:|---:|---:|---:|
| WAPE (%) | 29.33 | 14.03 | 29.15 | 14.26 |
| P10–P90 interval coverage (%) | 78.07 | 77.73 | 77.57 | 74.67 |

Test period: 2025-07-01 to 2025-12-31. Daily evaluation uses 248,486 rows and cumulative evaluation uses 248,395 valid targets. Coverage is below nominal 80%, cumulative test MASE is 1.0438, and underforecasting bias remains a limitation. Financial risk analysis estimates exposure, not realized savings or a completed policy simulation.

## Repository layout

- `docs/`: Stage 1 and Stage 2 specifications.
- `notebooks/`: original Stage 2–5 code (execution outputs removed), Stage 6 MLOps and deployment notebooks.
- `config/`: selected model and feature metadata.
- `reports/`: selected original evaluation tables and quality reports.
- `src/stage6/`: reusable batch inference and monitoring implementation.
- `deployment/stage6/`: FastAPI, Streamlit and Docker Compose source.

## Project data and artifacts (Google Drive)

Large files are stored separately in the original [ML_FINAL_PROJECT Google Drive folder](https://drive.google.com/drive/folders/1wo2x_bcjfYVkKVw1zAsdfVwu6s2wnLIc). This includes the synthetic source archive, engineered datasets, DuckDB warehouse, trained model artifacts, predictions and MLflow history. Access is subject to the owner's existing Google Drive permissions; request access if needed. The GitHub repository does not duplicate these large files.

## Reproduce in Colab

1. Restore the original synthetic data archive `Stage2_Full_Synthetic_Raw_Data.zip` into `/content/drive/MyDrive/ML_FINAL_PROJECT`. The provided Stage 2 notebook ingests the original archive; the generation script/data archive itself is not included in this public checkpoint.
2. Run Stage 2 data engineering and Stage 3 feature engineering. Review recorded quality exceptions and chronological split.
3. Run Stage 4 experiments, or restore the previously trained Stage 4 point and quantile models and configs from the authorized project Drive to avoid retraining. Use its recovery/checkpoint cells if reconnecting.
4. Run Stage 5 evaluation; the copied notebook includes the nullable-stock dtype fix used in the successful evaluation.
5. Run Stage 6 MLOps, then Stage 6B. Packaging copies the trained models into a versioned native registry; Stage 6B tests the API and creates the portable local Docker bundle. Stage 4 and 5 notebooks were separated so the Stage 4 copy does not execute the Stage 5 launcher automatically.

Raw source exports, large data/database files, model binaries, and MLflow database/artifacts are intentionally not committed. Saved reports document the existing results; exact end-to-end reruns require the original project data and model artifacts. No `.gitignore` was added; files were selected explicitly.

## Architecture

```mermaid
flowchart TD
  A[Synthetic warehouse sources] --> B[DuckDB ingestion and validation]
  B --> C[Chronological features]
  C --> D[CatBoost point and quantile models]
  D --> E[Versioned batch inference]
  E --> F[FastAPI]
  F --> G[Streamlit]
  E --> H[MLflow and monitoring]
  E --> I[Planned inventory optimization]
```

The Stage 6 deployment files are a prepared prototype; Stage 6B generates dependency files pinned to the real registered model release, tests the live estimators, and exports a bundle. Docker execution and automatic production scheduling have not been verified. Stage 7 adds controlled policy simulation, constrained inventory recommendations and the complete dashboard.

## Local deployment

After completing Stage 6 and Stage 6B in Colab, extract the generated `warehouse_stage6_docker_bundle.zip` on a machine with Docker Desktop. Follow the bundled README and run `docker compose --profile tracking up --build -d` from `ML_FINAL_PROJECT/deployment/stage6`. FastAPI documentation uses localhost:8000/docs, Streamlit localhost:8501, and the optional MLflow snapshot localhost:5000. No public inference endpoint or credentials are configured.
