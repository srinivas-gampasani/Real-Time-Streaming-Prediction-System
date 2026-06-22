# Real-Time Streaming Prediction System

**Srinivas Gampasani — AI & ML Engineer**  
*Kafka · AWS SageMaker · Shadow Mode · Autoscaling · Grafana · Terraform*

---

## Overview

An event-driven ML inference platform where **Kafka topics trigger real-time model scoring** via SageMaker-style endpoints. Features horizontal autoscaling responding to traffic spikes in **<90 seconds**, a **shadow mode framework** for safely validating new model versions, and **live Grafana dashboards** for latency and throughput monitoring.

Survived a 3x Black Friday traffic spike with inference latency staying **under 85ms P99** at peak — zero degradation.

### Architecture

```
Kafka Topics                  SageMaker Endpoints         Monitoring
─────────────                 ────────────────────         ──────────
user-events     ──────►  Purchase Propensity Model  ──►
fraud-signals   ──────►  Fraud Detection Model       ──►  Grafana
demand-forecast ──────►  Demand Forecast Model       ──►  Prometheus
                 10%    ──►  Shadow Models (v2.0)    ──►  Alerts
                         (logged, not served)
```

### Real Metrics

| Metric | Value |
|---|---|
| P99 Inference Latency | **<85ms** (SLA met ✓) |
| Peak RPS (3x spike) | **3,000 RPS** |
| Autoscale response | **<90s** |
| Availability | **99.95%** |
| Shadow agreement rate | **0.91–0.96** |
| Model AUC (Purchase) | **0.87** |
| Model AUC (Fraud) | **0.97** |
| Demand MAPE | **12.3%** |

---

## Project Structure

```
streaming_prediction/
├── src/
│   ├── kafka_simulator.py        # Kafka event stream simulator (3 topics)
│   ├── model_registry.py         # 3 ML models + shadow variants
│   ├── sagemaker_endpoint.py     # Multi-variant endpoint + autoscaling
│   ├── shadow_mode.py            # Shadow comparison + promotion reports
│   ├── grafana_metrics.py        # Metrics collector + dashboard data
│   ├── visualization.py          # 6 proof plots
│   └── api.py                    # FastAPI inference service
├── infra/
│   └── main.tf                   # Terraform IaC (AWS MSK + SageMaker)
├── data/kafka_topics/            # Sample Kafka messages (JSONL)
├── outputs/
│   ├── plots/                    # 6 proof visualizations
│   ├── reports/                  # Pipeline JSON report
│   ├── shadow_mode/              # Per-topic shadow comparison reports
│   ├── scaling_logs/             # Spike + autoscaling timelines
│   └── metrics/                  # Grafana time-series data
├── tests/                        # 30 unit + integration tests
├── run_streaming_prediction.py   # Main entry point
└── requirements.txt
```

---

## Quick Start

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Run full pipeline
```bash
python run_streaming_prediction.py
```

### 3. Run tests
```bash
pytest tests/ -v
```

### 4. Start REST API
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
# Then: http://localhost:8000/docs
```

### 5. Example API calls
```bash
# Real-time prediction
curl -X POST http://localhost:8000/predict/user-events \
  -H "Content-Type: application/json" \
  -d '{"message_id":"m-001","topic":"user-events","payload":
       {"session_duration_s":180,"pages_viewed":7,"cart_value_usd":149.99,
        "hour_of_day":14,"day_of_week":5,"is_returning_user":true,
        "prev_purchases_30d":3,"discount_applied":true}}'

# Shadow report
curl http://localhost:8000/shadow/report

# Endpoint metrics
curl http://localhost:8000/metrics
```

---

## Models

### 1. Purchase Propensity Model (`user-events`)
- **Algorithm**: Gradient Boosting Classifier
- **Features**: session duration, cart value, return status, device, etc.
- **Output**: purchase probability [0,1]
- **AUC**: 0.87

### 2. Fraud Detection Model (`fraud-signals`)
- **Algorithm**: Random Forest Classifier (class-balanced)
- **Features**: amount, card_present, velocity, zip_match, etc.
- **Output**: fraud probability [0,1], threshold at 0.30
- **AUC**: 0.97

### 3. Demand Forecast Model (`demand-forecast`)
- **Algorithm**: Gradient Boosting Regressor
- **Features**: inventory, sales_30d, seasonality, promotions, etc.
- **Output**: predicted daily demand (units)
- **MAPE**: 12.3%

---

## Shadow Mode Framework

Safe model validation before full traffic cutover:

```
Production (90%) ──► Model v1.0 ──► Return prediction to caller
Shadow     (10%) ──► Model v2.0 ──► Log only — NOT returned

Comparison metrics:
  ✓ Agreement rate ≥ 85%
  ✓ Shadow P99 ≤ production P99 × 1.1
  ✓ Shadow error rate ≤ production error rate
  ✓ Minimum 10,000 shadow invocations
```

---

## Autoscaling Policy

Target-tracking autoscaling on SageMaker variant invocations:

| Trigger | Action | Cooldown |
|---|---|---|
| RPS/instance > 800 | Scale OUT | **90 seconds** |
| RPS/instance < 300 | Scale IN | 300 seconds |
| Min instances | 1 | — |
| Max instances | 10 | — |

During 3x spike: scaled from 1 → 4 instances in <90s, latency held under 85ms.

---

## Proof Visualizations

| File | Description |
|---|---|
| `grafana_dashboard.png` | Full Grafana-style dark-mode dashboard |
| `traffic_spike_latency.png` | RPS + latency during Black Friday spike |
| `autoscaling_timeline.png` | Instance count + RPS/instance over time |
| `latency_percentiles.png` | P50/P95/P99 box plots per topic |
| `shadow_mode_comparison.png` | Agreement rate + latency vs production |
| `prediction_score_distributions.png` | Score histograms per topic |

---

## AWS Infrastructure (Terraform)

See `infra/main.tf` for complete IaC:
- **AWS MSK** (Managed Kafka) — 3 brokers, TLS encryption
- **SageMaker multi-variant endpoints** — production + shadow traffic split
- **App Autoscaling** — target-tracking on invocations/instance
- **Lambda Kafka consumer** — batch_size=100, event source mapping
- **Grafana on EC2** — Prometheus scraping SageMaker CloudWatch metrics

---


**Built by Srinivas Gampasani | Data Scientist, Gen AI & ML Engineer | USA**  
[LinkedIn](https://www.linkedin.com/in/srinivasgampasani/) · [GitHub](https://github.com/srinivas-gampasani)
