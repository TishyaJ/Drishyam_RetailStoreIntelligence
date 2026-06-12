<div align="center">

# 👁️ Drishyam
### Retail Store Intelligence System

**An end-to-end, edge-to-cloud computer vision system that transforms raw CCTV footage into real-time retail business intelligence.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![TimescaleDB](https://img.shields.io/badge/TimescaleDB-PostgreSQL-orange?style=flat-square&logo=postgresql&logoColor=white)](https://www.timescale.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![YOLOv11](https://img.shields.io/badge/YOLOv11m-Ultralytics-purple?style=flat-square)](https://ultralytics.com/)
[![Tests](https://img.shields.io/badge/Tests-75%20Passing%20|%2070%25%20Coverage-brightgreen?style=flat-square)]()

</div>

---

## What is Drishyam?

**Drishyam** (Hindi: *दृश्यम* — *vision*) is a production-grade retail analytics platform built from scratch. It processes video from multiple CCTV cameras simultaneously, extracts behavioural intelligence about each visitor, and exposes a real-time analytics API with metrics like conversion funnels, zone heatmaps, and anomaly detection.

The system was purpose-built to solve a real business problem: **brick-and-mortar retail stores have almost zero visibility into how customers move, explore, and make decisions on the shop floor.** Drishyam bridges that gap with commodity hardware and no vendor lock-in.

---

## Core Capabilities

| Capability | What it does |
|---|---|
| 👤 **Multi-Camera Person Tracking** | Tracks individuals across 8+ cameras simultaneously with ByteTrack + homography-based cross-camera deduplication |
| 🧠 **Visitor Re-Identification** | Recognises returning visitors using OSNet 512-dim embeddings — even after they leave and re-enter the store |
| 👔 **Staff Exclusion** | Ensemble classifier (MobileNetV3 + HSV histogram) filters out store staff from all analytics |
| 🗺️ **Zone Dwell Analytics** | Measures how long each visitor spends in each named store section using Shapely polygon hit-testing with hysteresis |
| 💳 **Conversion Funnel** | Tracks the full visitor journey: `Entry → Zone Browse → Queue Join → POS Purchase`, correlated against real transaction data |
| 🔥 **Zone Heatmaps** | Spatial hotspot mapping showing which parts of the store attract the most traffic and dwell time |
| 🚨 **Anomaly Detection** | EWMA + Z-score statistical engine auto-flags queue spikes, conversion drops, and dead zones in real-time |
| 📦 **Fault-Tolerant Delivery** | Exponential backoff retries + local disk buffer ensure zero event loss during API downtime |

---

## System Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│  CCTV Layer  (8 cameras across 2 stores)                           │
│  Store 1: CAM1 (zone), CAM2 (zone), CAM3 (entry), CAM5 (billing)  │
│  Store 2: CAM_ENTRY_1, CAM_ENTRY_2, CAM_ZONE, CAM_BILLING         │
└───────────────────────────┬────────────────────────────────────────┘
                            │ cv2.VideoCapture (frame batches)
                            ▼
┌────────────────────────────────────────────────────────────────────┐
│  Vision Pipeline  (8 parallel Python processes)                     │
│                                                                     │
│  Frame → YOLOv11m (ONNX) → ByteTrack → OSNet ReID                  │
│       → MobileNetV3 Staff Classifier                                │
│       → Homography Cross-Camera Deduplication                       │
│       → ZoneEngine (Shapely + Hysteresis)                           │
│       → EventEmitter (batch 50, retry 3×, buffer to disk)          │
└───────────────────────────┬────────────────────────────────────────┘
                            │ POST /events/ingest  (JSON batch)
                            ▼
┌────────────────────────────────────────────────────────────────────┐
│  API Server  (FastAPI + asyncpg + Uvicorn)                          │
│                                                                     │
│  POST /events/ingest    — Pydantic-validated batch ingestion        │
│  GET  /stores/{id}/metrics   — Visitors, dwell, conversion rate     │
│  GET  /stores/{id}/funnel    — 4-stage conversion funnel            │
│  GET  /stores/{id}/heatmap   — Zone visit frequency + dwell         │
│  GET  /stores/{id}/anomalies — EWMA + Z-score anomaly detection     │
│  GET  /health                — Feed freshness + DB connectivity     │
└───────────────────────────┬────────────────────────────────────────┘
                            │ asyncpg connection pool
                            ▼
┌────────────────────────────────────────────────────────────────────┐
│  TimescaleDB  (PostgreSQL 16 + time-series extension)               │
│                                                                     │
│  entry_exit_events │ zone_events │ queue_events │ pos_transactions  │
│  Continuous aggregates for sub-100ms analytics query response       │
└────────────────────────────────────────────────────────────────────┘
```

---

## Vision Pipeline — Deep Dive

Each of the 8 camera processes runs this full pipeline independently and in parallel:

```
Video Frame
    │
    ▼
[1] YOLOv11m Detection (ONNX / CPU)
    → Bounding boxes for `person` class
    → Dual confidence tiers: HIGH (≥0.60) and LOW (0.30–0.60) for ByteTrack
    │
    ▼
[2] ByteTrack Multi-Object Tracking
    → Dual-pass Hungarian matching (HIGH detections first, LOW second)
    → Kalman filter state prediction for occluded frames
    → 30-frame LOST threshold before track is killed
    │
    ▼
[3] OSNet-x0_25 Re-Identification
    → 512-dimensional visual embedding per track crop
    → Per-store gallery with 12-hour TTL
    → Cosine similarity matching to assign persistent `id_token`
    │
    ▼
[4] Staff Classification (Ensemble)
    → MobileNetV3-Small binary classifier (staff uniform vs. customer)
    → HSV colour histogram fallback (uniform colour profile matching)
    → Temporal voting: 5-frame buffer before `is_staff` flip
    │
    ▼
[5] Cross-Camera Deduplication
    → Foot-point projected to physical ground plane via Homography Matrix H
    → If ReID embedding matches + ground distance < 500mm → merge to same global id_token
    → Prevents double-counting at overlapping camera boundaries
    │
    ▼
[6] ZoneEngine (Shapely Polygons + Hysteresis)
    → Physical mm zones from zones.json (layout-derived coordinates)
    → Inner polygon = confirmed zone, outer polygon = hysteresis ring
    → Dwell timer starts on inner entry, stops on outer exit
    → Queue state machine: JOIN → SERVE → EXIT / ABANDON
    │
    ▼
[7] EventEmitter
    → Batches events (configurable, default 50)
    → Flush triggered by batch size or 5s timeout
    → 3× exponential backoff retry on POST failure
    → Local disk buffer (buffer.jsonl) on total failure
    → Also writes to output/event_log.jsonl for audit trail
```

---

## Technical Achievements

- **8 concurrent CCTV streams** processed in parallel using Python multiprocessing
- **Cross-camera deduplication** using Homography matrices — prevents a single visitor from being counted multiple times across overlapping camera FOVs
- **Sub-200ms API response** for all analytics endpoints using TimescaleDB continuous aggregates
- **70%+ test coverage** across 75 unit tests — mocking YOLO, ONNX, asyncpg, and Shapely
- **Zero data loss** guarantee via disk buffering and retry logic on all edge nodes
- **POS correlation** engine linking queue exit timestamps to point-of-sale transactions within a 5-minute window for funnel conversion attribution
- **Pydantic schema fingerprinting** — the ingest endpoint auto-routes 3 distinct event schemas from a single POST endpoint without a type discriminator field
- **Full Docker Compose** deployment — single command spins up DB, API, Redis, and all 8 vision workers

---

## Quickstart

```bash
# 1. Clone and configure
git clone https://github.com/TishyaJ/Drishyam_RetailStoreIntelligence.git
cd Drishyam_RetailStoreIntelligence
cp .env.example .env

# 2. Place your CCTV video clips:
#    Stores/Store 1/  → CAM 1 - zone.mp4, CAM 2 - zone.mp4, CAM 3 - entry.mp4, CAM 5 - billing.mp4
#    Stores/Store 2/  → entry 1.mp4, entry 2.mp4, zone.mp4, billing_area.mp4

# 3. Build and launch (DB + API + Vision Pipeline + Redis)
docker compose up --build -d

# 4. Confirm the system is healthy
curl http://localhost:8000/health

# 5. Query real-time analytics
curl http://localhost:8000/stores/ST1076/metrics
curl http://localhost:8000/stores/ST1076/funnel
curl http://localhost:8000/stores/ST1076/heatmap
curl http://localhost:8000/stores/ST1076/anomalies

# 6. The event log is written to:
#    output/event_log.jsonl  (schema-valid JSONL, auto-generated during pipeline run)
```

---

## API Reference

| Method | Endpoint | Description | Response time |
|--------|----------|-------------|---------------|
| `POST` | `/events/ingest` | Ingest batch (≤500) of mixed event types | — |
| `GET` | `/health` | System health, feed freshness, DB ping | <50ms |
| `GET` | `/stores/{id}/metrics` | Unique visitors, conversion rate, avg dwell, queue depth | <200ms |
| `GET` | `/stores/{id}/funnel` | 4-stage funnel: Entry → Browse → Queue → Purchase | <200ms |
| `GET` | `/stores/{id}/heatmap` | Zone visit frequency + avg dwell heatmap | <200ms |
| `GET` | `/stores/{id}/anomalies` | EWMA + Z-score flagged anomalies | <200ms |
| `POST` | `/admin/pos/reload` | Hot-reload POS transaction CSV into DB | — |

---

## Event Schema

Three distinct event schemas flow through the system (see `output/event_log.jsonl` for a live example with 684 events):

<details>
<summary><b>Entry / Exit Events</b> (emitted by entry-camera processes)</summary>

```json
{
  "event_type": "entry",
  "id_token": "ID_60001",
  "store_code": "store_1076",
  "camera_id": "CAM3",
  "event_timestamp": "2026-03-08T12:10:05.120000",
  "is_staff": false,
  "gender_pred": "F",
  "age_pred": 28,
  "age_bucket": "25-34",
  "is_face_hidden": false,
  "group_id": null,
  "group_size": null,
  "confidence": 0.91
}
```
</details>

<details>
<summary><b>Zone Events</b> (emitted by zone-camera processes)</summary>

```json
{
  "event_type": "zone_entered",
  "track_id": 101,
  "store_id": "ST1076",
  "camera_id": "CAM2",
  "zone_id": "PURPLLE_MUM_1076_Z01",
  "zone_name": "Left Shelf",
  "zone_type": "SHELF",
  "is_revenue_zone": "Yes",
  "event_time": "2026-03-08T12:10:45.280000",
  "zone_hotspot_x": 412.6,
  "zone_hotspot_y": 238.4,
  "gender": "F",
  "age": 28,
  "age_bucket": "25-34",
  "dwell_ms": null
}
```
</details>

<details>
<summary><b>Queue Events</b> (emitted by billing-camera processes)</summary>

```json
{
  "queue_event_id": "cfd8e3c5-7aa0-4ea3-9b59-692d50da8308",
  "event_type": "queue_completed",
  "track_id": 102,
  "store_id": "ST1076",
  "camera_id": "CAM5",
  "zone_id": "PURPLLE_MUM_1076_Z_BILLING_01",
  "zone_name": "Billing Counter Queue",
  "zone_type": "BILLING",
  "is_revenue_zone": "Yes",
  "queue_join_ts": "2026-03-08T12:13:05.080000",
  "queue_served_ts": "2026-03-08T12:13:13.240000",
  "queue_exit_ts": "2026-03-08T12:15:31.840000",
  "wait_seconds": 8,
  "queue_position_at_join": 2,
  "abandoned": false
}
```
</details>

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `STORE1_CLIP_START_UTC` | `2026-03-08T12:00:00Z` | Store 1 clip base timestamp (align to POS data date) |
| `STORE2_CLIP_START_UTC` | `2026-04-10T12:00:00Z` | Store 2 clip base timestamp |
| `USE_ONNX_CPU` | `true` | Force CPU ONNX inference (set false to use CUDA) |
| `PIPELINE_BATCH_SIZE` | `50` | Events per HTTP batch flush |
| `LOG_LEVEL` | `INFO` | structlog verbosity |
| `REID_GALLERY_TTL_HOURS` | `12` | Hours before Re-ID gallery entries expire |
| `STAFF_VOTE_FRAMES` | `5` | Frames in temporal voting buffer for staff classification |

---

## Running Tests

```bash
# Run full test suite with coverage report
pytest tests/ -v --cov=app --cov=pipeline --cov-report=term-missing

# Results: 75 passed, 70.29% coverage
```

The test suite covers:
- `test_pipeline.py` — ByteTrack, ZoneEngine, ReID gallery, Pydantic models
- `test_metrics.py` — All API endpoints with live DB integration
- `test_anomalies.py` — EWMA and Z-score anomaly detection logic
- `test_detect.py` — YOLO detection, ONNX inference path, Ultralytics path
- `test_homography.py` — Homography projection, cross-camera deduplication
- `test_emit.py` — Event batching, retry logic, disk buffer fallback
- `test_staff_classifier.py` — Ensemble classifier, HSV histogram, temporal voting

---

## Swapping in Custom ONNX Models

The pipeline is fully model-agnostic. Drop in your own fine-tuned ONNX files and restart:

```bash
cp /path/to/yolov11m_retail.onnx models/
cp /path/to/mobilenet_staff.onnx models/
docker compose restart vision-pipeline
# No code changes needed.
```

---

## Roadmap

The following improvements are planned to evolve Drishyam from a functional system to an enterprise-grade platform:

### Phase 2 — Live Dashboard (In Progress)
- [ ] Next.js real-time dashboard consuming the analytics API
- [ ] Live floor-plan heatmap overlay using canvas rendering
- [ ] WebSocket push for anomaly alerts
- [ ] Conversion funnel waterfall chart (Recharts)

### Phase 3 — Streaming Architecture
- [ ] Replace direct HTTP POST with **Apache Kafka** for high-throughput event streaming
- [ ] Introduce a Kafka consumer in the API server for scalable ingestion
- [ ] Enable replay of historical event streams for analytics backfill

### Phase 4 — GPU Acceleration
- [ ] TensorRT optimisation of YOLOv11m and OSNet (target: 30fps real-time)
- [ ] ONNX Runtime CUDA execution provider toggle
- [ ] Model quantisation (INT8) for edge deployment on Jetson Nano / RPi AI

### Phase 5 — CI/CD & Cloud Deployment
- [ ] GitHub Actions: auto-run Pytest on every push
- [ ] Docker image publishing to GHCR
- [ ] Terraform IaC for one-click AWS/GCP deployment
- [ ] Grafana + Prometheus metrics dashboard

### Phase 6 — Advanced Analytics
- [ ] Shopper path reconstruction (trajectory heatmaps)
- [ ] Group detection and family browsing pattern analysis
- [ ] A/B testing framework for store layout changes
- [ ] Predictive queue depth forecasting (LSTM)

---

## Project Structure

```
.
├── pipeline/               # Vision pipeline (per-camera ML processes)
│   ├── main_pipeline.py    # CLI entry point per camera
│   ├── detect.py           # YOLOv11m / ONNX detection
│   ├── tracker.py          # ByteTrack implementation
│   ├── reid.py             # OSNet Re-Identification gallery
│   ├── staff_classifier.py # MobileNetV3 + HSV ensemble
│   ├── homography.py       # Ground-plane projection + cross-cam dedup
│   ├── zone_engine.py      # Shapely zone hit-testing + hysteresis
│   ├── emit.py             # Batched HTTP event emitter with retry
│   ├── run.sh              # Multi-camera orchestrator
│   └── Dockerfile
├── app/                    # FastAPI analytics server
│   ├── main.py             # App + route registration
│   ├── ingestion.py        # POST /events/ingest
│   ├── metrics.py          # GET /metrics
│   ├── funnel.py           # GET /funnel (POS correlation)
│   ├── heatmap.py          # GET /heatmap
│   ├── anomalies.py        # GET /anomalies (EWMA + Z-score)
│   ├── health.py           # GET /health
│   ├── models.py           # Pydantic schemas
│   ├── database.py         # asyncpg connection pool
│   └── Dockerfile
├── db/migrations/          # TimescaleDB SQL schema + indexes
├── tests/                  # 75-test suite (70%+ coverage)
├── store_layout/           # zones.json, camera_config.json
├── models/                 # ONNX model directory (gitignored)
├── output/                 # Generated event_log.jsonl
├── colab/                  # Training notebooks (YOLOv11m, MobileNetV3)
├── DESIGN.md               # Architecture + AI-assisted decisions
├── CHOICES.md              # Key technical design decisions + trade-offs
├── docker-compose.yml      # Full stack: DB + API + Pipeline + Redis
└── .env.example
```

---

## Key Design Decisions

See [`DESIGN.md`](./DESIGN.md) and [`CHOICES.md`](./CHOICES.md) for detailed architectural rationale, including:
- Why three separate event schemas were chosen over a unified schema
- Why physical mm coordinates were used for zone definitions instead of pixel coordinates
- How cross-camera deduplication was architected to avoid false positive ReID merges
- Why the pipeline posts to an API instead of writing directly to PostgreSQL

---

<div align="center">

**Built by [Tishya Jha](https://github.com/TishyaJ)**

*Computer Vision • Distributed Systems • Real-Time Analytics*

</div>
