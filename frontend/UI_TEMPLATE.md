# NBA Performance Sentinel — UI Template (Phase 4)

> **Reference mockup:** saved from user design (`assets/mockup-dashboard.png`).  
> **Build against this spec** when implementing Phase 4 (React + Tailwind + Recharts).

---

## 1. Overall aesthetic

**Theme:** Dark-mode enterprise sports analytics / MLOps dashboard.

| Token | Value | Usage |
|-------|-------|-------|
| `--bg-page` | `#0f171e` | Page background (deep charcoal) |
| `--bg-card` | `#1a222a` | Card surfaces |
| `--border-subtle` | `#2a3540` | Card borders (~1px) |
| `--text-primary` | `#ffffff` | Headings, primary values |
| `--text-secondary` | `#94a3b8` | Subtitles, labels |
| `--accent-green` | `#4ade80` | Player profile, pipeline OK, chart actuals legend |
| `--accent-blue` | `#60a5fa` | Prediction card title, performance trend, chart fill |
| `--accent-purple` | `#a78bfa` | Confidence interval gradient (left → green right) |
| `--font-sans` | Inter, Roboto, system-ui | UI copy |
| `--font-mono` | JetBrains Mono, Fira Code, monospace | Model names, pipeline metrics, NumPy-style values |

**Layout:** Responsive bento grid — 2 columns on desktop (left stack + right stack), single column on mobile.

**Card style:** Rounded corners `rounded-xl` (8–12px), subtle border, generous padding (`p-5` / `p-6`), no heavy shadows.

---

## 2. Page structure

```
┌─────────────────────────────────────────────────────────────────┐
│  HEADER: Logo + title + subtitle          [ Search Player... 🔍 ] │
├──────────────────────────────┬──────────────────────────────────┤
│  PLAYER PROFILE              │  FUTURE MATCHUP PREDICTION         │
│  (top left)                  │  (top right)                       │
├──────────────────────────────┼──────────────────────────────────┤
│  PERFORMANCE TREND           │  PIPELINE TRACE METRICS            │
│  (bottom left)               │  (bottom right)                    │
└──────────────────────────────┴──────────────────────────────────┘
```

---

## 3. Header

| Element | Spec |
|---------|------|
| **Logo** | Basketball icon (🏀 or SVG) left of title |
| **Title** | `NBA Performance Sentinel` — bold white sans-serif |
| **Subtitle** | `MLOps Production Inference Pipeline` — smaller grey monospace |
| **Search** | Top-right rounded pill input: placeholder `Search Player...`, magnifying glass icon |
| **Behavior** | Maps to `PlayerSearch.jsx` — autocomplete from `GET /api/players?q=` |

---

## 4. Card: Player Profile (top left)

**Section label:** `PLAYER PROFILE` — small caps, accent green (`#4ade80`).

| Element | Spec |
|---------|------|
| **Headshot** | Circular or rounded-square player photo (placeholder avatar if no image API) |
| **Name** | Large white text (e.g. `Jayson Tatum`) |
| **Meta line** | `{Position} • #{Jersey} • {Team}` — grey secondary text |
| **Sub-section title** | `Advanced Form Metrics (NumPy):` — monospace |
| **Metrics list** | Monospace rows, label + value |
| | `True Shooting: 61.2% (np.float64)` |
| | `Usage Rate: 29.8%` |
| | `Safety Index: 2.41` |

**API mapping (Phase 4):**
- `true_shooting_pct` → True Shooting
- Usage / safety from featured row or extended stats when available
- Jersey / headshot: optional enrichment (placeholder OK for v1)

**Component:** Part of profile panel; search selection drives content.

---

## 5. Card: Future Matchup Prediction (top right)

**Section label:** `FUTURE MATCHUP PREDICTION` — small caps, accent blue.

| Element | Spec |
|---------|------|
| **Target label** | `Points (PTS)` — secondary text |
| **Hero value** | Very large bold white: `{predicted_pts} PTS` (e.g. `27.4 PTS`) |
| **Confidence bar** | Horizontal range UI: `[{low} – {high}]` with purple→green gradient fill showing position within interval |
| **Model footer** | Monospace: `Model: HistGradientBoostingRegressor` |

**API mapping:**
- `GET /api/predict?player={name}` → `predicted_pts`, `confidence_interval.low/high`
- Model name from artifact `model_type` or static label per spec

**Component:** `PredictionCard.jsx` — include loading skeleton (pulse on hero number + bar).

---

## 6. Card: Performance Trend (bottom left)

**Section label:** `PERFORMANCE TREND` — accent blue.

| Element | Spec |
|---------|------|
| **Subtitle** | `Historical vs. Predicted` |
| **Legend** | ■ Actual PTS (blue) — --- AI Predicted Value (green dashed) |
| **Chart type** | Recharts `AreaChart` + reference line |
| **X-axis** | Last N games (`G1` … `G6` or dates from `historical_scoring`) |
| **Actual series** | Filled blue area, smooth curve through actual PTS |
| **Prediction line** | Horizontal dashed green line at `predicted_pts` with end label `AI Predicted Value (27.4)` |

**API mapping:**
- `historical_scoring[]` → `{ date, pts }` for area series
- `predicted_pts` → horizontal reference line

**Component:** `AnalyticsChart.jsx`

---

## 7. Card: Pipeline Trace Metrics (bottom right)

**Section label:** `PIPELINE TRACE METRICS` — accent green.

**Style:** Terminal / log list — monospace, green `OK` badges.

| Row | Example content |
|-----|-----------------|
| ETL Ingestion | `242,150 rows (OK, 0ms latency)` |
| Feature Matrix | `14 Sabermetrics (OK, np.vectorize)` |
| Validation | `Chronological Split (OK, sklearn.model_selection)` |
| Inference Latency | `{ms}ms` (measure client-side or from `/api/health`) |

**Visual:** Small flowchart illustration on the right — DB icons → process nodes → ML node (decorative SVG).

**Data source:** Static pipeline facts from `context.md` / training metrics + live timing on predict.

---

## 8. Component map (Phase 4)

| Mockup region | React component | API |
|---------------|-----------------|-----|
| Header search | `PlayerSearch.jsx` | `GET /api/players`, triggers predict on select |
| Player Profile | `PlayerProfile.jsx` (new) | `/api/predict` + player metadata |
| Future Matchup | `PredictionCard.jsx` | `/api/predict` |
| Performance Trend | `AnalyticsChart.jsx` | `historical_scoring`, `predicted_pts` |
| Pipeline Trace | `PipelineMetrics.jsx` (new) | `/api/health`, static + latency |

---

## 9. Interaction states

| State | Behavior |
|-------|----------|
| **Empty** | Prompt in search: "Search a player to begin" |
| **Loading** | Skeleton cards; chart shimmer; disable search |
| **Error 404** | Toast or inline: "Player not found" |
| **Loaded** | All four cards populate from single `/api/predict` response |

---

## 10. Tech stack (Phase 4)

- **Vite + React**
- **Tailwind CSS** — use tokens above in `tailwind.config.js`
- **Recharts** — area chart + reference line
- **Proxy** — Vite dev proxy to `http://127.0.0.1:8000`

---

## 11. Reference image

Mockup file (user-provided):

```
frontend/assets/mockup-dashboard.png
```

When building Phase 4, match spacing, typography hierarchy, and color accents to this mockup.
