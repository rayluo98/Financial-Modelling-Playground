# Quant_Trading

Modular quantitative research, market-data engineering, and execution playground.

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    subgraph Sources["Data Sources"]
        M["Massive API\n(formerly Polygon.io)\nBars · Static · ETF Global"]
        DBN["Databento\n(.dbn / .dbn.zst)"]
        CR["JanitorAPI Crawlers\n(legacy HTML + API notes)"]
    end

    subgraph Storage["Hybrid Storage Tier"]
        LAKE[("Parquet DataLake\n<QUANT_DATA_LAKE_DIR>\nZSTD · row_group=250k\nHive-partitioned")]
        SQL[("MariaDB / SQL\n(relational / metadata)\nsecurity_master · splits\ncalendars · watermarks")]
    end

    subgraph Access["Unified MarketDataStore Protocol"]
        LOCAL["DataLake\n(DuckDB in-memory SQL)"]
        API["dataServer.py\n(Read-Only FastAPI)\nArrow IPC / Parquet stream"]
        REMOTE["RemoteDataClient\n(HTTP/TCP + Bearer ACL)"]
    end

    subgraph Consumers["Research & C++ Backtesting"]
        PY["Python Research\nBetaModels · DataAnalysis\nFiltering · ReplicationArb"]
        FEATHER[("Local NVMe Replay\nFeather v2 (Arrow IPC)\nsorted by (ts, ticker)")]
        CPP["C++ Arrow Replay\n(zero-copy mmap)"]
    end

    M --> LAKE
    M --> SQL
    DBN --> LAKE
    CR -.-> SQL
    LAKE --> LOCAL
    LAKE --> API
    API --> REMOTE
    LOCAL --> PY
    REMOTE --> PY
    LOCAL -->|export_replay_feather| FEATHER
    REMOTE -->|export_replay_feather| FEATHER
    FEATHER --> CPP
```

---

## 2. Canonical Parquet DataLake Layout

Coarsely partitioned by time to avoid small-file latency on network storage, with `adjusted={true|false}` isolating raw vs. split-adjusted prices:

```text
datalake/
├── market_bars/
│   └── timespan={day|hour|minute}/
│       └── adjusted={true|false}/
│           └── year={YYYY}/
│               ├── part.parquet                # day / hour (sorted ticker, ts)
│               └── month={MM}/part.parquet     # minute only (sorted ticker, ts)
├── etf_constituents/
│   └── composite_ticker={ETF}/year={YYYY}/part.parquet
├── etf_nav_flows/
│   └── year={YYYY}/part.parquet
├── shares_outstanding/
│   └── year={YYYY}/part.parquet
├── econ_calendar/
│   └── year={YYYY}/part.parquet
├── security_master/
│   └── part.parquet
└── derived/
    └── beta_calibration/
```

---

## 3. Legacy `_Cache` Non-Destructive Migration

`ReferentialData/migrateLegacyCache.py` reads the legacy `_Cache/` directory **strictly read-only** and writes deduplicated outputs into `datalake/` (plus optional MariaDB sync via `--to-db`):

```mermaid
flowchart TD
    C["Legacy _Cache (read-only)"]
    C --> RS["referential_static.csv"]
    C --> EC["Economic_Calendar/*.csv"]
    C --> BC["Beta_Callibration/{TKR}_histo.csv"]
    C --> ST["Stocks/{TKR}/*"]

    RS --> SM["security_master/part.parquet\n(+ MariaDB security_master)"]
    EC --> ECP["econ_calendar/year=YYYY/\n(+ MariaDB econ_calendar)"]
    BC --> DAY["market_bars/timespan=day/\nadjusted=false/"]
    BC --> DER["derived/beta_calibration/"]

    ST --> MIN["*_histo.csv, *_minute.csv\n→ timespan=minute, adjusted=false"]
    ST --> HR["*_hour.csv, *_raw.csv, *_.csv\n→ timespan=hour, adjusted=false"]
    ST --> ADJ["*_SplitAdjusted[.csv]\n→ timespan=hour, adjusted=true"]
    ST --> OA["*_oa.csv → shares_outstanding/"]
    ST --> SP["*_split.csv → MariaDB splits"]
```

---

## 4. Read-Only Remote Access Topology

No direct SSH/SFTP file-share exposure required—remote clients query a read-only streaming API behind an encrypted transport layer:

```mermaid
flowchart LR
    U["Remote Client\nRemoteDataClient\n(Python / C++ Arrow)"]
    GW["Encrypted Transport\n(VPN or TLS Reverse Proxy)"]
    SRV["quant-data-api Container\n(non-root · read_only fs)\nBearer token + Dataset ACLs"]
    RO[("datalake/\nmounted :ro")]

    U -->|"HTTPS / VPN TCP\nBearer token"| GW
    GW --> SRV
    SRV -->|"DuckDB read-only"| RO
    SRV -->|"Arrow IPC / ZSTD Parquet"| U
```

See [`deploy/docker-compose.yml`](deploy/docker-compose.yml), [`deploy/Dockerfile`](deploy/Dockerfile), and [`deploy/Caddyfile.example`](deploy/Caddyfile.example).

---

## 5. Repository Navigation

| Directory / File | Purpose |
| --- | --- |
| [`ReferentialData/massiveData.py`](ReferentialData/massiveData.py) | Massive (formerly Polygon.io) client + ETF Global v1 (`constituents`, `fund-flows/NAV`, `profiles`) + `DataLake`/DB sync helpers |
| [`ReferentialData/polygonData.py`](ReferentialData/polygonData.py) | Backward-compatibility shim re-exporting `PolygonAPI = MassiveAPI` |
| [`ReferentialData/databentoData.py`](ReferentialData/databentoData.py) | Databento wrapper + `ingest_dbn_to_lake(...)` |
| [`ReferentialData/dataLake.py`](ReferentialData/dataLake.py) | DuckDB + Hive-partitioned ZSTD Parquet lake + `export_replay_feather(...)` |
| [`ReferentialData/sqlConnection.py`](ReferentialData/sqlConnection.py) | SQLAlchemy 2.0 Core schema, connection pool, batched upserts, watermarks |
| [`ReferentialData/mariaDbConnection.py`](ReferentialData/mariaDbConnection.py) | MariaDB domain wrapper (`--ping`, `--init-schema`) |
| [`ReferentialData/dataStore.py`](ReferentialData/dataStore.py) | Shared `MarketDataStore` protocol + `open_data_store()` factory |
| [`ReferentialData/dataServer.py`](ReferentialData/dataServer.py) | Read-only FastAPI + DuckDB Arrow IPC / Parquet server |
| [`ReferentialData/remoteClient.py`](ReferentialData/remoteClient.py) | HTTP/TCP client implementing `MarketDataStore` |
| [`ReferentialData/migrateLegacyCache.py`](ReferentialData/migrateLegacyCache.py) | Non-destructive legacy `_Cache` → `DataLake` / MariaDB migrator |
| [`JanitorAPI(Crawlers)/`](JanitorAPI(Crawlers)/) | Modernized `BaseCrawler` + audit notes on TradingEconomics/Zacks/Investing.com |
| [`configLoader.py`](configLoader.py) | Unified environment-driven `StorageConfig` |
| [`deploy/`](deploy/) | Read-only Docker + optional TLS reverse-proxy templates |
| [`CMakeLists.txt`](CMakeLists.txt) & [`C2Py/`](C2Py/) | Native C++17 `pybind11` extension (`_quant_core`: `path_signatures`, `filtering`, `stats`) |
| [`BetaModels/`](BetaModels/) | Beta calibration, correlation bucketing & RMT factor bridge (uses `open_data_store()` + `_quant_core.stats`) |
| [`DataAnalysis/`](DataAnalysis/) | Returns EDA + pure C++17 `stats_core` (Hurst, rolling Hurst, pairwise beta/corr, rolling OLS) |
| [`FactorModeling/`](FactorModeling/) | HRT linear factor risk & Woodbury precision engine, Marchenko-Pastur + Tracy-Widom + BBP RMT eigenportfolio filtering, 2-week ($H=10\text{d}$) OU residual stat-arb engine, Purged/CPCV & Newey-West HAC validation |
| [`Factor Modeling/`](Factor%20Modeling/) | Barra WLS tracking-error engine (`Denice/Barra_Risk.py`) & purged replication arb (`SubstitutionDensity/ReplicationArb.py`) |
| [`FormalVerification/`](FormalVerification/) | Lean 4 machine-checked proofs (zero `sorry`, zero custom axioms): `LinearFactorRMTBlueprint.lean` |
| [`Filtering/`](Filtering/) | Pure C++17 `kalman_core` (1D & 2D Joseph-form Kalman filters + log-likelihood) |
| [`PathSignatures/`](PathSignatures/) | Pure C++17 `p_metric` (p-variation & norm) + path signatures |
| [`OptimizationEngine/`](OptimizationEngine/) | MIP & numerical optimization |
| [`BacktestEngine/`](BacktestEngine/) & [`AlgoRunner/`](AlgoRunner/) | Order book backtest engine & live runner |
| [`tests/`](tests/) | Unit test suite (`python -m unittest discover -s tests -v`) |

---

## 6. Environment Variables (Placeholders Only)

| Variable | Example / Default | Purpose |
| --- | --- | --- |
| `MASSIVE_API_KEY` | `<your-massive-key>` | Massive (formerly Polygon.io) REST & ETF Global key |
| `DATABENTO_API_KEY` | `<your-databento-key>` | Databento API key |
| `QUANT_NAS_ROOT` | `<storage-root>` | Base storage root directory (defaults to `./_nas_local`) |
| `QUANT_DATA_LAKE_DIR` | `<storage-root>/datalake` | Canonical Parquet DataLake path |
| `QUANT_REPLAY_DIR` | `./_replay_cache` | Local NVMe folder for Arrow IPC replay Feather exports |
| `MARIADB_HOST` | `localhost` | MariaDB TCP host |
| `MARIADB_PORT` | `3306` | MariaDB TCP port |
| `MARIADB_USER` / `MARIADB_PASSWORD` | `<db-user>` / `<db-pass>` | Relational tier credentials |
| `QUANT_DATA_ENDPOINT` | `https://data.example.com` | Switches `open_data_store()` to `RemoteDataClient` |
| `QUANT_API_TOKEN` | `<bearer-token>` | Per-user token for `RemoteDataClient` |
| `QUANT_API_TOKENS_JSON` | `{"<tok>":{"user":"u","datasets":["*"]}}` | Server-side token & dataset ACL map (fail-closed if empty) |

---

## 7. Native C++17 Extension (`C2Py._quant_core`)

Pure C++17 numerical cores live alongside their domain modules (zero Python headers, reusable from standalone C++ tools) and are bound via `pybind11` with zero-copy NumPy buffers and GIL release:

| Submodule | Exported Functions | C++ Source |
| --- | --- | --- |
| `C2Py.path_signatures` | `pvar`, `pvar_norm`, `pvar_batch` | [`PathSignatures/p_metric.cpp`](PathSignatures/p_metric.cpp) |
| `C2Py.filtering` | `univariate_filter`, `univariate_filter_diagnostics`, `pairs_slope_intercept_filter`, `pairs_slope_intercept_diagnostics` | [`Filtering/KalmanFilter/kalman_core.cpp`](Filtering/KalmanFilter/kalman_core.cpp) |
| `C2Py.stats` | `hurst_exponent`, `rolling_hurst`, `pairwise_beta_corr`, `rolling_ols_beta` | [`DataAnalysis/stats_core.cpp`](DataAnalysis/stats_core.cpp) |

Build command:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
```

---

## 8. Quickstart Commands

```powershell
# Run full unit test suite
python -m unittest discover -s tests -v

# Preview legacy _Cache migration safely (no writes)
python -m ReferentialData.migrateLegacyCache --datasets security_master econ_calendar daily --limit 10 --dry-run

# Check / initialize MariaDB schema
python -m ReferentialData.mariaDbConnection --ping --init-schema

# Pull Massive ETF Global constituents & NAV/flows (once add-on is enabled)
python -m ReferentialData.massiveData etf-constituents --tickers SPY --date 2026-12-19
python -m ReferentialData.massiveData etf-nav --tickers SPY --start 2026-12-01

# Launch read-only Data API server
python -m ReferentialData.dataServer
```
