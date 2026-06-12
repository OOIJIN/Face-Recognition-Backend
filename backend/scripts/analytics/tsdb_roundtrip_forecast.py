"""
Optional round-trip forecast via TimescaleDB / InfluxDB / TDengine.

Uses the same walk-forward rolling mean as rolling_walk_forward.py so RMSE/MAPE
are comparable to ML models in compare_attendance_models.py.

Configure via environment variables (all optional):
  TIMESCALE_URL          postgresql://user:pass@host:5432/dbname
  INFLUX_URL             http://localhost:8086
  INFLUX_TOKEN           ...
  INFLUX_ORG             ...
  INFLUX_BUCKET          attendance_cmp
  TDENGINE_HOST          localhost
  TDENGINE_PORT          6041
  TDENGINE_USER          root
  TDENGINE_PASSWORD      taosdata
  TDENGINE_DATABASE      attendance_cmp
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from model_utils import build_series_and_exog, compute_metrics, load_daily_frame, split_train_test

_TS_TABLE = "attendance_fyp_benchmark"
_INFLUX_MEASUREMENT = "attendance_daily"


def _forecast_from_db_loop(
    _full_index: pd.DatetimeIndex,
    test_index: pd.DatetimeIndex,
    window: int,
    query_avg_prior: Callable[[pd.Timestamp], float],
) -> Tuple[float, pd.Series]:
    t0 = time.perf_counter()
    preds: List[float] = []
    for t in test_index:
        # Normalize to UTC naive for DB APIs that expect naive UTC
        preds.append(query_avg_prior(pd.Timestamp(t)))
    elapsed = time.perf_counter() - t0
    pred = pd.Series(preds, index=test_index, name="pred")
    return elapsed, pred


def run_timescale_rolling(*, test_size: int = 20, window: int = 5) -> Dict[str, Any]:
    try:
        import psycopg2
        from psycopg2.extras import execute_values
    except ImportError as e:
        raise RuntimeError("Install psycopg2-binary for TimescaleDB/Postgres benchmark") from e

    url = os.getenv("TIMESCALE_URL", "").strip()
    if not url:
        raise RuntimeError("TIMESCALE_URL not set")

    daily = load_daily_frame()
    ts, _ex = build_series_and_exog(daily)
    _train_ts, test_ts = split_train_test(ts, test_size=test_size)
    rows_db: List[tuple] = []
    dmap = daily.set_index(pd.to_datetime(daily["Date"]).dt.normalize())
    for idx in ts.index:
        key = idx.normalize()
        if key not in dmap.index:
            continue
        r = dmap.loc[key]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        tutc = idx.tz_convert("UTC") if idx.tzinfo else idx.tz_localize("UTC")
        rows_db.append(
            (
                tutc.to_pydatetime(),
                float(r["attendance_rate"]),
                float(r["Enrolled"]),
                float(r["Present"]),
                float(r["temp_max"]) if "temp_max" in r and pd.notna(r.get("temp_max")) else None,
                float(r["temp_min"]) if "temp_min" in r and pd.notna(r.get("temp_min")) else None,
                float(r["precipitation"]) if "precipitation" in r and pd.notna(r.get("precipitation")) else None,
            )
        )

    conn = psycopg2.connect(url)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {_TS_TABLE} (
            time timestamptz PRIMARY KEY,
            attendance_rate double precision NOT NULL,
            enrolled double precision,
            present double precision,
            temp_max double precision,
            temp_min double precision,
            precipitation double precision
        );
        """
    )
    try:
        cur.execute(
            f"SELECT create_hypertable('{_TS_TABLE}', 'time', if_not_exists => TRUE);"
        )
    except Exception:
        pass
    cur.execute(f"TRUNCATE {_TS_TABLE};")

    t_ingest_start = time.perf_counter()
    execute_values(
        cur,
        f"""INSERT INTO {_TS_TABLE}
            (time, attendance_rate, enrolled, present, temp_max, temp_min, precipitation)
            VALUES %s""",
        rows_db,
    )
    ingest_sec = time.perf_counter() - t_ingest_start

    def query_avg(cutoff: pd.Timestamp) -> float:
        ct = cutoff.tz_convert("UTC") if cutoff.tzinfo else cutoff.tz_localize("UTC")
        cur.execute(
            f"""
            SELECT AVG(attendance_rate) FROM (
                SELECT attendance_rate FROM {_TS_TABLE}
                WHERE time < %s
                ORDER BY time DESC
                LIMIT %s
            ) s;
            """,
            (ct.to_pydatetime(), window),
        )
        row = cur.fetchone()
        if row is None or row[0] is None:
            return float("nan")
        return float(row[0])

    test_utc = test_ts.index
    query_sec, pred = _forecast_from_db_loop(ts.index, test_utc, window, query_avg)
    cur.close()
    conn.close()

    metrics = compute_metrics(test_ts, pred)
    return {
        "model": f"RollingMean-{window}d (TimescaleDB)",
        "metrics": metrics,
        "actual": test_ts,
        "pred": pred,
        "ingest_sec": ingest_sec,
        "query_sec": query_sec,
    }


def run_influx_rolling(*, test_size: int = 20, window: int = 5) -> Dict[str, Any]:
    try:
        from influxdb_client import InfluxDBClient, Point
        from influxdb_client.client.write_api import SYNCHRONOUS
    except ImportError as e:
        raise RuntimeError("Install influxdb-client for InfluxDB benchmark") from e

    url = os.getenv("INFLUX_URL", "http://127.0.0.1:8086").rstrip("/")
    token = os.getenv("INFLUX_TOKEN", "").strip()
    org = os.getenv("INFLUX_ORG", "").strip()
    bucket = os.getenv("INFLUX_BUCKET", "attendance_cmp").strip()
    if not token or not org:
        raise RuntimeError("INFLUX_TOKEN and INFLUX_ORG must be set")

    daily = load_daily_frame()
    ts, _ex = build_series_and_exog(daily)
    _train_ts, test_ts = split_train_test(ts, test_size=test_size)

    dmap = daily.set_index(pd.to_datetime(daily["Date"]).dt.normalize())
    points: List[Point] = []
    for idx in ts.index:
        key = idx.normalize()
        if key not in dmap.index:
            continue
        r = dmap.loc[key]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        tutc = idx.tz_convert("UTC") if idx.tzinfo else idx.tz_localize("UTC")
        p = (
            Point(_INFLUX_MEASUREMENT)
            .time(tutc.to_pydatetime(), write_precision="ns")
            .field("attendance_rate", float(r["attendance_rate"]))
            .field("enrolled", float(r["Enrolled"]))
            .field("present", float(r["Present"]))
        )
        for c in ["temp_max", "temp_min", "precipitation"]:
            if c in r.index and pd.notna(r.get(c)):
                p = p.field(c, float(r[c]))
        points.append(p)

    client = InfluxDBClient(url=url, token=token, org=org)
    write_api = client.write_api(write_options=SYNCHRONOUS)
    delete_api = client.delete_api()
    # Clear bucket range (whole epoch) for this measurement — best-effort
    try:
        delete_api.delete(
            datetime(1970, 1, 1, tzinfo=timezone.utc),
            datetime(2100, 1, 1, tzinfo=timezone.utc),
            f'_measurement="{_INFLUX_MEASUREMENT}"',
            bucket=bucket,
        )
    except Exception:
        pass

    t0 = time.perf_counter()
    write_api.write(bucket=bucket, org=org, record=points)
    ingest_sec = time.perf_counter() - t0
    write_api.close()

    query_api = client.query_api()

    def query_avg(cutoff: pd.Timestamp) -> float:
        ct = cutoff.tz_convert("UTC") if cutoff.tzinfo else cutoff.tz_localize("UTC")
        cutoff_rfc = ct.isoformat().replace("+00:00", "Z")
        flux = f"""
        from(bucket: "{bucket}")
          |> range(start: 1970-01-01T00:00:00Z, stop: time(v: "{cutoff_rfc}"))
          |> filter(fn: (r) => r._measurement == "{_INFLUX_MEASUREMENT}" and r._field == "attendance_rate")
          |> sort(columns: ["_time"], desc: true)
          |> limit(n: {window})
          |> mean(column: "_value")
        """
        tables = query_api.query(flux, org=org)
        for t in tables:
            for r in t.records:
                v = r.get_value()
                if v is not None:
                    return float(v)
        return float("nan")

    query_sec, pred = _forecast_from_db_loop(ts.index, test_ts.index, window, query_avg)
    client.close()

    metrics = compute_metrics(test_ts, pred)
    return {
        "model": f"RollingMean-{window}d (InfluxDB)",
        "metrics": metrics,
        "actual": test_ts,
        "pred": pred,
        "ingest_sec": ingest_sec,
        "query_sec": query_sec,
    }


def run_tdengine_rolling(*, test_size: int = 20, window: int = 5) -> Dict[str, Any]:
    try:
        import taosws
    except ImportError as e:
        raise RuntimeError("Install taos-ws-py for TDengine 3.x websocket benchmark") from e

    host = os.getenv("TDENGINE_HOST", "127.0.0.1").strip()
    port = int(os.getenv("TDENGINE_PORT", "6041"))
    user = os.getenv("TDENGINE_USER", "root").strip()
    password = os.getenv("TDENGINE_PASSWORD", "taosdata").strip()
    database = os.getenv("TDENGINE_DATABASE", "attendance_cmp").strip()

    daily = load_daily_frame()
    ts, _ex = build_series_and_exog(daily)
    _train_ts, test_ts = split_train_test(ts, test_size=test_size)

    dmap = daily.set_index(pd.to_datetime(daily["Date"]).dt.normalize())

    # TDengine 3.x websocket (taos-ws-py); connect without DB first so we can create it.
    base_dsn = f"taosws://{user}:{password}@{host}:{port}"
    conn = taosws.connect(base_dsn)
    cur = conn.cursor()
    cur.execute(f"CREATE DATABASE IF NOT EXISTS {database};")
    cur.execute(f"USE {database};")
    cur.execute(f"DROP TABLE IF EXISTS {_TS_TABLE};")
    cur.execute(
        f"""
        CREATE TABLE {_TS_TABLE} (
            ts TIMESTAMP,
            attendance_rate FLOAT,
            enrolled FLOAT,
            present FLOAT,
            temp_max FLOAT,
            temp_min FLOAT,
            precipitation FLOAT
        );
        """
    )

    rows_sql: List[tuple] = []
    for idx in ts.index:
        key = idx.normalize()
        if key not in dmap.index:
            continue
        r = dmap.loc[key]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        tutc = idx.tz_convert("UTC") if idx.tzinfo else idx.tz_localize("UTC")
        def fopt(name: str) -> Optional[float]:
            if name not in r.index:
                return None
            v = r.get(name)
            if pd.isna(v):
                return None
            return float(v)

        rows_sql.append(
            (
                tutc.strftime("%Y-%m-%d %H:%M:%S"),
                float(r["attendance_rate"]),
                float(r["Enrolled"]),
                float(r["Present"]),
                fopt("temp_max"),
                fopt("temp_min"),
                fopt("precipitation"),
            )
        )

    t0 = time.perf_counter()
    for row in rows_sql:
        tm, ar, en, pr, tmx, tmn, pc = row
        tmax_sql = "NULL" if tmx is None else str(tmx)
        tmin_sql = "NULL" if tmn is None else str(tmn)
        prec_sql = "NULL" if pc is None else str(pc)
        cur.execute(
            f"""INSERT INTO {_TS_TABLE} VALUES (
                '{tm}', {ar}, {en}, {pr}, {tmax_sql}, {tmin_sql}, {prec_sql}
            );"""
        )
    ingest_sec = time.perf_counter() - t0

    def query_avg(cutoff: pd.Timestamp) -> float:
        ct = cutoff.tz_convert("UTC") if cutoff.tzinfo else cutoff.tz_localize("UTC")
        cut = ct.strftime("%Y-%m-%d %H:%M:%S")
        cur.execute(
            f"""
            SELECT AVG(attendance_rate) FROM (
                SELECT attendance_rate FROM {_TS_TABLE}
                WHERE ts < '{cut}'
                ORDER BY ts DESC
                LIMIT {window}
            );
            """
        )
        one = cur.fetchone()
        if not one or one[0] is None:
            return float("nan")
        return float(one[0])

    query_sec, pred = _forecast_from_db_loop(ts.index, test_ts.index, window, query_avg)
    cur.close()
    conn.close()

    metrics = compute_metrics(test_ts, pred)
    return {
        "model": f"RollingMean-{window}d (TDengine)",
        "metrics": metrics,
        "actual": test_ts,
        "pred": pred,
        "ingest_sec": ingest_sec,
        "query_sec": query_sec,
    }


def try_run_tsdb_benchmarks(*, test_size: int = 20, window: int = 5) -> List[Dict[str, Any]]:
    """
    Attempt Timescale, Influx, TDengine if env/config and drivers allow.
    """
    out: List[Dict[str, Any]] = []
    runners = [
        ("TimescaleDB", run_timescale_rolling),
        ("InfluxDB", run_influx_rolling),
        ("TDengine", run_tdengine_rolling),
    ]
    for label, fn in runners:
        try:
            out.append(fn(test_size=test_size, window=window))
        except Exception as e:
            print(f"[SKIP] {label}: {e}")
    return out
