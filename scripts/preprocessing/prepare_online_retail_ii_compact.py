from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


ORIGIN = "2009-12-01 00:00:00"
MODEL_START_HOUR = 720
PRETRAIN_END_HOUR = 9600
ANCHOR_END_HOUR = 10320
STREAM_START_HOUR = 11040
VALIDATION_END_HOUR = 13440
STREAM_END_HOUR = 15840
MATURATION_END_HOUR = 17736
FINAL_HORIZON_HOURS = 720
COMPACT_BINS = 30
HASH_KEY = "MVRLUCIRepeat1!!"

BLOCK_1 = ["event_hour_sin", "event_hour_cos", "event_week_sin", "event_week_cos"]
BLOCK_2 = [
    "log_quantity",
    "log_unit_price",
    "log_line_value",
    "log_basket_distinct_stocks",
    "log_basket_total_quantity",
    "log_basket_total_value",
    "log_customer_prior_purchases_24h",
    "log_customer_prior_purchases_168h",
    "log_customer_prior_purchases_720h",
    "log_customer_prior_purchases_2160h",
    "log_customer_prior_unique_stocks_720h",
    "log_stock_prior_purchases_168h",
    "log_stock_prior_purchases_720h",
    "log_stock_prior_unique_customers_720h",
    "log_customer_stock_prior_purchases_720h",
    "log_customer_stock_prior_purchases_2160h",
]
NUMERIC_NAMES = [*BLOCK_1, *BLOCK_2]
CATEGORICAL_NAMES = ["country", "stock_code", "customer_id_text"]
CATEGORICAL_BUCKETS = [256, 65536, 16384]
GROUPS = {
    "block_1": BLOCK_1,
    "block_2": BLOCK_2,
    "block_3": ["country"],
    "block_4": ["stock_code"],
    "block_5": ["customer_id_text"],
}
REGIMES = {
    "all_fields": ["block_1", "block_2", "block_3", "block_4", "block_5"],
    "drop_block_5": ["block_1", "block_2", "block_3", "block_4"],
    "drop_blocks_4_5": ["block_1", "block_2", "block_3"],
    "core_block": ["block_1"],
}


def hash_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def record(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": hash_file(path)}


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def table_exists(connection: duckdb.DuckDBPyConnection, name: str) -> bool:
    return bool(
        connection.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name=?", [name]
        ).fetchone()[0]
    )


def validate_receipts(args: argparse.Namespace) -> dict[str, Any]:
    source_audit = json.loads(args.source_audit.read_text(encoding="utf-8"))
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    if source_audit.get("status") != "PASS":
        raise ValueError("Online Retail II amended source audit did not pass")
    if amendment.get("status") != "REGISTERED_AFTER_SOURCE_AUDIT_AND_BEFORE_ANY_MODEL_RUN":
        raise ValueError("Online Retail II amendment status mismatch")
    if registration.get("status") != "REGISTERED_BEFORE_SOURCE_AUDIT_OR_MODELING":
        raise ValueError("Online Retail II registration status mismatch")
    expected = source_audit["clean_triggers"]
    if (
        args.clean_triggers.stat().st_size != expected["bytes"]
        or hash_file(args.clean_triggers) != expected["sha256"]
    ):
        raise ValueError("Clean-trigger receipt mismatch")
    return {
        "official_source": registration["official_source"],
        "registration": record(args.registration),
        "active_day_amendment": record(args.amendment),
        "amended_source_audit": record(args.source_audit),
        "clean_triggers": record(args.clean_triggers),
        "timezone": "source-local civil time as supplied by UCI; no timezone conversion",
    }


def create_histories(connection: duckdb.DuckDBPyConnection, parquet: Path) -> None:
    source = parquet.as_posix().replace("'", "''")
    if not table_exists(connection, "trigger_base"):
        connection.execute(f"""
            CREATE TABLE trigger_base AS
            SELECT row_number() OVER(ORDER BY timestamp,customer_id,stock_code,invoice)::BIGINT rid,
                   *,hour::INTEGER event_hour
            FROM read_parquet('{source}')
        """)
    if not table_exists(connection, "customer_history"):
        connection.execute("""
            CREATE TABLE customer_hourly AS
            SELECT customer_id,event_hour,count(*)::INTEGER purchases,
                   count(DISTINCT stock_code)::INTEGER unique_stocks
            FROM trigger_base GROUP BY customer_id,event_hour
        """)
        connection.execute("""
            CREATE TABLE customer_history AS
            SELECT customer_id,event_hour,
              coalesce(sum(purchases) OVER w24,0)::INTEGER customer_prior_purchases_24h,
              coalesce(sum(purchases) OVER w168,0)::INTEGER customer_prior_purchases_168h,
              coalesce(sum(purchases) OVER w720,0)::INTEGER customer_prior_purchases_720h,
              coalesce(sum(purchases) OVER w2160,0)::INTEGER customer_prior_purchases_2160h,
              coalesce(sum(unique_stocks) OVER w720,0)::INTEGER customer_prior_unique_stocks_720h
            FROM customer_hourly
            WINDOW
              w24 AS(PARTITION BY customer_id ORDER BY event_hour RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING),
              w168 AS(PARTITION BY customer_id ORDER BY event_hour RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING),
              w720 AS(PARTITION BY customer_id ORDER BY event_hour RANGE BETWEEN 720 PRECEDING AND 1 PRECEDING),
              w2160 AS(PARTITION BY customer_id ORDER BY event_hour RANGE BETWEEN 2160 PRECEDING AND 1 PRECEDING)
        """)
    if not table_exists(connection, "stock_history"):
        connection.execute("""
            CREATE TABLE stock_hourly AS
            SELECT stock_code,event_hour,count(*)::INTEGER purchases,
                   count(DISTINCT customer_id)::INTEGER unique_customers
            FROM trigger_base GROUP BY stock_code,event_hour
        """)
        connection.execute("""
            CREATE TABLE stock_history AS
            SELECT stock_code,event_hour,
              coalesce(sum(purchases) OVER w168,0)::INTEGER stock_prior_purchases_168h,
              coalesce(sum(purchases) OVER w720,0)::INTEGER stock_prior_purchases_720h,
              coalesce(sum(unique_customers) OVER w720,0)::INTEGER stock_prior_unique_customers_720h
            FROM stock_hourly
            WINDOW
              w168 AS(PARTITION BY stock_code ORDER BY event_hour RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING),
              w720 AS(PARTITION BY stock_code ORDER BY event_hour RANGE BETWEEN 720 PRECEDING AND 1 PRECEDING)
        """)
    if not table_exists(connection, "customer_stock_history"):
        connection.execute("""
            CREATE TABLE customer_stock_hourly AS
            SELECT customer_id,stock_code,event_hour,count(*)::INTEGER purchases
            FROM trigger_base GROUP BY customer_id,stock_code,event_hour
        """)
        connection.execute("""
            CREATE TABLE customer_stock_history AS
            SELECT customer_id,stock_code,event_hour,
              coalesce(sum(purchases) OVER w720,0)::INTEGER customer_stock_prior_purchases_720h,
              coalesce(sum(purchases) OVER w2160,0)::INTEGER customer_stock_prior_purchases_2160h
            FROM customer_stock_hourly
            WINDOW
              w720 AS(PARTITION BY customer_id,stock_code ORDER BY event_hour RANGE BETWEEN 720 PRECEDING AND 1 PRECEDING),
              w2160 AS(PARTITION BY customer_id,stock_code ORDER BY event_hour RANGE BETWEEN 2160 PRECEDING AND 1 PRECEDING)
        """)


def create_model_rows(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    if not table_exists(connection, "model_rows"):
        connection.execute(f"""
            CREATE TABLE model_rows AS
            SELECT b.rid,b.event_hour rel_hour,
              date_diff('second',TIMESTAMP '{ORIGIN}',b.timestamp)::INTEGER click_ts,
              CASE WHEN b.label=1 THEN date_diff('second',TIMESTAMP '{ORIGIN}',b.next_strict_timestamp)::INTEGER ELSE -1 END pay_ts,
              b.label::UTINYINT y_final,
              (b.label=1 AND b.next_strict_timestamp<=b.timestamp+INTERVAL 1 HOUR)::UTINYINT y_observed,
              sin(2*pi()*(date_part('hour',b.timestamp)+date_part('minute',b.timestamp)/60.0)/24.0) event_hour_sin,
              cos(2*pi()*(date_part('hour',b.timestamp)+date_part('minute',b.timestamp)/60.0)/24.0) event_hour_cos,
              sin(2*pi()*date_part('dow',b.timestamp)/7.0) event_week_sin,
              cos(2*pi()*date_part('dow',b.timestamp)/7.0) event_week_cos,
              ln(1+b.quantity) log_quantity,ln(1+b.unit_price) log_unit_price,
              ln(1+b.line_value) log_line_value,
              ln(1+b.basket_distinct_stocks) log_basket_distinct_stocks,
              ln(1+b.basket_total_quantity) log_basket_total_quantity,
              ln(1+b.basket_total_value) log_basket_total_value,
              ln(1+ch.customer_prior_purchases_24h) log_customer_prior_purchases_24h,
              ln(1+ch.customer_prior_purchases_168h) log_customer_prior_purchases_168h,
              ln(1+ch.customer_prior_purchases_720h) log_customer_prior_purchases_720h,
              ln(1+ch.customer_prior_purchases_2160h) log_customer_prior_purchases_2160h,
              ln(1+ch.customer_prior_unique_stocks_720h) log_customer_prior_unique_stocks_720h,
              ln(1+sh.stock_prior_purchases_168h) log_stock_prior_purchases_168h,
              ln(1+sh.stock_prior_purchases_720h) log_stock_prior_purchases_720h,
              ln(1+sh.stock_prior_unique_customers_720h) log_stock_prior_unique_customers_720h,
              ln(1+csh.customer_stock_prior_purchases_720h) log_customer_stock_prior_purchases_720h,
              ln(1+csh.customer_stock_prior_purchases_2160h) log_customer_stock_prior_purchases_2160h,
              b.country,b.stock_code,b.customer_id::VARCHAR customer_id_text,
              least(floor(b.event_hour*{COMPACT_BINS}.0/{STREAM_END_HOUR})::INTEGER,{COMPACT_BINS - 1}) bin_index
            FROM trigger_base b
            JOIN customer_history ch USING(customer_id,event_hour)
            JOIN stock_history sh USING(stock_code,event_hour)
            JOIN customer_stock_history csh USING(customer_id,stock_code,event_hour)
            WHERE (b.event_hour>={MODEL_START_HOUR} AND b.event_hour<{ANCHOR_END_HOUR})
               OR (b.event_hour>={STREAM_START_HOUR} AND b.event_hour<{STREAM_END_HOUR})
            ORDER BY b.timestamp,b.customer_id,b.stock_code,b.invoice,b.rid
        """)
    invalid = connection.execute(
        """
        SELECT count(*) FILTER(WHERE y_final=0 AND pay_ts<>-1),
               count(*) FILTER(WHERE y_final=1 AND(pay_ts-click_ts<=0 OR pay_ts-click_ts>?)),
               count(*) FILTER(WHERE rel_hour>=? AND rel_hour<?)
        FROM model_rows
    """,
        [FINAL_HORIZON_HOURS * 3600, ANCHOR_END_HOUR, STREAM_START_HOUR],
    ).fetchone()
    if any(int(value) for value in invalid):
        raise ValueError(f"Online Retail II causal gate failed: {invalid}")
    support: dict[str, Any] = {}
    for split, rows, positives, rate in connection.execute(f"""
        SELECT CASE WHEN rel_hour<{PRETRAIN_END_HOUR} THEN 'pretrain'
                    WHEN rel_hour<{ANCHOR_END_HOUR} THEN 'anchor'
                    WHEN rel_hour<{VALIDATION_END_HOUR} THEN 'development'
                    ELSE 'later_assessment' END,
               count(*),sum(y_final),avg(y_final)
        FROM model_rows GROUP BY 1 ORDER BY 1
    """).fetchall():
        support[str(split)] = {
            "rows": int(rows),
            "positives": int(positives),
            "positive_rate": float(rate),
        }
    daily = connection.execute(f"""
        SELECT floor((rel_hour-{STREAM_START_HOUR})/24.0)::INTEGER day_index,
               count(*),sum(y_final)
        FROM model_rows WHERE rel_hour>={STREAM_START_HOUR}
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    active_days = [row for row in daily if int(row[1]) > 0]
    if any(int(row[2]) <= 0 or int(row[2]) >= int(row[1]) for row in active_days):
        raise ValueError("An active Online Retail II stream day lacks both classes")
    support["stream_calendar"] = {
        "calendar_days": (STREAM_END_HOUR - STREAM_START_HOUR) // 24,
        "active_days": len(active_days),
        "minimum_active_daily_rows": min(int(row[1]) for row in active_days),
        "minimum_active_daily_positives": min(int(row[2]) for row in active_days),
    }
    return support


def normalization(connection: duckdb.DuckDBPyConnection) -> tuple[list[float], list[float]]:
    expressions = []
    for name in NUMERIC_NAMES:
        expressions.extend([f"avg({name})", f"stddev_pop({name})"])
    row = connection.execute(
        f"SELECT {','.join(expressions)} FROM model_rows WHERE rel_hour>=? AND rel_hour<?",
        [MODEL_START_HOUR, PRETRAIN_END_HOUR],
    ).fetchone()
    means, deviations = [], []
    for index in range(0, len(row), 2):
        means.append(float(row[index] or 0.0))
        deviations.append(max(float(row[index + 1] or 1.0), 1e-3))
    return means, deviations


def encode(series: pd.Series, buckets: int) -> np.ndarray:
    normalized = series.astype("string").str.strip().fillna("")
    hashed = pd.util.hash_pandas_object(normalized, index=False, hash_key=HASH_KEY, categorize=True)
    return (hashed.to_numpy(np.uint64) % np.uint64(buckets) + 1).astype(np.int32)


def write_compact(connection: duckdb.DuckDBPyConnection, output: Path) -> tuple[list, list]:
    output.mkdir(parents=True, exist_ok=False)
    days, timing, previous = [], [], None
    columns = [
        "rid",
        "click_ts",
        "pay_ts",
        "y_final",
        "y_observed",
        *NUMERIC_NAMES,
        *CATEGORICAL_NAMES,
    ]
    for index in range(COMPACT_BINS):
        frame = connection.execute(
            f"SELECT {','.join(columns)} FROM model_rows WHERE bin_index=? ORDER BY click_ts,rid",
            [index],
        ).fetch_df()
        numeric = frame[NUMERIC_NAMES].to_numpy(np.float32, copy=True)
        categorical = np.column_stack(
            [
                encode(frame[name], buckets)
                for name, buckets in zip(CATEGORICAL_NAMES, CATEGORICAL_BUCKETS, strict=True)
            ]
        ).astype(np.int32, copy=False)
        group_missing = np.zeros((len(frame), len(GROUPS)), np.float32)
        y = frame.y_final.to_numpy(np.uint8, copy=True)
        observed = frame.y_observed.to_numpy(np.uint8, copy=True)
        click = frame.click_ts.to_numpy(np.int32, copy=True)
        pay = frame.pay_ts.to_numpy(np.int32, copy=True)
        if len(frame) and previous is not None and int(click[0]) < previous:
            raise ValueError("Global time order failure")
        if len(frame):
            previous = int(click[-1])
        feature = output / f"day_{index + 1:02d}.npz"
        clock = output / f"day_{index + 1:02d}_timing.npz"
        np.savez(
            feature,
            numeric=numeric,
            categorical=categorical,
            group_missing=group_missing,
            y_final=y,
            y_observed=observed,
        )
        np.savez(clock, click_ts=click, pay_ts=pay)
        days.append(
            {
                "day": index + 1,
                "rows": len(frame),
                "final_positives": int(y.sum()),
                "observed_positives": int(observed.sum()),
                "file": feature.name,
            }
        )
        timing.append(
            {
                "day": index + 1,
                "rows": len(frame),
                "first_click_ts": int(click[0]) if len(frame) else None,
                "last_click_ts": int(click[-1]) if len(frame) else None,
                "file": clock.name,
            }
        )
    return days, timing


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in (
        "clean-triggers",
        "registration",
        "amendment",
        "source-audit",
        "output",
        "work-db",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_name(args.output.name + ".partial").exists():
        raise FileExistsError(args.output)
    receipt = validate_receipts(args)
    connection = duckdb.connect(str(args.work_db))
    connection.execute("SET threads=6")
    connection.execute("SET memory_limit='16GB'")
    connection.execute(
        f"SET temp_directory='{args.work_db.parent.as_posix()}/online_retail_ii_temp'"
    )
    try:
        create_histories(connection, args.clean_triggers)
        support = create_model_rows(connection)
        means, deviations = normalization(connection)
        partial = args.output.with_name(args.output.name + ".partial")
        days, timing_rows = write_compact(connection, partial)
    finally:
        connection.close()
    order = list(GROUPS)
    feature_group = {name: order.index(group) for group, names in GROUPS.items() for name in names}
    metadata = {
        "source": receipt,
        "age_minutes": 60,
        "group_order": order,
        "privacy_regimes": REGIMES,
        "primary_regime": "drop_block_5",
        "numeric_names": NUMERIC_NAMES,
        "numeric_group_ids": [feature_group[name] for name in NUMERIC_NAMES],
        "numeric_means": means,
        "numeric_standard_deviations": deviations,
        "categorical_names": CATEGORICAL_NAMES,
        "categorical_group_ids": [feature_group[name] for name in CATEGORICAL_NAMES],
        "categorical_buckets": CATEGORICAL_BUCKETS,
        "categorical_encoding": {"hash_key": HASH_KEY, "zero_reserved_for_missing_or_masked": True},
        "temporal_protocol": {
            "origin_source_local": ORIGIN,
            "history_warmup_hours_excluded": [0, MODEL_START_HOUR],
            "pretrain_hours": [MODEL_START_HOUR, PRETRAIN_END_HOUR],
            "mature_anchor_hours": [PRETRAIN_END_HOUR, ANCHOR_END_HOUR],
            "embargo_hours_excluded": [ANCHOR_END_HOUR, STREAM_START_HOUR],
            "development_hours": [STREAM_START_HOUR, VALIDATION_END_HOUR],
            "later_assessment_hours": [VALIDATION_END_HOUR, STREAM_END_HOUR],
            "maturation_tail_hours": [STREAM_END_HOUR, MATURATION_END_HOUR],
            "final_label_horizon_hours": FINAL_HORIZON_HOURS,
            "stream_calendar_days": 200,
            "compact_bins": COMPACT_BINS,
        },
        "days": days,
    }
    timing = {
        "clock_unit": f"integer seconds from {ORIGIN} source-local civil time",
        "event_order": "invoice time, customer, stock, invoice, source trigger id",
        "alignment": "row-aligned",
        "rows": timing_rows,
    }
    quality = {
        "status": "PASS",
        "grain": "exact-deduplicated and invoice-aggregated customer-stock purchase trigger",
        "source_quality": json.loads(args.source_audit.read_text(encoding="utf-8")),
        "label_support": support,
        "checks": {
            "clean_trigger_receipt_matches": True,
            "v1_calendar_day_failure_preserved": True,
            "active_day_amendment_registered_before_modeling": True,
            "same_timestamp_ties_never_label_each_other": True,
            "strictly_prior_hour_histories": True,
            "warmup_and_embargo_excluded": True,
            "complete_720_hour_maturation_tail": True,
            "every_active_stream_day_has_both_classes": True,
            "four_nested_feature_access_views": True,
        },
    }
    for name, payload in (
        ("source_receipt.json", receipt),
        ("metadata.json", metadata),
        ("timing_metadata.json", timing),
        ("data_quality.json", quality),
    ):
        write_json(partial / name, payload)
    paths = [
        partial / "source_receipt.json",
        partial / "metadata.json",
        partial / "timing_metadata.json",
        partial / "data_quality.json",
        *[partial / f"day_{index:02d}.npz" for index in range(1, COMPACT_BINS + 1)],
        *[partial / f"day_{index:02d}_timing.npz" for index in range(1, COMPACT_BINS + 1)],
    ]
    write_json(
        partial / "processed_manifest.json",
        {
            "files": {
                path.name: {"bytes": path.stat().st_size, "sha256": hash_file(path)}
                for path in paths
            }
        },
    )
    partial.replace(args.output)
    print(
        json.dumps(
            {"status": "PASS", "label_support": support, "output": str(args.output.resolve())},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
