from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


ORIGIN = ""
MODEL_START_HOUR = 168
PRETRAIN_END_HOUR = 11664
ANCHOR_END_HOUR = 12384
STREAM_START_HOUR = 12552
VALIDATION_END_HOUR = 14952
STREAM_END_HOUR = 17352
MATURATION_END_HOUR = 17520
FINAL_HORIZON_HOURS = 168
COMPACT_BINS = 30
HASH_KEY = "MVRLSteamV2Data!"

BLOCK_1 = ["event_hour_sin", "event_hour_cos", "event_week_sin", "event_week_cos"]
BLOCK_2 = [
    "log_hours",
    "log_user_prior_reviews_24h",
    "log_user_prior_reviews_168h",
    "log_user_prior_reviews_720h",
    "log_user_prior_reviews_2160h",
    "log_user_prior_unique_items_720h",
    "log_item_prior_reviews_168h",
    "log_item_prior_reviews_720h",
    "log_item_prior_unique_users_720h",
    "log_user_item_prior_reviews_720h",
    "log_user_item_prior_reviews_2160h",
]
NUMERIC_NAMES = [*BLOCK_1, *BLOCK_2]
CATEGORICAL_NAMES = ["early_access_bucket", "product_id", "user_id"]
CATEGORICAL_BUCKETS = [4, 262144, 1048576]
GROUPS = {
    "block_1": BLOCK_1,
    "block_2": BLOCK_2,
    "block_3": ["early_access_bucket"],
    "block_4": ["product_id"],
    "block_5": ["user_id"],
}
REGIMES = {
    "all_fields": ["block_1", "block_2", "block_3", "block_4", "block_5"],
    "drop_block_5": ["block_1", "block_2", "block_3", "block_4"],
    "drop_blocks_4_5": ["block_1", "block_2", "block_3"],
    "core_block": ["block_1"],
}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def record(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256(path)}


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def table_exists(connection: duckdb.DuckDBPyConnection, name: str) -> bool:
    return bool(
        connection.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name=?", [name]
        ).fetchone()[0]
    )


def receipt(args: argparse.Namespace) -> dict[str, Any]:
    audit = json.loads(args.source_audit.read_text(encoding="utf-8"))
    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or not audit["gates"].get("no_null_labels"):
        raise ValueError("Steam V2 source audit did not pass")
    if registration.get("status") != "LOCKED_BEFORE_SOURCE_TRANSFER_INSPECTION_OR_MODELING":
        raise ValueError("Steam V2 registration mismatch")
    expected = audit["clean_triggers"]
    if (
        args.clean_triggers.stat().st_size != expected["bytes"]
        or sha256(args.clean_triggers) != expected["sha256"]
    ):
        raise ValueError("Steam V2 clean-trigger receipt mismatch")
    return {
        "official_source": registration["official_source"],
        "registration": record(args.registration),
        "source_audit": record(args.source_audit),
        "clean_triggers": record(args.clean_triggers),
    }


def histories(connection: duckdb.DuckDBPyConnection, clean_triggers: Path) -> None:
    source = clean_triggers.as_posix().replace("'", "''")
    if not table_exists(connection, "trigger_base"):
        connection.execute(f"""
            CREATE TABLE trigger_base AS
            SELECT *,event_hour::INTEGER rel_hour FROM read_parquet('{source}')
        """)
    if not table_exists(connection, "user_history"):
        connection.execute("""
            CREATE TABLE user_hourly AS
            SELECT user_id,rel_hour,count(*)::INTEGER reviews,
                   count(DISTINCT product_id)::INTEGER unique_items
            FROM trigger_base GROUP BY user_id,rel_hour
        """)
        connection.execute("""
            CREATE TABLE user_history AS
            SELECT user_id,rel_hour,
              coalesce(sum(reviews) OVER w24,0)::INTEGER user_prior_reviews_24h,
              coalesce(sum(reviews) OVER w168,0)::INTEGER user_prior_reviews_168h,
              coalesce(sum(reviews) OVER w720,0)::INTEGER user_prior_reviews_720h,
              coalesce(sum(reviews) OVER w2160,0)::INTEGER user_prior_reviews_2160h,
              coalesce(sum(unique_items) OVER w720,0)::INTEGER user_prior_unique_items_720h
            FROM user_hourly
            WINDOW
              w24 AS(PARTITION BY user_id ORDER BY rel_hour RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING),
              w168 AS(PARTITION BY user_id ORDER BY rel_hour RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING),
              w720 AS(PARTITION BY user_id ORDER BY rel_hour RANGE BETWEEN 720 PRECEDING AND 1 PRECEDING),
              w2160 AS(PARTITION BY user_id ORDER BY rel_hour RANGE BETWEEN 2160 PRECEDING AND 1 PRECEDING)
        """)
    if not table_exists(connection, "item_history"):
        connection.execute("""
            CREATE TABLE item_hourly AS
            SELECT product_id,rel_hour,count(*)::INTEGER reviews,
                   count(DISTINCT user_id)::INTEGER unique_users
            FROM trigger_base GROUP BY product_id,rel_hour
        """)
        connection.execute("""
            CREATE TABLE item_history AS
            SELECT product_id,rel_hour,
              coalesce(sum(reviews) OVER w168,0)::INTEGER item_prior_reviews_168h,
              coalesce(sum(reviews) OVER w720,0)::INTEGER item_prior_reviews_720h,
              coalesce(sum(unique_users) OVER w720,0)::INTEGER item_prior_unique_users_720h
            FROM item_hourly
            WINDOW
              w168 AS(PARTITION BY product_id ORDER BY rel_hour RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING),
              w720 AS(PARTITION BY product_id ORDER BY rel_hour RANGE BETWEEN 720 PRECEDING AND 1 PRECEDING)
        """)
    if not table_exists(connection, "user_item_history"):
        connection.execute("""
            CREATE TABLE user_item_hourly AS
            SELECT user_id,product_id,rel_hour,count(*)::INTEGER reviews
            FROM trigger_base GROUP BY user_id,product_id,rel_hour
        """)
        connection.execute("""
            CREATE TABLE user_item_history AS
            SELECT user_id,product_id,rel_hour,
              coalesce(sum(reviews) OVER w720,0)::INTEGER user_item_prior_reviews_720h,
              coalesce(sum(reviews) OVER w2160,0)::INTEGER user_item_prior_reviews_2160h
            FROM user_item_hourly
            WINDOW
              w720 AS(PARTITION BY user_id,product_id ORDER BY rel_hour RANGE BETWEEN 720 PRECEDING AND 1 PRECEDING),
              w2160 AS(PARTITION BY user_id,product_id ORDER BY rel_hour RANGE BETWEEN 2160 PRECEDING AND 1 PRECEDING)
        """)


def model_rows(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    if not table_exists(connection, "model_rows"):
        connection.execute(f"""
            CREATE TABLE model_rows AS
            SELECT b.source_row::BIGINT rid,b.rel_hour,
              date_diff('second',TIMESTAMPTZ '{ORIGIN}',b.event_time)::INTEGER click_ts,
              CASE WHEN b.final_label=1 THEN date_diff('second',TIMESTAMPTZ '{ORIGIN}',b.next_strict_time)::INTEGER ELSE -1 END pay_ts,
              b.final_label::UTINYINT y_final,
              (b.final_label=1 AND b.next_strict_time<=b.event_time+INTERVAL 1 HOUR)::UTINYINT y_observed,
              sin(2*pi()*(date_part('hour',b.event_time)+date_part('minute',b.event_time)/60.0)/24.0) event_hour_sin,
              cos(2*pi()*(date_part('hour',b.event_time)+date_part('minute',b.event_time)/60.0)/24.0) event_hour_cos,
              sin(2*pi()*date_part('dow',b.event_time)/7.0) event_week_sin,
              cos(2*pi()*date_part('dow',b.event_time)/7.0) event_week_cos,
              ln(1+b.play_hours) log_hours,
              ln(1+uh.user_prior_reviews_24h) log_user_prior_reviews_24h,
              ln(1+uh.user_prior_reviews_168h) log_user_prior_reviews_168h,
              ln(1+uh.user_prior_reviews_720h) log_user_prior_reviews_720h,
              ln(1+uh.user_prior_reviews_2160h) log_user_prior_reviews_2160h,
              ln(1+uh.user_prior_unique_items_720h) log_user_prior_unique_items_720h,
              ln(1+ih.item_prior_reviews_168h) log_item_prior_reviews_168h,
              ln(1+ih.item_prior_reviews_720h) log_item_prior_reviews_720h,
              ln(1+ih.item_prior_unique_users_720h) log_item_prior_unique_users_720h,
              ln(1+uih.user_item_prior_reviews_720h) log_user_item_prior_reviews_720h,
              ln(1+uih.user_item_prior_reviews_2160h) log_user_item_prior_reviews_2160h,
              CASE WHEN b.early_access THEN 'early_access' ELSE 'standard' END early_access_bucket,b.product_id,b.user_id,
              least(floor(b.rel_hour*{COMPACT_BINS}.0/{STREAM_END_HOUR})::INTEGER,{COMPACT_BINS - 1}) bin_index
            FROM trigger_base b
            JOIN user_history uh USING(user_id,rel_hour)
            JOIN item_history ih USING(product_id,rel_hour)
            JOIN user_item_history uih USING(user_id,product_id,rel_hour)
            WHERE (b.rel_hour>={MODEL_START_HOUR} AND b.rel_hour<{ANCHOR_END_HOUR})
               OR (b.rel_hour>={STREAM_START_HOUR} AND b.rel_hour<{STREAM_END_HOUR})
            ORDER BY b.event_time,b.user_id,b.product_id,b.source_row
        """)
    invalid = connection.execute(
        """
        SELECT count(*) FILTER(WHERE y_final IS NULL),
               count(*) FILTER(WHERE y_final=0 AND pay_ts<>-1),
               count(*) FILTER(WHERE y_final=1 AND(pay_ts-click_ts<=0 OR pay_ts-click_ts>?)),
               count(*) FILTER(WHERE rel_hour>=? AND rel_hour<?)
        FROM model_rows
    """,
        [FINAL_HORIZON_HOURS * 3600, ANCHOR_END_HOUR, STREAM_START_HOUR],
    ).fetchone()
    if any(int(value) for value in invalid):
        raise ValueError(f"Steam V2 causal gate failed: {invalid}")
    support = {}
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
        SELECT floor((rel_hour-{STREAM_START_HOUR})/24.0)::INTEGER,count(*),sum(y_final)
        FROM model_rows WHERE rel_hour>={STREAM_START_HOUR} GROUP BY 1 ORDER BY 1
    """).fetchall()
    if [int(row[0]) for row in daily] != list(range(200)):
        raise ValueError("Steam V2 stream calendar day missing")
    if any(int(row[2]) <= 0 or int(row[2]) >= int(row[1]) for row in daily):
        raise ValueError("Steam V2 stream day lacks both classes")
    support["stream_days"] = {
        "count": len(daily),
        "minimum_rows": min(int(row[1]) for row in daily),
        "maximum_rows": max(int(row[1]) for row in daily),
        "minimum_positives": min(int(row[2]) for row in daily),
        "maximum_positives": max(int(row[2]) for row in daily),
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
    global ORIGIN
    parser = argparse.ArgumentParser()
    for name in ("clean-triggers", "registration", "source-audit", "output", "work-db"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_name(args.output.name + ".partial").exists():
        raise FileExistsError(args.output)
    source_receipt = receipt(args)
    ORIGIN = json.loads(args.source_audit.read_text(encoding="utf-8"))["origin_utc"]
    connection = duckdb.connect(str(args.work_db))
    connection.execute("SET threads=6")
    connection.execute("SET memory_limit='16GB'")
    connection.execute("SET TimeZone='UTC'")
    connection.execute(
        f"SET temp_directory='{args.work_db.parent.as_posix()}/steam_v2_compact_temp'"
    )
    try:
        histories(connection, args.clean_triggers)
        support = model_rows(connection)
        means, deviations = normalization(connection)
        partial = args.output.with_name(args.output.name + ".partial")
        days, timing_rows = write_compact(connection, partial)
    finally:
        connection.close()
    order = list(GROUPS)
    feature_group = {name: order.index(group) for group, names in GROUPS.items() for name in names}
    metadata = {
        "source": source_receipt,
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
            "origin_utc": ORIGIN,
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
        "clock_unit": f"integer seconds from {ORIGIN}",
        "event_order": "UTC event time, user, product, source row",
        "alignment": "row-aligned",
        "rows": timing_rows,
    }
    quality = {
        "status": "PASS",
        "grain": "exact-deduplicated Steam V2 review event",
        "source_quality": json.loads(args.source_audit.read_text(encoding="utf-8")),
        "label_support": support,
        "checks": {
            "official_source_and_transport_identity_match": True,
            "official_reported_row_count_matches": True,
            "no_null_labels": True,
            "same_day_ties_are_not_future_events": True,
            "strictly_prior_hour_histories": True,
            "warmup_and_embargo_excluded": True,
            "complete_168_hour_maturation_tail": True,
            "all_200_stream_days_have_both_classes": True,
            "four_nested_feature_access_views": True,
        },
    }
    for name, payload in (
        ("source_receipt.json", source_receipt),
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
                path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in paths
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
