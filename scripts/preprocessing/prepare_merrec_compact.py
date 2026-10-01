from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


MONTHS = ("20230501", "20230601", "20230701", "20230801", "20230901", "20231001")
EXPECTED_SHARDS = tuple(range(20))
ORIGIN_EPOCH_SECONDS = 1682899200  # 2023-05-01 00:00:00 UTC
HORIZON_HOURS = 168
COMPACT_INTERVALS = ((168, 1296), (1464, 4224))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def encode_integer(values: pd.Series, buckets: int) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce")
    missing = numeric.isna() | numeric.lt(0)
    encoded = np.zeros(len(values), dtype=np.int32)
    valid = ~missing
    encoded[valid.to_numpy()] = (numeric[valid].astype("int64").to_numpy() % buckets + 1).astype(
        np.int32
    )
    return encoded


def encode_string(values: pd.Series, buckets: int) -> np.ndarray:
    missing = values.isna() | values.astype("string").str.len().fillna(0).eq(0)
    encoded = np.zeros(len(values), dtype=np.int32)
    valid = ~missing
    hashed = pd.util.hash_pandas_object(values[valid].astype("string"), index=False).to_numpy(
        dtype=np.uint64
    )
    encoded[valid.to_numpy()] = (hashed % np.uint64(buckets) + 1).astype(np.int32)
    return encoded


def validate_files(raw_dir: Path) -> list[Path]:
    expected = [
        raw_dir / f"{month}_{index:012d}.parquet" for month in MONTHS for index in EXPECTED_SHARDS
    ]
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} registered shards; first={missing[0]}")
    extra = [
        path
        for path in raw_dir.glob("*.parquet")
        if re.fullmatch(r"\d{8}_\d{12}\.parquet", path.name) and path not in expected
    ]
    if extra:
        raise ValueError(f"Unregistered MerRec parquet shards present: {extra[:3]}")
    return expected


def sql_list(paths: list[Path]) -> str:
    return "[" + ",".join("'" + str(p).replace("'", "''") + "'" for p in paths) + "]"


def build_feature_table(
    connection: duckdb.DuckDBPyConnection, paths: list[Path], feature_path: Path
) -> None:
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE events AS
        SELECT
          user_id::BIGINT AS user_id,
          item_id::BIGINT AS item_id,
          epoch(stime)::BIGINT - {ORIGIN_EPOCH_SECONDS} AS event_ts,
          floor((epoch(stime) - {ORIGIN_EPOCH_SECONDS}) / 3600)::INTEGER AS event_hour,
          event_id::VARCHAR AS event_id,
          price::DOUBLE AS price,
          c0_id::BIGINT AS c0_id,
          c1_id::BIGINT AS c1_id,
          c2_id::BIGINT AS c2_id,
          brand_id::BIGINT AS brand_id,
          item_condition_id::BIGINT AS item_condition_id,
          size_id::BIGINT AS size_id,
          color::VARCHAR AS color,
          shipper_id::BIGINT AS shipper_id
        FROM read_parquet({sql_list(paths)}, union_by_name=true)
        WHERE stime >= TIMESTAMP '2023-05-01 00:00:00'
          AND stime < TIMESTAMP '2023-10-31 00:00:00'
          AND event_id IN (
            'item_view', 'item_like', 'item_add_to_cart_tap',
            'offer_make', 'buy_start', 'buy_comp'
          )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS events_user_item_time ON events(user_id, item_id, event_ts)"
    )

    connection.execute(
        """
        CREATE OR REPLACE TABLE user_hour AS
        WITH hourly AS (
          SELECT user_id, event_hour,
            count(*) FILTER (WHERE event_id='item_view')::INTEGER AS views,
            count(*) FILTER (WHERE event_id='item_like')::INTEGER AS likes,
            count(*) FILTER (WHERE event_id='item_add_to_cart_tap')::INTEGER AS carts,
            count(*) FILTER (WHERE event_id='buy_comp')::INTEGER AS buys
          FROM events GROUP BY user_id, event_hour
        )
        SELECT user_id, event_hour,
          coalesce(sum(views) OVER u24, 0)::INTEGER AS user_views_24h,
          coalesce(sum(views) OVER u168, 0)::INTEGER AS user_views_168h,
          coalesce(sum(likes) OVER u24, 0)::INTEGER AS user_likes_24h,
          coalesce(sum(likes) OVER u168, 0)::INTEGER AS user_likes_168h,
          coalesce(sum(carts) OVER u168, 0)::INTEGER AS user_carts_168h,
          coalesce(sum(buys) OVER u168, 0)::INTEGER AS user_buys_168h
        FROM hourly
        WINDOW
          u24 AS (PARTITION BY user_id ORDER BY event_hour RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING),
          u168 AS (PARTITION BY user_id ORDER BY event_hour RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING)
        """
    )

    connection.execute(
        """
        CREATE OR REPLACE TABLE item_hour AS
        WITH hourly AS (
          SELECT item_id, event_hour,
            count(*) FILTER (WHERE event_id='item_view')::INTEGER AS views,
            count(*) FILTER (WHERE event_id='item_like')::INTEGER AS likes,
            count(*) FILTER (WHERE event_id='item_add_to_cart_tap')::INTEGER AS carts,
            count(*) FILTER (WHERE event_id='buy_comp')::INTEGER AS buys
          FROM events GROUP BY item_id, event_hour
        )
        SELECT item_id, event_hour,
          coalesce(sum(views) OVER i24, 0)::INTEGER AS item_views_24h,
          coalesce(sum(views) OVER i168, 0)::INTEGER AS item_views_168h,
          coalesce(sum(likes) OVER i168, 0)::INTEGER AS item_likes_168h,
          coalesce(sum(carts) OVER i168, 0)::INTEGER AS item_carts_168h,
          coalesce(sum(buys) OVER i168, 0)::INTEGER AS item_buys_168h
        FROM hourly
        WINDOW
          i24 AS (PARTITION BY item_id ORDER BY event_hour RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING),
          i168 AS (PARTITION BY item_id ORDER BY event_hour RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING)
        """
    )

    connection.execute(
        """
        CREATE OR REPLACE TABLE category_hour AS
        WITH base AS (
          SELECT coalesce(c2_id, c1_id, c0_id, -1)::BIGINT AS category_id,
                 event_hour,
                 count(*) FILTER (WHERE event_id='item_like')::INTEGER AS likes,
                 count(*) FILTER (WHERE event_id='buy_comp')::INTEGER AS buys
          FROM events
          GROUP BY category_id, event_hour
        )
        SELECT category_id, event_hour,
          coalesce(sum(likes) OVER c168, 0)::INTEGER AS category_likes_168h,
          coalesce(sum(buys) OVER c168, 0)::INTEGER AS category_buys_168h
        FROM base
        WINDOW c168 AS (
          PARTITION BY category_id ORDER BY event_hour
          RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING
        )
        """
    )

    connection.execute(
        """
        CREATE OR REPLACE TABLE scoring AS
        SELECT user_id, item_id, event_hour,
          min(event_ts)::BIGINT AS click_ts,
          arg_min(price, event_ts)::DOUBLE AS price,
          arg_min(c0_id, event_ts)::BIGINT AS c0_id,
          arg_min(c1_id, event_ts)::BIGINT AS c1_id,
          arg_min(c2_id, event_ts)::BIGINT AS c2_id,
          arg_min(brand_id, event_ts)::BIGINT AS brand_id,
          arg_min(item_condition_id, event_ts)::BIGINT AS item_condition_id,
          arg_min(size_id, event_ts)::BIGINT AS size_id,
          arg_min(color, event_ts)::VARCHAR AS color,
          arg_min(shipper_id, event_ts)::BIGINT AS shipper_id
        FROM events
        WHERE event_id='item_like'
        GROUP BY user_id, item_id, event_hour
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TABLE buys AS
        SELECT user_id, item_id, event_ts::BIGINT AS pay_ts
        FROM events WHERE event_id='buy_comp'
        ORDER BY user_id, item_id, pay_ts
        """
    )
    connection.execute(
        f"""
        COPY (
          WITH labeled AS (
            SELECT s.*,
              CASE WHEN b.pay_ts <= s.click_ts + {HORIZON_HOURS * 3600}
                   THEN b.pay_ts ELSE -1 END::BIGINT AS pay_ts,
              coalesce(s.c2_id, s.c1_id, s.c0_id, -1)::BIGINT AS category_id
            FROM scoring s
            ASOF LEFT JOIN buys b
              ON s.user_id=b.user_id AND s.item_id=b.item_id AND s.click_ts < b.pay_ts
          )
          SELECT l.* EXCLUDE(category_id),
            uh.user_views_24h, uh.user_views_168h,
            uh.user_likes_24h, uh.user_likes_168h,
            uh.user_carts_168h, uh.user_buys_168h,
            ih.item_views_24h, ih.item_views_168h,
            ih.item_likes_168h, ih.item_carts_168h, ih.item_buys_168h,
            ch.category_likes_168h, ch.category_buys_168h
          FROM labeled l
          LEFT JOIN user_hour uh USING(user_id, event_hour)
          LEFT JOIN item_hour ih USING(item_id, event_hour)
          LEFT JOIN category_hour ch ON l.category_id=ch.category_id AND l.event_hour=ch.event_hour
          WHERE (l.event_hour >= 168 AND l.event_hour < 1296)
             OR (l.event_hour >= 1464 AND l.event_hour < 4224)
          ORDER BY l.click_ts, l.user_id, l.item_id
        ) TO '{str(feature_path).replace("'", "''")}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )


def write_compact(
    feature_path: Path,
    output_dir: Path,
    source_receipts: list[dict[str, Any]],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    frame = pd.read_parquet(feature_path)
    if frame.empty or not frame.click_ts.is_monotonic_increasing:
        raise ValueError("Feature table is empty or not time sorted")
    if frame.duplicated(["user_id", "item_id", "event_hour"]).any():
        raise ValueError("Scoring grain is not unique")
    if ((frame.pay_ts >= 0) & (frame.pay_ts <= frame.click_ts)).any():
        raise ValueError("Noncausal conversion time found")
    if ((frame.pay_ts >= 0) & (frame.pay_ts > frame.click_ts + HORIZON_HOURS * 3600)).any():
        raise ValueError("Conversion exceeds final horizon")
    if frame.event_hour.between(1296, 1463).any():
        raise ValueError("Embargo rows present")

    hour = (frame.event_hour % 24).to_numpy()
    week = (frame.event_hour % 168).to_numpy()
    numeric_names = [
        "event_hour_sin",
        "event_hour_cos",
        "event_week_sin",
        "event_week_cos",
        "log1p_price",
        "user_views_24h",
        "user_views_168h",
        "user_likes_24h",
        "user_likes_168h",
        "user_carts_168h",
        "user_buys_168h",
        "item_views_24h",
        "item_views_168h",
        "item_likes_168h",
        "item_carts_168h",
        "item_buys_168h",
        "category_likes_168h",
        "category_buys_168h",
    ]
    numeric = np.column_stack(
        [
            np.sin(2 * math.pi * hour / 24),
            np.cos(2 * math.pi * hour / 24),
            np.sin(2 * math.pi * week / 168),
            np.cos(2 * math.pi * week / 168),
            np.log1p(frame.price.clip(lower=0).to_numpy(dtype=np.float64)),
        ]
        + [frame[name].fillna(0).to_numpy(dtype=np.float64) for name in numeric_names[5:]]
    ).astype(np.float32)
    price_missing = ~np.isfinite(frame.price.to_numpy(dtype=np.float64))
    numeric[price_missing, 4] = np.nan

    categorical_names = [
        "c0_id",
        "c1_id",
        "c2_id",
        "brand_id",
        "item_condition_id",
        "size_id",
        "color",
        "shipper_id",
        "item_id",
        "user_id",
    ]
    categorical_buckets = [4096, 8192, 8192, 65536, 16, 1024, 256, 8, 262144, 262144]
    categorical = np.column_stack(
        [
            encode_integer(frame.c0_id, 4096),
            encode_integer(frame.c1_id, 8192),
            encode_integer(frame.c2_id, 8192),
            encode_integer(frame.brand_id, 65536),
            encode_integer(frame.item_condition_id, 16),
            encode_integer(frame.size_id, 1024),
            encode_string(frame.color, 256),
            encode_integer(frame.shipper_id, 8),
            encode_integer(frame.item_id, 262144),
            encode_integer(frame.user_id, 262144),
        ]
    ).astype(np.int32)
    group_missing = np.zeros((len(frame), 5), dtype=np.float32)
    group_missing[:, 1] = (categorical[:, :3] == 0).all(axis=1)
    group_missing[:, 2] = (categorical[:, 3:8] == 0).all(axis=1)

    pretrain = frame.event_hour.between(168, 743).to_numpy()
    if pretrain.sum() == 0:
        raise ValueError("No pretraining rows")
    means = np.nanmean(numeric[pretrain], axis=0).astype(np.float64)
    scales = np.nanstd(numeric[pretrain], axis=0).astype(np.float64)
    scales[~np.isfinite(scales) | (scales < 1e-6)] = 1.0
    means[~np.isfinite(means)] = 0.0

    click_ts = frame.click_ts.to_numpy(dtype=np.int32)
    pay_ts = frame.pay_ts.to_numpy(dtype=np.int64)
    if pay_ts.max(initial=-1) > np.iinfo(np.int32).max:
        raise ValueError("Relative pay timestamps do not fit int32")
    pay_ts = pay_ts.astype(np.int32)
    y_final = (pay_ts >= 0).astype(np.uint8)
    y_observed = ((pay_ts >= 0) & (pay_ts <= click_ts.astype(np.int64) + 24 * 3600)).astype(
        np.uint8
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    chunks = np.array_split(np.arange(len(frame)), 30)
    days = []
    for day, index in enumerate(chunks, start=1):
        np.savez_compressed(
            output_dir / f"day_{day:02d}.npz",
            numeric=numeric[index],
            categorical=categorical[index],
            group_missing=group_missing[index],
            y_final=y_final[index],
            y_observed=y_observed[index],
        )
        np.savez_compressed(
            output_dir / f"day_{day:02d}_timing.npz",
            click_ts=click_ts[index],
            pay_ts=pay_ts[index],
        )
        days.append(
            {
                "day": day,
                "rows": int(index.size),
                "final_positives": int(y_final[index].sum()),
                "observed_24h_positives": int(y_observed[index].sum()),
            }
        )

    partitions = {}
    for name, (start, end) in {
        "pretraining": (168, 744),
        "mature_anchor": (744, 1296),
        "development_validation": (1464, 2952),
        "locked_final_test": (2952, 4224),
    }.items():
        mask = frame.event_hour.between(start, end - 1).to_numpy()
        partitions[name] = {
            "hours": [start, end],
            "rows": int(mask.sum()),
            "positives": int(y_final[mask].sum()),
            "positive_rate": float(y_final[mask].mean()) if mask.any() else None,
            "populated_utc_days": int(frame.loc[mask, "event_hour"].floordiv(24).nunique()),
        }

    metadata = {
        "source": {"dataset": "MerRec", "receipts": source_receipts},
        "registration": protocol,
        "age_minutes": 60,
        "group_order": ["block_1", "block_2", "block_3", "block_4", "block_5"],
        "privacy_regimes": {
            "all_fields": ["block_1", "block_2", "block_3", "block_4", "block_5"],
            "drop_block_5": ["block_1", "block_2", "block_3", "block_4"],
            "drop_blocks_4_5": ["block_1", "block_2", "block_3"],
            "core_block": ["block_1"],
        },
        "primary_regime": "drop_block_5",
        "numeric_names": numeric_names,
        "numeric_group_ids": [0] * len(numeric_names),
        "numeric_means": means.tolist(),
        "numeric_standard_deviations": scales.tolist(),
        "categorical_names": categorical_names,
        "categorical_group_ids": [1, 1, 1, 2, 2, 2, 2, 2, 3, 4],
        "categorical_buckets": categorical_buckets,
        "categorical_encoding": {
            "zero_reserved_for_missing_or_masked": True,
            "integer_encoding": "nonnegative integer modulo bucket count plus one",
            "string_encoding": "pandas stable uint64 hash modulo bucket count plus one",
        },
        "temporal_protocol": protocol["temporal_partitions_hours"],
        "partitions": partitions,
        "days": days,
    }
    write_json(output_dir / "metadata.json", metadata)

    manifest = []
    for path in sorted(output_dir.glob("day_*.npz")) + [output_dir / "metadata.json"]:
        manifest.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    write_json(output_dir / "processed_manifest.json", {"status": "PASS", "files": manifest})

    quality = {
        "status": "PASS",
        "rows": len(frame),
        "positives": int(y_final.sum()),
        "unique_grain": True,
        "time_sorted": True,
        "embargo_rows": 0,
        "partitions": partitions,
        "final_test_support_pass": (
            partitions["locked_final_test"]["rows"] >= 1_000_000
            and partitions["locked_final_test"]["positives"] >= 5_000
            and partitions["locked_final_test"]["populated_utc_days"] >= 45
        ),
    }
    if not quality["final_test_support_pass"]:
        quality["status"] = "FAIL_LABEL_SUPPORT"
    write_json(output_dir / "data_quality.json", quality)
    return quality


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--memory-limit", default="40GB")
    args = parser.parse_args()

    paths = validate_files(args.raw_dir.resolve())
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol.get("status") != "LOCKED_BEFORE_EXPANDED_PREPROCESSING_OR_MODEL_EXECUTION":
        raise ValueError("MerRec benchmark protocol is not locked")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    feature_path = args.work_dir / "merrec_features.parquet"
    database_path = args.work_dir / "merrec_build.duckdb"
    connection = duckdb.connect(str(database_path))
    connection.execute(f"SET threads={args.threads}")
    connection.execute(f"SET memory_limit='{args.memory_limit}'")
    connection.execute(f"SET temp_directory='{str(args.work_dir / 'tmp').replace("'", "''")}'")
    build_feature_table(connection, paths, feature_path)
    source_receipts = [
        {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)} for path in paths
    ]
    quality = write_compact(feature_path, args.output_dir.resolve(), source_receipts, protocol)
    print(json.dumps(quality, indent=2))
    if quality["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
