from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


ORIGIN = "2009-11-15 00:00:00"
MODEL_START_HOUR = 168
PRETRAIN_END_HOUR = 1752
ANCHOR_END_HOUR = 2472
STREAM_START_HOUR = 2640
VALIDATION_END_HOUR = 5040
STREAM_END_HOUR = 7440
MATURATION_END_HOUR = 7608
FINAL_HORIZON_HOURS = 168
COMPACT_BINS = 30
STREAM_DAYS = 200
HASH_KEY = "MVRLGowallaKey1!"
BLOCK_1 = ["event_hour_sin", "event_hour_cos", "event_week_sin", "event_week_cos"]
BLOCK_2 = [
    "latitude",
    "longitude",
    "user_prior_checkins_1h",
    "user_prior_checkins_24h",
    "user_prior_checkins_168h",
    "user_prior_hourly_unique_locations_24h",
    "user_prior_hourly_unique_locations_168h",
    "user_location_prior_checkins_168h",
    "user_location_prior_checkins_720h",
    "location_prior_checkins_24h",
    "location_prior_checkins_168h",
    "location_prior_hourly_unique_users_168h",
]
NUMERIC_NAMES = [*BLOCK_1, *BLOCK_2]
CATEGORICAL_NAMES = ["region_1deg", "location_id", "user_id_text"]
CATEGORICAL_BUCKETS = [65536, 524288, 262144]
GROUPS = {
    "block_1": BLOCK_1,
    "block_2": BLOCK_2,
    "block_3": ["region_1deg"],
    "block_4": ["location_id"],
    "block_5": ["user_id_text"],
}
REGIMES = {
    "all_fields": ["block_1", "block_2", "block_3", "block_4", "block_5"],
    "drop_block_5": ["block_1", "block_2", "block_3", "block_4"],
    "drop_blocks_4_5": ["block_1", "block_2", "block_3"],
    "core_block": ["block_1"],
}


def hash_file(path: Path, algorithm: str = "sha256") -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def record(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": hash_file(path)}


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return bool(
        con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name=?", [name]
        ).fetchone()[0]
    )


def source_receipt(
    source: Path,
    registration: Path,
    hashes: Path,
    count_amendment: Path,
    coordinate_amendment: Path,
    profile: Path,
) -> dict[str, Any]:
    reg = json.loads(registration.read_text())
    transfer = json.loads(hashes.read_text())
    counts = json.loads(count_amendment.read_text())
    coords = json.loads(coordinate_amendment.read_text())
    quality = json.loads(profile.read_text())
    if reg.get("status") != "LOCKED_BEFORE_DOWNLOAD_OR_SOURCE_ROW_INSPECTION":
        raise ValueError("SNAP registration is not locked")
    if transfer.get("status") != "LOCKED_AFTER_OFFICIAL_TRANSFER_BEFORE_SOURCE_ROW_INSPECTION":
        raise ValueError("SNAP transfer hashes are not locked")
    if counts.get("status") != "LOCKED_AFTER_OFFICIAL_FILE_AUDIT_BEFORE_ANY_SNAP_MODEL_RUN":
        raise ValueError("SNAP count amendment is not locked")
    if coords.get("status") != "LOCKED_DURING_SOURCE_AUDIT_BEFORE_LABEL_CONSTRUCTION_OR_MODEL_RUNS":
        raise ValueError("Gowalla coordinate amendment is not locked")
    if quality.get("status") != "PASS":
        raise ValueError("Gowalla source profile failed")
    expected = transfer["files"]["gowalla"]
    if source.stat().st_size != expected["bytes"] or hash_file(source) != expected["sha256"]:
        raise ValueError("Gowalla official source receipt mismatch")
    return {
        "official_source": reg["official_sources"]["gowalla"],
        "source": record(source),
        "registration": record(registration),
        "source_hashes": record(hashes),
        "source_count_amendment": record(count_amendment),
        "coordinate_quality_amendment": record(coordinate_amendment),
        "source_profile": record(profile),
        "sample_rule": "numeric user_id modulo 2 equals 0",
    }


def create_histories(con: duckdb.DuckDBPyConnection) -> None:
    if not table_exists(con, "gowalla_history_base"):
        con.execute(f"""
            CREATE TABLE gowalla_history_base AS
            SELECT *,floor(date_diff('second',TIMESTAMP '{ORIGIN}',event_time)/3600.0)
                       ::INTEGER event_hour,
                   floor(latitude)::INTEGER||':'||floor(longitude)::INTEGER region_1deg
            FROM events_unique
        """)
    if not table_exists(con, "gowalla_user_history"):
        con.execute("""
            CREATE TABLE gowalla_user_hourly AS
            SELECT user_id,event_hour,count(*)::INTEGER checkins,
                   count(DISTINCT location_id)::INTEGER unique_locations
            FROM gowalla_history_base GROUP BY user_id,event_hour
        """)
        con.execute("""
            CREATE TABLE gowalla_user_history AS
            SELECT user_id,event_hour,
              coalesce(sum(checkins) OVER w1,0)::INTEGER user_prior_checkins_1h,
              coalesce(sum(checkins) OVER w24,0)::INTEGER user_prior_checkins_24h,
              coalesce(sum(checkins) OVER w168,0)::INTEGER user_prior_checkins_168h,
              coalesce(sum(unique_locations) OVER w24,0)::INTEGER
                user_prior_hourly_unique_locations_24h,
              coalesce(sum(unique_locations) OVER w168,0)::INTEGER
                user_prior_hourly_unique_locations_168h
            FROM gowalla_user_hourly
            WINDOW w1 AS(PARTITION BY user_id ORDER BY event_hour RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING),
                   w24 AS(PARTITION BY user_id ORDER BY event_hour RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING),
                   w168 AS(PARTITION BY user_id ORDER BY event_hour RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING)
        """)
    if not table_exists(con, "gowalla_user_location_history"):
        con.execute("""
            CREATE TABLE gowalla_user_location_hourly AS
            SELECT user_id,location_id,event_hour,count(*)::INTEGER checkins
            FROM gowalla_history_base GROUP BY user_id,location_id,event_hour
        """)
        con.execute("""
            CREATE TABLE gowalla_user_location_history AS
            SELECT user_id,location_id,event_hour,
              coalesce(sum(checkins) OVER w168,0)::INTEGER user_location_prior_checkins_168h,
              coalesce(sum(checkins) OVER w720,0)::INTEGER user_location_prior_checkins_720h
            FROM gowalla_user_location_hourly
            WINDOW w168 AS(PARTITION BY user_id,location_id ORDER BY event_hour
                           RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING),
                   w720 AS(PARTITION BY user_id,location_id ORDER BY event_hour
                           RANGE BETWEEN 720 PRECEDING AND 1 PRECEDING)
        """)
    if not table_exists(con, "gowalla_location_history"):
        con.execute("""
            CREATE TABLE gowalla_location_hourly AS
            SELECT location_id,event_hour,count(*)::INTEGER checkins,
                   count(DISTINCT user_id)::INTEGER unique_users
            FROM gowalla_history_base GROUP BY location_id,event_hour
        """)
        con.execute("""
            CREATE TABLE gowalla_location_history AS
            SELECT location_id,event_hour,
              coalesce(sum(checkins) OVER w24,0)::INTEGER location_prior_checkins_24h,
              coalesce(sum(checkins) OVER w168,0)::INTEGER location_prior_checkins_168h,
              coalesce(sum(unique_users) OVER w168,0)::INTEGER
                location_prior_hourly_unique_users_168h
            FROM gowalla_location_hourly
            WINDOW w24 AS(PARTITION BY location_id ORDER BY event_hour
                          RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING),
                   w168 AS(PARTITION BY location_id ORDER BY event_hour
                           RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING)
        """)


def create_model_rows(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    if not table_exists(con, "gowalla_model_rows"):
        con.execute(f"""
            CREATE TABLE gowalla_model_rows AS
            SELECT h.source_row::BIGINT rid,h.event_hour rel_hour,
              date_diff('second',TIMESTAMP '{ORIGIN}',h.event_time)::INTEGER click_ts,
              CASE WHEN l.final_label=1 THEN date_diff('second',TIMESTAMP '{ORIGIN}',
                   l.next_same_location_time)::INTEGER ELSE -1 END pay_ts,
              l.final_label::UTINYINT y_final,
              (l.final_label=1 AND l.next_same_location_time<=h.event_time+INTERVAL 1 HOUR)
                ::UTINYINT y_observed,
              sin(2*pi()*(date_part('hour',h.event_time)+date_part('minute',h.event_time)/60.0)/24.0)
                event_hour_sin,
              cos(2*pi()*(date_part('hour',h.event_time)+date_part('minute',h.event_time)/60.0)/24.0)
                event_hour_cos,
              sin(2*pi()*date_part('dow',h.event_time)/7.0) event_week_sin,
              cos(2*pi()*date_part('dow',h.event_time)/7.0) event_week_cos,
              h.latitude,h.longitude,uh.user_prior_checkins_1h,uh.user_prior_checkins_24h,
              uh.user_prior_checkins_168h,uh.user_prior_hourly_unique_locations_24h,
              uh.user_prior_hourly_unique_locations_168h,
              ulh.user_location_prior_checkins_168h,ulh.user_location_prior_checkins_720h,
              lh.location_prior_checkins_24h,lh.location_prior_checkins_168h,
              lh.location_prior_hourly_unique_users_168h,
              h.region_1deg,h.location_id,h.user_id::VARCHAR user_id_text,
              least(floor(h.event_hour*{COMPACT_BINS}.0/{STREAM_END_HOUR})::INTEGER,
                    {COMPACT_BINS - 1}) bin_index
            FROM gowalla_history_base h
            JOIN labeled l USING(user_id,event_time,location_id,source_row)
            JOIN gowalla_user_history uh USING(user_id,event_hour)
            JOIN gowalla_user_location_history ulh USING(user_id,location_id,event_hour)
            JOIN gowalla_location_history lh USING(location_id,event_hour)
            WHERE (h.event_hour>={MODEL_START_HOUR} AND h.event_hour<{ANCHOR_END_HOUR})
               OR (h.event_hour>={STREAM_START_HOUR} AND h.event_hour<{STREAM_END_HOUR})
            ORDER BY h.event_time,h.user_id,h.location_id,h.source_row
        """)
    invalid = con.execute(
        """
        SELECT count(*) FILTER(WHERE y_final=0 AND pay_ts<>-1),
               count(*) FILTER(WHERE y_final=1 AND(pay_ts-click_ts<=0 OR pay_ts-click_ts>604800)),
               count(*) FILTER(WHERE rel_hour>=? AND rel_hour<?),
               count(*) FILTER(WHERE NOT isfinite(latitude) OR NOT isfinite(longitude))
        FROM gowalla_model_rows
    """,
        [ANCHOR_END_HOUR, STREAM_START_HOUR],
    ).fetchone()
    if any(int(v) for v in invalid):
        raise ValueError(f"Gowalla causal gate failed: {invalid}")
    support = {}
    for split, rows, pos, rate in con.execute(f"""
        SELECT CASE WHEN rel_hour<{PRETRAIN_END_HOUR} THEN 'pretrain'
                    WHEN rel_hour<{ANCHOR_END_HOUR} THEN 'anchor'
                    WHEN rel_hour<{VALIDATION_END_HOUR} THEN 'development'
                    ELSE 'later_assessment' END,count(*),sum(y_final),avg(y_final)
        FROM gowalla_model_rows GROUP BY 1 ORDER BY 1
    """).fetchall():
        support[str(split)] = {
            "rows": int(rows),
            "positives": int(pos),
            "positive_rate": float(rate),
        }
    daily = con.execute(f"""
        SELECT floor((rel_hour-{STREAM_START_HOUR})/24.0)::INTEGER AS day_index,
               count(*),sum(y_final) FROM gowalla_model_rows
        WHERE rel_hour>={STREAM_START_HOUR} GROUP BY 1 ORDER BY 1
    """).fetchall()
    if [int(r[0]) for r in daily] != list(range(STREAM_DAYS)):
        raise ValueError("Gowalla stream day missing")
    if any(int(r[2]) == 0 or int(r[2]) == int(r[1]) for r in daily):
        raise ValueError("Gowalla stream day lacks both classes")
    support["stream_days"] = {
        "count": len(daily),
        "minimum_rows": min(int(r[1]) for r in daily),
        "maximum_rows": max(int(r[1]) for r in daily),
        "minimum_positives": min(int(r[2]) for r in daily),
        "maximum_positives": max(int(r[2]) for r in daily),
    }
    return support


def normalization(con: duckdb.DuckDBPyConnection) -> tuple[list[float], list[float]]:
    expressions = []
    for name in NUMERIC_NAMES:
        expressions.extend([f"avg({name})", f"stddev_pop({name})"])
    row = con.execute(
        f"SELECT {','.join(expressions)} FROM gowalla_model_rows WHERE rel_hour>=? AND rel_hour<?",
        [MODEL_START_HOUR, PRETRAIN_END_HOUR],
    ).fetchone()
    means = []
    deviations = []
    for i in range(0, len(row), 2):
        means.append(float(row[i] or 0))
        deviations.append(max(float(row[i + 1] or 1), 1e-3))
    return means, deviations


def encode(series: pd.Series, buckets: int) -> np.ndarray:
    normalized = series.astype("string").str.strip().fillna("")
    hashed = pd.util.hash_pandas_object(normalized, index=False, hash_key=HASH_KEY, categorize=True)
    return (hashed.to_numpy(np.uint64) % np.uint64(buckets) + 1).astype(np.int32)


def write_compact(con: duckdb.DuckDBPyConnection, output: Path) -> tuple[list, list]:
    output.mkdir(parents=True, exist_ok=False)
    days = []
    timing = []
    previous = None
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
        frame = con.execute(
            f"SELECT {','.join(columns)} FROM gowalla_model_rows WHERE bin_index=? ORDER BY click_ts,rid",
            [index],
        ).fetch_df()
        numeric = frame[NUMERIC_NAMES].to_numpy(np.float32, copy=True)
        categorical = np.column_stack(
            [
                encode(frame[n], b)
                for n, b in zip(CATEGORICAL_NAMES, CATEGORICAL_BUCKETS, strict=True)
            ]
        ).astype(np.int32, copy=False)
        group_missing = np.zeros((len(frame), 5), np.float32)
        y = frame.y_final.to_numpy(np.uint8, copy=True)
        observed = frame.y_observed.to_numpy(np.uint8, copy=True)
        click = frame.click_ts.to_numpy(np.int32, copy=True)
        pay = frame.pay_ts.to_numpy(np.int32, copy=True)
        if len(frame) and previous is not None and int(click[0]) < previous:
            raise ValueError("time sort")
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
        "source",
        "output",
        "work-db",
        "registration",
        "source-hashes",
        "count-amendment",
        "coordinate-amendment",
        "source-profile",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    if output.exists() or output.with_name(output.name + ".partial").exists():
        raise FileExistsError(output)
    receipt = source_receipt(
        args.source,
        args.registration,
        args.source_hashes,
        args.count_amendment,
        args.coordinate_amendment,
        args.source_profile,
    )
    con = duckdb.connect(str(args.work_db))
    con.execute("SET threads=12")
    con.execute("SET memory_limit='16GB'")
    con.execute(f"SET temp_directory='{args.work_db.parent.as_posix()}/gowalla_temp'")
    try:
        create_histories(con)
        support = create_model_rows(con)
        means, deviations = normalization(con)
        partial = output.with_name(output.name + ".partial")
        days, timing_rows = write_compact(con, partial)
    finally:
        con.close()
    order = list(GROUPS)
    feature_group = {n: order.index(g) for g, names in GROUPS.items() for n in names}
    metadata = {
        "source": receipt,
        "age_minutes": 60,
        "group_order": order,
        "privacy_regimes": REGIMES,
        "primary_regime": "drop_block_5",
        "numeric_names": NUMERIC_NAMES,
        "numeric_group_ids": [feature_group[n] for n in NUMERIC_NAMES],
        "numeric_means": means,
        "numeric_standard_deviations": deviations,
        "categorical_names": CATEGORICAL_NAMES,
        "categorical_group_ids": [feature_group[n] for n in CATEGORICAL_NAMES],
        "categorical_buckets": CATEGORICAL_BUCKETS,
        "categorical_encoding": {
            "hash_key": HASH_KEY,
            "zero_reserved_for_missing_or_masked": True,
            "encoding": "pandas stable uint64 string hash modulo bucket plus one",
        },
        "temporal_protocol": {
            "origin_utc": ORIGIN,
            "history_warmup_hours_excluded": [0, 168],
            "pretrain_hours": [168, 1752],
            "mature_anchor_hours": [1752, 2472],
            "embargo_hours_excluded": [2472, 2640],
            "development_hours": [2640, 5040],
            "later_assessment_hours": [5040, 7440],
            "maturation_tail_hours": [7440, 7608],
            "final_label_horizon_hours": 168,
            "stream_24_hour_blocks": 200,
            "compact_bins": 30,
        },
        "days": days,
    }
    timing = {
        "clock_unit": f"integer seconds from {ORIGIN} UTC",
        "event_order": "event time, user, location, source row",
        "alignment": "row-aligned",
        "rows": timing_rows,
    }
    quality = {
        "status": "PASS",
        "grain": "exact-deduplicated location check-in",
        "source_quality": json.loads(args.source_profile.read_text()),
        "label_support": support,
        "checks": {
            "official_byte_length_and_sha256_match": True,
            "provider_page_count_conflict_recorded": True,
            "invalid_coordinates_counted_and_excluded_before_labels": True,
            "exact_duplicates_collapsed": True,
            "next_same_location_event_matures_only_immediately_prior_trigger": True,
            "strictly_prior_hour_histories": True,
            "warmup_and_embargo_excluded": True,
            "complete_168_hour_maturation_tail": True,
            "all_200_stream_days_have_both_classes": True,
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
        *[partial / f"day_{i:02d}.npz" for i in range(1, 31)],
        *[partial / f"day_{i:02d}_timing.npz" for i in range(1, 31)],
    ]
    write_json(
        partial / "processed_manifest.json",
        {"files": {p.name: {"bytes": p.stat().st_size, "sha256": hash_file(p)} for p in paths}},
    )
    partial.replace(output)
    print(
        json.dumps(
            {"status": "PASS", "label_support": support, "output": str(output.resolve())}, indent=2
        )
    )


if __name__ == "__main__":
    main()
