from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


EXPECTED_BYTES = 1_338_063_248
EXPECTED_SHA256 = "40c6343deedf488689987749c5f8435233da48c163fbaa2a7766c215d584bc61"
EXPECTED_ROWS = 7_793_069
HORIZON_HOURS = 168
TOTAL_HOURS = 17_520
DEV = (12_552, 14_952)
LATER = (14_952, 17_352)


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def record(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256(path)}


def parse_loose_python_rows(source: Path, output: Path) -> None:
    if output.is_file():
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    schema = pa.schema(
        [
            ("raw_row", pa.int64()),
            ("username", pa.string()),
            ("product_id", pa.string()),
            ("date", pa.string()),
            ("hours", pa.float64()),
            ("hours_valid", pa.bool_()),
            ("early_access", pa.bool_()),
            ("parse_ok", pa.bool_()),
        ]
    )
    writer = pq.ParquetWriter(temporary, schema, compression="zstd")
    columns = {name: [] for name in schema.names}

    def flush() -> None:
        if not columns["raw_row"]:
            return
        writer.write_table(pa.Table.from_pydict(columns, schema=schema))
        for values in columns.values():
            values.clear()

    try:
        with gzip.open(source, "rt", encoding="utf-8", errors="replace") as handle:
            for raw_row, line in enumerate(handle, start=1):
                username = product_id = date = None
                hours = None
                hours_valid = True
                early_access = False
                parse_ok = True
                try:
                    value = ast.literal_eval(line)
                    if not isinstance(value, dict):
                        raise ValueError("Steam row is not a dictionary")
                    if value.get("username") is not None:
                        username = str(value["username"])
                    if value.get("product_id") is not None:
                        product_id = str(value["product_id"])
                    if value.get("date") is not None:
                        date = str(value["date"])
                    if value.get("hours") is not None:
                        try:
                            hours = float(value["hours"])
                            hours_valid = math.isfinite(hours)
                        except (TypeError, ValueError, OverflowError):
                            hours_valid = False
                    early_access = bool(value.get("early_access", False))
                except (ValueError, SyntaxError, TypeError, MemoryError):
                    parse_ok = False
                    hours_valid = False
                columns["raw_row"].append(raw_row)
                columns["username"].append(username)
                columns["product_id"].append(product_id)
                columns["date"].append(date)
                columns["hours"].append(hours)
                columns["hours_valid"].append(hours_valid)
                columns["early_access"].append(early_access)
                columns["parse_ok"].append(parse_ok)
                if len(columns["raw_row"]) >= 100_000:
                    flush()
        flush()
    finally:
        writer.close()
    os.replace(temporary, output)


def interval_profile(connection: duckdb.DuckDBPyConnection, start: int, end: int) -> dict[str, Any]:
    rows = connection.execute(
        """
        SELECT floor((event_hour-?)/24.0)::INTEGER day_index,count(*),sum(final_label)
        FROM labeled_selected WHERE event_hour>=? AND event_hour<? GROUP BY 1 ORDER BY 1
        """,
        [start, start, end],
    ).fetchall()
    daily = {int(day): (int(count), int(positives)) for day, count, positives in rows}
    calendar_days = (end - start) // 24
    active = [daily[index] for index in range(calendar_days) if index in daily]
    total_rows = sum(count for count, _ in active)
    total_positives = sum(positive for _, positive in active)
    return {
        "start_hour": start,
        "end_hour": end,
        "calendar_days": calendar_days,
        "rows": total_rows,
        "positives": total_positives,
        "positive_rate_percent": 100.0 * total_positives / total_rows if total_rows else None,
        "active_days": len(active),
        "active_days_with_both_classes": sum(0 < positive < count for count, positive in active),
        "minimum_active_daily_rows": min((count for count, _ in active), default=0),
        "minimum_active_daily_positives": min((positive for _, positive in active), default=0),
        "zero_row_days": [index for index in range(calendar_days) if index not in daily],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--transfer-amendment", type=Path, required=True)
    parser.add_argument("--identity-audit", type=Path, required=True)
    parser.add_argument("--work-db", type=Path, required=True)
    parser.add_argument("--clean-triggers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    amendment = json.loads(args.transfer_amendment.read_text(encoding="utf-8"))
    identity = json.loads(args.identity_audit.read_text(encoding="utf-8"))
    if registration.get("status") != "LOCKED_BEFORE_SOURCE_TRANSFER_INSPECTION_OR_MODELING":
        raise ValueError("Steam V2 source registration is not locked")
    if amendment.get("status") != "LOCKED_BEFORE_MIRROR_TRANSFER_OR_SOURCE_ROW_INSPECTION":
        raise ValueError("Steam V2 transfer amendment is not locked")
    if identity.get("status") != "PASS":
        raise ValueError("Steam V2 official-to-mirror identity probes did not pass")
    if args.source.stat().st_size != EXPECTED_BYTES or sha256(args.source) != EXPECTED_SHA256:
        raise ValueError("Steam V2 registered mirror receipt mismatch")

    parsed_events = args.work_db.parent / "parsed_events.parquet"
    parse_loose_python_rows(args.source, parsed_events)
    connection = duckdb.connect(str(args.work_db))
    connection.execute("SET threads=8")
    connection.execute("SET memory_limit='16GB'")
    connection.execute("SET TimeZone='UTC'")
    temp = args.work_db.parent.as_posix().replace("'", "''") + "/steam_v2_audit_temp"
    connection.execute(f"SET temp_directory='{temp}'")
    source = parsed_events.as_posix().replace("'", "''")
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE source AS
        SELECT * FROM read_parquet('{source}')
        """
    )
    source_rows = int(connection.execute("SELECT count(*) FROM source").fetchone()[0])
    parse_failed_rows = int(
        connection.execute("SELECT count(*) FROM source WHERE NOT parse_ok").fetchone()[0]
    )
    missing_required = int(
        connection.execute(
            """
            SELECT count(*) FROM source
            WHERE NOT parse_ok OR nullif(trim(username),'') IS NULL
               OR nullif(trim(product_id),'') IS NULL OR date IS NULL
            """
        ).fetchone()[0]
    )
    connection.execute(
        """
        CREATE OR REPLACE TABLE exact_unique AS
        SELECT min(raw_row)::BIGINT source_row,username,product_id,date,hours,hours_valid,early_access
        FROM source WHERE parse_ok
        GROUP BY username,product_id,date,hours,hours_valid,early_access
        """
    )
    exact_unique_rows = int(connection.execute("SELECT count(*) FROM exact_unique").fetchone()[0])
    exact_duplicates = source_rows - parse_failed_rows - exact_unique_rows
    invalid_rows = int(
        connection.execute(
            """
            SELECT count(*) FROM exact_unique
            WHERE nullif(trim(username),'') IS NULL OR nullif(trim(product_id),'') IS NULL
               OR try_strptime(date,'%Y-%m-%d') IS NULL
               OR NOT hours_valid OR (hours IS NOT NULL AND (NOT isfinite(hours) OR hours<0))
            """
        ).fetchone()[0]
    )
    connection.execute(
        """
        CREATE OR REPLACE TABLE valid AS
        SELECT source_row,trim(username) user_id,trim(product_id) product_id,
               coalesce(hours,0.0)::DOUBLE AS play_hours,
               coalesce(early_access,false)::BOOLEAN early_access,
               try_strptime(date,'%Y-%m-%d') AT TIME ZONE 'UTC' event_time
        FROM exact_unique
        WHERE nullif(trim(username),'') IS NOT NULL AND nullif(trim(product_id),'') IS NOT NULL
          AND try_strptime(date,'%Y-%m-%d') IS NOT NULL
          AND hours_valid AND (hours IS NULL OR (isfinite(hours) AND hours>=0))
        """
    )
    valid_rows = int(connection.execute("SELECT count(*) FROM valid").fetchone()[0])
    maximum_time = connection.execute("SELECT max(event_time) FROM valid").fetchone()[0]
    if maximum_time is None:
        raise ValueError("Steam V2 has no valid timestamps")
    origin = connection.execute(
        f"SELECT (date_trunc('day',?::TIMESTAMPTZ)+INTERVAL 1 DAY-INTERVAL {TOTAL_HOURS} HOURS)::TIMESTAMPTZ",
        [maximum_time],
    ).fetchone()[0]
    origin_sql = str(origin).replace("'", "''")
    connection.execute(
        """
        CREATE OR REPLACE TABLE user_times AS
        SELECT user_id,event_time,min(product_id) minimum_item,max(product_id) maximum_item,
               count(DISTINCT product_id)::INTEGER distinct_items
        FROM valid GROUP BY user_id,event_time
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TABLE user_times_with_next AS
        SELECT *,lead(event_time) OVER(PARTITION BY user_id ORDER BY event_time) next_strict_time,
               lead(minimum_item) OVER(PARTITION BY user_id ORDER BY event_time) next_minimum_item,
               lead(maximum_item) OVER(PARTITION BY user_id ORDER BY event_time) next_maximum_item,
               lead(distinct_items) OVER(PARTITION BY user_id ORDER BY event_time) next_distinct_items
        FROM user_times
        """
    )
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE labeled_selected AS
        SELECT v.*,u.next_strict_time,
               floor(date_diff('second',TIMESTAMPTZ '{origin_sql}',v.event_time)/3600.0)::INTEGER event_hour,
               coalesce((u.next_strict_time>v.event_time
                 AND u.next_strict_time<=v.event_time+INTERVAL {HORIZON_HOURS} HOURS
                 AND (u.next_distinct_items>1 OR u.next_minimum_item<>v.product_id)),false)::UTINYINT final_label
        FROM valid v JOIN user_times_with_next u USING(user_id,event_time)
        WHERE v.event_time>=TIMESTAMPTZ '{origin_sql}'
          AND v.event_time<TIMESTAMPTZ '{origin_sql}'+INTERVAL {TOTAL_HOURS} HOURS
        """
    )
    selected_rows = int(connection.execute("SELECT count(*) FROM labeled_selected").fetchone()[0])
    args.clean_triggers.parent.mkdir(parents=True, exist_ok=True)
    clean = args.clean_triggers.as_posix().replace("'", "''")
    connection.execute(
        f"""
        COPY (SELECT source_row,user_id,product_id,play_hours,early_access,event_time,next_strict_time,
                     final_label,event_hour FROM labeled_selected
              ORDER BY event_time,user_id,product_id,source_row)
        TO '{clean}' (FORMAT PARQUET,COMPRESSION ZSTD)
        """
    )
    profile = connection.execute(
        """
        SELECT min(event_time),max(event_time),count(DISTINCT user_id),count(DISTINCT product_id),
               sum(final_label),avg(final_label),
               count(*) FILTER(WHERE next_strict_time IS NOT NULL AND next_strict_time<=event_time),
               count(*) FILTER(WHERE final_label IS NULL)
        FROM labeled_selected
        """
    ).fetchone()
    dev = interval_profile(connection, *DEV)
    later = interval_profile(connection, *LATER)
    scored_rows = dev["rows"] + later["rows"]
    scored_positives = dev["positives"] + later["positives"]
    scored_rate = 100.0 * scored_positives / scored_rows if scored_rows else None
    gates = {
        "official_reported_row_count_matches": source_rows == EXPECTED_ROWS,
        "required_fields_present": missing_required == 0,
        "row_accounting_reconciles": source_rows
        == parse_failed_rows + exact_duplicates + invalid_rows + valid_rows,
        "strict_next_event_clock": int(profile[6]) == 0,
        "no_null_labels": int(profile[7]) == 0,
        "dev_has_at_least_90_active_days": dev["active_days"] >= 90,
        "later_has_at_least_90_active_days": later["active_days"] >= 90,
        "every_dev_active_day_has_both_classes": dev["active_days_with_both_classes"]
        == dev["active_days"],
        "every_later_active_day_has_both_classes": later["active_days_with_both_classes"]
        == later["active_days"],
        "scored_positive_rate_in_registered_range": scored_rate is not None
        and 0.2 <= scored_rate <= 30.0,
    }
    connection.close()
    payload = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "source": record(args.source),
        "parsed_events": record(parsed_events),
        "registration": record(args.registration),
        "transfer_amendment": record(args.transfer_amendment),
        "identity_audit": record(args.identity_audit),
        "origin_utc": str(origin),
        "row_accounting": {
            "source_rows": source_rows,
            "parse_failed_rows": parse_failed_rows,
            "exact_duplicate_rows_removed": exact_duplicates,
            "invalid_rows_excluded": invalid_rows,
            "valid_rows_all_time": valid_rows,
            "selected_clean_triggers": selected_rows,
        },
        "selected_profile": {
            "timestamp_min": str(profile[0]),
            "timestamp_max": str(profile[1]),
            "distinct_users": int(profile[2]),
            "distinct_products": int(profile[3]),
            "positives": int(profile[4]),
            "positive_rate_percent": float(100 * profile[4] / selected_rows),
        },
        "scored_profile": {
            "rows": scored_rows,
            "positives": scored_positives,
            "positive_rate_percent": scored_rate,
            "dev": dev,
            "later": later,
        },
        "gates": gates,
        "clean_triggers": record(args.clean_triggers),
        "paper_status": "frozen",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
