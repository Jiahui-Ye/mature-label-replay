from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb


ORIGIN = "2009-11-15 00:00:00"
COLUMNS = {
    "user_id_text": "VARCHAR",
    "event_time_text": "VARCHAR",
    "latitude_text": "VARCHAR",
    "longitude_text": "VARCHAR",
    "location_id": "VARCHAR",
}
INTERVALS = {
    "warmup": (0, 168),
    "pretrain": (168, 1752),
    "anchor": (1752, 2472),
    "embargo": (2472, 2640),
    "development": (2640, 5040),
    "later_assessment": (5040, 7440),
    "maturation_tail": (7440, 7608),
}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("gowalla",), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expected-bytes", type=int, required=True)
    parser.add_argument("--expected-rows", type=int, required=True)
    parser.add_argument("--work-db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    if source.stat().st_size != args.expected_bytes:
        raise ValueError("SNAP source byte length mismatch")
    args.work_db.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(args.work_db))
    con.execute("SET threads=8")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{args.work_db.parent.as_posix()}/tmp_{args.dataset}'")
    reader = (
        "read_csv(?,delim='\\t',header=false,columns=?,all_varchar=true,"
        "quote='',escape='',null_padding=false,ignore_errors=false)"
    )
    full_rows = int(
        con.execute(f"SELECT count(*) FROM {reader}", [str(source), COLUMNS]).fetchone()[0]
    )
    if not con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name='sampled_raw'"
    ).fetchone()[0]:
        con.execute(
            f"""
            CREATE TABLE sampled_raw AS
            SELECT row_number() OVER ()::BIGINT source_row,
                   try_cast(user_id_text AS UBIGINT) user_id,
                   try_strptime(trim(event_time_text),'%Y-%m-%dT%H:%M:%SZ') event_time,
                   try_cast(latitude_text AS DOUBLE) latitude,
                   try_cast(longitude_text AS DOUBLE) longitude,
                   nullif(trim(location_id),'') location_id
            FROM {reader}
            WHERE try_cast(user_id_text AS UBIGINT)%2=0
        """,
            [str(source), COLUMNS],
        )
    stats = con.execute("""
        SELECT count(*),count(DISTINCT user_id),count(DISTINCT location_id),
               min(event_time),max(event_time),
               count(*) FILTER(WHERE user_id IS NULL),
               count(*) FILTER(WHERE event_time IS NULL),
               count(*) FILTER(WHERE location_id IS NULL),
               count(*) FILTER(WHERE latitude IS NULL OR longitude IS NULL),
               count(*) FILTER(WHERE latitude NOT BETWEEN -90 AND 90
                                  OR longitude NOT BETWEEN -180 AND 180)
        FROM sampled_raw
    """).fetchone()
    if any(int(stats[i]) for i in (5, 6, 7, 8)):
        raise ValueError(f"SNAP required-field gate failed: {stats}")
    if not con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name='sampled_valid'"
    ).fetchone()[0]:
        con.execute("""
            CREATE TABLE sampled_valid AS
            SELECT * FROM sampled_raw
            WHERE latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180
        """)
    retained_rows = int(con.execute("SELECT count(*) FROM sampled_valid").fetchone()[0])
    if int(stats[0]) - retained_rows != int(stats[9]):
        raise ValueError("Invalid-coordinate exclusion accounting mismatch")
    if not con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name='events_unique'"
    ).fetchone()[0]:
        con.execute("""
            CREATE TABLE events_unique AS
            SELECT min(source_row)::BIGINT source_row,user_id,event_time,location_id,
                   avg(latitude)::DOUBLE latitude,avg(longitude)::DOUBLE longitude,
                   count(*)::INTEGER duplicate_multiplicity
            FROM sampled_valid GROUP BY user_id,event_time,location_id
        """)
    unique_rows, duplicates = con.execute(
        "SELECT count(*),coalesce(sum(duplicate_multiplicity-1),0) FROM events_unique"
    ).fetchone()
    if not con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name='labeled'"
    ).fetchone()[0]:
        con.execute(f"""
            CREATE TABLE labeled AS
            WITH sequenced AS (
              SELECT *,lead(event_time) OVER (
                PARTITION BY user_id,location_id ORDER BY event_time,source_row
              ) next_same_location_time
              FROM events_unique
            )
            SELECT *,date_diff('hour',TIMESTAMP '{ORIGIN}',event_time)::INTEGER rel_hour,
                   CASE WHEN next_same_location_time>event_time
                              AND next_same_location_time<=event_time+INTERVAL 168 HOUR
                        THEN 1 ELSE 0 END::UTINYINT final_label,
                   CASE WHEN next_same_location_time>event_time
                              AND next_same_location_time<=event_time+INTERVAL 168 HOUR
                        THEN next_same_location_time
                        ELSE event_time+INTERVAL 168 HOUR END label_time
            FROM sequenced
        """)
    support: dict[str, Any] = {}
    for name, (start, end) in INTERVALS.items():
        rows, positive = con.execute(
            "SELECT count(*),sum(final_label) FROM labeled WHERE rel_hour>=? AND rel_hour<?",
            [start, end],
        ).fetchone()
        positive = int(positive or 0)
        support[name] = {
            "rows": int(rows),
            "positives": positive,
            "positive_rate": positive / int(rows) if rows else None,
        }
    daily_rows = con.execute("""
        SELECT floor((rel_hour-2640)/24.0)::INTEGER AS day_index,
               count(*) AS row_count,sum(final_label)::BIGINT AS positive_count,
               avg(final_label)::DOUBLE AS positive_rate
        FROM labeled WHERE rel_hour>=2640 AND rel_hour<7440
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    daily = [
        {"day_index": int(d), "rows": int(r), "positives": int(p), "positive_rate": float(rate)}
        for d, r, p, rate in daily_rows
    ]
    scored_rows = support["development"]["rows"] + support["later_assessment"]["rows"]
    scored_pos = support["development"]["positives"] + support["later_assessment"]["positives"]
    required_end = con.execute(f"SELECT TIMESTAMP '{ORIGIN}'+INTERVAL 7608 HOUR").fetchone()[0]
    checks = {
        "published_total_rows_match": full_rows == args.expected_rows,
        "required_sample_fields_valid": all(int(stats[i]) == 0 for i in (5, 6, 7, 8)),
        "invalid_coordinates_explicitly_counted_and_excluded": (
            int(stats[0]) - retained_rows == int(stats[9])
        ),
        "source_reaches_registered_maturation_end": stats[4] >= required_end,
        "two_hundred_scored_days_present": [row["day_index"] for row in daily] == list(range(200)),
        "every_scored_day_has_both_classes": len(daily) == 200
        and all(row["positives"] > 0 and row["positives"] < row["rows"] for row in daily),
        "scored_positive_rate_in_gate": scored_rows > 0
        and 0.002 <= scored_pos / scored_rows <= 0.30,
        "label_times_strict_and_bounded": int(
            con.execute("""
            SELECT count(*) FROM labeled WHERE final_label=1 AND
              (label_time<=event_time OR label_time>event_time+INTERVAL 168 HOUR)
        """).fetchone()[0]
        )
        == 0,
    }
    payload = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "dataset": args.dataset,
        "source": {
            "path": str(source),
            "bytes": source.stat().st_size,
            "sha256": sha256(source),
            "full_rows": full_rows,
        },
        "sample": {
            "rule": "numeric user_id modulo 2 equals 0",
            "rows_before_coordinate_filter": int(stats[0]),
            "excluded_invalid_coordinate_rows": int(stats[9]),
            "invalid_coordinate_exclusion_rate": int(stats[9]) / int(stats[0]),
            "rows_before_exact_deduplication": retained_rows,
            "users": int(stats[1]),
            "locations": int(stats[2]),
            "minimum_event_time": str(stats[3]),
            "maximum_event_time": str(stats[4]),
            "rows_after_exact_deduplication": int(unique_rows),
            "exact_duplicate_rows_beyond_first": int(duplicates),
        },
        "registered_origin_utc": ORIGIN,
        "registered_maturation_end": str(required_end),
        "interval_support": support,
        "scored_support": {
            "rows": scored_rows,
            "positives": scored_pos,
            "positive_rate": scored_pos / scored_rows if scored_rows else None,
            "days": len(daily),
            "minimum_daily_rows": min((r["rows"] for r in daily), default=0),
            "minimum_daily_positives": min((r["positives"] for r in daily), default=0),
        },
        "daily_support": daily,
        "checks": checks,
        "paper_status": "frozen",
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
