from __future__ import annotations

import gzip
import hashlib
import json
import math
import shutil
import tarfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, TextIO

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap


RAW_COLUMNS = [
    "Sale",
    "SalesAmountInEuro",
    "time_delay_for_conversion",
    "click_timestamp",
    "nb_clicks_1week",
    "product_price",
    "product_age_group",
    "device_type",
    "audience_id",
    "product_gender",
    "product_brand",
    *[f"product_category_{index}" for index in range(1, 8)],
    "product_country",
    "product_id",
    "product_title",
    "partner_id",
    "user_id",
]

NUMERIC_NAMES = [
    "nb_clicks_1week",
    "product_price",
    "click_day_sin",
    "click_day_cos",
    "click_week_sin",
    "click_week_cos",
]

CATEGORICAL_NAMES = [
    "product_age_group",
    "device_type",
    "product_gender",
    "product_country",
    "product_brand",
    *[f"product_category_{index}" for index in range(1, 8)],
    "product_id",
    "product_title",
    "partner_id",
    "audience_id",
    "user_id",
]

SPONSORED_SEARCH_GROUPS = {
    "block_1": [
        "nb_clicks_1week",
        "product_price",
        "click_day_sin",
        "click_day_cos",
        "click_week_sin",
        "click_week_cos",
        "product_age_group",
        "device_type",
        "product_gender",
        "product_country",
    ],
    "block_2": ["product_brand", "product_category_1", "product_category_2"],
    "block_3": [f"product_category_{index}" for index in range(3, 8)],
    "block_4": ["product_id", "product_title", "partner_id"],
    "block_5": ["audience_id", "user_id"],
}

SPONSORED_SEARCH_REGIMES = {
    "all_fields": ["block_1", "block_2", "block_3", "block_4", "block_5"],
    "drop_block_5": ["block_1", "block_2", "block_3", "block_4"],
    "drop_blocks_4_5": ["block_1", "block_2", "block_3"],
    "core_block": ["block_1"],
}

HIGH_CARDINALITY = {
    "product_brand",
    "product_id",
    "product_title",
    "partner_id",
    "audience_id",
    "user_id",
}

SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR
SECONDS_PER_WEEK = 7 * SECONDS_PER_DAY
FINAL_HORIZON_SECONDS = 30 * SECONDS_PER_DAY
TOTAL_CLICK_SECONDS = 90 * SECONDS_PER_DAY
BIN_SECONDS = 3 * SECONDS_PER_DAY
PRETRAIN_END_SECONDS = 20 * SECONDS_PER_DAY
ANCHOR_END_SECONDS = 30 * SECONDS_PER_DAY
STREAM_START_SECONDS = 60 * SECONDS_PER_DAY
EARLY_OBSERVATION_SECONDS = 60 * 60
MAX_INVALID_REQUIRED_RATE = 0.001
CATEGORICAL_HASH_KEY = "mvrl-search-v1!!"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _data_member(archive: tarfile.TarFile) -> tarfile.TarInfo:
    fallback: tarfile.TarInfo | None = None
    for member in archive:
        if not member.isfile():
            continue
        basename = Path(member.name).name.casefold()
        if basename in {"criteosearchdata", "criteo_search_data"}:
            return member
        if "readme" not in basename and member.size > 1024 * 1024 and fallback is None:
            fallback = member
    if fallback is None:
        raise ValueError("The archive contains no sponsored-search data file")
    return fallback


@contextmanager
def _open_text_source(path: Path) -> Iterator[TextIO]:
    path = Path(path)
    lower = path.name.casefold()
    if lower.endswith((".tar.gz", ".tgz")):
        with tarfile.open(path, "r:gz") as archive:
            member = _data_member(archive)
            raw = archive.extractfile(member)
            if raw is None:
                raise ValueError(f"Could not read archive member {member.name}")
            import io

            with io.TextIOWrapper(raw, encoding="utf-8", errors="strict", newline="") as text:
                yield text
        return
    if lower.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="strict", newline="") as text:
            yield text
        return
    with path.open("r", encoding="utf-8", errors="strict", newline="") as text:
        yield text


def _source_description(path: Path) -> dict[str, Any]:
    path = Path(path)
    description: dict[str, Any] = {
        "source_file": str(path),
        "source_bytes": path.stat().st_size,
        "source_sha256": _sha256(path),
    }
    if path.name.casefold().endswith((".tar.gz", ".tgz")):
        with tarfile.open(path, "r:gz") as archive:
            member = _data_member(archive)
            description["archive_member"] = member.name
            description["archive_member_bytes"] = member.size
    return description


def _has_header(path: Path) -> bool:
    with _open_text_source(path) as handle:
        first = handle.readline()
    fields = first.rstrip("\r\n").split("\t")
    if len(fields) != len(RAW_COLUMNS):
        raise ValueError(
            f"Expected {len(RAW_COLUMNS)} tab-separated fields, found {len(fields)} in first row"
        )
    return fields[0].strip().casefold() == "sale"


def _chunks(path: Path, *, chunksize: int, has_header: bool) -> Iterator[pd.DataFrame]:
    with _open_text_source(path) as handle:
        yield from pd.read_csv(
            handle,
            sep="\t",
            names=RAW_COLUMNS,
            header=None,
            skiprows=1 if has_header else 0,
            chunksize=chunksize,
            low_memory=False,
            dtype=str,
            keep_default_na=False,
        )


def _as_number(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=True)


def _numeric_matrix(chunk: pd.DataFrame, click_timestamp: np.ndarray) -> np.ndarray:
    clicks = _as_number(chunk["nb_clicks_1week"])
    price = _as_number(chunk["product_price"])
    clicks[clicks < 0] = np.nan
    price[price < 0] = np.nan
    day_angle = 2.0 * math.pi * np.mod(click_timestamp, SECONDS_PER_DAY) / SECONDS_PER_DAY
    week_angle = 2.0 * math.pi * np.mod(click_timestamp, SECONDS_PER_WEEK) / SECONDS_PER_WEEK
    return np.column_stack(
        [
            clicks,
            price,
            np.sin(day_angle),
            np.cos(day_angle),
            np.sin(week_angle),
            np.cos(week_angle),
        ]
    ).astype(np.float32)


def _categorical_column(series: pd.Series, buckets: int) -> tuple[np.ndarray, np.ndarray]:
    normalized = series.astype("string").str.strip()
    missing = normalized.isna().to_numpy() | normalized.isin(["", "-1"]).to_numpy()
    hashed = pd.util.hash_pandas_object(
        normalized,
        index=False,
        hash_key=CATEGORICAL_HASH_KEY,
        categorize=True,
    ).to_numpy(dtype=np.uint64, copy=False)
    encoded = np.zeros(len(series), dtype=np.int32)
    valid = ~missing
    encoded[valid] = (
        np.mod(hashed[valid], np.uint64(buckets)) + np.uint64(1)
    ).astype(np.int32)
    return encoded, missing


def _categorical_matrix(
    chunk: pd.DataFrame,
    buckets: list[int],
) -> tuple[np.ndarray, list[np.ndarray]]:
    columns: list[np.ndarray] = []
    missing: list[np.ndarray] = []
    for name, bucket_count in zip(CATEGORICAL_NAMES, buckets, strict=True):
        encoded, is_missing = _categorical_column(chunk[name], bucket_count)
        columns.append(encoded)
        missing.append(is_missing)
    return np.column_stack(columns).astype(np.int32, copy=False), missing


def _row_state(
    chunk: pd.DataFrame,
    origin: int,
) -> dict[str, np.ndarray]:
    raw_click = _as_number(chunk["click_timestamp"])
    rounded_click = np.rint(raw_click)
    timestamp_valid = (
        np.isfinite(raw_click)
        & (raw_click > 0)
        & (np.abs(raw_click - rounded_click) <= 1e-6)
    )
    click = np.where(timestamp_valid, rounded_click, origin).astype(np.int64)
    relative = click - int(origin)
    sale = _as_number(chunk["Sale"])
    delay = _as_number(chunk["time_delay_for_conversion"])
    sale_valid = np.isin(sale, [0.0, 1.0])
    positive = sale == 1.0
    positive_delay_valid = (
        np.isfinite(delay)
        & (delay >= 0)
        & (delay <= FINAL_HORIZON_SECONDS)
        & (np.abs(delay - np.rint(delay)) <= 1e-6)
    )
    required_valid = timestamp_valid & sale_valid & (~positive | positive_delay_valid)
    in_kept_windows = (
        ((relative >= 0) & (relative < ANCHOR_END_SECONDS))
        | ((relative >= STREAM_START_SECONDS) & (relative < TOTAL_CLICK_SECONDS))
    )
    retained = required_valid & in_kept_windows
    return {
        "raw_click": raw_click,
        "click": click,
        "relative": relative,
        "timestamp_valid": timestamp_valid,
        "sale": sale,
        "delay": delay,
        "sale_valid": sale_valid,
        "positive": positive,
        "positive_delay_valid": positive_delay_valid,
        "required_valid": required_valid,
        "retained": retained,
    }


def _group_layout() -> tuple[list[str], dict[str, int], list[int], list[int]]:
    group_order = list(SPONSORED_SEARCH_GROUPS)
    feature_group = {
        feature: group_index
        for group_index, group in enumerate(group_order)
        for feature in SPONSORED_SEARCH_GROUPS[group]
    }
    numeric_group_ids = [feature_group[name] for name in NUMERIC_NAMES]
    categorical_group_ids = [feature_group[name] for name in CATEGORICAL_NAMES]
    return group_order, feature_group, numeric_group_ids, categorical_group_ids


def _empty_payload(rows: int) -> dict[str, np.ndarray]:
    return {
        "numeric": np.empty((rows, len(NUMERIC_NAMES)), dtype=np.float32),
        "categorical": np.empty((rows, len(CATEGORICAL_NAMES)), dtype=np.int32),
        "group_missing": np.empty((rows, len(SPONSORED_SEARCH_GROUPS)), dtype=np.float32),
        "y_final": np.empty(rows, dtype=np.uint8),
        "y_observed": np.empty(rows, dtype=np.uint8),
        "click_ts": np.empty(rows, dtype=np.int32),
        "pay_ts": np.empty(rows, dtype=np.int32),
    }


def _close_day_maps(day_maps: dict[str, np.memmap]) -> None:
    for array in day_maps.values():
        array.flush()
        mmap_handle = getattr(array, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()


def prepare_sponsored_search_compact(
    source_path: Path,
    output_dir: Path,
    *,
    selection_config: Path | None = None,
    format_amendment: Path | None = None,
    chunksize: int = 500_000,
    max_invalid_required_rate: float = MAX_INVALID_REQUIRED_RATE,
) -> dict[str, Any]:
    """Prepare the locked 90-day sponsored-search experiment without label leakage.

    The middle 30 days of clicks are deliberately omitted.  Consequently the
    runner's logical anchor interval contains only clicks from days 20--30, all
    of which are fully mature when the day-60 online stream begins.
    """

    source_path = Path(source_path)
    output_dir = Path(output_dir)
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    if (output_dir / "metadata.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed compact data: {output_dir}")
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")
    if not (0 <= max_invalid_required_rate < 1):
        raise ValueError("max_invalid_required_rate must be in [0, 1)")

    has_header = _has_header(source_path)
    group_order, _, numeric_group_ids, categorical_group_ids = _group_layout()
    categorical_buckets = [
        65536 if name in HIGH_CARDINALITY else 4096 for name in CATEGORICAL_NAMES
    ]

    origin: int | None = None
    maximum_click: int | None = None
    scan_rows = 0
    previous_click: int | None = None
    out_of_order_transitions = 0
    for chunk in _chunks(source_path, chunksize=chunksize, has_header=has_header):
        scan_rows += len(chunk)
        raw_click = _as_number(chunk["click_timestamp"])
        valid_click_values = np.rint(
            raw_click[np.isfinite(raw_click) & (raw_click > 0)]
        ).astype(np.int64)
        if not valid_click_values.size:
            continue
        chunk_min = int(valid_click_values.min())
        chunk_max = int(valid_click_values.max())
        origin = chunk_min if origin is None else min(origin, chunk_min)
        maximum_click = chunk_max if maximum_click is None else max(maximum_click, chunk_max)
        if previous_click is not None and int(valid_click_values[0]) < previous_click:
            out_of_order_transitions += 1
        out_of_order_transitions += int((np.diff(valid_click_values) < 0).sum())
        previous_click = int(valid_click_values[-1])

    if origin is None or maximum_click is None or scan_rows == 0:
        raise ValueError("The source contains no valid clicks")

    raw_rows = 0
    valid_timestamp_rows = 0
    invalid_required_rows = 0
    retained_rows = 0
    embargo_rows = 0
    outside_rows = 0
    negative_with_nonnegative_delay = 0
    positive_rows = 0
    retained_positive_rows = 0
    day_counts = np.zeros(30, dtype=np.int64)
    day_positives = np.zeros(30, dtype=np.int64)
    sums = np.zeros(len(NUMERIC_NAMES), dtype=np.float64)
    sums_of_squares = np.zeros(len(NUMERIC_NAMES), dtype=np.float64)
    counts = np.zeros(len(NUMERIC_NAMES), dtype=np.int64)
    source_missing_counts = {name: 0 for name in NUMERIC_NAMES[:2] + CATEGORICAL_NAMES}

    for chunk in _chunks(source_path, chunksize=chunksize, has_header=has_header):
        raw_rows += len(chunk)
        state = _row_state(chunk, origin)
        valid_timestamp_rows += int(state["timestamp_valid"].sum())
        invalid_required_rows += int((~state["required_valid"]).sum())
        positive_rows += int(state["positive"].sum())
        negative_with_nonnegative_delay += int(
            ((state["sale"] == 0) & np.isfinite(state["delay"]) & (state["delay"] >= 0)).sum()
        )
        relative = state["relative"]
        required_valid = state["required_valid"]
        embargo_rows += int(
            (required_valid & (relative >= ANCHOR_END_SECONDS) & (relative < STREAM_START_SECONDS)).sum()
        )
        outside_rows += int(
            (required_valid & ((relative < 0) | (relative >= TOTAL_CLICK_SECONDS))).sum()
        )
        selected = state["retained"]
        retained_rows += int(selected.sum())
        retained_positive_rows += int((selected & state["positive"]).sum())
        if not selected.any():
            continue

        numeric = _numeric_matrix(chunk, state["click"])
        train = selected & (relative < PRETRAIN_END_SECONDS)
        train_numeric = numeric[train]
        finite = np.isfinite(train_numeric)
        safe = np.where(finite, train_numeric, 0.0).astype(np.float64)
        sums += safe.sum(axis=0)
        sums_of_squares += np.square(safe).sum(axis=0)
        counts += finite.sum(axis=0)

        for name in NUMERIC_NAMES[:2]:
            values = _as_number(chunk[name])
            missing = ~np.isfinite(values) | (values < 0)
            source_missing_counts[name] += int((missing & selected).sum())
        for name in CATEGORICAL_NAMES:
            normalized = chunk[name].astype("string").str.strip()
            missing = normalized.isna().to_numpy() | normalized.isin(["", "-1"]).to_numpy()
            source_missing_counts[name] += int((missing & selected).sum())

        days = (relative[selected] // BIN_SECONDS).astype(np.int16)
        positives = state["positive"][selected]
        day_counts += np.bincount(days, minlength=30)[:30]
        day_positives += np.bincount(days[positives], minlength=30)[:30]

    if raw_rows != scan_rows:
        raise ValueError("Source row count changed between preprocessing passes")
    invalid_rate = invalid_required_rows / raw_rows
    if invalid_rate > max_invalid_required_rate:
        raise ValueError(
            f"Invalid required-row rate {invalid_rate:.6f} exceeds {max_invalid_required_rate:.6f}"
        )
    coverage_hours = (maximum_click - origin) / SECONDS_PER_HOUR
    if not 2040 <= coverage_hours <= 2280:
        raise ValueError(
            f"Observed click coverage {coverage_hours:.2f}h is incompatible with the registered 90-day source"
        )
    if retained_rows == 0 or day_counts[20:].sum() == 0:
        raise ValueError("The registered training or stream window is empty")

    means = sums / np.maximum(counts, 1)
    variances = sums_of_squares / np.maximum(counts, 1) - np.square(means)
    standard_deviations = np.sqrt(np.maximum(variances, 1e-6))

    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = output_dir / ".sponsored_search_tmp"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir()
    maps: dict[int, dict[str, np.memmap]] = {}
    shapes = {
        "numeric": (len(NUMERIC_NAMES), np.float32),
        "categorical": (len(CATEGORICAL_NAMES), np.int32),
        "group_missing": (len(group_order), np.float32),
    }
    for day_index, rows_value in enumerate(day_counts):
        rows = int(rows_value)
        if rows == 0:
            continue
        day_maps: dict[str, np.memmap] = {}
        for name, (columns, dtype) in shapes.items():
            day_maps[name] = open_memmap(
                temp_dir / f"day_{day_index + 1:02d}_{name}.npy",
                mode="w+",
                dtype=dtype,
                shape=(rows, columns),
            )
        for name, dtype in {
            "y_final": np.uint8,
            "y_observed": np.uint8,
            "click_ts": np.int32,
            "pay_ts": np.int32,
        }.items():
            day_maps[name] = open_memmap(
                temp_dir / f"day_{day_index + 1:02d}_{name}.npy",
                mode="w+",
                dtype=dtype,
                shape=(rows,),
            )
        maps[day_index] = day_maps
    offsets = np.zeros(30, dtype=np.int64)

    try:
        for chunk in _chunks(source_path, chunksize=chunksize, has_header=has_header):
            state = _row_state(chunk, origin)
            selected = state["retained"]
            if not selected.any():
                continue
            numeric_all = _numeric_matrix(chunk, state["click"])
            categorical_all, categorical_missing = _categorical_matrix(
                chunk, categorical_buckets
            )
            numeric_missing = ~np.isfinite(numeric_all)
            group_missing_counts = np.zeros((len(chunk), len(group_order)), dtype=np.float32)
            group_feature_counts = np.zeros(len(group_order), dtype=np.int16)
            for column_index, group_index in enumerate(numeric_group_ids):
                group_missing_counts[:, group_index] += numeric_missing[:, column_index]
                group_feature_counts[group_index] += 1
            for missing, group_index in zip(
                categorical_missing, categorical_group_ids, strict=True
            ):
                group_missing_counts[:, group_index] += missing
                group_feature_counts[group_index] += 1
            group_missing_all = group_missing_counts / np.maximum(group_feature_counts, 1)

            relative = state["relative"][selected].astype(np.int64)
            selected_delay = state["delay"][selected]
            delay = np.where(
                np.isfinite(selected_delay), np.rint(selected_delay), -1
            ).astype(np.int64)
            y_final = state["positive"][selected].astype(np.uint8)
            pay_ts = np.where(y_final == 1, relative + delay, -1).astype(np.int32)
            y_observed = ((y_final == 1) & (delay <= EARLY_OBSERVATION_SECONDS)).astype(np.uint8)
            numeric = numeric_all[selected]
            categorical = categorical_all[selected]
            group_missing = group_missing_all[selected].astype(np.float32)
            days = (relative // BIN_SECONDS).astype(np.int16)

            for day_index in np.unique(days):
                day_selected = days == day_index
                count = int(day_selected.sum())
                start = int(offsets[day_index])
                end = start + count
                target = maps[int(day_index)]
                target["numeric"][start:end] = numeric[day_selected]
                target["categorical"][start:end] = categorical[day_selected]
                target["group_missing"][start:end] = group_missing[day_selected]
                target["y_final"][start:end] = y_final[day_selected]
                target["y_observed"][start:end] = y_observed[day_selected]
                target["click_ts"][start:end] = relative[day_selected].astype(np.int32)
                target["pay_ts"][start:end] = pay_ts[day_selected]
                offsets[day_index] = end

        if not np.array_equal(offsets, day_counts):
            raise ValueError("Second-pass row counts do not match the first-pass allocation")

        day_rows: list[dict[str, Any]] = []
        timing_rows: list[dict[str, Any]] = []
        for day_index in range(30):
            rows = int(day_counts[day_index])
            if rows == 0:
                payload: dict[str, np.ndarray] = _empty_payload(0)
            else:
                day_maps = maps[day_index]
                order = np.argsort(np.asarray(day_maps["click_ts"]), kind="stable")
                payload = {
                    name: np.asarray(array)[order]
                    for name, array in day_maps.items()
                }
                if np.any(np.diff(payload["click_ts"].astype(np.int64)) < 0):
                    raise ValueError(f"Failed to sort compact time bin {day_index + 1}")
            feature_path = output_dir / f"day_{day_index + 1:02d}.npz"
            timing_path = output_dir / f"day_{day_index + 1:02d}_timing.npz"
            np.savez(
                feature_path,
                numeric=np.asarray(payload["numeric"]),
                categorical=np.asarray(payload["categorical"]),
                group_missing=np.asarray(payload["group_missing"]),
                y_final=np.asarray(payload["y_final"]),
                y_observed=np.asarray(payload["y_observed"]),
            )
            np.savez(
                timing_path,
                click_ts=np.asarray(payload["click_ts"]),
                pay_ts=np.asarray(payload["pay_ts"]),
            )
            first_click = int(payload["click_ts"][0]) if rows else None
            last_click = int(payload["click_ts"][-1]) if rows else None
            day_rows.append(
                {
                    "day": day_index + 1,
                    "rows": rows,
                    "final_positives": int(day_positives[day_index]),
                    "observed_positives": int(np.asarray(payload["y_observed"]).sum()),
                    "file": feature_path.name,
                }
            )
            timing_rows.append(
                {
                    "day": day_index + 1,
                    "rows": rows,
                    "first_click_ts": first_click,
                    "last_click_ts": last_click,
                    "arrived_conversions": int((np.asarray(payload["pay_ts"]) >= 0).sum()),
                    "file": timing_path.name,
                }
            )
            if rows:
                _close_day_maps(maps[day_index])
                del maps[day_index]

        source = _source_description(source_path)
        source.update(
            {
                "dataset": "Criteo Sponsored Search Conversion Log Dataset",
                "has_header": has_header,
                "raw_rows": raw_rows,
                "valid_timestamp_rows": valid_timestamp_rows,
                "origin_click_timestamp": origin,
                "maximum_click_timestamp": maximum_click,
                "coverage_hours": coverage_hours,
                "retained_rows": retained_rows,
                "retained_positive_rows": retained_positive_rows,
                "raw_out_of_order_transitions": out_of_order_transitions,
                "stable_sort_applied_within_time_bins": out_of_order_transitions > 0,
                "time_binning": "30 fixed 72-hour bins over the registered 90-day click clock",
                "excluded_fields": [
                    "Sale",
                    "SalesAmountInEuro",
                    "time_delay_for_conversion",
                    "click_timestamp_as_an_absolute_feature",
                ],
            }
        )
        metadata: dict[str, Any] = {
            "source": source,
            "selection_config": str(selection_config) if selection_config else None,
            "selection_config_sha256": _sha256(selection_config)
            if selection_config is not None
            else None,
            "format_amendment": str(format_amendment) if format_amendment else None,
            "format_amendment_sha256": _sha256(format_amendment)
            if format_amendment is not None
            else None,
            "age_minutes": 60,
            "group_order": group_order,
            "privacy_regimes": SPONSORED_SEARCH_REGIMES,
            "primary_regime": "drop_block_5",
            "numeric_names": NUMERIC_NAMES,
            "numeric_group_ids": numeric_group_ids,
            "numeric_means": means.tolist(),
            "numeric_standard_deviations": standard_deviations.tolist(),
            "categorical_names": CATEGORICAL_NAMES,
            "categorical_group_ids": categorical_group_ids,
            "categorical_buckets": categorical_buckets,
            "categorical_encoding": {
                "algorithm": "pandas stable uint64 string hash followed by bucket modulo",
                "hash_key": CATEGORICAL_HASH_KEY,
                "zero_reserved_for_missing_or_masked": True,
                "source_tokens_preserved_as_strings": True,
            },
            "temporal_protocol": {
                "pretrain_click_hours": [0, 480],
                "mature_anchor_click_hours": [480, 720],
                "embargo_click_hours_excluded": [720, 1440],
                "stream_click_hours": [1440, 2160],
                "final_label_horizon_hours": 720,
                "delay_unit": "seconds",
            },
            "days": day_rows,
        }
        timing_metadata = {
            "clock_unit": "seconds from the minimum valid click_timestamp",
            "event_order": "predict clicks in hour h, then update on supervision arriving in hour h",
            "alignment": "row-aligned with day_XX.npz",
            "rows": timing_rows,
        }
        quality = {
            "status": "PASS",
            "grain": "one sponsored-search product-ad click",
            "raw_rows": raw_rows,
            "valid_timestamp_rows": valid_timestamp_rows,
            "invalid_required_rows": invalid_required_rows,
            "invalid_required_rate": invalid_rate,
            "maximum_invalid_required_rate": max_invalid_required_rate,
            "positive_rows": positive_rows,
            "retained_rows": retained_rows,
            "retained_positive_rows": retained_positive_rows,
            "embargo_rows_excluded": embargo_rows,
            "outside_registered_window_rows_excluded": outside_rows,
            "negative_rows_with_nonnegative_delay": negative_with_nonnegative_delay,
            "raw_out_of_order_transitions": out_of_order_transitions,
            "click_coverage_hours": coverage_hours,
            "retained_feature_missing_counts": source_missing_counts,
            "retained_feature_missing_rates": {
                name: count / retained_rows for name, count in source_missing_counts.items()
            },
            "checks": {
                "source_sorted": out_of_order_transitions == 0,
                "stable_time_sort_applied": True,
                "published_90_day_coverage_compatible": True,
                "label_and_delay_validity": True,
                "post_outcome_fields_excluded_from_features": True,
                "embargo_excluded": True,
            },
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (output_dir / "timing_metadata.json").write_text(
            json.dumps(timing_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (output_dir / "data_quality.json").write_text(
            json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        manifest_files = [
            output_dir / "metadata.json",
            output_dir / "timing_metadata.json",
            output_dir / "data_quality.json",
            *[output_dir / f"day_{day:02d}.npz" for day in range(1, 31)],
            *[output_dir / f"day_{day:02d}_timing.npz" for day in range(1, 31)],
        ]
        manifest = {
            "files": {
                path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
                for path in manifest_files
            }
        }
        (output_dir / "processed_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return metadata
    finally:
        for day_maps in maps.values():
            _close_day_maps(day_maps)
        maps.clear()
        if temp_dir.exists():
            shutil.rmtree(temp_dir)


__all__ = [
    "CATEGORICAL_NAMES",
    "NUMERIC_NAMES",
    "RAW_COLUMNS",
    "SPONSORED_SEARCH_GROUPS",
    "SPONSORED_SEARCH_REGIMES",
    "prepare_sponsored_search_compact",
]
