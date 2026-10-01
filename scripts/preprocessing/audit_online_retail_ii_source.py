from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


ORIGIN = pd.Timestamp("2009-12-01 00:00:00")
HORIZON_HOURS = 720
DEV = (11040, 13440)
LATER = (13440, 15840)
REGISTERED_TAIL_END = 17736


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def interval_profile(frame: pd.DataFrame, start: int, end: int) -> dict:
    part = frame.loc[(frame.hour >= start) & (frame.hour < end), ["hour", "label"]].copy()
    part["day"] = np.floor((part.hour - start) / 24).astype(np.int32)
    daily = part.groupby("day", observed=True).label.agg(["size", "sum"])
    expected_days = (end - start) // 24
    daily = daily.reindex(range(expected_days), fill_value=0)
    return {
        "start_hour": start,
        "end_hour": end,
        "expected_days": expected_days,
        "rows": int(len(part)),
        "positives": int(part.label.sum()),
        "positive_rate_percent": float(100.0 * part.label.mean()) if len(part) else None,
        "days_with_rows": int((daily["size"] > 0).sum()),
        "days_with_positives": int((daily["sum"] > 0).sum()),
        "minimum_daily_rows": int(daily["size"].min()),
        "minimum_daily_positives": int(daily["sum"].min()),
        "maximum_daily_rows": int(daily["size"].max()),
        "maximum_daily_positives": int(daily["sum"].max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--xlsx", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean-triggers", type=Path, required=True)
    args = parser.parse_args()

    registration = json.loads(args.registration.read_text(encoding="utf-8"))
    assert registration["status"] == "REGISTERED_BEFORE_SOURCE_AUDIT_OR_MODELING"
    assert registration["label"]["horizon_hours"] == HORIZON_HOURS
    assert registration["time_protocol"]["dev_hours"] == list(DEV)
    assert registration["time_protocol"]["later_hours"] == list(LATER)

    with zipfile.ZipFile(args.zip) as archive:
        members = archive.infolist()
        assert len(members) == 1 and members[0].filename == args.xlsx.name
        zip_member = {
            "name": members[0].filename,
            "uncompressed_bytes": members[0].file_size,
            "compressed_bytes": members[0].compress_size,
            "crc32": f"{members[0].CRC:08x}",
        }

    sheets = pd.read_excel(args.xlsx, sheet_name=None, engine="openpyxl")
    sheet_rows = {name: int(len(frame)) for name, frame in sheets.items()}
    source = pd.concat(
        [frame.assign(_source_sheet=name) for name, frame in sheets.items()],
        ignore_index=True,
    )
    source.columns = [
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "unit_price",
        "customer_id",
        "country",
        "source_sheet",
    ]
    source_rows = int(len(source))

    # The source sheet is provenance, not part of an exact business-row duplicate.
    business_columns = [
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "unit_price",
        "customer_id",
        "country",
    ]
    exact_duplicate_mask = source.duplicated(business_columns, keep="first")
    exact_duplicate_rows = int(exact_duplicate_mask.sum())
    frame = source.loc[~exact_duplicate_mask].copy()

    invoice_text = frame.invoice.astype("string").str.strip()
    stock_text = frame.stock_code.astype("string").str.strip()
    timestamp = pd.to_datetime(frame.invoice_date, errors="coerce")
    quantity = pd.to_numeric(frame.quantity, errors="coerce")
    price = pd.to_numeric(frame.unit_price, errors="coerce")
    customer = pd.to_numeric(frame.customer_id, errors="coerce")

    remaining = pd.Series(True, index=frame.index)
    missing_customer = remaining & customer.isna()
    remaining &= ~missing_customer
    cancellation = remaining & invoice_text.str.lower().str.startswith("c", na=False)
    remaining &= ~cancellation
    invalid_quantity = remaining & (~np.isfinite(quantity) | (quantity <= 0))
    remaining &= ~invalid_quantity
    invalid_price = remaining & (~np.isfinite(price) | (price <= 0))
    remaining &= ~invalid_price
    invalid_key_or_time = remaining & (
        invoice_text.isna()
        | stock_text.isna()
        | (invoice_text == "")
        | (stock_text == "")
        | timestamp.isna()
    )
    remaining &= ~invalid_key_or_time

    valid = frame.loc[remaining].copy()
    valid["invoice"] = invoice_text.loc[remaining].astype(str)
    valid["stock_code"] = stock_text.loc[remaining].astype(str)
    valid["timestamp"] = timestamp.loc[remaining]
    valid["quantity"] = quantity.loc[remaining].astype(np.float64)
    valid["unit_price"] = price.loc[remaining].astype(np.float64)
    valid["customer_id"] = customer.loc[remaining].round().astype(np.int64)
    valid["country"] = valid.country.astype("string").fillna("<MISSING>").str.strip()
    valid.loc[valid.country == "", "country"] = "<MISSING>"
    valid["line_value"] = valid.quantity * valid.unit_price

    invoice_keys = ["customer_id", "invoice", "timestamp"]
    basket = (
        valid.groupby(invoice_keys, sort=False, observed=True)
        .agg(
            basket_distinct_stocks=("stock_code", "nunique"),
            basket_line_rows=("stock_code", "size"),
            basket_total_quantity=("quantity", "sum"),
            basket_total_value=("line_value", "sum"),
        )
        .reset_index()
    )

    trigger_keys = ["customer_id", "stock_code", "invoice", "timestamp"]
    triggers = (
        valid.groupby(trigger_keys, sort=False, observed=True)
        .agg(
            quantity=("quantity", "sum"),
            unit_price=("unit_price", "median"),
            line_value=("line_value", "sum"),
            country=("country", "first"),
            source_line_rows=("stock_code", "size"),
        )
        .reset_index()
    )
    triggers = triggers.merge(basket, on=invoice_keys, how="left", validate="many_to_one")

    # Find the next strictly later time for each customer-item pair. Tied invoices
    # share the same next-distinct-time result, so same-minute ties never label each other.
    unique_times = triggers[["customer_id", "stock_code", "timestamp"]].drop_duplicates()
    unique_times.sort_values(["customer_id", "stock_code", "timestamp"], inplace=True)
    unique_times["next_strict_timestamp"] = unique_times.groupby(
        ["customer_id", "stock_code"], sort=False, observed=True
    ).timestamp.shift(-1)
    triggers = triggers.merge(
        unique_times,
        on=["customer_id", "stock_code", "timestamp"],
        how="left",
        validate="many_to_one",
    )
    delta_hours = (triggers.next_strict_timestamp - triggers.timestamp).dt.total_seconds() / 3600.0
    triggers["label"] = ((delta_hours > 0) & (delta_hours <= HORIZON_HOURS)).astype(np.uint8)
    triggers["hour"] = (
        ((triggers.timestamp - ORIGIN).dt.total_seconds() / 3600.0)
        .apply(math.floor)
        .astype(np.int32)
    )
    triggers.sort_values(["timestamp", "customer_id", "stock_code", "invoice"], inplace=True)
    triggers.reset_index(drop=True, inplace=True)

    dev = interval_profile(triggers, *DEV)
    later = interval_profile(triggers, *LATER)
    scored = triggers.loc[
        ((triggers.hour >= DEV[0]) & (triggers.hour < DEV[1]))
        | ((triggers.hour >= LATER[0]) & (triggers.hour < LATER[1]))
    ]
    scored_rate = float(100.0 * scored.label.mean()) if len(scored) else None

    gates = {
        "official_reported_row_count_matches": source_rows == 1_067_371,
        "source_accounting_reconciles": source_rows
        == (
            exact_duplicate_rows
            + int(missing_customer.sum())
            + int(cancellation.sum())
            + int(invalid_quantity.sum())
            + int(invalid_price.sum())
            + int(invalid_key_or_time.sum())
            + len(valid)
        ),
        "dev_has_100_days_with_rows": dev["days_with_rows"] == 100,
        "dev_has_100_days_with_positives": dev["days_with_positives"] == 100,
        "later_has_100_days_with_rows": later["days_with_rows"] == 100,
        "later_has_100_days_with_positives": later["days_with_positives"] == 100,
        "scored_positive_rate_in_registered_range": scored_rate is not None
        and 0.2 <= scored_rate <= 30.0,
        "next_event_is_strictly_later": bool((delta_hours.dropna() > 0).all()),
        "no_duplicate_trigger_key": not bool(triggers.duplicated(trigger_keys).any()),
    }
    status = "PASS" if all(gates.values()) else "FAIL"

    args.clean_triggers.parent.mkdir(parents=True, exist_ok=True)
    triggers.to_parquet(args.clean_triggers, index=False)
    payload = {
        "status": status,
        "registration": str(args.registration),
        "source": {
            "zip": str(args.zip),
            "zip_bytes": args.zip.stat().st_size,
            "zip_sha256": sha256(args.zip),
            "xlsx": str(args.xlsx),
            "xlsx_bytes": args.xlsx.stat().st_size,
            "xlsx_sha256": sha256(args.xlsx),
            "zip_member": zip_member,
            "sheet_rows": sheet_rows,
            "source_rows": source_rows,
            "timestamp_min": str(timestamp.min()),
            "timestamp_max": str(timestamp.max()),
        },
        "row_accounting": {
            "source_rows": source_rows,
            "exact_duplicate_rows_removed": exact_duplicate_rows,
            "missing_customer_rows_excluded": int(missing_customer.sum()),
            "cancellation_rows_excluded": int(cancellation.sum()),
            "invalid_quantity_rows_excluded": int(invalid_quantity.sum()),
            "invalid_price_rows_excluded": int(invalid_price.sum()),
            "invalid_key_or_time_rows_excluded": int(invalid_key_or_time.sum()),
            "eligible_source_line_rows": int(len(valid)),
            "invoice_stock_triggers_after_aggregation": int(len(triggers)),
            "within_invoice_duplicate_line_reduction": int(len(valid) - len(triggers)),
        },
        "trigger_profile": {
            "rows": int(len(triggers)),
            "positives_all_time": int(triggers.label.sum()),
            "positive_rate_all_time_percent": float(100.0 * triggers.label.mean()),
            "distinct_customers": int(triggers.customer_id.nunique()),
            "distinct_stocks": int(triggers.stock_code.nunique()),
            "distinct_invoices": int(triggers.invoice.nunique()),
            "tied_pair_timestamp_trigger_rows": int(
                triggers.duplicated(["customer_id", "stock_code", "timestamp"], keep=False).sum()
            ),
            "rows_before_origin": int((triggers.hour < 0).sum()),
            "rows_at_or_after_registered_tail_end": int(
                (triggers.hour >= REGISTERED_TAIL_END).sum()
            ),
        },
        "scored_profile": {
            "rows": int(len(scored)),
            "positives": int(scored.label.sum()),
            "positive_rate_percent": scored_rate,
            "dev": dev,
            "later": later,
        },
        "gates": gates,
        "clean_triggers": {
            "path": str(args.clean_triggers),
            "bytes": args.clean_triggers.stat().st_size,
            "sha256": sha256(args.clean_triggers),
        },
        "paper_status": "frozen",
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
