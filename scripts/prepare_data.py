"""Prepare a supported dataset from files downloaded by the user."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/data"
SCRIPTS = ROOT / "scripts/preprocessing"


def execute(script, **kwargs):
    command = [sys.executable, str(SCRIPTS / script)]
    for name, value in kwargs.items():
        command.extend(["--" + name.replace("_", "-"), str(value)])
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        choices=["sponsored_search", "merrec", "snap_gowalla", "uci_online_retail_ii", "steam_v2"],
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Raw file; for MerRec, directory containing 20 shards per month",
    )
    parser.add_argument(
        "--xlsx", type=Path, help="Extracted online_retail_II.xlsx, required for Online Retail II"
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.source.exists():
        parser.error("Source does not exist")
    if args.output.exists() or args.output.with_name(args.output.name + ".partial").exists():
        parser.error("Output or its .partial directory already exists")
    if args.work.exists() and any(args.work.iterdir()):
        parser.error("Use an empty work directory to avoid reusing stale intermediate tables")
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    work = args.work.resolve()
    source = args.source.resolve()
    output = args.output.resolve()
    if args.dataset == "sponsored_search":
        from pdm_cvr.sponsored_search import prepare_sponsored_search_compact

        result = prepare_sponsored_search_compact(
            source,
            output,
            selection_config=CONFIG / "mvrl_sponsored_search_selection_v1.json",
            format_amendment=CONFIG / "mvrl_sponsored_search_format_amendment_v2.json",
        )
        print(json.dumps(result, indent=2))
    elif args.dataset == "merrec":
        execute(
            "prepare_merrec_compact.py",
            raw_dir=source,
            work_dir=work,
            output_dir=output,
            protocol=CONFIG / "merrec_benchmark_protocol.json",
        )
    elif args.dataset == "snap_gowalla":
        hashes = json.loads((CONFIG / "snap_source_hashes_20260730.json").read_text())
        count = json.loads((CONFIG / "snap_source_count_amendment_20260730.json").read_text())
        audit = work / "source_audit.json"
        database = work / "gowalla.duckdb"
        execute(
            "audit_snap_checkins.py",
            dataset="gowalla",
            source=source,
            expected_bytes=hashes["files"]["gowalla"]["bytes"],
            expected_rows=count["conflict"]["gowalla"]["official_gzip_decompressed_lines"],
            work_db=database,
            output=audit,
        )
        execute(
            "prepare_gowalla_compact.py",
            source=source,
            work_db=database,
            output=output,
            registration=CONFIG / "snap_checkins_registration_20260730.json",
            source_hashes=CONFIG / "snap_source_hashes_20260730.json",
            count_amendment=CONFIG / "snap_source_count_amendment_20260730.json",
            coordinate_amendment=CONFIG / "gowalla_coordinate_quality_amendment_20260730.json",
            source_profile=audit,
        )
    elif args.dataset == "uci_online_retail_ii":
        if args.xlsx is None or not args.xlsx.is_file():
            parser.error("Online Retail II requires --xlsx with the extracted workbook")
        registration = CONFIG / "online_retail_ii_registration_20260730.json"
        amendment = CONFIG / "online_retail_ii_active_day_amendment_20260801.json"
        triggers = work / "clean_triggers.parquet"
        execute(
            "audit_online_retail_ii_source.py",
            zip=source,
            xlsx=args.xlsx.resolve(),
            registration=registration,
            output=work / "calendar_audit.json",
            clean_triggers=triggers,
        )
        execute(
            "apply_online_retail_ii_active_day_gate.py",
            v1_audit=work / "calendar_audit.json",
            amendment=amendment,
            output=work / "source_audit.json",
        )
        execute(
            "prepare_online_retail_ii_compact.py",
            clean_triggers=triggers,
            registration=registration,
            amendment=amendment,
            source_audit=work / "source_audit.json",
            output=output,
            work_db=work / "retail.duckdb",
        )
    else:
        registration = CONFIG / "steam_v2_registration_20260801.json"
        triggers = work / "clean_triggers.parquet"
        audit = work / "source_audit.json"
        database = work / "steam.duckdb"
        execute(
            "audit_steam_v2_source.py",
            source=source,
            registration=registration,
            transfer_amendment=CONFIG / "steam_v2_transfer_route_amendment_20260801.json",
            identity_audit=CONFIG / "steam_v2_transport_identity_audit.json",
            work_db=database,
            clean_triggers=triggers,
            output=audit,
        )
        execute(
            "prepare_steam_v2_compact.py",
            clean_triggers=triggers,
            registration=registration,
            source_audit=audit,
            output=output,
            work_db=database,
        )


if __name__ == "__main__":
    main()
