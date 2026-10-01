from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-audit", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.v1_audit.read_text(encoding="utf-8"))
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    assert audit["status"] == "FAIL"
    assert amendment["status"] == "REGISTERED_AFTER_SOURCE_AUDIT_AND_BEFORE_ANY_MODEL_RUN"
    dev = audit["scored_profile"]["dev"]
    later = audit["scored_profile"]["later"]
    low, high = amendment["revised_source_gate"]["overall_scored_positive_rate_percent"]
    gates = {
        "v1_failure_preserved": audit["status"] == "FAIL",
        "dev_calendar_span_is_100_days": dev["expected_days"] == 100,
        "later_calendar_span_is_100_days": later["expected_days"] == 100,
        "dev_has_at_least_60_active_days": dev["days_with_rows"] >= 60,
        "later_has_at_least_60_active_days": later["days_with_rows"] >= 60,
        "every_dev_active_day_has_positive": dev["days_with_positives"] == dev["days_with_rows"],
        "every_later_active_day_has_positive": later["days_with_positives"]
        == later["days_with_rows"],
        "scored_positive_rate_in_range": low
        <= audit["scored_profile"]["positive_rate_percent"]
        <= high,
        "all_non_activity_gates_from_v1_pass": all(
            value
            for key, value in audit["gates"].items()
            if key
            not in {
                "dev_has_100_days_with_rows",
                "dev_has_100_days_with_positives",
                "later_has_100_days_with_rows",
                "later_has_100_days_with_positives",
            }
        ),
    }
    payload = {
        "status": "PASS" if all(gates.values()) else "FAIL",
        "v1_audit": str(args.v1_audit),
        "amendment": str(args.amendment),
        "source_and_row_accounting": audit["source"],
        "row_accounting": audit["row_accounting"],
        "trigger_profile": audit["trigger_profile"],
        "scored_profile": audit["scored_profile"],
        "gates": gates,
        "clean_triggers": audit["clean_triggers"],
        "model_runs_observed_at_amendment": 0,
        "selection_data": "dev only",
        "later_status": "sealed for configuration selection",
        "paper_status": "frozen",
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
