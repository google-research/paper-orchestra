# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Resolve existing search candidates without invoking a model or writing a paper."""
import argparse
from datetime import date
import json
from pathlib import Path

from utils.formal_sources import FormalAbstractReader
from utils.literature_resolution import resolve_candidate
from utils.paper_metadata import bibtex, citation_map, identity_key, find_record_key, merge_paper_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, help="JSON list of naturally discovered title/year/ID/URL candidates")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--source_records", help="Optional same-identity formal abstracts/routes; automatic official fallback remains the default")
    parser.add_argument("--mode", choices=["current", "historical"], default="current")
    parser.add_argument("--cutoff", help="Inclusive YYYY-MM-DD, YYYY-MM, or YYYY; required for historical replay")
    args = parser.parse_args()
    if args.mode == "historical" and not args.cutoff:
        parser.error("historical mode requires --cutoff")
    cutoff = args.cutoff or date.today().isoformat()
    candidates = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    sources = json.loads(Path(args.source_records).read_text(encoding="utf-8")) if args.source_records else []
    if not isinstance(candidates, list) or not isinstance(sources, list):
        parser.error("candidate and source records must be JSON lists")
    reader, records, diagnostics = FormalAbstractReader(), {}, []
    for candidate in candidates:
        record, receipt = resolve_candidate(candidate, cutoff, formal_reader=reader, source_records=sources)
        diagnostics.append(receipt)
        if record:
            key = identity_key(record)
            alias = find_record_key(records, record)
            if alias is not None:
                key = alias
            if key not in records:
                records[key] = record
            else:
                merged, status = merge_paper_records(records[key], record)
                records[key] = merged
                receipt["duplicate_status"] = status
                if "conflict" in status:
                    receipt["returned_record"] = record
    ready = [p for p in records.values() if p["reading_status"] == "abstract_available"]
    pending = [p for p in records.values() if p["reading_status"] == "pending_full_text"]
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    references = bibtex(ready)  # settles any duplicate keys before citation_map
    for name, data in [("citation_map.json", citation_map(ready)), ("pending_full_text.json", pending),
                       ("lookup_diagnostics.json", diagnostics)]:
        (output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "references.bib").write_text(references, encoding="utf-8")
    print(json.dumps({"candidates": len(candidates), "abstract_available": len(ready),
                      "pending_full_text": len(pending), "mode": args.mode, "cutoff": cutoff}))


if __name__ == "__main__":
    main()
