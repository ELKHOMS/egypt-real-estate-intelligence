"""python -m estateiq <command>"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DB_URL, SAMPLE_PATH


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="estateiq")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate-sample", help="Regenerate the SYNTHETIC sample listings")
    i = sub.add_parser("import", help="Import a CSV/Excel file of listings")
    i.add_argument("file", type=Path)
    i.add_argument("--name", required=True, help="Dataset name")
    i.add_argument("--source", required=True, help="Where the data comes from (URL or description)")
    i.add_argument("--licence", required=True, help="Licence or permission under which you use it")
    i.add_argument("--listing-type", choices=["sale", "rent"], help="Use when the file has no sale/rent column")
    sub.add_parser("demo", help="Load the synthetic demo data")
    t = sub.add_parser("train", help="Train and evaluate the price models")
    t.add_argument("--listing-type", choices=["sale", "rent"], default="sale")
    r = sub.add_parser("report", help="Write Excel and HTML market reports")
    r.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args(argv)
    try:
        if args.cmd == "generate-sample":
            from .synthetic import generate

            generate().to_csv(SAMPLE_PATH, index=False)
            print(f"Wrote {SAMPLE_PATH} (SYNTHETIC)")
            return 0
        from .db import make_session_factory
        from .service import all_listings, ensure_demo, import_file

        factory = make_session_factory(DB_URL)
        with factory() as s:
            if args.cmd == "import":
                res = import_file(s, args.file, args.name, args.source, args.licence, default_listing_type=args.listing_type)
                print(json.dumps(res, indent=2))
                return 0
            ensure_demo(s)
            df = all_listings(s)
        if args.cmd == "demo":
            print(f"{len(df):,} listings in the database")
        elif args.cmd == "train":
            from .model import train

            m = train(df, args.listing_type)
            print(json.dumps(m.metrics, indent=2, default=str))
        elif args.cmd == "report":
            from .reports import html_report, market_sheets, to_excel_bytes

            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "market_report.xlsx").write_bytes(to_excel_bytes(market_sheets(df)))
            (args.out / "market_report.html").write_text(html_report(df, synthetic=bool(df["is_synthetic"].any())), encoding="utf-8")
            print(f"Wrote {args.out / 'market_report.xlsx'} and {args.out / 'market_report.html'}")
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
