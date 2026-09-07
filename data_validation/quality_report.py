"""quality_report.py - generate human-readable quality report."""
from pathlib import Path
from .validator import validate_historical_data, validate_live_data

def generate_report(db_path: str | Path, out_path: str | Path | None = None) -> dict:
    db_path = Path(db_path)
    hist = validate_historical_data(db_path)
    live = validate_live_data(db_path)

    report = {
        "database": str(db_path),
        "historical": hist,
        "live": live,
    }

    text = []
    text.append(f"Data Quality Report for {db_path}")
    text.append("=" * 60)
    text.append("Historical IPOs:")
    text.append(f"  Total: {hist['total_records']}, Valid: {hist['valid_records']}, Invalid: {hist['invalid_records']}, Duplicates: {hist['duplicates']}")
    if hist["missing_values"]:
        text.append(f"  Missing values: {hist['missing_values']}")
    if hist["errors"]:
        text.append(f"  Errors (first 5):")
        for e in hist["errors"][:5]:
            text.append(f"    - {e}")
    text.append("")
    text.append("Live Snapshots:")
    text.append(f"  Total: {live['total_records']}, Valid: {live['valid_records']}, Invalid: {live['invalid_records']}, Duplicates: {live['duplicates']}")
    if live["missing_values"]:
        text.append(f"  Missing values: {live['missing_values']}")
    if live["errors"]:
        text.append(f"  Errors (first 5):")
        for e in live["errors"][:5]:
            text.append(f"    - {e}")

    report["text"] = "\n".join(text)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(report["text"])
    print(report["text"])
    return report

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="data/ipo.db")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    generate_report(args.db, args.out)
