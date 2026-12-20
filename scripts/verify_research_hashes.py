"""Read-only check of the Expanded and Weather V1 SHA-256 manifests."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = (
    ROOT / "Fog_Mode_Expanded/Expanded/SHA256SUMS",
    ROOT / "data/weather/weather_coverage_v1_20261218/FILES.sha256",
)


def csv_record_endings(data):
    """Rebuild CRLF record separators while retaining LF inside quoted fields."""
    lines = data.split(b"\n")
    output = bytearray()
    quoted = False
    for line in lines[:-1]:
        if line.count(b'"') % 2:
            quoted = not quoted
        output.extend(line)
        output.extend(b"\n" if quoted else b"\r\n")
    output.extend(lines[-1])
    return output


def classify(path, expected):
    if not path.is_file():
        return "missing"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() == expected:
        return "exact"
    if b"\0" in raw:
        return "mismatch"
    lf = raw.replace(b"\r\n", b"\n")
    if sha256(lf).hexdigest() == expected:
        return "lf"
    if sha256(lf.replace(b"\n", b"\r\n")).hexdigest() == expected:
        return "crlf"
    if path.suffix.lower() == ".csv" and sha256(csv_record_endings(lf)).hexdigest() == expected:
        return "csv_record_endings"
    return "mismatch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    failed = False
    for manifest in MANIFESTS:
        counts = Counter()
        for row in manifest.read_text(encoding="utf-8").splitlines():
            if not row.strip():
                continue
            expected, name = row.split(maxsplit=1)
            path = (manifest.parent / name.lstrip("*")).resolve()
            if manifest.parent not in path.parents or len(bytes.fromhex(expected)) != 32:
                raise ValueError(f"Invalid manifest entry in {manifest.name}")
            status = classify(path, expected.lower())
            counts[status] += 1
            if status == "mismatch":
                print("Mismatch:", name)
        print(manifest.parent.name, dict(counts))
        failed |= bool(counts["mismatch"] or (args.require_complete and counts["missing"]))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
