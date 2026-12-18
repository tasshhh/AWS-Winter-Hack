"""Read-only path inventory. Run with Python 3 from a Git checkout."""
from collections import Counter
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RAIL = Path("V2.2/Release")
MANIFESTS = (
    Path("Fog_Mode_Expanded/Expanded/SHA256SUMS"),
    Path("data/weather/weather_coverage_v1_20261218/FILES.sha256"),
)


def inventory(tracked):
    for manifest in MANIFESTS:
        lines = (ROOT / manifest).read_text(encoding="utf-8").splitlines()
        expected = set()
        for line in lines:
            if not line.strip():
                continue
            digest, name = line.split(maxsplit=1)
            rel = Path(name.lstrip("*"))
            if len(digest) != 64 or rel.anchor or ".." in rel.parts:
                raise ValueError(f"Invalid manifest entry in {manifest}")
            expected.add((manifest.parent / rel).as_posix())
        absent = {p for p in expected if not (ROOT / p).is_file()}
        print(f"{manifest.parent}: {len(expected)} listed, "
              f"{len(expected - tracked)} outside Git, {len(absent)} missing locally")
        if absent:
            counts = Counter(Path(p).relative_to(manifest.parent).parts[0] for p in absent)
            print("  Missing by folder:", dict(sorted(counts.items())))
    for name in ("stage2a", "stage2b", "stage2c", "context", "targets"):
        folder = RAIL / name
        local = sum(1 for p in (ROOT / folder).rglob("*.parquet") if p.is_file())
        count = sum(p.startswith(folder.as_posix() + "/") and p.endswith(".parquet")
                    for p in tracked)
        print(f"{folder}: {count} tracked, {local} local Parquet files")


if __name__ == "__main__":
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    inventory(set(paths.decode("utf-8", errors="surrogateescape").split("\0")))
