"""Download public inputs and pinned reference code inside downstream_task only."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from data import DATASETS, ROOT, load_graph


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading {url}", flush=True)
        request = urllib.request.Request(url, headers={"User-Agent": "graph-decoding-downstream"})
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = response.read()
        temp = path.with_suffix(path.suffix + ".part")
        temp.write_bytes(payload)
        temp.replace(path)
    return {"url": url, "path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    records = []
    if args.reference:
        # Resolve a commit, then download immutable source URLs for provenance.
        provenance = ROOT / "reference" / "provenance.json"
        if provenance.exists():
            previous = json.loads(provenance.read_text())
            commit = previous["commit"]
            for item in previous["files"]:
                local = ROOT / item["path"]
                if local.exists() and hashlib.sha256(local.read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError(f"Reference file was modified: {local}")
        else:
            request = urllib.request.Request("https://api.github.com/repos/joisino/gnnrecover/commits/main",
                                             headers={"User-Agent": "graph-decoding-downstream"})
            with urllib.request.urlopen(request, timeout=60) as response:
                commit = json.load(response)["sha"]
        for filename in ("accuracy_of_recovered_features.py", "util.py", "LICENSE", "README.md"):
            records.append(download(f"https://raw.githubusercontent.com/joisino/gnnrecover/{commit}/{filename}",
                                    ROOT / "reference" / filename))
        (ROOT / "reference" / "provenance.json").write_text(
            json.dumps({"repository": "https://github.com/joisino/gnnrecover", "commit": commit,
                        "files": records.copy()}, indent=2), encoding="utf-8")
    for name in args.datasets:
        folder = ROOT / "data" / "raw_datasets" / name / "raw"
        if name in ("Cora", "CiteSeer", "PubMed"):
            for part in ("x", "tx", "allx", "y", "ty", "ally", "graph", "test.index"):
                filename = f"ind.{name.lower()}.{part}"
                records.append(download(f"https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/{filename}",
                                        folder / filename))
        else:
            filename = (f"amazon_electronics_{name.lower()}.npz" if name in ("Computers", "Photo")
                        else f"ms_academic_{name[:3].lower()}.npz")
            records.append(download(f"https://raw.githubusercontent.com/shchur/gnn-benchmark/master/data/npz/{filename}",
                                    folder / filename))
        *_, meta = load_graph(name)
        print(json.dumps(meta), flush=True)
    manifest = ROOT / "data" / "downloads.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else []
    merged = {item["path"]: item for item in previous + records}
    manifest.write_text(json.dumps(list(merged.values()), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
