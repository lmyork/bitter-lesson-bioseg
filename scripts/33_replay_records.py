"""Records that let the released archives be scored again (author; run after scripts 30 and 31).

  reproduce/records/items.jsonl.gz   one record per image and arm: mapping, crop, checksums of input and reference
  reproduce/records/calls.jsonl.gz   one record per call: request settings, returned file, cost, error
  reproduce/archives.json            name, size and SHA-256 of the two archives on Zenodo

No image and no key is in them.

    .venv/bin/python scripts/33_replay_records.py"""
import gzip
import hashlib
import json

from bitter_lesson.study2 import config as C
from bitter_lesson.study2.pool import item_dir
from bitter_lesson.study2.release import release_set
from bitter_lesson.study2.selector import load_selection

DST = C.ROOT / "reproduce" / "records"


def write(name: str, rows: list[dict]) -> None:
    text = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)
    (DST / name).write_bytes(gzip.compress(text.encode(), 9, mtime=0))
    print(name, len(rows), f"{(DST / name).stat().st_size / 1e6:.2f} MB")


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    import csv
    used = {r["sha256"] for d in ("images.csv", "arms/images.csv")
            for r in csv.DictReader(open(C.ROOT / "release" / "benchmark-images-v1" / d))}
    items = [json.loads((item_dir(*k) / "item.json").read_text()) for k in sorted(release_set(load_selection()))
             if (item_dir(*k) / "item.json").is_file()]
    items = [r for r in items if r["input_sha256"] in used]
    assert len(items) == len(used), (len(items), len(used))
    write("items.jsonl.gz", items)
    calls = []
    for store in ("calls", "replaced_calls"):
        for p in sorted((C.RUNS / store).glob("*/*/*.json")):
            r = json.loads(p.read_text())
            assert p.stem == r["cache_key"]
            for k in ("key_name", "request_id"):
                r.pop(k, None)
            calls.append({"store": store, "has_output": p.with_suffix(".out").is_file(), "record": r})
    write("calls.jsonl.gz", calls)
    state = json.loads((C.ROOT / "release" / "zenodo_state.json").read_text())
    arch = {}
    for k, name in (("images", "benchmark-images-v1.zip"), ("outputs", "model-outputs-v1.zip")):
        p, h = C.ROOT / "release" / name, hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        arch[k] = {"file": name, "bytes": p.stat().st_size, "sha256": h.hexdigest(), "doi": state[k]["doi"],
                   "url": f"https://zenodo.org/records/{state[k]['id']}/files/{name}?download=1"}
    (C.ROOT / "reproduce" / "archives.json").write_text(json.dumps(arch, indent=1) + "\n")
    print(arch)


if __name__ == "__main__":
    main()
