"""Create (or finish) the three Zenodo drafts from release/zenodo-{images,outputs,code}.md, reserve their DOIs and upload
the zips and the overview pictures of scripts/34_infographics.py (`reserve` as a second argument stops after the DOIs, which the code archive itself has to state). Never publishes: that is done by hand on zenodo.org. State is kept in release/zenodo_state.json.

    uv run --with requests python scripts/32_zenodo_drafts.py <file holding a token with scope deposit:write>"""
import hashlib
import html
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "release"
STATE = REL / "zenodo_state.json"
API = "https://zenodo.org/api"
CREATOR = {"person_or_org": {"type": "personal", "family_name": "York", "given_name": "Larry M.",
                             "identifiers": [{"scheme": "orcid", "identifier": "0000-0002-1995-9479"}]},
           "affiliations": [{"name": "AgenticForge Labs, LLC"}]}
SETS = {"images": ("benchmark-images-v1.zip", ["cc-by-4.0", "cc-by-nc-4.0", "cc-by-nc-2.0", "cc0-1.0", "gpl-2.0-only"]),
        "outputs": ("model-outputs-v1.zip", ["cc-by-4.0", "cc-by-nc-4.0", "cc-by-nc-2.0", "gpl-2.0-only"]),
        "code": ("bitter-lesson-bioseg-1.0.0.zip", ["mit", "cc-by-4.0"])}
PICTURE = {"images": "A_overview_benchmark_images.png", "outputs": "A_overview_model_outputs.png",
           "code": "A_overview_code_and_tables.png"}         # named to be listed first; shown as the preview
PREPRINT = "10.64898/2026.12.29.777195"
SITE, GITHUB = "https://phenotyper.com/biosegbench/", "https://github.com/lmyork/bitter-lesson-bioseg"


def to_html(md: str) -> str:
    link = lambda s: re.sub(r"(https?://[^\s<),]*[^\s<),.;])", r'<a href="\1">\1</a>', html.escape(s, quote=False))
    out = []
    for n, block in enumerate(md.strip().split("\n\n")):
        lines = block.split("\n")
        items = [x[2:] for x in lines if x.startswith("- ")]
        head = " ".join(x for x in lines if not x.startswith("- "))
        if head:
            out.append(f"<p><strong>{link(head)}</strong></p>" if n == 0 else f"<p>{link(head)}</p>")
        if items:
            out.append("<ul>" + "".join(f"<li>{link(x)}</li>" for x in items) + "</ul>")
    return "".join(out)


def links(kind: str, dois: dict) -> str:
    """The block of links under the first paragraph of each description."""
    this = lambda k: " (this record)" if k == kind else ""
    return "\n".join(["Links:", f"- Preprint: https://doi.org/{PREPRINT} (bioRxiv; the link works once it is posted)",
                      f"- Website with every image and score: {SITE}",
                      f"- Images and references{this('images')}: https://doi.org/{dois['images']}",
                      f"- Model outputs{this('outputs')}: https://doi.org/{dois['outputs']}",
                      f"- Code and result tables{this('code')}: https://doi.org/{dois['code']} and {GITHUB}",
                      "- Registration: https://osf.io/a372c"]) + (
        f"\n\nThere is one file to download, {SETS[kind][0]}. The picture {PICTURE[kind]} explains what is in it.")


def metadata(kind: str, dois: dict) -> dict:
    t = (REL / f"zenodo-{kind}.md").read_text()
    desc = t.split("## Description")[1].split("## Related works")[0]
    if len(dois) == len(SETS):
        first, rest = desc.strip().split("\n\n", 1)
        desc = "\n\n".join([first, links(kind, dois), rest])
    rel = [("doi", PREPRINT, "issupplementto"), ("url", SITE, "isdocumentedby"), ("url", "https://osf.io/a372c", "isdocumentedby")]
    if kind != "code" and "code" in dois:
        rel.append(("doi", dois["code"], "issupplementedby"))
    if kind == "images":
        for x in re.findall(r"^- (\S+) \(", t.split("## Related works")[1], re.M):
            rel.append(("url" if x.startswith("http") else "doi", x, "isderivedfrom"))
        if "outputs" in dois:
            rel.append(("doi", dois["outputs"], "issourceof"))
    elif kind == "code":
        rel += [("doi", dois[k], "issupplementedby") for k in ("images", "outputs")]
        rel.append(("url", GITHUB, "isidenticalto"))
    else:
        desc = desc.replace("[ADD IMAGES DOI]", "https://doi.org/" + dois["images"])
        rel.append(("doi", dois["images"], "isderivedfrom"))
    assert "[ADD" not in desc
    field = lambda k: re.search(rf"^\*\*{k}:\*\* (.+)$", t, re.M).group(1)
    return {"title": field("Title"), "resource_type": {"id": "software" if kind == "code" else "dataset"}, "creators": [CREATOR],
            "publication_date": time.strftime("%Y-%m-%d"), "publisher": "Zenodo", "version": "1.0.0" if kind == "code" else "1.0",
            "description": to_html(desc), "rights": [{"id": r} for r in SETS[kind][1]],
            "languages": [{"id": "eng"}], "subjects": [{"subject": s.strip()} for s in field("Keywords").split(";")],
            "related_identifiers": [{"scheme": s, "identifier": i, "relation_type": {"id": r}} for s, i, r in rel]}


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def put(token: str, url: str, p: Path) -> bool:
    """Upload with curl, which copes better with slow links; the token goes in on stdin, not the command line. Gives up
    if under 1 kB/s for five minutes."""
    r = subprocess.run(["curl", "-sS", "-K", "-", "-T", str(p), "-H", "Content-Type: application/octet-stream",
                        "-H", "Expect:", "--http1.1", "--speed-limit", "1000", "--speed-time", "300", "-o", "/dev/null",
                        "-w", "%{http_code} %{size_upload} bytes in %{time_total}s, %{speed_upload} B/s", url],
                       input=f'header = "Authorization: Bearer {token}"\n', text=True, capture_output=True)
    print("  ", p.name, r.stdout, r.stderr.strip(), flush=True)
    return r.returncode == 0 and r.stdout.startswith("20")


def main(token: str, reserve: bool = False) -> None:
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {token}"
    s.headers["Accept"] = "application/vnd.inveniordm.v1+json"     # the default reply is Zenodo's older format

    def call(method, path, ok=(200, 201, 202), **kw):
        if "/files" in path:
            kw["headers"] = {"Accept": "application/json"} | kw.get("headers", {})
        r = s.request(method, API + path, timeout=kw.pop("timeout", 120), **kw)
        if r.status_code not in ok:
            sys.exit(f"{method} {path}: {r.status_code} {r.text[:800]}")
        return r.json() if r.text else {}

    state = json.loads(STATE.read_text()) if STATE.is_file() else {}
    body = lambda k, d: {"access": {"record": "public", "files": "public"}, "files": {"enabled": True},
                         "metadata": metadata(k, d)}
    dois = {k: v["doi"] for k, v in state.items() if "doi" in v}
    for k in SETS:
        if k not in state:
            state[k] = {"id": call("POST", "/records", json=body(k, dois))["id"]}
            STATE.write_text(json.dumps(state, indent=1))
        if "doi" not in state[k]:
            i = state[k]["id"]
            d = call("GET", f"/records/{i}/draft")
            if "doi" not in d.get("pids", {}):
                d = call("POST", f"/records/{i}/draft/pids/doi")
            state[k]["doi"] = d["pids"]["doi"]["identifier"]
            STATE.write_text(json.dumps(state, indent=1))
        dois[k] = state[k]["doi"]
        print(k, "draft", state[k]["id"], "DOI", dois[k], flush=True)
    if reserve:
        return
    for k, (zipname, _) in SETS.items():
        i = state[k]["id"]
        for p in (REL / zipname, REL / "infographics" / PICTURE[k]):
            name, want = p.name, "md5:" + md5(p)
            have = {e["key"]: e for e in call("GET", f"/records/{i}/draft/files").get("entries", [])}
            if have.get(name, {}).get("checksum") != want or have[name].get("status") != "completed":
                for attempt in range(1, 6):
                    if name in {e["key"] for e in call("GET", f"/records/{i}/draft/files").get("entries", [])}:
                        call("DELETE", f"/records/{i}/draft/files/{name}", ok=(200, 204))
                    call("POST", f"/records/{i}/draft/files", json=[{"key": name}])
                    if put(token, f"{API}/records/{i}/draft/files/{name}/content", p):
                        break
                    print(k, "attempt", attempt, "failed", flush=True)
                    time.sleep(30)
                else:
                    sys.exit(f"{name}: upload failed five times")
                call("POST", f"/records/{i}/draft/files/{name}/commit", timeout=1800)
            e = call("GET", f"/records/{i}/draft/files/{name}")
            assert e["checksum"] == want and e["size"] == p.stat().st_size, e
        cur = call("GET", f"/records/{i}/draft")         # replaces any edit made to the draft on zenodo.org
        new = body(k, dois) | {"pids": cur["pids"]}
        new["files"]["default_preview"] = PICTURE[k]
        print(k, "metadata errors:", call("PUT", f"/records/{i}/draft", json=new).get("errors") or "none", flush=True)
        d = call("GET", f"/records/{i}/draft")
        print(k, "files", sorted(d["files"]["entries"]), "checksums match; preview:", d["files"].get("default_preview"), "| published:", d["is_published"],
              "| licences", [x["id"] for x in d["metadata"]["rights"]],
              "| related", len(d["metadata"]["related_identifiers"]), "|", f"https://zenodo.org/uploads/{i}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).read_text().strip(), "reserve" in sys.argv[2:])
