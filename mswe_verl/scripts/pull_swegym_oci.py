#!/usr/bin/env python3
"""Download SWE-Gym docker images into a deduplicated OCI layout.

Images live at docker.io/xingyaoww/sweb.eval.x86_64.<instance_id with __ -> _s_>:latest.
Docker Hub is unreachable from this host; docker.1panel.live mirrors it.

Layout: <out>/oci/{oci-layout,index.json,blobs/sha256/*}
Shared layers are stored once (5304 unique blobs, ~2.9 TB for 2401 images).

Resume-safe: re-running skips blobs already present with the right size.
"""

import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

OUT = "/sharedata/djx_oss/data/SWE-Gym/oci"
BLOBS = os.path.join(OUT, "blobs", "sha256")
INDEX = os.path.join(OUT, "index.json")
STATE = "/sharedata/djx_oss/data/SWE-Gym/oci_state.jsonl"
LAYERS_JSONL = "/sharedata/djx_oss/data/SWE-Gym/image_layers.jsonl"
LOG = "/sharedata/djx_oss/data/SWE-Gym/oci_download.log"

HOSTS = ["docker.1panel.live", "docker.1ms.run", "docker.imgdb.de"]
ACCEPT = ",".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
])

WORKERS = int(os.environ.get("WORKERS", "128"))
MANIFEST_WORKERS = int(os.environ.get("MANIFEST_WORKERS", "12"))

_lock = threading.Lock()
_done_bytes = 0
_missing = 0
_failed = 0
_blob_repo = {}


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def blob_path(digest):
    return os.path.join(BLOBS, digest.split(":", 1)[1])


def have_blob(digest, size):
    try:
        return os.path.getsize(blob_path(digest)) == size
    except OSError:
        return False


def save_blob_bytes(body):
    digest = "sha256:" + hashlib.sha256(body).hexdigest()
    p = blob_path(digest)
    if not os.path.exists(p):
        with open(p + ".tmp", "wb") as f:
            f.write(body)
        os.replace(p + ".tmp", p)
    return digest, len(body)


def api_get(repo, url, stream=False, extra_headers=None):
    last = None
    for attempt in range(8):
        host = HOSTS[0] if attempt < 6 else HOSTS[1]
        try:
            h = {"Accept": ACCEPT}
            if extra_headers:
                h.update(extra_headers)
            r = requests.get(f"https://{host}/v2/{repo}/{url}",
                             headers=h, timeout=(20, 90),
                             stream=stream)
            if r.status_code == 200:
                return r
            r.close()
            last = r.status_code
            if r.status_code in (403, 404):
                return last
        except Exception as e:
            last = type(e).__name__
        time.sleep(min(60, 3 * (attempt + 1)) + random.random() * 3)
    return last


def fetch_image_manifest(repo):
    """Return (child_digest, child_size, child_mediatype, layer_list) or None."""
    r = api_get(repo, "manifests/latest")
    if not isinstance(r, requests.Response):
        return None, r
    try:
        body = r.content
        ctype = r.headers.get("content-type", "").split(";")[0].strip()
        d = json.loads(body)
        if "manifests" in d:
            amd = [x for x in d["manifests"]
                   if x.get("platform", {}).get("architecture") == "amd64"
                   and x.get("platform", {}).get("os") == "linux"]
            if not amd:
                return None, "no-amd64"
            child = amd[0]
            r2 = api_get(repo, f"manifests/{child['digest']}")
            if not isinstance(r2, requests.Response):
                return None, r2
            cbody = r2.content
            cd = json.loads(cbody)
            return {
                "digest": save_blob_bytes(cbody)[0],
                "size": len(cbody),
                "mediaType": r2.headers.get("content-type", "").split(";")[0].strip()
                             or child.get("mediaType"),
                "layers": [[l["digest"], l["size"]] for l in cd.get("layers", [])],
                "config": cd.get("config", {}).get("digest"),
                "config_size": cd.get("config", {}).get("size", 0),
            }, None
        return {
            "digest": save_blob_bytes(body)[0],
            "size": len(body),
            "mediaType": ctype or "application/vnd.docker.distribution.manifest.v2+json",
            "layers": [[l["digest"], l["size"]] for l in d.get("layers", [])],
            "config": d.get("config", {}).get("digest"),
            "config_size": d.get("config", {}).get("size", 0),
        }, None
    finally:
        r.close()


def download_blob(digest, size, repo):
    """Download with HTTP Range resume: .part file survives timeouts/retries."""
    global _done_bytes, _missing, _failed
    path = blob_path(digest)
    if have_blob(digest, size):
        return True
    tmp = path + ".part"
    for attempt in range(40):
        try:
            start = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            if start > size:
                os.truncate(tmp, 0)
                start = 0
            if start == size:
                break
            hdrs = {"Range": f"bytes={start}-"} if start else {}
            r = api_get(repo, f"blobs/{digest}", stream=True, extra_headers=hdrs)
            if not isinstance(r, requests.Response):
                if r in (403, 404):
                    with _lock:
                        _missing += 1
                    return False
                continue
            if start and r.status_code != 206:
                # server ignored Range -> restart blob
                r.close()
                os.truncate(tmp, 0)
                start = 0
                continue
            got = 0
            with open(tmp, "ab" if start else "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
            r.close()
            if os.path.getsize(tmp) == size:
                break
        except Exception:
            try:
                r.close()
            except Exception:
                pass
            time.sleep(min(30, 2 + attempt) + random.random() * 2)
    else:
        with _lock:
            _failed += 1
        return False
    if os.path.exists(tmp) and os.path.getsize(tmp) == size:
        os.replace(tmp, path)
        with _lock:
            _done_bytes += size
        return True
    with _lock:
        _failed += 1
    return False


def main():
    os.makedirs(BLOBS, exist_ok=True)
    # clean stale .part<tid> files from the old non-resumable version
    for f in os.listdir(BLOBS):
        m = re.match(r"^[0-9a-f]{64}\.part\d+$", f)
        if m:
            try:
                os.unlink(os.path.join(BLOBS, f))
            except OSError:
                pass
    rows = [json.loads(l) for l in open(LAYERS_JSONL)]
    log(f"images: {len(rows)} download_workers={WORKERS}")

    state = {}
    if os.path.exists(STATE):
        for line in open(STATE):
            x = json.loads(line)
            state[x["instance_id"]] = x
        log(f"resume: {len(state)} manifests known")

    todo = [r for r in rows if r["instance_id"] not in state]
    t0 = time.time()
    sf = open(STATE, "a")
    with ThreadPoolExecutor(MANIFEST_WORKERS) as ex:
        futs = {ex.submit(fetch_image_manifest, r["repo"]): r for r in todo}
        for n, (fut, r) in enumerate(futs.items(), 1):
            m, err = fut.result()
            if m is None:
                log(f"manifest failed {r['instance_id']}: {err}")
                continue
            rec = {"instance_id": r["instance_id"], "repo": r["repo"], **m}
            state[r["instance_id"]] = rec
            sf.write(json.dumps(rec) + "\n")
            if n % 200 == 0:
                sf.flush()
                log(f"manifests {n}/{len(todo)}")
    sf.close()
    log(f"manifest phase done in {time.time()-t0:.0f}s (total {len(state)})")

    entries = []
    jobs = {}
    for iid, m in sorted(state.items()):
        entries.append({
            "mediaType": m["mediaType"],
            "digest": m["digest"],
            "size": m["size"],
            "annotations": {"org.opencontainers.image.ref.name": iid},
            "platform": {"architecture": "amd64", "os": "linux"},
        })
        for digest, size in m["layers"]:
            jobs[digest] = (size, m["repo"])
        if m.get("config"):
            jobs[m["config"]] = (m.get("config_size", 0), m["repo"])
    with open(INDEX, "w") as f:
        json.dump({"schemaVersion": 2, "manifests": entries}, f, indent=1)

    total = sum(s for s, _ in jobs.values())
    present = sum(s for d, (s, _) in jobs.items() if have_blob(d, s))
    try:
        lite = set(json.load(open("/sharedata/djx_oss/data/SWE-Gym/lite_ids.json")))
    except Exception:
        lite = set()
    lite_blobs = set()
    for iid in lite:
        m = state.get(iid)
        if not m:
            continue
        for d, _ in m["layers"]:
            lite_blobs.add(d)
        if m.get("config"):
            lite_blobs.add(m["config"])

    remaining = [(d, s, r) for d, (s, r) in jobs.items() if not have_blob(d, s)]
    # SWE-Gym Lite (230 instances) first, big blobs first within each group
    remaining.sort(key=lambda t: (0 if t[0] in lite_blobs else 1, -t[1]))
    n_lite_left = sum(1 for d, _, _ in remaining if d in lite_blobs)
    log(f"unique blobs {len(jobs)} | total {total/1e12:.3f} TB | present {present/1e12:.3f} TB "
        f"| to fetch {len(remaining)} ({(total-present)/1e12:.3f} TB) | lite-left {n_lite_left}")

    stop_evt = threading.Event()

    def monitor():
        last_b, last_t = 0, time.time()
        while not stop_evt.wait(120):
            b, t = _done_bytes, time.time()
            inflight = sum(os.path.getsize(os.path.join(BLOBS, f))
                           for f in os.listdir(BLOBS) if f.endswith(".part"))
            rate = (b - last_b) / max(t - last_t, 1) / 1e6
            last_b, last_t = b, t
            log(f"progress {b/1e9:.1f} GB done + {inflight/1e9:.1f} GB in-flight "
                f"| {rate:.2f} MB/s | missing={_missing} failed={_failed}")

    threading.Thread(target=monitor, daemon=True).start()
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(download_blob, d, s, r) for d, s, r in remaining]
        for fut in futs:
            fut.result()
    stop_evt.set()

    log(f"DONE bytes={_done_bytes/1e12:.3f}TB missing={_missing} failed={_failed} "
        f"entries={len(entries)}")


if __name__ == "__main__":
    sys.exit(main())
