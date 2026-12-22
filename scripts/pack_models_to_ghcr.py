#!/usr/bin/env python3
"""
Streaming OCI layer packer for GitHub Container Registry (GHCR).

Appends large Hugging Face model weights directly onto an existing runtime image
(e.g. ghcr.io/<owner>/quvirl-qwen4-engine:runtime) WITHOUT needing 130+ GB local disk
and WITHOUT using Google Cloud Build.

How it works:
  1. Fetches the runtime image manifest + config from GHCR.
  2. Downloads each Hugging Face model repository in bounded batches (<= 3.0 GB raw/layer).
  3. Builds a deterministic tar archive mapped under /models/<dir_name>/..., pipes through
     gzip (pigz -1 if installed, else Python zlib level 1) while simultaneously computing:
       - uncompressed diff_id (sha256 of .tar)
       - compressed layer digest (sha256 of .tar.gz) & byte size
  4. Checks HEAD /blobs/<digest> (skips upload on cache hit / resume!).
  5. Uploads each compressed layer in 64 MiB PATCH chunks, then deletes all temp files
     before downloading the next batch (peak runner disk < 9 GB!).
  6. Appends layers & diff_ids to the image config, uploads the config, and PUTs final
     tags (:qwen4-35b-a3b-fp8 and :latest).
"""
import argparse
import base64
import concurrent.futures
import copy
import datetime
import gzip
import hashlib
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


MODELS_SPEC = [
    # Pack smallest models first so POST -> PATCH -> PUT commit is validated in seconds!
    {
        "repo_id": "facebook/wav2vec2-base-960h",
        "dest_dir": "wav2vec2-base-960h",
        "skip_files": {"pytorch_model.bin", "tf_model.h5"},
    },
    {
        "repo_id": "openai/whisper-large-v3-turbo",
        "dest_dir": "whisper-large-v3-turbo",
        "skip_files": set(),
    },
    {
        "repo_id": "Qwen/Qwen4-35B-A3B-FP8",
        "dest_dir": "Qwen4-35B-A3B-FP8",
        "skip_files": set(),
    },
]

MAX_LAYER_RAW_BYTES = int(3.0 * 1024 * 1024 * 1024)  # Flush layer at ~3.0 GB raw (always < 4 GiB compressed)
UPLOAD_CHUNK_BYTES = 4000 * 1024  # Strictly under GHCR's 4.00 MiB PATCH body limit


class GHCRClient:
    def __init__(self, repository: str, username: str, password: str):
        self.repository = repository.lower().strip("/")
        self.username = username
        self.password = password
        self._token_lock = threading.Lock()
        self.token = self._fetch_token()

    def _refresh_token(self) -> str:
        with self._token_lock:
            self.token = self._fetch_token()
            return self.token

    def _fetch_token(self) -> str:
        url = f"https://ghcr.io/token?service=ghcr.io&scope=repository:{self.repository}:pull,push"
        req = urllib.request.Request(url)
        if self.username and self.password:
            creds = base64.b64encode(f"{self.username}:{self.password}".encode()).decode()
            req.add_header("Authorization", f"Basic {creds}")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())["token"]

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {"Authorization": f"Bearer {self.token}", "User-Agent": "quvirl-oci-packer/1.0"}
        if extra:
            h.update(extra)
        return h

    def _retry(self, fn, label: str, attempts: int = 5):
        for i in range(1, attempts + 1):
            try:
                return fn()
            except urllib.error.HTTPError as e:
                if e.code == 401 and i < attempts:
                    print(f"  [GHCR] 401 on {label}, refreshing bearer token...", flush=True)
                    self._refresh_token()
                    continue
                body = ""
                try:
                    body = e.read().decode("utf-8", "replace")[:400]
                except Exception:
                    pass
                print(f"  [GHCR] HTTP {e.code} on {label} (attempt {i}/{attempts}): {body}", flush=True)
                if e.code in (400, 403, 404) and i == attempts:
                    raise
                if i == attempts:
                    raise
                time.sleep(min(30, 3 * i))
            except Exception as e:
                print(f"  [GHCR] Error on {label} (attempt {i}/{attempts}): {e}", flush=True)
                if i == attempts:
                    raise
                time.sleep(min(30, 3 * i))

    def get_manifest(self, ref: str) -> Tuple[dict, str]:
        accept = ", ".join([
            "application/vnd.oci.image.manifest.v1+json",
            "application/vnd.docker.distribution.manifest.v2+json",
            "application/vnd.oci.image.index.v1+json",
            "application/vnd.docker.distribution.manifest.list.v2+json",
        ])

        def _do():
            req = urllib.request.Request(
                f"https://ghcr.io/v2/{self.repository}/manifests/{ref}",
                headers=self._headers({"Accept": accept}),
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode()), resp.headers.get("Content-Type", "")

        manifest, ctype = self._retry(_do, f"GET manifest {ref}")
        if "manifests" in manifest:
            amd = [
                m for m in manifest["manifests"]
                if m.get("platform", {}).get("architecture") == "amd64"
                and m.get("platform", {}).get("os") == "linux"
            ]
            if not amd:
                raise RuntimeError(f"No linux/amd64 manifest in index for {ref}")
            return self.get_manifest(amd[0]["digest"])
        return manifest, manifest.get("mediaType") or ctype

    def get_blob_json(self, digest: str) -> dict:
        def _do():
            req = urllib.request.Request(
                f"https://ghcr.io/v2/{self.repository}/blobs/{digest}",
                headers=self._headers(),
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode())

        return self._retry(_do, f"GET blob {digest[:19]}")

    def blob_exists(self, digest: str) -> bool:
        req = urllib.request.Request(
            f"https://ghcr.io/v2/{self.repository}/blobs/{digest}",
            headers=self._headers(),
            method="HEAD",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status == 200
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            if e.code == 401:
                self._refresh_token()
                return self.blob_exists(digest)
            return False

    def upload_blob_bytes(self, data: bytes, digest: str):
        if self.blob_exists(digest):
            print(f"  [GHCR] Blob already exists: {digest[:19]} ({len(data)/1e6:.1f} MB)", flush=True)
            return
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(data)
            tmp_path = Path(tf.name)
        try:
            self.upload_blob_file(tmp_path, digest, len(data))
        finally:
            tmp_path.unlink(missing_ok=True)

    def _abs_url(self, location: str) -> str:
        if location.startswith("http://") or location.startswith("https://"):
            return location
        return f"https://ghcr.io{location}"

    def upload_blob_file(self, path: Path, digest: str, size: int):
        if self.blob_exists(digest):
            print(f"  [GHCR] Blob HIT (skipped upload): {digest[:19]} ({size/(1024**3):.2f} GiB)", flush=True)
            return

        def _full_upload():
            # 1. Initiate upload session
            init_req = urllib.request.Request(
                f"https://ghcr.io/v2/{self.repository}/blobs/uploads/",
                data=b"",
                headers=self._headers({"Content-Length": "0"}),
                method="POST",
            )
            with urllib.request.urlopen(init_req, timeout=60) as resp:
                loc = self._abs_url(resp.headers["Location"])

            # 2. Stream PATCH chunks (<= 4.00 MiB each per GHCR limit) over persistent HTTP/1.1 keep-alive
            offset = 0
            t0 = time.time()
            last_log_bytes = 0
            conn = None
            conn_host = None
            try:
                with open(path, "rb") as f:
                    while offset < size:
                        chunk = f.read(UPLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        end_byte = offset + len(chunk) - 1
                        parsed = urllib.parse.urlsplit(loc)
                        target_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")

                        for c_try in range(1, 5):
                            try:
                                if conn is None or conn_host != parsed.netloc:
                                    if conn is not None:
                                        try:
                                            conn.close()
                                        except Exception:
                                            pass
                                    conn = http.client.HTTPSConnection(parsed.netloc, timeout=120)
                                    conn_host = parsed.netloc
                                headers = self._headers({
                                    "Content-Type": "application/octet-stream",
                                    "Content-Length": str(len(chunk)),
                                    "Content-Range": f"{offset}-{end_byte}",
                                    "Connection": "keep-alive",
                                })
                                conn.request("PATCH", target_path, body=chunk, headers=headers)
                                resp = conn.getresponse()
                                body = resp.read()
                                if resp.status == 401 and c_try < 4:
                                    self._refresh_token()
                                    continue
                                if resp.status not in (200, 202, 204):
                                    raise RuntimeError(f"PATCH HTTP {resp.status} at {offset}-{end_byte}: {body.decode('utf-8','replace')[:300]}")
                                next_loc = resp.getheader("Location")
                                if next_loc:
                                    loc = self._abs_url(next_loc)
                                break
                            except Exception as pe:
                                try:
                                    conn.close()
                                except Exception:
                                    pass
                                conn = None
                                if c_try == 4:
                                    raise
                                print(f"    -> chunk retry {c_try}/4 at {offset/(1024**2):.0f} MiB: {pe}", flush=True)
                                time.sleep(2 * c_try)

                        offset += len(chunk)
                        if offset - last_log_bytes >= 128 * 1024 * 1024 or offset >= size:
                            last_log_bytes = offset
                            pct = (offset / max(1, size)) * 100.0
                            mbps = (offset / (1024 * 1024)) / max(0.001, time.time() - t0)
                            print(f"    -> uploaded {pct:5.1f}% ({offset/(1024**2):.0f}/{size/(1024**2):.0f} MiB, {mbps:.1f} MiB/s)", flush=True)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

            # 3. Commit upload over clean http.client (prevents urllib from injecting default Content-Type)
            sep = "&" if "?" in loc else "?"
            put_url = f"{loc}{sep}digest={urllib.parse.quote(digest, safe=':')}"
            parsed_put = urllib.parse.urlsplit(put_url)
            put_path = parsed_put.path + (f"?{parsed_put.query}" if parsed_put.query else "")
            put_conn = http.client.HTTPSConnection(parsed_put.netloc, timeout=120)
            try:
                put_conn.request(
                    "PUT",
                    put_path,
                    body=b"",
                    headers=self._headers({
                        "Content-Type": "application/octet-stream",
                        "Content-Length": "0",
                    }),
                )
                put_resp = put_conn.getresponse()
                put_body = put_resp.read().decode("utf-8", "replace")
                if put_resp.status not in (200, 201, 202):
                    raise RuntimeError(f"PUT commit HTTP {put_resp.status}: {put_body[:300]}")
            finally:
                put_conn.close()

        self._retry(_full_upload, f"UPLOAD blob {digest[:19]}", attempts=4)
        print(f"  [GHCR] Uploaded blob {digest[:19]} ({size/(1024**3):.2f} GiB)", flush=True)

    def put_manifest(self, tag: str, manifest: dict, media_type: str):
        body = json.dumps(manifest, indent=2).encode("utf-8")

        def _do():
            req = urllib.request.Request(
                f"https://ghcr.io/v2/{self.repository}/manifests/{tag}",
                data=body,
                headers=self._headers({
                    "Content-Type": media_type,
                    "Content-Length": str(len(body)),
                }),
                method="PUT",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.headers.get("Docker-Content-Digest", "")

        dg = self._retry(_do, f"PUT manifest {tag}")
        print(f"[GHCR] Pushed tag :{tag} -> {dg}", flush=True)


def list_hf_files(repo_id: str, skip_files: set, hf_token: Optional[str]) -> List[Tuple[str, int]]:
    headers = {"User-Agent": "quvirl-oci-packer/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo_id}?blobs=true", headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode())
    files = []
    for s in data.get("siblings", []):
        name = s["rfilename"]
        if name in skip_files or name.startswith(".git"):
            continue
        files.append((name, int(s.get("size") or 0)))
    # Put small metadata files first, then shards in sorted order
    files.sort(key=lambda x: (1 if x[0].endswith(".safetensors") else 0, x[0]))
    return files


def download_hf_file(repo_id: str, rfilename: str, dest_path: Path, hf_token: Optional[str]):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    quoted = urllib.parse.quote(rfilename, safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{quoted}"
    headers = {"User-Agent": "quvirl-oci-packer/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    for attempt in range(1, 5):
        try:
            t0 = time.time()
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=300) as resp, open(dest_path, "wb") as out:
                total = 0
                while True:
                    buf = resp.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
                    total += len(buf)
            mbps = (total / (1024 * 1024)) / max(0.001, time.time() - t0)
            print(f"    downloaded {rfilename} ({total/(1024**2):.1f} MiB at {mbps:.1f} MiB/s)", flush=True)
            return
        except Exception as e:
            print(f"    retry {attempt}/4 downloading {rfilename}: {e}", flush=True)
            dest_path.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(5 * attempt)


def build_tar_gz_layer(staging_root: Path, out_tgz: Path, dest_dir: str, rel_files: List[str]) -> Tuple[str, str, int]:
    """Build tar.gz layer from staging_root/rel_files mapped under models/<dest_dir>/.

    Returns (diff_id_uncompressed, digest_compressed, size_compressed).
    Uses pigz -1 if present for multi-core speed; falls back to Python gzip level 1.
    """
    raw_sha = hashlib.sha256()
    gz_sha = hashlib.sha256()

    def _add_entries(tf: tarfile.TarFile):
        # Ensure parent directory entries exist cleanly
        created_dirs = set()
        for d in ["models", f"models/{dest_dir}"]:
            ti = tarfile.TarInfo(name=d)
            ti.type = tarfile.DIRTYPE
            ti.mode = 0o755
            ti.uid = 0
            ti.gid = 0
            ti.mtime = 0
            tf.addfile(ti)
            created_dirs.add(d)

        for rel in sorted(rel_files):
            full_path = staging_root / rel
            arc_name = f"models/{dest_dir}/{rel}"
            parent = str(Path(arc_name).parent).replace("\\", "/")
            parts = parent.split("/")
            cur = ""
            for p in parts:
                cur = f"{cur}/{p}" if cur else p
                if cur not in created_dirs:
                    di = tarfile.TarInfo(name=cur)
                    di.type = tarfile.DIRTYPE
                    di.mode = 0o755
                    di.uid = 0
                    di.gid = 0
                    di.mtime = 0
                    tf.addfile(di)
                    created_dirs.add(cur)

            st = full_path.stat()
            ti = tarfile.TarInfo(name=arc_name)
            ti.size = st.st_size
            ti.mode = 0o644
            ti.uid = 0
            ti.gid = 0
            ti.mtime = 0
            with open(full_path, "rb") as f:
                tf.addfile(ti, fileobj=f)

    class HashingWriter:
        def __init__(self, target, hasher):
            self.target = target
            self.hasher = hasher
            self.written = 0

        def write(self, b: bytes) -> int:
            self.hasher.update(b)
            self.written += len(b)
            self.target.write(b)
            return len(b)

        def flush(self):
            self.target.flush()

    pigz = shutil.which("pigz")
    if pigz:
        with open(out_tgz, "wb") as raw_out:
            proc = subprocess.Popen([pigz, "-1", "-c"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

            def _drain():
                assert proc.stdout is not None
                while True:
                    b = proc.stdout.read(4 * 1024 * 1024)
                    if not b:
                        break
                    gz_sha.update(b)
                    raw_out.write(b)

            import threading
            t = threading.Thread(target=_drain, daemon=True)
            t.start()
            assert proc.stdin is not None
            hw = HashingWriter(proc.stdin, raw_sha)
            with tarfile.open(fileobj=hw, mode="w|", format=tarfile.PAX_FORMAT) as tf:
                _add_entries(tf)
            proc.stdin.close()
            t.join()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"pigz failed with exit code {rc}")
    else:
        with open(out_tgz, "wb") as raw_out:
            hw_gz = HashingWriter(raw_out, gz_sha)
            with gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=hw_gz, mtime=0) as gzf:
                hw_raw = HashingWriter(gzf, raw_sha)
                with tarfile.open(fileobj=hw_raw, mode="w|", format=tarfile.PAX_FORMAT) as tf:
                    _add_entries(tf)

    comp_size = out_tgz.stat().st_size
    return f"sha256:{raw_sha.hexdigest()}", f"sha256:{gz_sha.hexdigest()}", comp_size


def batch_files(files: List[Tuple[str, int]], max_bytes: int) -> List[List[Tuple[str, int]]]:
    batches: List[List[Tuple[str, int]]] = []
    cur: List[Tuple[str, int]] = []
    cur_sz = 0
    for name, sz in files:
        if cur and (cur_sz + sz > max_bytes):
            batches.append(cur)
            cur = []
            cur_sz = 0
        cur.append((name, sz))
        cur_sz += sz
    if cur:
        batches.append(cur)
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repository", required=True, help="owner/package (e.g. ayazzxcs/quvirl-qwen4-engine)")
    ap.add_argument("--base-tag", default="runtime")
    ap.add_argument("--target-tags", nargs="+", default=["qwen4-35b-a3b-fp8", "latest"])
    args = ap.parse_args()

    username = os.getenv("GHCR_USERNAME") or os.getenv("GITHUB_ACTOR") or ""
    password = os.getenv("GHCR_TOKEN") or os.getenv("GITHUB_TOKEN") or ""
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None
    if not password:
        raise RuntimeError("GITHUB_TOKEN or GHCR_TOKEN is required.")

    client = GHCRClient(args.repository, username, password)
    print(f"[Packer] Fetching base manifest ghcr.io/{args.repository.lower()}:{args.base_tag}...", flush=True)
    base_manifest, base_media_type = client.get_manifest(args.base_tag)
    base_cfg_desc = base_manifest["config"]
    base_cfg = client.get_blob_json(base_cfg_desc["digest"])

    is_oci = "oci" in (base_media_type or "")
    layer_media_type = (
        "application/vnd.oci.image.layer.v1.tar+gzip"
        if is_oci
        else "application/vnd.docker.image.rootfs.diff.tar.gzip"
    )
    cfg_media_type = (
        "application/vnd.oci.image.config.v1+json"
        if is_oci
        else "application/vnd.docker.container.image.v1+json"
    )
    manifest_media_type = (
        "application/vnd.oci.image.manifest.v1+json"
        if is_oci
        else "application/vnd.docker.distribution.manifest.v2+json"
    )

    new_manifest = copy.deepcopy(base_manifest)
    new_cfg = copy.deepcopy(base_cfg)
    new_cfg.setdefault("rootfs", {"type": "layers", "diff_ids": []})
    new_cfg.setdefault("history", [])
    print(f"[Packer] Base has {len(new_manifest['layers'])} layers (mediaType={base_media_type}).", flush=True)

    work_dir = Path(tempfile.mkdtemp(prefix="oci_model_pack_"))
    workers = max(1, min(6, int(os.getenv("PACK_WORKERS", "4"))))
    try:
        tasks = []
        for spec in MODELS_SPEC:
            repo_id = spec["repo_id"]
            dest_dir = spec["dest_dir"]
            files = list_hf_files(repo_id, spec["skip_files"], hf_token)
            batches = batch_files(files, MAX_LAYER_RAW_BYTES)
            total_gb = sum(sz for _, sz in files) / (1024**3)
            print(f"\n=== Queued {repo_id} -> /models/{dest_dir} ({len(files)} files, {total_gb:.2f} GiB, {len(batches)} layers) ===", flush=True)
            for b_idx, batch in enumerate(batches, 1):
                tasks.append((len(tasks), repo_id, dest_dir, b_idx, len(batches), batch))

        print(f"\n[Packer] Running {len(tasks)} layer jobs across {workers} concurrent workers...", flush=True)
        results = [None] * len(tasks)
        done_count = 0
        done_lock = threading.Lock()

        def _run_layer(task):
            nonlocal done_count
            global_idx, repo_id, dest_dir, b_idx, b_total, batch = task
            tag = f"[{dest_dir} {b_idx}/{b_total}]"
            b_gb = sum(sz for _, sz in batch) / (1024**3)
            print(f"\n{tag} Starting ({len(batch)} files, {b_gb:.2f} GiB raw)", flush=True)
            staging = work_dir / f"stage_{global_idx:03d}"
            out_tgz = work_dir / f"layer_{global_idx:03d}.tar.gz"
            shutil.rmtree(staging, ignore_errors=True)
            out_tgz.unlink(missing_ok=True)
            try:
                rel_names = []
                for rname, _ in batch:
                    download_hf_file(repo_id, rname, staging / rname, hf_token)
                    rel_names.append(rname)

                print(f"{tag} Packing tar.gz (pigz={'yes' if shutil.which('pigz') else 'no'})...", flush=True)
                diff_id, comp_digest, comp_size = build_tar_gz_layer(staging, out_tgz, dest_dir, rel_names)
                shutil.rmtree(staging, ignore_errors=True)

                client.upload_blob_file(out_tgz, comp_digest, comp_size)
                with done_lock:
                    done_count += 1
                    print(f"{tag} DONE ({done_count}/{len(tasks)} layers complete, {comp_size/(1024**3):.2f} GiB)", flush=True)
                return (
                    global_idx,
                    {
                        "mediaType": layer_media_type,
                        "size": comp_size,
                        "digest": comp_digest,
                    },
                    diff_id,
                    {
                        "created": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
                        "created_by": f"oci-pack {repo_id} batch {b_idx}/{b_total} -> /models/{dest_dir}",
                    },
                )
            finally:
                shutil.rmtree(staging, ignore_errors=True)
                out_tgz.unlink(missing_ok=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_layer, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futs):
                g_idx, l_desc, diff_id, hist = fut.result()
                results[g_idx] = (l_desc, diff_id, hist)

        for l_desc, diff_id, hist in results:
            new_manifest["layers"].append(l_desc)
            new_cfg["rootfs"]["diff_ids"].append(diff_id)
            new_cfg["history"].append(hist)

        # Upload updated image config
        cfg_bytes = json.dumps(new_cfg, separators=(",", ":")).encode("utf-8")
        cfg_digest = f"sha256:{hashlib.sha256(cfg_bytes).hexdigest()}"
        client.upload_blob_bytes(cfg_bytes, cfg_digest)
        new_manifest["config"] = {
            "mediaType": cfg_media_type,
            "size": len(cfg_bytes),
            "digest": cfg_digest,
        }
        new_manifest["mediaType"] = manifest_media_type

        total_layers = len(new_manifest["layers"])
        total_comp_gb = sum(l["size"] for l in new_manifest["layers"]) / (1024**3)
        print(f"\n[Packer] Final image: {total_layers} layers, {total_comp_gb:.2f} GiB compressed.", flush=True)
        for tag in args.target_tags:
            client.put_manifest(tag, new_manifest, manifest_media_type)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
