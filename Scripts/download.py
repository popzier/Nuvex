#!/usr/bin/env python3
"""Download pinned GGUF files in resumable blocks. Needs only Python 3 and curl."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
catalog = {item["id"]: item for item in json.loads((ROOT / "Core/Resources/Weights.json").read_text())}
block = 32 * 1024**2


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(data)
    return digest.hexdigest()


def read_headers(stream, first, last, total):
    """curl --include emits a header block per redirect, then the final payload."""
    while True:
        line = stream.readline(8192)
        match = re.match(rb"HTTP/\S+ (\d{3})(?:\s|$)", line)
        if not match:
            raise ValueError("未收到 HTTP 响应")
        code = int(match[1])
        headers = http.client.parse_headers(stream)
        if 100 <= code < 200 or code in (301, 302, 303, 307, 308):
            continue
        if code != 206:
            raise ValueError(f"需要 HTTP 206，收到 {code}")
        expected = f"bytes {first}-{last}/{total}"
        if headers.get_all("Content-Range") != [expected]:
            raise ValueError(f"Content-Range 与请求不符，应为 {expected}")
        if headers.get_all("Content-Length") not in (None, [str(last - first + 1)]):
            raise ValueError("Content-Length 与请求不符")
        if headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("响应包含意外的内容编码")
        return


def resume_chunk(item, tmp, offset, length, stopping):
    # The old downloader may have left a complete .chunk without a marker.
    # Recheck its last byte with a 206 request before committing that chunk.
    have = tmp.stat().st_size if tmp.exists() else 0
    if have > length:
        tmp.unlink()
        have = 0
    have = min(have, length - 1)
    first, last = offset + have, offset + length - 1
    command = [
        "curl", "--disable", "--silent", "--show-error", "--fail", "--location",
        "--proto", "=https", "--proto-redir", "=https", "--globoff",
        "--include", "--suppress-connect-headers", "--header", "Accept-Encoding: identity",
        "--connect-timeout", "30", "--max-time", "1800", "--speed-time", "120", "--speed-limit", "512",
        # curl also checks the redirect response size, even for a one-byte range.
        "--max-filesize", str(max(65536, length - have)), "--range", f"{first}-{last}", item["url"]
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            read_headers(proc.stdout, first, last, item["bytes"])
            with tmp.open("r+b" if tmp.exists() else "wb") as chunk:
                chunk.seek(have)
                chunk.truncate()
                while not stopping.is_set():
                    data = proc.stdout.read1(256 * 1024)
                    if not data:
                        break
                    if chunk.tell() + len(data) > length:
                        chunk.truncate(have)
                        raise ValueError("下载分段超出预期长度")
                    chunk.write(data)
                if stopping.is_set():
                    raise concurrent.futures.CancelledError()
                status = proc.wait()
                if status or chunk.tell() != length:
                    raise ValueError(f"分段传输中断（curl {status}）")
        finally:
            if proc.poll() is None:
                proc.kill()


def fetch(item, folder, jobs):
    dest = folder / item["name"]
    if dest.exists():
        if sha256(dest) != item["sha256"]:
            raise ValueError(f"已有同名文件且校验失败，未覆盖 {dest}")
        print(f"已校验 {dest}")
        return
    parts = folder / ("." + dest.name + ".parts")
    parts.mkdir(exist_ok=True)
    total = item["bytes"]
    chunks = list(range(0, total, block))
    partial = parts / "data"
    if not partial.exists() and shutil.disk_usage(folder).free < total + (jobs + 1) * block:
        raise OSError("存储空间不足")
    start = time.monotonic()
    done = 0
    stopping = threading.Event()
    print(f"{dest}  {total/1e9:.2f} GB", flush=True)

    with partial.open("r+b" if partial.exists() else "w+b") as out:
        if partial.stat().st_size > total:
            out.truncate(total)

        def download(offset):
            length = min(block, total - offset)
            marker = parts / str(offset)
            if marker.exists() and partial.stat().st_size >= offset + length:
                return 0
            tmp = marker.with_suffix(".chunk")
            initial = tmp.stat().st_size if tmp.exists() else 0
            for retry in range(6):
                if stopping.is_set():
                    raise concurrent.futures.CancelledError()
                try:
                    resume_chunk(item, tmp, offset, length, stopping)
                    break
                except (ValueError, http.client.HTTPException) as error:
                    if retry == 5:
                        raise OSError(f"获取分块失败 {offset}（{error}），重新运行即可续传") from error
                    stopping.wait(min(2**retry, 16))
            with tmp.open("rb") as source:
                pos = offset
                for data in iter(lambda: source.read(1024**2), b""):
                    if pos + len(data) > offset + length or os.pwrite(out.fileno(), data, pos) != len(data):
                        raise OSError("写入失败")
                    pos += len(data)
                if pos != offset + length:
                    raise OSError("临时分块长度错误")
            marker.touch()
            tmp.unlink()
            return length - initial if initial <= length else length

        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            tasks = [pool.submit(download, offset) for offset in chunks]
            try:
                for index, future in enumerate(concurrent.futures.as_completed(tasks), 1):
                    done += future.result()
                    print(f"{index}/{len(chunks)}  {done/1e6/(time.monotonic()-start):.1f} MB/s", flush=True)
            finally:
                stopping.set()
                for task in tasks:
                    task.cancel()
    if partial.stat().st_size != total or sha256(partial) != item["sha256"]:
        for offset in chunks:
            (parts / str(offset)).unlink(missing_ok=True)
        raise ValueError("SHA-256 校验失败，请重新运行下载")
    partial.rename(dest)
    shutil.rmtree(parts)
    print(f"SHA-256 校验成功 {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=catalog)
    parser.add_argument("--output", type=Path, default=ROOT / "Models")
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=6)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for file in catalog[args.model]["files"]:
        fetch(file, args.output, args.jobs)
