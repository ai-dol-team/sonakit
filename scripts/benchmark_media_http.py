#!/usr/bin/env python3
"""Media API benchmark; never fetches source media itself.

Example:
 python scripts/benchmark_media_http.py --case age-raw --urls /path/age.txt \
   --cache /path/cache --concurrency 1,2,4 --seconds 90 --output /path/results.jsonl

Cache files are addressed by sha256(url). Each exact URL from the list maps to
<cache>/<sha256>.bin. Populate the cache separately and verify content hashes.
Video cases use source URLs directly. Result files contain URL hashes, not URLs.
"""

import argparse
import base64
import hashlib
import json
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CASES = ("age-url", "age-raw", "age-multipart", "age-base64", "video-near", "video-random")
MIXED = "mixed"


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int((len(values) - 1) * q))], 2)


def make_payload(case, url, data):
    if case.startswith("video-"):
        body = json.dumps(
            {
                "video_url": url,
                "frame_selection_strategy": "near_start"
                if case == "video-near"
                else "random_cover",
            }
        ).encode()
        return "/api/v1/video/thumbnail", "application/json", body
    if case == "age-url":
        body = json.dumps({"source": {"type": "url", "url": url}}).encode()
        return "/api/v1/image/minors/detect", "application/json", body
    if case == "age-raw":
        return "/api/v1/image/minors/detect", "application/octet-stream", data
    if case == "age-base64":
        body = json.dumps(
            {"source": {"type": "base64", "data": base64.b64encode(data).decode()}}
        ).encode()
        return "/api/v1/image/minors/detect", "application/json", body
    boundary = "sonakit-" + uuid.uuid4().hex
    body = (
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="source.bin"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode()
        + data
        + f"\r\n--{boundary}--\r\n".encode()
    )
    return "/api/v1/image/minors/detect", "multipart/form-data; boundary=" + boundary, body


def summarize(rows, elapsed, concurrency, case):
    codes = Counter(str(r["http_status"]) if r["http_status"] else "client_error" for r in rows)
    good = [r for r in rows if r["valid"]]
    complete = [r for r in good if r.get("evaluated_person_count", 0) > 0]
    decisions = Counter(row["has_suspected_minor"] for row in good if "has_suspected_minor" in row)
    reasons = Counter(
        r.get("reason") or r.get("code") or "unspecified" for r in rows if r["http_status"] == 503
    )

    def latency(items):
        values = [r["latency_ms"] for r in items]
        return {
            "n": len(values),
            "p50_ms": quantile(values, 0.50),
            "p95_ms": quantile(values, 0.95),
            "p99_ms": quantile(values, 0.99),
            "max_ms": max(values) if values else None,
        }

    return {
        "type": "summary",
        "case": case,
        "concurrency": concurrency,
        "elapsed_s": round(elapsed, 3),
        "requests": len(rows),
        "http_status": dict(codes),
        "valid_responses": len(good),
        "evaluated_age": len(complete),
        "has_suspected_minor": dict(decisions),
        "rejection_reasons": dict(reasons),
        "valid_per_second": round(len(good) / elapsed, 3),
        "evaluated_age_per_second": round(len(complete) / elapsed, 3),
        "latency_all": latency(rows),
        "latency_valid": latency(good),
        "latency_evaluated_age": latency(complete),
    }


def run_level(args, samples, concurrency, output):
    rows = []
    lock = threading.Lock()
    stop = threading.Event()
    counter = 0
    start = time.monotonic()
    deadline = start + args.seconds
    jobs = queue.Queue(maxsize=concurrency)
    planned = 0
    dropped = 0
    scheduled_end = None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def worker():
        nonlocal counter
        while True:
            if args.rate:
                job = jobs.get()
                if job is None:
                    jobs.task_done()
                    return
                index, planned_at = job
                if stop.is_set():
                    jobs.task_done()
                    continue
            else:
                with lock:
                    if (
                        stop.is_set()
                        or time.monotonic() >= deadline
                        or (args.count and counter >= args.count)
                    ):
                        return
                    index = counter
                    counter += 1
                planned_at = time.monotonic()
            selected_case = args.case
            if selected_case == MIXED:
                age_case = CASES[(index // 2) % 4]
                video_case = CASES[4 + (index // 2) % 2]
                selected_case = age_case if (index * 37) % 100 < args.age_percent else video_case
            pool = samples["age"] if selected_case.startswith("age-") else samples["video"]
            sample = pool[index % len(pool)]
            path, content_type, body = make_payload(
                selected_case,
                sample["url"],
                sample["path"].read_bytes() if "path" in sample else None,
            )
            request_id = str(uuid.uuid4())
            req = urllib.request.Request(
                args.base_url.rstrip("/") + path,
                data=body,
                headers={"Content-Type": content_type, "X-Request-ID": request_id},
            )
            sent = time.monotonic()
            row = {
                "type": "request",
                "case": selected_case,
                "concurrency": concurrency,
                "sample_id": sample["id"],
                "request_id": request_id,
                "planned_offset_ms": round((planned_at - start) * 1000, 2),
                "started_offset_ms": round((sent - start) * 1000, 2),
                "dispatch_lag_ms": round((sent - planned_at) * 1000, 2),
                "http_status": None,
                "valid": False,
            }
            try:
                try:
                    response = opener.open(req, timeout=args.timeout)
                except urllib.error.HTTPError as exc:
                    response = exc
                with response:
                    row["http_status"] = response.status
                    content = response.read()
                    row["response_bytes"] = len(content)
                    if response.status == 200 and selected_case.startswith("video-"):
                        row["valid"] = (
                            content.startswith(b"\xff\xd8\xff")
                            and response.headers.get_content_type() == "image/jpeg"
                            and all(
                                response.headers.get(h)
                                for h in (
                                    "X-Frame-Time-Seconds",
                                    "X-Frame-Strategy",
                                    "X-Source-Duration-Seconds",
                                )
                            )
                        )
                    elif response.status == 200:
                        parsed = json.loads(content)
                        row.update(
                            has_suspected_minor=parsed.get("has_suspected_minor"),
                            evaluated_person_count=parsed.get("evaluated_person_count"),
                            age_threshold=parsed.get("age_threshold"),
                        )
                        persons = parsed.get("persons", [])
                        row["valid"] = (
                            type(parsed.get("has_suspected_minor")) is bool
                            and isinstance(parsed.get("age_threshold"), int)
                            and parsed.get("evaluated_person_count")
                            == sum(p.get("estimated_age") is not None for p in persons)
                            and parsed.get("skipped_person_count")
                            == sum(p.get("skip_reason") is not None for p in persons)
                        )
                    else:
                        try:
                            parsed = json.loads(content)
                            row.update(code=parsed.get("code"), reason=parsed.get("reason"))
                        except (ValueError, AttributeError):
                            pass
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                row["client_error"] = type(exc).__name__
            if row["http_status"] in (404, 405) or (row["http_status"] == 200 and not row["valid"]):
                stop.set()
            row["latency_ms"] = round((time.monotonic() - sent) * 1000, 2)
            with lock:
                rows.append(row)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
            if args.rate:
                jobs.task_done()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(worker) for _ in range(concurrency)]
        if args.rate:
            while True:
                planned_at = start + planned / args.rate
                if (
                    stop.is_set()
                    or planned_at >= deadline
                    or (args.count and planned >= args.count)
                ):
                    break
                delay = planned_at - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                try:
                    jobs.put_nowait((planned, planned_at))
                except queue.Full:
                    dropped += 1
                planned += 1
            scheduled_end = time.monotonic()
            for _ in range(concurrency):
                jobs.put(None)
        for future in futures:
            future.result()
    elapsed = time.monotonic() - start
    summary = summarize(rows, elapsed, concurrency, args.case)
    summary.update(
        rate=args.rate,
        planned_requests=planned if args.rate else counter,
        dropped_before_dispatch=dropped,
        drain_s=round(time.monotonic() - scheduled_end, 3) if scheduled_end else None,
    )
    output.write(json.dumps(summary, ensure_ascii=False) + "\n")
    output.flush()
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if stop.is_set():
        raise RuntimeError("Aborted: route unavailable or response contract invalid")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:62793")
    parser.add_argument("--case", required=True, choices=(*CASES, MIXED))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--urls", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--group", type=int, choices=(0, 1, 2), help="required with manifest")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--concurrency", default="1,2,4,8,16,32")
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--warmup", type=float, default=0)
    parser.add_argument(
        "--rate", type=float, default=0, help="planned requests/second; 0 is closed loop"
    )
    parser.add_argument("--age-percent", type=int, default=50, help="mixed traffic age percentage")
    parser.add_argument(
        "--count", type=int, default=0, help="maximum requests per level; 0 means unlimited"
    )
    parser.add_argument(
        "--max-requests", type=int, default=100000, help="maximum requests held per phase"
    )
    parser.add_argument("--timeout", type=float, default=75)
    parser.add_argument(
        "--output", type=Path, required=True, help="new JSONL file; never overwrites"
    )
    args = parser.parse_args()
    levels = [int(item) for item in args.concurrency.split(",")]
    if (
        not levels
        or min(levels) < 1
        or max(levels) > 1024
        or args.seconds <= 0
        or args.count < 0
        or args.max_requests < 1
        or args.timeout <= 0
        or args.warmup < 0
        or args.rate < 0
        or not 0 <= args.age_percent <= 100
    ):
        parser.error("invalid concurrency, duration, count or timeout")
    args.count = min(args.count or args.max_requests, args.max_requests)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(args.base_url.rstrip("/") + "/openapi.json", timeout=10) as response:
            paths = json.load(response)["paths"]
        required = []
        if args.case.startswith("age-") or args.case == MIXED:
            required.append("/api/v1/image/minors/detect")
        if args.case.startswith("video-") or args.case == MIXED:
            required.append("/api/v1/video/thumbnail")
        if any("post" not in paths.get(path, {}) for path in required):
            parser.error("target OpenAPI is missing required POST route(s): " + ", ".join(required))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"target OpenAPI preflight failed: {type(exc).__name__}")
    needs_cache = args.case in ("age-raw", "age-multipart", "age-base64", MIXED)
    if needs_cache and not args.cache:
        parser.error("--cache required for file inputs")
    if args.manifest:
        if args.group is None and args.case != MIXED:
            parser.error("--group required with --manifest")
        if args.case == MIXED and args.group is not None:
            parser.error("mixed case uses all groups")
        records = [
            x
            for x in json.loads(args.manifest.read_text())
            if args.case == MIXED or x["group"] == args.group
        ]
        failed = [x["id"] for x in records if x.get("status") != "ok"]
        if failed:
            parser.error(
                f"manifest contains {len(failed)} unavailable samples; resolve or filter explicitly"
            )
    else:
        if args.case == MIXED:
            parser.error("mixed case requires a manifest")
        records = [
            {"url": url, "id": hashlib.sha256(url.encode()).hexdigest()}
            for url in (line.strip() for line in args.urls.read_text().splitlines())
            if url
        ]
    if not records:
        parser.error("no samples")
    samples = []
    for record in records:
        sample = {"url": record["url"], "id": record["id"], "group": record.get("group")}
        if needs_cache and (args.case != MIXED or record["group"] == 0):
            name = record["id"] if args.manifest else record["id"] + ".bin"
            sample["path"] = args.cache / name
            if args.manifest and hashlib.sha256(
                sample["path"].read_bytes()
            ).hexdigest() != record.get("sha256"):
                parser.error(f"cache hash mismatch for {record['id']}")
        samples.append(sample)
    if args.case == MIXED:
        pools = {
            "age": [s for s in samples if s["group"] == 0],
            "video": [s for s in samples if s["group"] in (1, 2)],
        }
        if not pools["age"] or not pools["video"]:
            parser.error("mixed case requires age and video samples")
    else:
        pools = {"age": samples, "video": samples}
    with args.output.open("x", encoding="utf-8") as output:
        for level in levels:
            if args.warmup:
                original_seconds = args.seconds
                args.seconds = args.warmup
                output.write(json.dumps({"type": "phase", "name": "warmup"}) + "\n")
                run_level(args, pools, level, output)
                args.seconds = original_seconds
                output.write(json.dumps({"type": "phase", "name": "measurement"}) + "\n")
            run_level(args, pools, level, output)


if __name__ == "__main__":
    main()
