"""Build optional UCL history hints from two archived files of the same run."""
import argparse
import hashlib
import json
from pathlib import Path
import re

FLAG = "UCL_PREPARE_HISTORY_SUBMIT_ORDER"
HEX = re.compile(r"[0-9a-fA-F]{16}")
WAIT = re.compile(r"\[INFO *\] D3D12\.X: slow pipeline wait ([0-9]{1,12}) ms ")
FIELDS = re.compile(r"(?:^| )([a-z_]+)=([^ ]+)")
LIMIT = 4096


def record_key(record):
    value = (0xcbf29ce484222325 ^ int(record, 16)) * 0x100000001b3
    return f"{(value & ((1 << 64) - 1)) | 1:016x}"


def lines(stream, digest, *, log=False):
    while True:
        raw = stream.readline(1 << 20)
        if not raw:
            return
        digest.update(raw)
        if not raw.endswith(b"\n"):
            if len(raw) >= 1 << 20:
                raise ValueError("line too long")
            if log:  # an incomplete terminal log event cannot be evidence
                return
        yield raw.rstrip(b"\r\n").decode("utf-8", "replace" if log else "strict")


def submit_waits(stream, digest):
    events = {}
    for line in lines(stream, digest, log=True):
        if "slow pipeline wait " not in line:
            continue
        match = WAIT.search(line)
        if not match:
            continue
        pairs = FIELDS.findall(line[match.end():])
        if len(pairs) > 64:
            raise ValueError("unexpected number of fields")
        f = dict(pairs)
        if len(f) != len(pairs):
            raise ValueError("duplicate wait field")
        if (f.get("kind"), f.get("at_submit"), f.get("phase"), f.get("outcome")) != (
                "compute", "true", "gameplay", "built"):
            continue
        record, key = f.get("record", "").lower(), f.get("key", "").lower()
        if not HEX.fullmatch(record) or not int(record, 16) or record_key(record) != key:
            raise ValueError("inconsistent compute record and key")
        if not re.fullmatch(r"[0-9]{1,20}", f.get("wait_id", "")):
            raise ValueError("invalid wait id")
        idx, ms = int(f["wait_id"]), int(match[1])
        if not ms or idx in events or len(events) >= 65536:
            raise ValueError("invalid, duplicate or excessive submit waits")
        events[idx] = (key, record, ms)
    return events


def number(field, bits=64):
    if not field or len(field) > 39 or not field.isascii() or not field.isdigit() or int(field) >= 1 << bits:
        raise ValueError("invalid manifest number")
    return int(field)


def tail(stream, digest, records):
    rows = lines(stream, digest)
    if not next(rows, "").startswith("# ucl pso manifest v1: "):
        raise ValueError("expected UCL PSO manifest v1")
    compute, graphics, builds = {}, set(), {}
    present, count, overflow = None, 0, False
    for row in rows:
        f = row.split("\t")
        if len(f) < 4 or number(f[0]) != count:
            raise ValueError(f"invalid manifest sequence at event {count}")
        count += 1
        number(f[1], 128)
        if f[2] == "present" and len(f) == 4:
            present = number(f[3])
            compute.clear()
            graphics.clear()
            builds.clear()
            overflow = False
        elif f[2] == "use" and len(f) in (6, 7):
            key, kind, status = f[3].lower(), f[4], f[5]
            recipe = f[6].lower() if len(f) == 7 else "-"
            if not HEX.fullmatch(key) or kind not in ("compute", "graphics") or status not in ("ready", "cold"):
                raise ValueError(f"invalid use event {count - 1}")
            if recipe != "-" and not HEX.fullmatch(recipe):
                raise ValueError("invalid recipe")
            if not overflow:
                if kind == "compute":
                    compute.setdefault(key, len(compute) + 1)
                elif recipe != "-":
                    graphics.add(recipe)
                overflow = len(compute) + len(graphics) > LIMIT
        elif f[2] == "build" and len(f) in (9, 13):
            record = f[5].lower()
            if f[3] == "compute" and record in records:
                item = builds.setdefault(record, {"calls": 0, "driver_ms": 0, "slot_ms": 0, "sources": {}})
                item["calls"] += 1
                item["driver_ms"] += number(f[7])
                item["slot_ms"] += number(f[8])
                source = f[10] if len(f) == 13 else f[6]
                if source not in ("cold", "memory", "disk", "blob", "library"):
                    source = "other"
                item["sources"][source] = item["sources"].get(source, 0) + 1
        else:
            raise ValueError(f"invalid manifest event {count - 1}")
    if overflow or present is None:
        raise ValueError("expected a recorded present and a tail within the UCL limit")
    return count, present, compute, graphics, builds


def analyze(log, manifest):
    log_sha, manifest_sha = hashlib.sha256(), hashlib.sha256()
    waits = submit_waits(log, log_sha)
    n, present, compute, graphics, builds = tail(manifest, manifest_sha, {r for _, r, _ in waits.values()})
    groups = {}
    for idx, (key, record, ms) in waits.items():
        if key not in compute or record not in builds:
            continue
        group = groups.setdefault(key, dict(key=key, record=record, tail_rank=compute[key],
                                          builds=builds[record], peak_ms=0, events=[]))
        if group["record"] != record:
            raise ValueError("ambiguous record for a compute key")
        group["events"].append(dict(wait_id=idx, ms=ms))
        group["peak_ms"] = max(ms, group["peak_ms"])
    picked = sorted(groups.values(), key=lambda r: (-r["peak_ms"], r["tail_rank"]))[:8]
    return dict(log_sha256=log_sha.hexdigest(), manifest_sha256=manifest_sha.hexdigest(),
                manifest_events=n, final_present=present, tail_compute=len(compute),
                tail_graphics=len(graphics), submit_events=len(waits), matching_keys=len(groups),
                selected=picked, selected_event_ms=sum(e["ms"] for g in picked for e in g["events"]),
                order=",".join(r["key"] for r in picked))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true")
    mode.add_argument("--value", action="store_true", help="print only the value, empty when no matches")
    args = parser.parse_args()
    try:
        with args.log.open("rb") as log, args.manifest.open("rb") as manifest:
            result = analyze(log, manifest)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
    elif args.value:
        print(result["order"])
    elif result["order"]:
        print(f'{FLAG}={result["order"]}')
    else:
        print("No matching tail compute waits. Leave the order unset.")


if __name__ == "__main__":
    main()
