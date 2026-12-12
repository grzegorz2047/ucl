"""Fast render checks. Run in a UCL checkout or point --exe at its Windows lib-test binary."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

CHECKS = [
    "try_overlap_probes_fail_closed_during_last_live_to_late_release_handoff",
    "va_overlap_index_matches_linear_scan_across_edge_cases",
    "dependency_trace_uses_only_later_reads_and_checked_word_addresses",
    "indirect_reads_protect_only_the_preceding_deferred_segments",
    "producer_scope_is_nested_and_the_extra_window_expires",
    "batch_hints_require_new_nonzero_windows_and_restore_full_peak_on_rebound",
    "adjacent_uploads_keep_mirror_sources_and_respect_holes_windows_and_wrap",
    "refresh_gap_replay_preserves_all_hot_bytes_and_reports_scan_cost",
    "hot_block_granularity_env_and_cold_walk_union_invariant",
    "tracked_srvs_by_resource_candidates_match_full_scan",
    "tracked_srv_reconciliation_does_not_remove_a_newer_generation",
    "stale_srv_probes_are_throttled_and_do_not_postpone_the_long_drain",
    "adaptive_scratch_cannot_raise_a_cap_or_retain_inflight_work",
    "component_reuse_requires_matching_input_driver_budget_and_contents",
]
GPU = [
    "gpu_scale_args_multi_slice_partitions_groups_and_reports_total_cap_feedback",
    "gpu_scale_args_wave_reduced_feedback_matches_multi_and_partial_waves",
    "indirect_feedback_defers_copy_across_foreign_queue_without_wait",
    "same_address_new_pipeline_does_not_inherit_the_old_feedback_or_late_result",
]
HEAP_REGRESSION = [
    "two_pass_binds_set_the_shared_view_heap",
    "a_mapping_put_off_is_sent_without_a_submit",
]

def run(cmd, env, timeout):
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=timeout, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}\n{result.stdout[-3500:]}")
    return result.stdout

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, help="Prebuilt ucl lib-test executable, including its runtime dependencies")
    parser.add_argument("--runner", help="Path to a Wine executable when running outside Windows")
    parser.add_argument("--cpu-only", action="store_true", help="Exclude live D3D12 checks")
    parser.add_argument("--heap-regression", action="store_true", help="Also test device isolation before sparse initialization")
    parser.add_argument("--timeout", type=int, default=120, help="Per test-process timeout in seconds")
    args = parser.parse_args()
    if args.cpu_only and args.heap_regression:
        parser.error("--heap-regression requires GPU checks")
    env = dict(os.environ, UCL_INDIRECT_SLICE_STATS="1", UCL_INDIRECT_DEPENDENCIES="1",
               UCL_SPARSE_MERGE_COPIES="1", UCL_ADAPTIVE_SCRATCH="1", UCL_INDIRECT_SLICE_DECAY="0")
    prefix = []
    if args.runner:
        if not args.exe:
            parser.error("--runner requires --exe")
        prefix = [args.runner]
    if args.exe:
        exe = args.exe.resolve(strict=True)
    else:
        cmd = ["cargo", "test", "--offline", "--locked", "-p", "ucl", "--lib", "--no-run", "--message-format=json"]
        build = run(cmd, env, 1800)
        artifacts = [json.loads(line) for line in build.splitlines() if line.startswith("{")]
        paths = {m["executable"] for m in artifacts if m.get("reason") == "compiler-artifact"
                 and m.get("executable") and m["target"]["name"] == "ucl" and m["profile"]["test"]}
        if len(paths) != 1:
            raise RuntimeError("expected exactly one ucl test executable")
        exe = Path(paths.pop()).resolve(strict=True)
    command = [*prefix, str(exe)]
    listing = run(command + ["--list", "--format", "terse"], env, args.timeout)
    tests = [s[:-6] for s in listing.splitlines() if s.endswith(": test")]
    results = {}
    groups = [("core", CHECKS)]
    if not args.cpu_only:
        groups.append(("gpu", GPU))
    if args.heap_regression:
        groups.append(("heap_regression", HEAP_REGRESSION))
    for group, names in groups:
        selected = []
        for name in names:
            hits = [s for s in tests if s.endswith("::" + name)]
            if len(hits) != 1:
                raise RuntimeError(f"{name}: expected one test, found {len(hits)}")
            selected.append(hits[0])
        start = time.monotonic()
        group_env = dict(env, UCL_HEAP_WINDOWS="1") if group == "heap_regression" else env
        output = run(command + ["--exact", *selected, "--test-threads=1", "--nocapture"], group_env, args.timeout)
        if "SKIPPED" in output or f"test result: ok. {len(selected)} passed; 0 failed; 0 ignored;" not in output:
            raise RuntimeError(f"{group} incomplete\n{output[-3500:]}")
        results[group] = {"passed": len(selected), "elapsed_s": round(time.monotonic() - start, 3)}
        if group == "core":
            scans = re.findall(r"refresh planner adaptive=(true|false) gap=(\d+) bytes=(\d+) calls=(\d+) plans=(\d+) us=(\d+)", output)
            if len(scans) != 2 or {row[0] for row in scans} != {"true", "false"}:
                raise RuntimeError("missing refresh benchmark output")
            results["synthetic_planner"] = {k: dict(zip(("gap","bytes","calls","plans","us"), map(int,v))) for k,*v in scans}
    results["gpu_requested"] = not args.cpu_only
    print(json.dumps(results, indent=2))
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        sys.exit(1)
