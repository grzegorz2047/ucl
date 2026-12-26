# Testing and Merge-Checking Pull Requests

This guide is for contributors and AI agents asked to test or review a pull request (e.g., `"test #12"` or `"test <PR URL>"`). Its goal is to turn every test run into a clear `merge-check` verdict so maintainers do not have to guess whether a PR is ready from raw test counts alone.

## 1. Pick a PR (if none was given)

1. Check open [pull requests](https://github.com/grzegorz2047/ucl/pulls) and pick one that still needs verification (especially on a different GPU vendor, e.g. NVIDIA vs AMD).
2. Before spending time testing, verify the PR is not a draft, has no merge conflicts, and has green `Build and test (Windows, no GPU)` + `PR description` checks.

## 2. Claim the PR (when doing a merge-check)

If you intend to post a full `merge-check`, check that the PR's current head does not already have two active claims/checks (a third check is useful only when the first two disagree or for a GPU vendor neither tested). Post on the PR:

```text
merge-check claim
head: <full PR head commit SHA>
```

Claims expire after 6 hours. When finished, edit the claim comment into your `merge-check` report (or post a new comment on the PR).

## 3. Choose the right test tier

Do **not** run a long shader precompile or full world-load session for every PR. Match the test depth to what the PR touches:

| Tier | What the PR changes | Required verification |
|---|---|---|
| **Tier 0** | Docs, scripts, CI workflows, or test-only diffs | Diff review + relevant script tests (`python -m unittest ...`) or `cargo test` for touched test targets. No retail game run needed. |
| **Tier 1** | Recompiler/ISA/DXIL logic, HLE (`kernelx`, `XGameRuntime`, `VFS`, `PE loader`, `DirectStorage`), CLI/tooling | Clean merge onto current base + `cargo build --workspace` + full `cargo test --workspace --no-fail-fast -- --test-threads=4` (report exact counts and `SKIPPED` GPU tests) + full diff review. |
| **Tier 1, cores** | `cores/`, `crates/x86-jit`, `crates/xbox-formats`, `crates/ucl/src/cores.rs` | **Tier 1**, and green workflows `Core tests`, `Xbox core` (original Xbox) and `Cores` (Xbox 360), which run a title of our own in the core. Say whether a retail title of that console was run, on which GPU. `scripts/smoke.ps1` does not cover these consoles. |
| **Tier 2** | `D3D12.X` runtime, memory/VRAM/sparse heaps, command lists, sync/barriers | Everything in **Tier 1** + a 60 s `scripts/smoke.ps1 -Game <folder>` comparison on the base commit vs. the merged PR tree (if you own a retail title). If you cannot run a retail title, say so explicitly under `review:` / `performance:` and note what remains untested. |
| **Tier 3** | Shader prep/caching/PSO libraries, mesh/graphics rendering, world-load blockers | Everything in **Tier 2** + targeted verification of the changed path (e.g., world-load / FPS / peak commit / visual check on the target GPU: wave32 NVIDIA or wave64 AMD). |

D3D11.X automatically selects blt when several non-stereo swap chains share a window
before the first native chain is needed. A single chain uses flip. Compare the HWND,
buffer count and swap effect in the `CreateSwapChainForHwnd` log entries. A request
after the first native use can still fail with `0x80070005`. In PowerShell, set
`$env:UCL_D3D11_BLT = '1'` before launch to force blt from the start for non-stereo
chains, or `'0'` for immediate flip creation. Use `Remove-Item Env:UCL_D3D11_BLT`
to restore automatic selection.

On Windows the Xbox One ERA title bar shows FPS over intervals of at least one
second. Check that the rate drops to zero when presentation stops. A successful
present array counts as one frame even when it updates several swap chains.
Wine skips caption updates to avoid painting over the live image.

## 4. Run the merge-check locally

Never modify `main` or test against a stale base:

```powershell
git fetch origin
git worktree add ..\wt-check-<PR> --detach origin/<base>
cd ..\wt-check-<PR>
git fetch origin pull/<PR>/head:pr-<PR>
git merge --no-edit pr-<PR>          # verify clean merge against live base
git diff --check origin/<base>..HEAD # whitespace / conflict markers
cargo build --workspace
cargo test --workspace --no-fail-fast -- --test-threads=4
```

- Count and report every `SKIPPED <test>: <reason>` notice — skipped GPU tests are **not** coverage.
- Read the **entire diff** (`git diff origin/<base>..pr-<PR>`) before calling a PR safe: check scope (under ~400 lines unless justified), hidden behavior changes, UB/lifetime/sync bugs, license/provenance rules, and whether tests actually cover the claimed fix.
- Clean up your temporary worktree when done (`git worktree remove ..\wt-check-<PR>`).

## 5. Post the `merge-check` format

Keep the first line (`merge-check`), the `head:` commit SHA, and the `verdict:` line (`safe to merge` or `not yet`). **Always include a clear human-readable verdict and why** — never post raw test counts alone.

```text
merge-check
base: <full base commit SHA you merged into>
head: <full PR head commit SHA>
merge: clean | conflicts
build: cargo build --workspace -> ok | failed
tests: cargo test --workspace --no-fail-fast -- --test-threads=4 -> N passed, N failed, N ignored; SKIPPED: <count and reasons>; failing: <none, or names and whether they fail on base too>
review: <concrete findings in the merge result, most serious first; write "none" only after reading the whole diff; mention any untested GPU/game paths>
performance: <can it cost frame time or memory by default? measured (smoke/world delta) or reasoned>
verdict: safe to merge | not yet: <specific blocker or missing evidence>
hardware / tool and model: <GPU + driver, CPU, Windows version> / <manual, or tool and exact model name>
```

### Verdict discipline
- Use `verdict: safe to merge` **only** when the merge is clean, build and suite pass (no new failures), you read the full diff with no unresolved critical findings, and the evidence matches the PR's tier.
- Use `verdict: not yet: <reason>` whenever anything blocks merging (failing test, bug/UB in diff, missing GPU coverage for a vendor-specific change, unmeasured perf/memory risk, scope/duplicate issue, or stale/missing smoke run).
- One open critical finding or measured regression blocks a merge regardless of how many other checks said `safe to merge`.
- **Never** invent numbers, test counts, or `ucl-smoke` blocks. Report only what you actually ran on your machine.
- **Agents:** do not post comments on GitHub unless the user explicitly asked you to post them in this session; otherwise print the completed `merge-check` block for the user to review and post.
