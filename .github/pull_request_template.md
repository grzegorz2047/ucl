<!-- What changes and why, in a few sentences. "Fixes #N" / "Part of #N". Stacked: "Stacked on #N". -->

**What is in it**
-

**Tested**
- hardware (GPU + driver, CPU), Rust version, debug / release:
- `cargo test --workspace -- --test-threads=4`: N passed, N failed, N ignored (SKIPPED GPU tests: …)

**Regression run**
<!-- For runtime changes, run scripts/smoke.ps1 on the same game for the same duration
     on main and the clean PR head. Paste both blocks and rerun the PR after every push.
     No game name is required. Keep the default anonymous title label or use the same
     neutral -Title label for both runs. Skip this section for docs, tests or scripts only. -->

main:

PR:

**Not tested**
-

**AI use**
- none / tool and model, and what it did
