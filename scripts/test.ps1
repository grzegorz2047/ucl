# Build everything (the e2e test needs the test title + DLL) and run all tests.
# Arguments go to the test binaries (after `--`), e.g. `.\scripts\test.ps1 --skip <name>`.
# Low-RAM 16 GB hosts can run `ucl --lib` in disjoint feature shards with:
#   .\scripts\test.ps1 -Sharded [-LibOnly] [-ListOnly] [-Shards t-d3d12x-sparse,t-d3d12x-vram] [-- <test args>]
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$Sharded = $false
$LibOnly = $false
$ListOnly = $false
$TestThreads = 1
$DefaultShards = @(
    't-core-host',
    't-d3d12x-sparse',
    't-d3d12x-vram',
    't-d3d12x-real',
    't-d3d12x-bind-pso',
    't-d3d12x-misc',
    't-recomp',
    't-dxil'
)
$SelectedShards = $null
$TestArgs = @()

$idx = 0
while ($idx -lt $args.Count) {
    $tok = "$($args[$idx])"
    if ($tok -eq '--') {
        if ($idx + 1 -lt $args.Count) {
            $TestArgs += $args[($idx + 1)..($args.Count - 1)]
        }
        break
    } elseif ($tok -ieq '-Sharded') {
        $Sharded = $true
    } elseif ($tok -ieq '-LibOnly') {
        $LibOnly = $true
    } elseif ($tok -ieq '-ListOnly') {
        $ListOnly = $true
    } elseif ($tok -ieq '-Shards') {
        $idx++
        if ($idx -ge $args.Count) { throw '-Shards requires a comma-separated shard list' }
        $SelectedShards = ("$($args[$idx])" -split ',') | ForEach-Object { $_.Trim() } | Where-Object { $_ }
    } elseif ($tok -ieq '-TestThreads') {
        $idx++
        if ($idx -ge $args.Count) { throw '-TestThreads requires a positive integer' }
        $TestThreads = [int]$args[$idx]
    } else {
        $TestArgs += $tok
    }
    $idx++
}

# tests on game data pass without running anything when their variable is not set
$missing = 'UCL_SAMPLE_RPF', 'UCL_SAMPLE_DLLS', 'UCL_SAMPLE_TTPF', 'UCL_SAMPLE_BCPACK', 'UCL_SAMPLE_BK2', 'UCL_SAMPLE_BVH4', 'UCL_SAMPLE_AWC', 'UCL_SAMPLE_XG', 'UCL_SAMPLE_DXC' | Where-Object { -not (Test-Path "env:$_") }
if ($missing) { Write-Host "not set, their tests are skipped: $($missing -join ', ')" }
# Windows PowerShell 5.1 treats redirected native stderr as an error even when Cargo succeeds.
$null = Get-Command cargo -ErrorAction Stop

if (-not $Sharded) {
    $ErrorActionPreference = 'Continue'
    cargo build --workspace
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    # Compile every custom benchmark target and execute each closure once without timing samples.
    cargo bench -p ucl --bench '*' -- --test
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    # GPU tests that cannot run on this adapter pass too: each prints "SKIPPED <test>: <reason>"
    # to stderr (UCL_REQUIRE_GPU=wave64 / =mesh makes them fail); counted at the end
    $skipped = @()
    cargo test --workspace -- --test-threads=4 @TestArgs 2>&1 | ForEach-Object {
        $line = "$_"
        if ($line -match '^SKIPPED \S+: (.+)$') { $skipped += $Matches[1] }
        Write-Host $line
    }
    $code = $LASTEXITCODE
    if ($skipped) {
        $counts = $skipped | Group-Object | Sort-Object Count -Descending | ForEach-Object { "$($_.Count) ($($_.Name))" }
        Write-Host "GPU tests skipped on this adapter: $($counts -join ', ')"
    }
    exit $code
}

# --- Sharded low-RAM mode for `ucl --lib` ---
if (-not $SelectedShards) { $SelectedShards = $DefaultShards }
$IsFullShardSet = ($SelectedShards.Count -eq $DefaultShards.Count) -and `
    (@(Compare-Object $SelectedShards $DefaultShards).Count -eq 0)

# Static orphan-gate verification: every `feature = "t-*"` in crates/ucl/src must be in DefaultShards
# and listed in Cargo.toml `default = [...]`, so no #[test] can ever be silently orphaned.
$srcRoot = Join-Path (Get-Location) 'crates\ucl\src'
$referencedFeatures = New-Object 'System.Collections.Generic.HashSet[string]'
Get-ChildItem $srcRoot -Recurse -Filter '*.rs' | ForEach-Object {
    Select-String -Path $_.FullName -Pattern 'feature\s*=\s*"(t-[a-z0-9-]+)"' -AllMatches | ForEach-Object {
        foreach ($m in $_.Matches) { [void]$referencedFeatures.Add($m.Groups[1].Value) }
    }
}
$orphans = @($referencedFeatures | Where-Object { $DefaultShards -notcontains $_ })
if ($orphans.Count -gt 0) {
    Write-Error "ORPHAN TEST SHARD FEATURE(S) in crates/ucl/src not in DefaultShards: $($orphans -join ', ')"
    exit 2
}
$cargoToml = Get-Content (Join-Path (Get-Location) 'crates\ucl\Cargo.toml') -Raw
foreach ($sh in $DefaultShards) {
    if ($cargoToml -notmatch ('"' + [regex]::Escape($sh) + '"')) {
        Write-Error "Shard '$sh' missing from crates/ucl/Cargo.toml"
        exit 2
    }
}

# Keep compiler peak RAM low on 16 GB hosts without altering production profiles.
if (-not $env:CARGO_INCREMENTAL) { $env:CARGO_INCREMENTAL = '0' }
if (-not $env:CARGO_PROFILE_DEV_DEBUG) { $env:CARGO_PROFILE_DEV_DEBUG = '0' }
if (-not $env:CARGO_PROFILE_TEST_DEBUG) { $env:CARGO_PROFILE_TEST_DEBUG = '0' }
if (-not $env:CARGO_PROFILE_DEV_CODEGEN_UNITS) { $env:CARGO_PROFILE_DEV_CODEGEN_UNITS = '64' }
if (-not $env:CARGO_PROFILE_TEST_CODEGEN_UNITS) { $env:CARGO_PROFILE_TEST_CODEGEN_UNITS = '64' }
if (-not $env:XCL_BUILD_SLOTS) { $env:XCL_BUILD_SLOTS = '1' }

function Invoke-ShardList {
    param([string]$Feature, [string[]]$ExtraArgs)
    $cargoArgs = @('test', '-p', 'ucl', '--lib', '-j', '1', '--no-default-features')
    if ($Feature -ne 'none') { $cargoArgs += @('--features', $Feature) }
    $cargoArgs += @('--', '--list')
    if ($ExtraArgs) { $cargoArgs += $ExtraArgs }
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $out = & cargo @cargoArgs 2>&1
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($rc -ne 0) {
        $errs = @($out | Select-String -Pattern '^error' -Context 0,6)
        if ($errs.Count -gt 0) {
            $errs | ForEach-Object { Write-Host "$_" }
        } else {
            $out | Select-Object -Last 30 | ForEach-Object { Write-Host "$_" }
        }
        throw "cargo list failed for shard '$Feature' (rc=$rc)"
    }
    $names = New-Object 'System.Collections.Generic.HashSet[string]'
    foreach ($ln in $out) {
        $s = "$ln"
        if ($s -match '^(.+): test$') { [void]$names.Add($Matches[1]) }
    }
    return ,$names
}

function Build-SkipArgsForBase {
    param(
        [System.Collections.Generic.HashSet[string]]$BaseSet,
        [System.Collections.Generic.HashSet[string]]$ShardOnly
    )
    # Collapse base test names to module prefixes `a::b::` whenever no ShardOnly test shares that prefix.
    $prefixes = New-Object 'System.Collections.Generic.HashSet[string]'
    $exactSkips = New-Object 'System.Collections.Generic.List[string]'
    foreach ($name in $BaseSet) {
        $lastSep = $name.LastIndexOf('::')
        if ($lastSep -gt 0) {
            [void]$prefixes.Add($name.Substring(0, $lastSep + 2))
        } else {
            $exactSkips.Add($name)
        }
    }
    $skipArgs = New-Object 'System.Collections.Generic.List[string]'
    foreach ($pfx in ($prefixes | Sort-Object)) {
        $collides = $false
        foreach ($st in $ShardOnly) {
            if ($st.Contains($pfx)) {
                $collides = $true
                break
            }
        }
        if (-not $collides) {
            $skipArgs.Add('--skip')
            $skipArgs.Add($pfx)
        } else {
            foreach ($name in $BaseSet) {
                if ($name.StartsWith($pfx, [System.StringComparison]::Ordinal)) {
                    $skipArgs.Add('--skip')
                    $skipArgs.Add($name)
                }
            }
        }
    }
    foreach ($name in $exactSkips) {
        $skipArgs.Add('--skip')
        $skipArgs.Add($name)
    }
    return ,$skipArgs.ToArray()
}

function Invoke-ShardRun {
    param([string]$Feature, [string[]]$SkipArgs, [string[]]$UserArgs)
    $cargoArgs = @('test', '-p', 'ucl', '--lib', '-j', '1', '--no-default-features')
    if ($Feature -ne 'none') { $cargoArgs += @('--features', $Feature) }
    $hasUserThreads = @($UserArgs | Where-Object { $_ -like '--test-threads*' }).Count -gt 0
    if ($hasUserThreads) {
        $cargoArgs += @('--')
    } else {
        $cargoArgs += @('--', "--test-threads=$TestThreads")
    }
    if ($SkipArgs) { $cargoArgs += $SkipArgs }
    if ($UserArgs) { $cargoArgs += $UserArgs }
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $passed = 0; $failed = 0; $ignored = 0; $filteredOut = 0; $sawSummary = $false
    $localSkipped = @()
    $inFailureBlock = $false
    & cargo @cargoArgs 2>&1 | ForEach-Object {
        $line = "$_"
        if ($line -match '^SKIPPED \S+: (.+)$') { $localSkipped += $Matches[1] }
        if ($line -match '^failures:$') { $inFailureBlock = $true }
        if ($line -match '^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out') {
            # Use the final outer libtest summary line (ignore any child-process summaries printed inside a test's stdout).
            $passed = [int]$Matches[1]
            $failed = [int]$Matches[2]
            $ignored = [int]$Matches[3]
            $filteredOut = [int]$Matches[4]
            $sawSummary = $true
            $inFailureBlock = $false
        }
        if ($inFailureBlock -or $line -match '^(running \d+ tests|test result:|test .+ FAILED|failures:|SKIPPED |error(\[|:))') {
            Write-Host $line
        }
    }
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return [pscustomobject]@{
        Shard = $Feature
        ExitCode = $rc
        Passed = $passed
        Failed = $failed
        Ignored = $ignored
        FilteredOut = $filteredOut
        SawSummary = $sawSummary
        GpuSkipped = $localSkipped
    }
}

$totalPassed = 0
$totalFailed = 0
$totalIgnored = 0
$allGpuSkipped = @()
$seenShardTests = New-Object 'System.Collections.Generic.HashSet[string]'
$overallRc = 0

Write-Host "=== [shard 0/$($SelectedShards.Count)] core (none / --no-default-features) ==="
$baseSet = Invoke-ShardList -Feature 'none' -ExtraArgs @()
Write-Host "  listed=$($baseSet.Count) (base/ungated)"
foreach ($t in $baseSet) { [void]$seenShardTests.Add($t) }
if (-not $ListOnly) {
    $res0 = Invoke-ShardRun -Feature 'none' -SkipArgs @() -UserArgs $TestArgs
    $totalPassed += $res0.Passed
    $totalFailed += $res0.Failed
    $totalIgnored += $res0.Ignored
    $allGpuSkipped += $res0.GpuSkipped
    if ($res0.ExitCode -ne 0 -or -not $res0.SawSummary) { $overallRc = if ($res0.ExitCode -ne 0) { $res0.ExitCode } else { 1 } }
    if ($TestArgs.Count -eq 0 -and ($res0.Passed + $res0.Failed + $res0.Ignored) -ne $baseSet.Count) {
        Write-Error "Base shard count mismatch: executed=$($res0.Passed + $res0.Failed + $res0.Ignored) listed=$($baseSet.Count)"
        exit 2
    }
}

$passNum = 0
foreach ($sh in $SelectedShards) {
    $passNum++
    Write-Host "=== [shard $passNum/$($SelectedShards.Count)] $sh ==="
    $allInShard = Invoke-ShardList -Feature $sh -ExtraArgs @()
    # Every ungated base test must still exist in every shard.
    $missingBase = @($baseSet | Where-Object { -not $allInShard.Contains($_) })
    if ($missingBase.Count -gt 0) {
        Write-Error "Shard '$sh' dropped $($missingBase.Count) base test(s), e.g. $($missingBase[0])"
        exit 2
    }
    $shardOnly = New-Object 'System.Collections.Generic.HashSet[string]'
    foreach ($t in $allInShard) {
        if (-not $baseSet.Contains($t)) {
            if ($seenShardTests.Contains($t)) {
                Write-Error "DUPLICATE TEST across shards: '$t' also appeared in shard '$sh'"
                exit 2
            }
            [void]$shardOnly.Add($t)
            [void]$seenShardTests.Add($t)
        }
    }
    if ($shardOnly.Count -eq 0) {
        Write-Error "EMPTY SHARD: '$sh' added 0 tests beyond base"
        exit 2
    }
    $skipArgs = Build-SkipArgsForBase -BaseSet $baseSet -ShardOnly $shardOnly
    $filteredList = Invoke-ShardList -Feature $sh -ExtraArgs $skipArgs
    if ($filteredList.Count -ne $shardOnly.Count -or -not $filteredList.SetEquals($shardOnly)) {
        Write-Error "Skip-filter set mismatch for shard '$sh': filtered=$($filteredList.Count) expected=$($shardOnly.Count)"
        exit 2
    }
    Write-Host "  listed_total=$($allInShard.Count) shard_only=$($shardOnly.Count) (verified disjoint, exact skip filter)"
    if (-not $ListOnly) {
        $res = Invoke-ShardRun -Feature $sh -SkipArgs $skipArgs -UserArgs $TestArgs
        $totalPassed += $res.Passed
        $totalFailed += $res.Failed
        $totalIgnored += $res.Ignored
        $allGpuSkipped += $res.GpuSkipped
        if ($res.ExitCode -ne 0 -or -not $res.SawSummary) {
            if ($overallRc -eq 0) { $overallRc = if ($res.ExitCode -ne 0) { $res.ExitCode } else { 1 } }
        }
        if ($TestArgs.Count -eq 0 -and ($res.Passed + $res.Failed + $res.Ignored) -ne $shardOnly.Count) {
            Write-Error "Shard '$sh' execution count mismatch: executed=$($res.Passed + $res.Failed + $res.Ignored) expected=$($shardOnly.Count)"
            exit 2
        }
    }
}

$uniqueTotal = $seenShardTests.Count
Write-Host "=== SHARDED LIB SUMMARY ==="
Write-Host "unique_tests=$uniqueTotal passed=$totalPassed failed=$totalFailed ignored=$totalIgnored shards=$($SelectedShards.Count)+base full_set=$IsFullShardSet"
if (-not $ListOnly -and $TestArgs.Count -eq 0 -and ($totalPassed + $totalFailed + $totalIgnored) -ne $uniqueTotal) {
    Write-Error "TOTAL COVERAGE MISMATCH: executed=$($totalPassed + $totalFailed + $totalIgnored) unique_listed=$uniqueTotal"
    exit 2
}
if ($allGpuSkipped) {
    $counts = $allGpuSkipped | Group-Object | Sort-Object Count -Descending | ForEach-Object { "$($_.Count) ($($_.Name))" }
    Write-Host "GPU tests skipped on this adapter: $($counts -join ', ')"
}
if ($overallRc -ne 0 -or $LibOnly -or $ListOnly) {
    exit $overallRc
}

# Full workspace mode: run benches and non-lib tests after sharded lib passes.
$ErrorActionPreference = 'Continue'
cargo bench -p ucl --bench '*' -j 1 -- --test
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cargo test --workspace --tests -j 1 -- --test-threads=4 @TestArgs
exit $LASTEXITCODE
