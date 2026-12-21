#!/usr/bin/env python3
"""Build and verify the distributable UCL-Start.zip archive and UCL-Start.zip.sha256."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = REPO_ROOT / "packaging" / "ucl-start"
TOKEN_RE = re.compile(r"@(?:UCL|GPU)_[A-Z0-9_]+@")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_output(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def read_crate_version(repo: Path) -> str:
    crate_data = tomllib.loads((repo / "crates" / "ucl" / "Cargo.toml").read_text(encoding="utf-8"))
    pkg_ver = crate_data.get("package", {}).get("version")
    if isinstance(pkg_ver, str):
        return pkg_ver
    root_data = tomllib.loads((repo / "Cargo.toml").read_text(encoding="utf-8"))
    ws_ver = root_data.get("workspace", {}).get("package", {}).get("version")
    if isinstance(ws_ver, str):
        return ws_ver
    raise RuntimeError("Could not find package or workspace.package version in Cargo.toml")


def find_vs_vcvars64() -> Path | None:
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        out = subprocess.check_output(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            text=True,
        ).strip()
        if out:
            cand = Path(out) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand.is_file():
                return cand
    return None


def compile_gpu_list(source_c: Path, out_exe: Path) -> None:
    out_exe.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        src_copy = tmp_dir / "gpu-list.c"
        shutil.copy2(source_c, src_copy)
        if shutil.which("cl"):
            subprocess.run(
                [
                    "cl",
                    "/nologo",
                    "/O2",
                    "/W3",
                    "/MT",
                    str(src_copy),
                    f"/Fe:{out_exe}",
                    "dxgi.lib",
                    "dxguid.lib",
                ],
                cwd=tmp_dir,
                check=True,
            )
            return
        if os.name == "nt":
            vcvars = find_vs_vcvars64()
            if vcvars is not None:
                bat = tmp_dir / "build-gpu-list.bat"
                bat.write_text(
                    f'@echo off\r\n'
                    f'call "{vcvars}" >nul || exit /b %errorlevel%\r\n'
                    f'cl /nologo /O2 /W3 /MT "{src_copy}" "/Fe:{out_exe}" dxgi.lib dxguid.lib\r\n',
                    encoding="utf-8",
                )
                subprocess.run(["cmd", "/d", "/c", str(bat)], cwd=tmp_dir, check=True)
                return
        gcc = shutil.which("x86_64-w64-mingw32-gcc") or shutil.which("gcc")
        if gcc:
            subprocess.run(
                [
                    gcc,
                    "-std=c11",
                    "-O2",
                    "-s",
                    "-static-libgcc",
                    str(src_copy),
                    "-o",
                    str(out_exe),
                    "-ldxgi",
                ],
                cwd=tmp_dir,
                check=True,
            )
            return
    raise RuntimeError("No C compiler found to build gpu-list.exe (tried MSVC cl.exe and MinGW gcc)")


def make_source_archive(repo: Path, commit: str, short_sha: str, out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "archive",
            "--format=zip",
            f"--prefix=ucl-{short_sha}/",
            "--output",
            str(out_zip),
            commit,
        ],
        check=True,
    )


def render_text(path: Path, tokens: dict[str, str], *, crlf: bool = False, bom: bool = False) -> bytes:
    text = path.read_text(encoding="utf-8-sig")
    for k, v in tokens.items():
        text = text.replace(k, v)
    leftover = TOKEN_RE.findall(text)
    if leftover:
        raise RuntimeError(f"Unreplaced template tokens in {path.name}: {leftover}")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if crlf:
        text = text.replace("\n", "\r\n")
    encoding = "utf-8-sig" if bom else "utf-8"
    return text.encode(encoding)


def add_zip_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes, *, mode: int = 0o100644) -> None:
    info = zipfile.ZipInfo(arcname)
    info.date_time = (2026, 1, 1, 0, 0, 0)
    info.create_system = 3  # Unix so external_attr permissions are respected on Linux
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = (mode & 0xFFFF) << 16
    zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def verify_archive(
    zip_path: Path,
    sha_path: Path,
    *,
    short_sha: str,
    full_sha: str,
    expected_ucl_sha: str,
    expected_probe_sha: str,
    include_third_party: bool | None = None,
) -> None:
    if include_third_party is None:
        include_third_party = (REPO_ROOT / "THIRD_PARTY.md").is_file()
    actual_zip_sha = sha256_file(zip_path)
    sha_line = sha_path.read_text(encoding="utf-8").strip()
    expected_sha_line = f"{actual_zip_sha}  {zip_path.name}"
    if sha_line != expected_sha_line:
        raise RuntimeError(f"SHA-256 file mismatch: {sha_line!r} != {expected_sha_line!r}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = {info.filename: info for info in zf.infolist()}
        expected_files = {
            "UCL-Start/linux.py",
            "UCL-Start/README.md",
            "UCL-Start/Start-UCL.cmd",
            "UCL-Start/Start-UCL.ps1",
            "UCL-Start/start-ucl.sh",
            "UCL-Start/SHA256SUMS.txt",
            "UCL-Start/runtime/COMMIT.txt",
            "UCL-Start/runtime/gpu-list.c",
            "UCL-Start/runtime/gpu-list.exe",
            "UCL-Start/runtime/LICENSE",
            f"UCL-Start/runtime/ucl-source-{short_sha}.zip",
            "UCL-Start/runtime/ucl.exe",
        }
        if include_third_party:
            expected_files.add("UCL-Start/runtime/THIRD_PARTY.md")
        if set(infos.keys()) != expected_files:
            missing = sorted(expected_files - set(infos.keys()))
            extra = sorted(set(infos.keys()) - expected_files)
            raise RuntimeError(f"Archive entry mismatch: missing={missing}, extra={extra}")

        # Verify POSIX executable bit and LF line endings on start-ucl.sh
        sh_info = infos["UCL-Start/start-ucl.sh"]
        sh_mode = (sh_info.external_attr >> 16) & 0o7777
        if sh_mode != 0o755:
            raise RuntimeError(f"UCL-Start/start-ucl.sh mode is {oct(sh_mode)}, expected 0o755")
        sh_bytes = zf.read("UCL-Start/start-ucl.sh")
        if b"\r" in sh_bytes:
            raise RuntimeError("UCL-Start/start-ucl.sh must use LF line endings (found CR)")

        # Verify COMMIT.txt
        commit_txt = zf.read("UCL-Start/runtime/COMMIT.txt").decode("utf-8").strip()
        if commit_txt != full_sha:
            raise RuntimeError(f"COMMIT.txt mismatch: {commit_txt} != {full_sha}")

        # Verify SHA256SUMS.txt covers every non-manifest entry with exact digest
        sums_raw = zf.read("UCL-Start/SHA256SUMS.txt").decode("utf-8")
        if "\r" in sums_raw:
            raise RuntimeError("SHA256SUMS.txt must use LF line endings")
        manifest: dict[str, str] = {}
        for line in sums_raw.splitlines():
            digest, rel = line.split("  ", 1)
            manifest[rel] = digest
        non_manifest = {name.removeprefix("UCL-Start/") for name in expected_files if name != "UCL-Start/SHA256SUMS.txt"}
        if set(manifest.keys()) != non_manifest:
            raise RuntimeError("SHA256SUMS.txt file list mismatch")
        for rel, digest in manifest.items():
            actual = sha256_bytes(zf.read(f"UCL-Start/{rel}"))
            if actual != digest:
                raise RuntimeError(f"SHA256SUMS mismatch for {rel}: {actual} != {digest}")

        if manifest["runtime/ucl.exe"] != expected_ucl_sha:
            raise RuntimeError("runtime/ucl.exe hash mismatch")
        if manifest["runtime/gpu-list.exe"] != expected_probe_sha:
            raise RuntimeError("runtime/gpu-list.exe hash mismatch")

        # Verify stamped templates contain no leftover tokens and match hashes
        ps1_text = zf.read("UCL-Start/Start-UCL.ps1").decode("utf-8-sig")
        py_text = zf.read("UCL-Start/linux.py").decode("utf-8")
        readme_text = zf.read("UCL-Start/README.md").decode("utf-8")
        c_text = zf.read("UCL-Start/runtime/gpu-list.c").decode("utf-8")
        for label, text in (("Start-UCL.ps1", ps1_text), ("linux.py", py_text), ("README.md", readme_text), ("gpu-list.c", c_text)):
            if TOKEN_RE.search(text):
                raise RuntimeError(f"Unreplaced template token in {label}")
        for needle in (f"windows-{short_sha}", expected_ucl_sha, expected_probe_sha):
            if needle not in ps1_text:
                raise RuntimeError(f"Start-UCL.ps1 missing expected stamp {needle}")
        for needle in (f"linux-{short_sha}", expected_ucl_sha, expected_probe_sha):
            if needle not in py_text:
                raise RuntimeError(f"linux.py missing expected stamp {needle}")
        compile(py_text, "UCL-Start/linux.py", "exec")

        # Verify nested ucl-source archive
        src_bytes = zf.read(f"UCL-Start/runtime/ucl-source-{short_sha}.zip")
        with tempfile.TemporaryFile() as tf:
            tf.write(src_bytes)
            tf.seek(0)
            with zipfile.ZipFile(tf, "r") as sz:
                names = sz.namelist()
                if not names or not all(n.startswith(f"ucl-{short_sha}/") for n in names):
                    raise RuntimeError(f"Nested source archive does not use ucl-{short_sha}/ prefix")

        # Validate PowerShell syntax when powershell / pwsh is available
        ps = shutil.which("pwsh") or shutil.which("powershell")
        if ps:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "Start-UCL.ps1"
                p.write_bytes(zf.read("UCL-Start/Start-UCL.ps1"))
                check_cmd = (
                    "$errs = $null; $tokens = $null; "
                    f"[void][System.Management.Automation.Language.Parser]::ParseFile('{p}', [ref]$tokens, [ref]$errs); "
                    "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
                )
                subprocess.run([ps, "-NoLogo", "-NoProfile", "-Command", check_cmd], check=True)


def build_package(
    *,
    repo: Path,
    ucl_exe: Path,
    out_dir: Path,
    commit: str | None = None,
    gpu_list_exe: Path | None = None,
) -> tuple[Path, Path]:
    if not ucl_exe.is_file():
        raise FileNotFoundError(f"ucl.exe not found at {ucl_exe}")
    full_sha = commit or git_output(repo, "rev-parse", "HEAD")
    short_sha = full_sha[:7]
    version = read_crate_version(repo)

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        base_tokens = {
            "@UCL_VERSION@": version,
            "@UCL_FULL_SHA@": full_sha,
            "@UCL_SHORT_SHA@": short_sha,
        }
        gpu_list_c_bytes = render_text(TEMPLATE_DIR / "gpu-list.c", base_tokens, crlf=False)
        rendered_c = tmp_dir / "gpu-list.c"
        rendered_c.write_bytes(gpu_list_c_bytes)

        probe_exe = gpu_list_exe
        if probe_exe is None:
            probe_exe = tmp_dir / "gpu-list.exe"
            compile_gpu_list(rendered_c, probe_exe)
        if not probe_exe.is_file():
            raise FileNotFoundError(f"gpu-list.exe not found at {probe_exe}")

        ucl_bytes = ucl_exe.read_bytes()
        probe_bytes = probe_exe.read_bytes()
        ucl_sha = sha256_bytes(ucl_bytes)
        probe_sha = sha256_bytes(probe_bytes)

        all_tokens = {
            **base_tokens,
            "@UCL_EXE_SHA256@": ucl_sha,
            "@GPU_LIST_SHA256@": probe_sha,
        }

        source_zip_path = tmp_dir / f"ucl-source-{short_sha}.zip"
        make_source_archive(repo, full_sha, short_sha, source_zip_path)
        source_zip_bytes = source_zip_path.read_bytes()

        third_party_path = repo / "THIRD_PARTY.md"
        has_third_party = third_party_path.is_file()
        files: list[tuple[str, bytes, int]] = [
            ("linux.py", render_text(TEMPLATE_DIR / "linux.py", all_tokens, crlf=False), 0o100644),
            ("README.md", render_text(TEMPLATE_DIR / "README.md", all_tokens, crlf=False), 0o100644),
            ("runtime/COMMIT.txt", f"{full_sha}\n".encode("utf-8"), 0o100644),
            ("runtime/gpu-list.c", gpu_list_c_bytes, 0o100644),
            ("runtime/gpu-list.exe", probe_bytes, 0o100644),
            ("runtime/LICENSE", (repo / "LICENSE").read_bytes(), 0o100644),
            (f"runtime/ucl-source-{short_sha}.zip", source_zip_bytes, 0o100644),
            ("runtime/ucl.exe", ucl_bytes, 0o100644),
            ("Start-UCL.cmd", render_text(TEMPLATE_DIR / "Start-UCL.cmd", all_tokens, crlf=True), 0o100644),
            ("Start-UCL.ps1", render_text(TEMPLATE_DIR / "Start-UCL.ps1", all_tokens, crlf=True, bom=True), 0o100644),
            ("start-ucl.sh", render_text(TEMPLATE_DIR / "start-ucl.sh", all_tokens, crlf=False), 0o100755),
        ]
        if has_third_party:
            files.insert(6, ("runtime/THIRD_PARTY.md", third_party_path.read_bytes(), 0o100644))

        sums_lines = [f"{sha256_bytes(data)}  {rel}" for rel, data, _ in files]
        sums_bytes = ("\n".join(sums_lines) + "\n").encode("utf-8")

        zip_path = out_dir / "UCL-Start.zip"
        sha_path = out_dir / "UCL-Start.zip.sha256"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel, data, mode in files:
                add_zip_bytes(zf, f"UCL-Start/{rel}", data, mode=mode)
            add_zip_bytes(zf, "UCL-Start/SHA256SUMS.txt", sums_bytes, mode=0o100644)

        zip_sha = sha256_file(zip_path)
        sha_path.write_text(f"{zip_sha}  {zip_path.name}\n", encoding="utf-8", newline="\n")

        verify_archive(
            zip_path,
            sha_path,
            short_sha=short_sha,
            full_sha=full_sha,
            expected_ucl_sha=ucl_sha,
            expected_probe_sha=probe_sha,
            include_third_party=has_third_party,
        )
        print(
            f"Packaged {zip_path} ({zip_path.stat().st_size} B, sha256={zip_sha})\n"
            f"  commit={full_sha} ({short_sha}) version={version}\n"
            f"  ucl.exe={ucl_sha}\n"
            f"  gpu-list.exe={probe_sha}"
        )
        return zip_path, sha_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and verify UCL-Start.zip release archive.")
    parser.add_argument("--ucl-exe", type=Path, default=REPO_ROOT / "target" / "release" / "ucl.exe")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument("--commit", default=None, help="Git commit SHA to stamp/archive (default: HEAD)")
    parser.add_argument("--gpu-list-exe", type=Path, default=None, help="Prebuilt gpu-list.exe (default: compile from packaging/ucl-start/gpu-list.c)")
    args = parser.parse_args()
    build_package(
        repo=REPO_ROOT,
        ucl_exe=args.ucl_exe.resolve(),
        out_dir=args.out_dir.resolve(),
        commit=args.commit,
        gpu_list_exe=args.gpu_list_exe.resolve() if args.gpu_list_exe else None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
