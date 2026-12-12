"""End-to-end verification tests for scripts/package_ucl_start.py and packaging/ucl-start."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import package_ucl_start as pkg


class PackageUclStartTests(unittest.TestCase):
    def test_build_and_verify_archive_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_dir = Path(tmp)
            fake_ucl = tmp_dir / "ucl.exe"
            fake_ucl.write_bytes(b"MZ" + b"\x00" * 1022)
            out_dir = tmp_dir / "dist"

            zip_path, sha_path = pkg.build_package(
                repo=pkg.REPO_ROOT,
                ucl_exe=fake_ucl,
                out_dir=out_dir,
            )
            self.assertTrue(zip_path.is_file())
            self.assertTrue(sha_path.is_file())
            self.assertEqual(pkg.read_crate_version(pkg.REPO_ROOT), "0.1.0")

            # Extract gpu-list.exe and confirm it executes cleanly on Windows (even without hardware GPU, rc 0 or 2).
            if os.name == "nt":
                with zipfile.ZipFile(zip_path, "r") as zf:
                    probe = tmp_dir / "gpu-list.exe"
                    probe.write_bytes(zf.read("UCL-Start/runtime/gpu-list.exe"))
                res = subprocess.run([str(probe)], capture_output=True, text=True, timeout=15)
                self.assertIn(res.returncode, (0, 2), f"unexpected gpu-list.exe rc={res.returncode}: {res.stderr}")

            # Tamper check: changing sha file must fail verify_archive.
            bad_sha = tmp_dir / "bad.sha256"
            bad_sha.write_text("0" * 64 + "  UCL-Start.zip\n", encoding="utf-8")
            full_sha = pkg.git_output(pkg.REPO_ROOT, "rev-parse", "HEAD")
            with self.assertRaises(RuntimeError):
                pkg.verify_archive(
                    zip_path,
                    bad_sha,
                    short_sha=full_sha[:7],
                    full_sha=full_sha,
                    expected_ucl_sha=pkg.sha256_file(fake_ucl),
                    expected_probe_sha="0" * 64,
                )


if __name__ == "__main__":
    unittest.main()
