"""UCL-Start • Linux x86_64. All Windows libraries are app-local."""
import argparse
import ctypes
import fcntl
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share").absolute() / "ucl-start"
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").absolute() / "ucl-start"
BIN = BASE / "linux-@UCL_SHORT_SHA@"
PREFIX = BASE / "prefix"
UCL = "@UCL_EXE_SHA256@"
PROBE = "@GPU_LIST_SHA256@"
WINE = "wine-11.23-amd64-wow64"
ASSETS = [
    ("microsoft/DirectXShaderCompiler", "v1.10.2611", "dxc_2026_11_26.zip",
     "c3a3a2ae487b80907671eb2b141749a875fe316f50de228d1bf20eb96374f113", {
         "bin/x64/dxcompiler.dll": "518cca724267f5d89e1ab5610b70cdcb29311ed65bb9f20ce956f451e7245238",
         "bin/x64/dxil.dll": "5f85c590a2580c261c8969d1667b8ffeb9bd4bb4e983e067ec880ae4e7039b85"}),
    ("doitsujin/dxvk", "v3.2.1", "dxvk-3.2.1.tar.gz",
     "18798917339c189a6b310f7f72a52fb85bbffc3b2c947b7934b5d271e522405c", {
         "dxvk-3.2.1/x64/dxgi.dll": "eeada6e931a810333c8888dc7eea7195c7ed735ec8f7cebbbbb9ff6eac26e401",
         "dxvk-3.2.1/x64/d3d11.dll": "6ddc278ea2cab3bc86ccbc82d3d11f38a8c9acc5f5068e3cce8b5ec0f7db761a"}),
    ("HansKristian-Work/vkd3d-proton", "v3.2", "vkd3d-proton-3.2.tar.zst",
     "48c7bec7ce0846d045d97998a66a9d1a34bc7643ef6dae75a3cb81e810d08d9b", {
         "vkd3d-proton-3.2/x64/d3d12.dll": "c53ef84c0948df474b71c50c70dfd3e885101af3a5582c276a48e181e760c90b",
         "vkd3d-proton-3.2/x64/d3d12core.dll": "9718e470804f3f1bd78fa2cb6af8dbecbb1b2184d2becab35b513723be8a5340"}),
]


def valid(file, expected):
    if not file.is_file():
        return False
    sha = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest() == expected


def save(stream, dest, sha):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "download"
        with path.open("wb") as f:
            shutil.copyfileobj(stream, f, 1024 * 1024)
        if not valid(path, sha):
            raise ValueError(f"Niezgodna suma SHA-256 pliku {dest.name}")
        path.replace(dest)


def fetch(repo, tag, name, sha):
    cached = CACHE / name
    if not valid(cached, sha):
        url = f"https://github.com/{repo}/releases/download/{tag}/{name}"
        print(f"Pobieram {name}", flush=True)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    if not response.url.startswith("https://"):
                        raise ValueError("Przekierowanie poza HTTPS")
                    save(response, cached, sha)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
    return cached


def zstd_archive(file):
    # The pinned archive is small. A bounded libzstd call also works on Python < 3.14.
    data = file.read_bytes()
    lib = ctypes.CDLL("libzstd.so.1")
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    buf = ctypes.create_string_buffer(64 << 20)
    n = lib.ZSTD_decompress(buf, len(buf), data, len(data))
    if n > len(buf):
        raise ValueError("Nie udało się rozpakować vkd3d-proton")
    return tarfile.open(fileobj=io.BytesIO(buf[:n]), mode="r:")


def install():
    for binary, sha in (("ucl.exe", UCL), ("gpu-list.exe", PROBE)):
        exe = BIN / binary
        if not valid(exe, sha):
            source = HERE / "runtime" / binary
            if not source.is_file():
                raise ValueError(f"Brak runtime/{binary}. Rozpakuj cały pakiet UCL-Start.")
            with source.open("rb") as f:
                save(f, exe, sha)
    for repo, tag, name, digest, entries in ASSETS:
        missing = {n: sha for n, sha in entries.items() if not valid(BIN / Path(n).name, sha)}
        if not missing:
            continue
        file = fetch(repo, tag, name, digest)
        if name.endswith(".zip"):
            with zipfile.ZipFile(file) as z:
                index = {x.replace("\\", "/"): x for x in z.namelist()}
                for n, sha in missing.items():
                    with z.open(index[n]) as f:
                        save(f, BIN / Path(n).name, sha)
        else:
            with (zstd_archive(file) if name.endswith(".zst") else tarfile.open(file, "r:gz")) as t:
                for n, sha in missing.items():
                    if not t.getmember(n).isfile():
                        raise ValueError(n)
                    with t.extractfile(n) as f:
                        save(f, BIN / Path(n).name, sha)


def wine_binary(system):
    if system:
        wine = shutil.which("wine") or shutil.which("wine64")
        if not wine:
            raise ValueError("Nie znaleziono systemowego Wine. Uruchom bez --system-wine.")
        return Path(wine)
    wine = BASE / WINE / "bin/wine"
    def ready(root):
        return (valid(root / "bin/wine", "db445fa39e621ccdf9c8113a7666eda65c9cec8d004ed48f8279a4eedc25ec74")
                and valid(root / "bin/wineserver", "43b0c806a8a86fced5d8c08d98292530c7766439014b0fb865340a02e3625ca5")
                and os.access(root / "bin/wine", os.X_OK)
                and any(root.glob("lib*/wine/x86_64-windows/ntdll.dll")))
    if not ready(BASE / WINE):
        file = fetch("Kron4ek/Wine-Builds", "11.23", WINE + ".tar.xz",
                     "9f5cda8a0f5f8ca0e08337fd133952ae49f0eddf9f63a6879ccec47cdfcc294d")
        print("Przygotowuję prywatne Wine…", flush=True)
        with tempfile.TemporaryDirectory(dir=BASE) as tmp:
            subprocess.run(["tar", "--no-same-owner", "-xJf", file, "-C", tmp], check=True)
            tree = Path(tmp) / WINE
            if not ready(tree):
                raise ValueError("Niekompletne Wine lub brak prawa wykonywania w katalogu użytkownika.")
            target = BASE / WINE
            if target.exists():
                target.rename(BASE / (WINE + ".old-" + str(time.time_ns())))
            tree.rename(target)
    return wine


def gpu_notice():
    # Avoid rejecting machines with nonstandard GPU devices (e.g. GPU passthrough).
    if shutil.which("vulkaninfo"):
        try:
            p = subprocess.run(["vulkaninfo", "--summary"], text=True, capture_output=True,
                               errors="replace", timeout=10)
            kinds = re.findall(r"deviceType\s*=\s*(\w+)", p.stdout)
            if kinds and all(k.upper().endswith("CPU") for k in kinds):
                print("Uwaga! Vulkan widzi tylko procesor. Sprawdź sterownik Vulkan i dostęp do GPU.", flush=True)
                return
            if p.returncode == 0 and kinds:
                return
        except (OSError, subprocess.TimeoutExpired):
            pass
    nodes = list(Path("/dev/dri").glob("renderD*")) + list(Path("/dev").glob("nvidia[0-9]*"))
    if not any(os.access(p, os.R_OK | os.W_OK) for p in nodes):
        print("Uwaga! Nie wykryto dostępnego urządzenia renderującego w /dev/dri ani /dev/nvidia*. "
              "Sprawdź sprzętowy Vulkan (vulkaninfo --summary).", flush=True)


def choose(value):
    if not value:
        if sys.stdin.isatty() or not stat.S_ISCHR(os.fstat(sys.stdin.fileno()).st_mode):
            value = input("Folder rozpakowanej gry Xbox Series X|S (Enter anuluje): ").strip()
        elif shutil.which("zenity"):
            p = subprocess.run(["zenity", "--file-selection", "--directory", "--title=Folder gry Xbox Series X|S"],
                               capture_output=True, text=True)
            if p.returncode:
                raise SystemExit(0)
            value = p.stdout.rstrip("\n")
        else:
            raise ValueError("Uruchom w terminalu albo podaj ścieżkę gry jako argument.")
        if not value:
            raise SystemExit(0)
        if value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Nie znaleziono folderu {root}")
    for path in (root, root / "Content", root / "content"):
        if path.is_dir() and any(p.name.lower() == "microsoftgame.config" and p.is_file() for p in path.iterdir()):
            return path
    if len([p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".exe" and p.name.lower() != "ucl.exe"]) == 1:
        return root
    raise ValueError("Wybierz folder z MicrosoftGame.config albo z jednym plikiem EXE rozpakowanej gry.")


def select_gpu(cards, args, env):
    if cards:
        print("Karty graficzne w kolejności UCL")
        for i, mib, name in cards:
            print(f"  [{i}] {name}  ({mib} MiB VRAM)")
    elif args.list_gpus:
        raise ValueError("DXGI nie widzi żadnej karty sprzętowej.")
    else:
        print("Nie wykryto GPU przez DXGI. Sprawdź sterownik Vulkan.")
    if args.list_gpus:
        return
    pick = (args.gpu or "").strip()
    if not pick and env.get("UCL_ADAPTER"):
        print("UCL_ADAPTER z otoczenia:", env["UCL_ADAPTER"], flush=True)
        return
    if not pick and not args.check and len(cards) > 1:
        if sys.stdin.isatty():
            pick = input("Wybierz numer GPU (Enter = ustawienie UCL, domyślnie auto): ").strip()
        elif not args.folder and shutil.which("zenity") and stat.S_ISCHR(os.fstat(sys.stdin.fileno()).st_mode):
            cmd = ["zenity", "--list", "--title=Wybór GPU", "--column=Numer", "--column=Karta",
                   "auto", "Automatycznie"]
            for i, mib, name in cards:
                cmd.extend([i, f"{name} ({mib} MiB)"])
            result = subprocess.run(cmd, text=True, capture_output=True)
            if result.returncode:
                raise SystemExit(0)
            pick = result.stdout.strip()
    if not pick:
        return
    if pick.lower() == "auto":
        env["UCL_ADAPTER"] = "auto"
        return
    found = [c for c in cards if c[0] == pick]
    if not found and pick.isdecimal():
        found = [c for c in cards if re.search(r"(?<![0-9])" + re.escape(pick) + r"(?![0-9])", c[2])]
    elif not found:
        found = [c for c in cards if pick.casefold() in c[2].casefold()]
    if len(found) != 1:
        raise ValueError("Brak jednoznacznego dopasowania GPU. Podaj numer z listy albo auto.")
    env["UCL_ADAPTER"] = found[0][0]
    print(f"Wybrano [{found[0][0]}] {found[0][2]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Uruchom rozpakowany tytuł Xbox Series X|S przez UCL.")
    parser.add_argument("folder", nargs="?")
    parser.add_argument("--check", action="store_true", help="Przygotuj pliki i sprawdź start UCL bez gry.")
    parser.add_argument("--gpu", help="Numer GPU w UCL, część nazwy albo auto.")
    parser.add_argument("--list-gpus", action="store_true", help="Pokaż karty widoczne w Wine bez gry.")
    parser.add_argument("--system-wine", action="store_true", help="Użyj Wine z PATH zamiast przenośnego Wine.")
    args = parser.parse_args()
    if os.geteuid() == 0:
        raise ValueError("Uruchom bez sudo.")
    game = choose(args.folder) if not args.list_gpus and (args.folder or not args.check) else None
    if game:
        print("Folder gry:", game, flush=True)
    gpu_notice()
    for p in (CACHE, BIN, PREFIX):
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (BASE / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        install()
        wine = wine_binary(args.system_wine)
    env = os.environ.copy()
    for key in ("UCL_HOST", "UCL_DXC_DIR", "UCL_D3D12_DIR", "WINESERVER", "WINELOADER", "WINEDLLPATH", "WINEARCH"):
        env.pop(key, None)
    env["WINEPREFIX"] = str(PREFIX)
    env["PATH"] = str(wine.parent) + ":" + env["PATH"]
    env["WINEDLLOVERRIDES"] = "d3d12,d3d12core,dxgi,d3d11,dxcompiler,dxil=n,b"
    env.setdefault("WINEDEBUG", "-all")
    def output(*cmd):
        return subprocess.check_output([wine, *cmd], cwd=BIN, env=env, text=True,
                                       errors="replace", timeout=120).strip()
    print(output("--version"), flush=True)
    if not (PREFIX / "system.reg").exists():
        print("Tworzę osobne środowisko Wine. Pierwsze uruchomienie może chwilę potrwać.", flush=True)
        setup = dict(env, WINEDLLOVERRIDES="mscoree,mshtml=")
        subprocess.run([wine, "wineboot", "-i"], cwd=BIN, env=setup, check=True, timeout=150)
    version = output("ucl.exe", "--version")
    if not version.lower().startswith("ucl "):
        raise ValueError(f"Brak odpowiedzi UCL na --version. {version}")
    print(f"{version} | DXC 1.10.2611 | DXVK 3.2.1 | vkd3d-proton 3.2", flush=True)
    probe = subprocess.run([wine, "gpu-list.exe"], cwd=BIN, env=dict(env, DXVK_LOG_LEVEL="none"),
                           text=True, encoding="utf-8", errors="replace", timeout=45, capture_output=True)
    cards = re.findall(r"^(\d+)\t(\d+)\t([^\r\n]+)$", probe.stdout, re.M) if probe.returncode == 0 else []
    select_gpu(cards, args, env)
    if args.list_gpus:
        return 0
    if game:
        win_path = output("winepath", "-w", str(game))
        if not win_path or "\n" in win_path:
            raise ValueError("Wine nie widzi ścieżki gry.")
        print("Ścieżka w Wine:", win_path, flush=True)
    if args.check:
        print("UCL uruchamia się. Kontrola nie obejmuje renderowania ani zgodności gry.")
        return 0
    if not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        raise ValueError("Uruchom grę w sesji graficznej Linux.")
    return subprocess.call([wine, "ucl.exe", "run", win_path], cwd=BIN, env=env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, EOFError, ValueError, KeyError, subprocess.SubprocessError, tarfile.TarError, zipfile.BadZipFile) as exc:
        sys.exit(f"UCL-Start: {exc}")
    except KeyboardInterrupt:
        sys.exit(130)
