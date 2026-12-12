#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ $(uname -sm) != "Linux x86_64" ]]; then echo "Wymagany Linux x86_64." >&2; exit 1; fi
if (( EUID == 0 )); then echo "Uruchom jako zwykły użytkownik, bez sudo." >&2; exit 1; fi

# Only the package manager runs with elevated rights. The title and Wine never do.
install_missing() {
    local cmd=$1
    shift
    printf 'Brakuje pakietów systemowych: %s\n' "$*"
    local answer
    read -r -p "Zainstalować je przez $cmd? [t/N] " answer || return 1
    [[ "$answer" == [TtYy] ]] || return 1
    case "$cmd" in
      apt-get) sudo apt-get update && sudo apt-get install -y --no-install-recommends "$@" ;;
      dnf) sudo dnf install -y "$@" ;;
      pacman) sudo pacman -S --needed "$@" ;;
      zypper) sudo zypper install -y "$@" ;;
    esac
}
manager=''
for m in apt-get dnf pacman zypper; do
    if command -v "$m" >/dev/null; then manager=$m; break; fi
done
deps=()
check_dep() {
    local check=$1 apt=$2 fedora=$3 arch=$4 suse=$5
    if [[ $check == lib*.so.* ]]; then
        [[ "$ldlibs" != *" $check "* ]] || return 0
    else
        if command -v "$check" >/dev/null; then return 0; fi
    fi
    case "$manager" in
      apt-get) deps+=("$apt") ;;
      dnf) deps+=("$fedora") ;;
      pacman) deps+=("$arch") ;;
      zypper) deps+=("$suse") ;;
      *) echo "Zainstaluj brakującą zależność: $check" >&2; exit 1 ;;
    esac
}
check_dep python3 python3 python3 python python3
check_dep tar tar tar tar tar
check_dep xz xz-utils xz xz xz
if [[ ! -s /etc/ssl/certs/ca-certificates.crt && ! -s /etc/pki/tls/certs/ca-bundle.crt && ! -s /etc/ssl/cert.pem ]]; then
    deps+=(ca-certificates)
fi
ldlibs=$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null | tr '\t' ' ' || :)
if [[ -n "$ldlibs" ]]; then
    check_dep libvulkan.so.1 libvulkan1 vulkan-loader vulkan-icd-loader libvulkan1
    check_dep libzstd.so.1 libzstd1 libzstd zstd libzstd1
    check_dep libX11.so.6 libx11-6 libX11 libx11 libX11-6
    check_dep libXext.so.6 libxext6 libXext libxext libXext6
    check_dep libXrender.so.1 libxrender1 libXrender libxrender libXrender1
    check_dep libXrandr.so.2 libxrandr2 libXrandr libxrandr libXrandr2
    check_dep libfreetype.so.6 libfreetype6 freetype freetype2 libfreetype6
    check_dep libfontconfig.so.1 libfontconfig1 fontconfig fontconfig libfontconfig1
    alsa=libasound2
    if [[ $manager == apt-get ]] && apt-cache show libasound2t64 >/dev/null 2>&1; then alsa=libasound2t64; fi
    check_dep libasound.so.2 "$alsa" alsa-lib alsa-lib libasound2
fi
if (( ${#deps[@]} )); then
    if [[ ! $manager ]] || ! command -v sudo >/dev/null; then
        echo "Zainstaluj pakiety: ${deps[*]}" >&2; exit 1
    fi
    install_missing "$manager" "${deps[@]}"
fi
exec python3 -I -B "$here/linux.py" "$@"
