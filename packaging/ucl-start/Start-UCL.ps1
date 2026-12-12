# Windows PowerShell 5.1 / PowerShell 7
[CmdletBinding()]
param(
    [Parameter(Position=0)][string]$Game,
    [string]$Gpu,
    [switch]$ListGpu,
    [switch]$Check,
    [switch]$Console
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$base = Join-Path $env:LOCALAPPDATA 'UCL-Start'
$cache = Join-Path $base 'downloads'
$bin = Join-Path $base 'windows-@UCL_SHORT_SHA@'
$uclHash = '@UCL_EXE_SHA256@'

function Confirm-FileHash([string]$File, [string]$Hash) {
    if (![IO.File]::Exists($File)) { return $false }
    $stream = [IO.File]::OpenRead($File)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-','') -eq $Hash }
    finally { $sha.Dispose(); $stream.Dispose() }
}
function Publish-File([string]$File, [string]$Destination) {
    if ([IO.File]::Exists($Destination)) { [IO.File]::Replace($File, $Destination, [NullString]::Value) }
    else { [IO.File]::Move($File, $Destination) }
}
function Get-UclPackage([string]$Name, [string]$Url, [string]$Hash) {
    $out = Join-Path $cache $Name
    if ($Hash -and (Confirm-FileHash $out $Hash)) { return $out }
    $temp = Join-Path $cache ([guid]::NewGuid().ToString('N') + '-' + $Name)
    try {
        Write-Host "Pobieram $Name"
        $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
        if (Test-Path -LiteralPath $curl) {
            & $curl -q -fLSs --proto '=https' --proto-redir '=https' --connect-timeout 20 --max-time 300 --retry 2 -o $temp $Url
            if ($LASTEXITCODE -ne 0) { throw "Pobieranie $Name nie powiodło się. Sprawdź połączenie z Internetem." }
        } else {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $temp -TimeoutSec 300
        }
        if ($Hash) {
            if (!(Confirm-FileHash $temp $Hash)) { throw "Niezgodna suma SHA-256 pliku $Name." }
        } else {
            $sig = Get-AuthenticodeSignature -LiteralPath $temp
            if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch '(^|, )O=Microsoft Corporation(,|$)') {
                throw 'Brak poprawnego podpisu Microsoft na instalatorze Visual C++.'
            }
        }
        Publish-File $temp $out
        return $out
    } finally { if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) } }
}
function Install-Libraries([string]$Name, [string]$Url, [string]$Hash, [string]$Target, [hashtable]$Files) {
    $null = [IO.Directory]::CreateDirectory($Target)
    $missing = @($Files.Keys | Where-Object {
        !(Confirm-FileHash (Join-Path $Target ([IO.Path]::GetFileName($_))) $Files[$_])
    })
    if (!$missing.Count) { return }
    $archive = Get-UclPackage $Name $Url $Hash
    $zip = [IO.Compression.ZipFile]::OpenRead($archive)
    try {
        foreach ($entryName in $missing) {
            $entry = $zip.Entries | Where-Object { $_.FullName.Replace('\','/') -eq $entryName } | Select-Object -First 1
            if (!$entry) { throw "Brak $entryName w $Name." }
            $dest = Join-Path $Target ([IO.Path]::GetFileName($entryName))
            $temp = $dest + '.' + [guid]::NewGuid().ToString('N')
            try {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $temp)
                if (!(Confirm-FileHash $temp $Files[$entryName])) { throw "Uszkodzony plik $entryName." }
                Publish-File $temp $dest
            } finally { if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) } }
        }
    } finally { $zip.Dispose() }
}
function Select-TitleFolder {
    if (!$Console -and [Environment]::UserInteractive) {
        try {
            Add-Type -AssemblyName System.Windows.Forms
            $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
            $dlg.Description = 'Wybierz folder rozpakowanej gry Xbox Series X|S z MicrosoftGame.config'
            $dlg.ShowNewFolderButton = $false
            try {
                if ($dlg.ShowDialog() -eq 'OK') { return $dlg.SelectedPath }
                return ''
            } finally { $dlg.Dispose() }
        } catch { Write-Host 'Wpisz lokalizację w konsoli.' }
    }
    return (Read-Host 'Folder rozpakowanej gry Xbox Series X|S (Enter anuluje)')
}
function Resolve-TitleFolder([string]$Path) {
    $Path = $Path.Trim().Trim('"')
    if (!(Test-Path -LiteralPath $Path -PathType Container)) { throw "Nie znaleziono folderu $Path." }
    $root = (Get-Item -LiteralPath $Path).FullName
    foreach ($sub in @('', 'Content')) {
        $p = if ($sub) { Join-Path $root $sub } else { $root }
        if (Test-Path -LiteralPath (Join-Path $p 'MicrosoftGame.config') -PathType Leaf) { return $p }
    }
    $exe = @(Get-ChildItem -LiteralPath $root -File -Filter '*.exe' | Where-Object { $_.Name -ne 'ucl.exe' })
    if ($exe.Count -eq 1) { return $root }
    throw 'Wybierz folder z MicrosoftGame.config albo z jednym plikiem EXE rozpakowanej gry.'
}
function Select-UclAdapter {
    $probe = Join-Path $PSScriptRoot 'runtime\gpu-list.exe'
    if (!(Confirm-FileHash $probe '@GPU_LIST_SHA256@')) {
        throw 'Niepoprawny runtime\gpu-list.exe. Rozpakuj ponownie cały pakiet.'
    }
    $rows = @(& $probe)
    if ($LASTEXITCODE -ne 0) { $rows = @() }
    $cards = @()
    foreach ($row in $rows) {
        if ($row -match '^(\d+)\t(\d+)\t(.+)$') {
            $cards += [pscustomobject]@{Id=$Matches[1]; MiB=$Matches[2]; Name=$Matches[3]}
        }
    }
    if ($cards.Count) {
        Write-Host 'Karty graficzne w kolejności UCL'
        foreach ($card in $cards) { Write-Host ("  [{0}] {1}  ({2} MiB VRAM)" -f $card.Id,$card.Name,$card.MiB) }
    } elseif ($ListGpu) { throw 'DXGI nie widzi żadnej karty sprzętowej.' }
    else { Write-Warning 'Nie udało się wykryć GPU przez DXGI. Sprawdź sterownik.' }
    if ($ListGpu) { return }
    $pick = $Gpu.Trim()
    if (!$pick -and $env:UCL_ADAPTER) {
        Write-Host "UCL_ADAPTER z otoczenia: $env:UCL_ADAPTER"
        return
    }
    if (!$pick -and !$Check -and $cards.Count -gt 1 -and ($Console -or ![Console]::IsInputRedirected)) {
        $pick = ([string](Read-Host 'Wybierz numer GPU (Enter = ustawienie UCL, domyślnie auto)')).Trim()
    }
    if (!$pick) { return }
    if ($pick -eq 'auto') { $env:UCL_ADAPTER = 'auto'; return }
    $found = @($cards | Where-Object { $_.Id -eq $pick })
    if (!$found.Count -and $pick -match '^[0-9]+$') {
        $found = @($cards | Where-Object { $_.Name -match "(?<![0-9])$pick(?![0-9])" })
    } elseif (!$found.Count) {
        $found = @($cards | Where-Object { $_.Name.IndexOf($pick,[StringComparison]::OrdinalIgnoreCase) -ge 0 })
    }
    if ($found.Count -ne 1) { throw 'Brak jednoznacznego dopasowania GPU. Podaj numer z listy albo auto.' }
    $env:UCL_ADAPTER = $found[0].Id
    Write-Host ("Wybrano [{0}] {1}" -f $env:UCL_ADAPTER,$found[0].Name)
}
try {
    if (![Environment]::Is64BitProcess -or [Environment]::OSVersion.Version.Major -lt 10) {
        throw 'Wymagany Windows 10/11 i 64-bitowy PowerShell.'
    }
    if ($ListGpu) { Select-UclAdapter; exit 0 }
    if (!$Game -and !$Check) {
        $Game = Select-TitleFolder
        if ([string]::IsNullOrWhiteSpace($Game)) { exit 0 }
    }
    if ($Game) {
        $Game = Resolve-TitleFolder $Game
        Write-Host "Folder gry: $Game"
    }
    Select-UclAdapter
    $null = [IO.Directory]::CreateDirectory($cache)
    $null = [IO.Directory]::CreateDirectory($bin)
    $ucl = Join-Path $bin 'ucl.exe'
    if (!(Confirm-FileHash $ucl $uclHash)) {
        $source = Join-Path $PSScriptRoot 'runtime\ucl.exe'
        if (!(Confirm-FileHash $source $uclHash)) { throw 'Brak poprawnego runtime\ucl.exe. Rozpakuj ponownie cały pakiet UCL-Start.' }
        $tmp = $ucl + '.' + [guid]::NewGuid().ToString('N')
        try {
            [IO.File]::Copy($source, $tmp)
            if (!(Confirm-FileHash $tmp $uclHash)) { throw 'Błąd kopiowania UCL.' }
            Publish-File $tmp $ucl
        } finally { if ([IO.File]::Exists($tmp)) { [IO.File]::Delete($tmp) } }
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $env:UCL_DXC_DIR = Join-Path $bin 'DXC'
    $env:UCL_D3D12_DIR = Join-Path $bin 'D3D12'
    Install-Libraries 'dxc_2026_11_26.zip' 'https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.10.2611/dxc_2026_11_26.zip' 'c3a3a2ae487b80907671eb2b141749a875fe316f50de228d1bf20eb96374f113' $env:UCL_DXC_DIR @{
        'bin/x64/dxcompiler.dll' = '518cca724267f5d89e1ab5610b70cdcb29311ed65bb9f20ce956f451e7245238'
        'bin/x64/dxil.dll' = '5f85c590a2580c261c8969d1667b8ffeb9bd4bb4e983e067ec880ae4e7039b85'
    }
    Install-Libraries 'Microsoft.Direct3D.D3D12.1.621.0.nupkg.zip' 'https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/1.621.0/microsoft.direct3d.d3d12.1.621.0.nupkg' '560fb6b1904812529fb505a71840674ec1f34bbe48fba47729170370cdaf0141' $env:UCL_D3D12_DIR @{
        'build/native/bin/x64/D3D12Core.dll' = '156098a8827828f378fc62d1a148b44cd062429e7dec14f109540f7b5b2048df'
        'build/native/bin/x64/D3D12StateObjectCompiler.dll' = 'adf712dbc25bedd5340a7ac03d984296b212520b6e4a56c866fa8587bec76f70'
    }
    if (!(Test-Path -LiteralPath (Join-Path $env:SystemRoot 'System32\vcruntime140.dll'))) {
        $installer = Get-UclPackage 'vc_redist.x64.exe' 'https://aka.ms/vc14/vc_redist.x64.exe' ''
        Write-Host 'Brak Microsoft Visual C++ x64. Potwierdź instalację w oknie Microsoft.'
        $proc = Start-Process -FilePath $installer -ArgumentList '/install','/norestart' -Wait -PassThru
        if ($proc.ExitCode -eq 3010) { throw 'Instalator wymaga ponownego uruchomienia Windows.' }
        if ($proc.ExitCode -ne 0) { throw "Błąd instalacji Visual C++ ($($proc.ExitCode))." }
    }
    $env:UCL_HOST = $null
    Push-Location -LiteralPath $bin
    try {
        $version = & $ucl --version
        if ($LASTEXITCODE -ne 0 -or "$version" -notmatch '^ucl\s') { throw 'UCL nie odpowiada na --version. Sprawdź biblioteki systemowe.' }
        Write-Host "$version | Windows x64 | DXC 1.10.2611 | Agility 1.621.0"
        if ($Check) { Write-Host 'UCL uruchamia się. Kontrola nie obejmuje renderowania ani zgodności gry.'; exit 0 }
        & $ucl run $Game
        $code = $LASTEXITCODE
        if ($code -ne 0) { Write-Host "UCL zakończył pracę z kodem $code. Sprawdź logi w katalogu danych UCL." }
        exit $code
    } finally { Pop-Location }
} catch {
    [Console]::Error.WriteLine("UCL-Start: " + $_.Exception.Message)
    exit 1
}
