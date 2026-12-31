# UCL-Start • Windows i Linux

Wypakuj **cały ZIP** do nowego folderu. Zostaw podfolder **runtime** obok skryptów. Przy pierwszym starcie potrzebny jest internet. Kolejne uruchomienia korzystają z lokalnych plików.

Przygotuj własny, rozpakowany tytuł Xbox Series X|S w formacie GDK (Scarlett). Wskaż katalog z plikiem `MicrosoftGame.config` i plikami gry albo jego katalog nadrzędny, jeśli gra leży w podfolderze `Content`. Gdy brakuje konfiguracji, skrypt akceptuje także folder z jednym EXE na najwyższym poziomie. Uruchamiaj wyłącznie zaufane pliki. UCL wykonuje kod gry na komputerze.

Pakiet nie zawiera gier. UCL ma ograniczoną zgodność z tytułami. Obrazy płyt, archiwa i zaszyfrowane pakiety nie są obsługiwane przez ten skrypt. Tytułów z Xbox 360 i pierwszego Xbox ten pakiet nie uruchomi: potrzebują osobnych rdzeni, których w nim nie ma. [Opis w README projektu](https://github.com/grzegorz2047/ucl#xbox-360-and-the-original-xbox).

## Windows 10/11 x64

1. Kliknij dwukrotnie **Start-UCL.cmd**.
2. Wybierz folder gry i zatwierdź.
3. Zaczekaj na pobranie bibliotek i uruchomienie. Jeśli brakuje Visual C++ x64, potwierdź instalację w oknie Microsoftu.

Możesz też otworzyć PowerShell w wypakowanym katalogu i wykonać jedno z poleceń.

```powershell
.\Start-UCL.cmd -Console
.\Start-UCL.cmd "D:\Gry\Wybrany tytuł"
.\Start-UCL.cmd -Check
```

`-Console` pyta o ścieżkę w terminalu. `-Check` przygotowuje pliki i sprawdza odpowiedź na `ucl.exe --version`. Opcjonalnie przyjmuje `-Game "D:\Gry\Wybrany tytuł"`. Jeśli system blokuje pobrany skrypt, sprawdź pochodzenie paczki i lokalne zasady uruchamiania PowerShell. Nie trzeba zmieniać polityki całego systemu.

- Skrypt używa Windows PowerShell, pobiera [DXC 1.10.2611](https://github.com/microsoft/DirectXShaderCompiler/releases/tag/v1.10.2611) i [Agility SDK 1.621.0](https://www.nuget.org/packages/Microsoft.Direct3D.D3D12/1.621.0). Dla instalatora [Visual C++](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) sprawdza podpis Microsoft.
- Wymagana jest karta graficzna z odpowiednim sterownikiem D3D12. UCL wymaga Shader Model 6.6. W części gier do renderowania geometrii potrzebne są mesh shadery. Niektóre funkcje online mogą wymagać dodatkowych usług Xbox.
- Pliki uruchomieniowe i pobrane archiwa znajdziesz w `%LOCALAPPDATA%\UCL-Start`. Domyślny katalog danych tytułu to `%LOCALAPPDATA%\UCL\<tytuł>\`.

## Linux x86_64

W sesji graficznej otwórz terminal w wypakowanym folderze. Uruchom jako zwykły użytkownik.

```bash
bash ./start-ucl.sh
```

Po pytaniu wklej pełną ścieżkę katalogu gry i naciśnij Enter. Możesz również podać ścieżkę w poleceniu albo sprawdzić konfigurację bez gry.

```bash
bash ./start-ucl.sh "/home/anna/Gry/Wybrany tytuł"
bash ./start-ucl.sh --check
bash ./start-ucl.sh --system-wine "/home/anna/Gry/Wybrany tytuł"
```

- Skrypt używa Bash, Pythona 3, tar, xz, libzstd i standardowych bibliotek systemu z glibc. Dla APT, DNF, Pacmana i Zyppera proponuje instalację wykrytych braków. Tylko menedżer pakietów korzysta z sudo, po potwierdzeniu użytkownika.
- Domyślnie pobiera prywatne [Wine 11.23 WoW64](https://github.com/Kron4ek/Wine-Builds/releases/tag/11.23), DXC dla Windows, [DXVK 3.2.1](https://github.com/doitsujin/dxvk/releases/tag/v3.2.1) oraz [vkd3d-proton 3.2](https://github.com/HansKristian-Work/vkd3d-proton/releases/tag/v3.2). Opcja `--system-wine` korzysta z zainstalowanego Wine. Oba tryby używają tego samego osobnego prefiksu UCL-Start.
- Potrzebny jest działający 64-bitowy sterownik Vulkan z funkcjami wymaganymi przez warstwy graficzne. Skrypt nie wymienia sterownika GPU. Jeśli `vulkaninfo --summary` pokazuje tylko llvmpipe, system renderuje na CPU. Sprawdź dostęp do GPU i sterownik swojej karty.
- Pliki programu i prefiks Wine są domyślnie w `~/.local/share/ucl-start`. Archiwa trafiają do `~/.cache/ucl-start`. Skrypt respektuje XDG_DATA_HOME oraz XDG_CACHE_HOME. Zapisy i logi znajdują się w `prefix/drive_c/users/<użytkownik>/AppData/Local/UCL/<tytuł>/`. Przed usunięciem prefiksu zrób kopię zapisów.

## Komputer z kilkoma kartami graficznymi

Przy uruchamianiu interaktywnym, gdy UCL widzi kilka kart, po wyborze folderu pojawi się lista z numerami i ilością dedykowanej pamięci. Wpisz numer wybranej karty. Na laptopie zwykle warto wybrać kartę dedykowaną. Enter zachowuje ustawienie UCL dla tytułu, domyślnie automatyczne. Tryb `auto` preferuje karty sprzętowe według kolejności wysokiej wydajności DXGI. Numery zaczynają się od zera i mogą być inne niż w Menedżerze zadań. Dla dwóch kart o tej samej nazwie użyj numeru z aktualnej listy.

Windows w PowerShell

```powershell
.\Start-UCL.cmd -ListGpu
.\Start-UCL.cmd -Gpu 0 "D:\Gry\Wybrany tytuł"
.\Start-UCL.cmd -Gpu "RTX 3060"
```

Linux w terminalu

```bash
bash ./start-ucl.sh --list-gpus
bash ./start-ucl.sh --gpu 0 "/home/anna/Gry/Wybrany tytuł"
bash ./start-ucl.sh --gpu "RTX 3060"
```

Skrypt przekazuje wybór do UCL przez `UCL_ADAPTER` tylko na czas uruchomienia. Parametr w poleceniu ma pierwszeństwo, następnie istniejąca zmienna UCL_ADAPTER, a potem wybór interaktywny lub konfiguracja gry. Parametr `-Gpu auto` lub `--gpu auto` pomija pytanie. Krótki fragment nazwy może pasować do kilku kart. Wtedy podaj numer. Linux pokazuje karty dostępne przez Wine i DXVK. Przy pierwszym wywołaniu listy przygotowuje te zależności.

Po starcie sprawdź wiersz `GPU:` w komunikatach UCL. Widoczność karty w DXGI nie gwarantuje obsługi wymaganych shaderów. Przy błędach dotyczących SM 6.6 lub rozmiaru fali wybierz inną kartę. UCL potrzebuje obsługi fal 32- lub 64-wątkowych. Źródło pomocniczego programu do odczytu listy kart jest w `runtime/gpu-list.c`.

## Jak diagnozować start

Skrypty wykonują bezpośrednio `ucl.exe run "<folder>"`. Linux wcześniej przelicza ścieżkę przez winepath. Skrypty nie kopiują bibliotek do katalogu gry. Nazwa tytułu i ścieżka nie są wysyłane do serwisów pobierania zależności.

Tryb kontroli potwierdza przygotowanie plików i start programu. Zgodność konkretnego tytułu oraz renderowanie wymagają osobnego sprawdzenia. Przy błędach uruchom skrypt w terminalu, zachowaj komunikaty i sprawdź pliki `logs/ucl.log` oraz `logs/report.json` w katalogu danych tytułu. Ustawienie UCL_DATA_ROOT może zmienić ten katalog.

Przy uszkodzeniu biblioteki uruchom skrypt ponownie. Zweryfikuje sumy SHA-256 i odtworzy brakujące biblioteki z archiwów. Jeśli brakuje samego `runtime/ucl.exe`, wypakuj ponownie cały ZIP.

## Wersja

Dołączony [UCL](https://github.com/grzegorz2047/ucl) to kompilacja Windows x64 @UCL_VERSION@ z rewizji `@UCL_FULL_SHA@` (`@UCL_SHORT_SHA@`). Archiwum źródeł (`runtime/ucl-source-@UCL_SHORT_SHA@.zip`), identyfikator rewizji (`runtime/COMMIT.txt`), warunki GPL-3.0-or-later (`runtime/LICENSE`) i informacje o komponentach zewnętrznych (`runtime/THIRD_PARTY.md`) znajdują się w katalogu `runtime`. Biblioteki zewnętrzne są pobierane bezpośrednio od ich dostawców.
