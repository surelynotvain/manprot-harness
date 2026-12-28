#!/usr/bin/env bash
# Build the two portable CPU packages on Linux x86-64.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
mkdir -p dist build
work=$(mktemp -d "$root/build/stage.XXXXXXXX")
uv python install --no-bin --install-dir "$work/python" cpython-3.12.15-linux-x86_64-gnu cpython-3.12.15-windows-x86_64-none
uv export --locked --no-emit-project --no-hashes -o "$work/constraints.txt"
for os in linux windows; do
    dest="$work/$os/Manprot-Harness"
    mkdir -p "$dest"
    git archive HEAD | tar -xf - -C "$dest"
    if [[ $os == windows ]]; then
        target=windows
        site=Lib/site-packages
    else
        target=x86_64-manylinux_2_39
        site=lib/python3.12/site-packages
    fi
    mv "$work/python/cpython-3.12.15-$os-"* "$dest/runtime"
    uv pip install --target "$dest/runtime/$site" --python-version 3.12 --python-platform "$target" \
        --only-binary :all: --link-mode copy -r pyproject.toml -c "$work/constraints.txt"
    # uv-generated console scripts have build-host shebangs. Neither launcher uses them.
    mv "$dest/runtime/$site/bin" "$work/$os-scripts"
    if [[ $os == windows ]]; then
        [[ ! -L "$dest/runtime/python" ]] || mv "$dest/runtime/python" "$work/windows-link"
        cp "$dest/runtime/$site/PySide6/"msvcp140*.dll "$dest/runtime/"
        magick webui/mark-light.png -define icon:auto-resize=256,128,64,48,32,16 "$work/logo.ico"
        echo '1 ICON "logo.ico"' > "$work/app.rc"
        (cd "$work" && x86_64-w64-mingw32-windres app.rc -O coff -o app.o)
        x86_64-w64-mingw32-gcc -Os -s -municode -mwindows packaging/windows.c "$work/app.o" -o "$dest/Manprot Harness.exe"
        (cd "$work/$os" && zip -q -1 -r "$work/archive.zip" Manprot-Harness)
        mv "$work/archive.zip" "$root/dist/Manprot-Harness-windows-x64.zip"
    else
        (cd "$work/$os" && tar -cf - Manprot-Harness | gzip -1 > "$root/dist/Manprot-Harness-linux-x64.tar.gz")
    fi
done
(cd dist && sha256sum Manprot-Harness-linux-x64.tar.gz Manprot-Harness-windows-x64.zip > SHA256SUMS)
