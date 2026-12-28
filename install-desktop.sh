#!/usr/bin/env bash
# Install the launcher for this checkout, after extraction or uv sync.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
dest="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
test -x "$here/runtime/bin/python3" || test -x "$here/.venv/bin/python"
mkdir -p "$dest"
cat > "$dest/manprot-harness.desktop" <<ENTRY
[Desktop Entry]
Type=Application
Name=Manprot Harness
Comment=Chat with MP-02 and work with files in separate sandboxes
Exec="$here/launch.sh" desktop --continue
Icon=$here/webui/mark-light.png
Terminal=false
Categories=Development;
StartupNotify=true
ENTRY
if command -v desktop-file-validate >/dev/null; then
    desktop-file-validate "$dest/manprot-harness.desktop"
fi
if command -v update-desktop-database >/dev/null; then
    update-desktop-database "$dest"
fi
printf 'Installed %s\n' "$dest/manprot-harness.desktop"
