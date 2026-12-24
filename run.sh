#!/bin/sh
set -eu
cd "$(dirname "$0")"

if ! command -v watchexec >/dev/null 2>&1; then
    echo "Install watchexec with 'brew install watchexec' or 'cargo install --locked watchexec-cli'." >&2
    exit 1
fi

# Give Cook time to shut down its model workers before the next build.
exec watchexec --restart --stop-timeout 20s --shell=none \
    --watch-non-recursive . --watch src --watch cookbooks/engines --watch cookbooks/models \
    --exts rs,py,toml,lock \
    -- cargo run -- start --foreground --ttl 0
