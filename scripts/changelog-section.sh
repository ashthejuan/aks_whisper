#!/usr/bin/env bash
# Print the body of one version's section from CHANGELOG.md (without the heading).
# Usage: scripts/changelog-section.sh <x.y.z|Unreleased> [changelog-file]
set -euo pipefail

version="${1:-}"
file="${2:-$(dirname "$0")/../CHANGELOG.md}"
[[ -n "$version" ]] || { echo "usage: $0 <x.y.z|Unreleased> [file]" >&2; exit 2; }
[[ -f "$file" ]] || { echo "no such file: $file" >&2; exit 2; }

awk -v want="$version" '
  /^## \[/ {
    if (on) exit
    name = $0
    sub(/^## \[/, "", name)
    sub(/\].*$/, "", name)
    on = (name == want)
    found = found || on
    next
  }
  on { lines[++n] = $0 }
  END {
    if (!found) { print "section not found: " want > "/dev/stderr"; exit 1 }
    s = 1; while (s <= n && lines[s] ~ /^[[:space:]]*$/) s++
    e = n; while (e >= s && lines[e] ~ /^[[:space:]]*$/) e--
    for (i = s; i <= e; i++) print lines[i]
  }
' "$file"
