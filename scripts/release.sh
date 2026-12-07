#!/usr/bin/env bash
# Cut a release: bump the version, roll the CHANGELOG, commit, tag, and (after asking) push.
#
# Usage: scripts/release.sh [--dry-run] <x.y.z>
#
# Run it from `main`, clean and up to date with origin. Pushing the `vX.Y.Z` tag starts the
# release workflow in GitHub Actions. With --dry-run every check runs and the would-be changes
# are printed, but nothing is written (failed checks are reported instead of aborting).
set -euo pipefail

dry_run=0
version=""
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=1 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    -*) echo "unknown flag: $arg" >&2; exit 2 ;;
    *) [[ -z "$version" ]] || { echo "usage: $0 [--dry-run] <x.y.z>" >&2; exit 2; }; version="$arg" ;;
  esac
done
[[ -n "$version" ]] || { echo "usage: $0 [--dry-run] <x.y.z>" >&2; exit 2; }

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/.." && pwd)"
cd "$root"
manifest="Cargo.toml"
changelog="CHANGELOG.md"
tag="v$version"
failed=0

# Abort on a failed check, or just note it under --dry-run.
fail() {
  if [[ $dry_run -eq 1 ]]; then
    echo "check failed (would abort): $*" >&2
    failed=1
  else
    echo "error: $*" >&2
    exit 1
  fi
}

# 0 when $1 < $2 (both x.y.z).
version_lt() {
  local IFS=.
  local -a a=($1) b=($2)
  local i
  for i in 0 1 2; do
    (( ${a[i]} < ${b[i]} )) && return 0
    (( ${a[i]} > ${b[i]} )) && return 1
  done
  return 1
}

[[ "$version" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]] \
  || { echo "error: '$version' is not a plain x.y.z version" >&2; exit 2; }

current="$(awk '
  /^\[workspace\.package\]/ { on = 1; next }
  /^\[/ { on = 0 }
  on && /^version[[:space:]]*=/ { split($0, parts, "\""); print parts[2]; exit }
' "$manifest")"
[[ -n "$current" ]] || { echo "error: no [workspace.package] version in $manifest" >&2; exit 1; }

# ---- checks ----
version_lt "$current" "$version" || fail "new version $version must be greater than the current $current"

branch="$(git rev-parse --abbrev-ref HEAD)"
[[ "$branch" == "main" ]] || fail "must be on main (on '$branch')"

[[ -z "$(git status --porcelain)" ]] || fail "working tree is not clean"

if git fetch --quiet origin; then
  if [[ "$branch" == "main" ]]; then
    [[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] \
      || fail "main is not up to date with origin/main (pull or push first)"
  fi
else
  fail "git fetch origin failed"
fi

if git rev-parse -q --verify "refs/tags/$tag" >/dev/null; then
  fail "tag $tag already exists"
fi

unreleased="$("$here/changelog-section.sh" Unreleased "$changelog" || true)"
# Only blank lines and ### headings counts as empty.
real_content="$(printf '%s\n' "$unreleased" | grep -Ev '^(#{3,}.*|[[:space:]]*)$' || true)"
[[ -n "$real_content" ]] || fail "the [Unreleased] section of $changelog is empty"

date_today="$(date +%Y-%m-%d)"

echo "Release $current -> $version ($tag, $date_today)"
echo "Release notes:"
echo "----------------------------------------"
echo "${unreleased:-<empty>}"
echo "----------------------------------------"

if [[ $dry_run -eq 1 ]]; then
  echo "Would: set [workspace.package] version = \"$version\" in $manifest"
  echo "Would: run cargo update -w so Cargo.lock follows"
  echo "Would: move [Unreleased] under '## [$version] - $date_today' in $changelog"
  echo "Would: commit 'release $tag' and create annotated tag $tag"
  echo "Would: ask to push main and $tag to origin"
  [[ $failed -eq 0 ]] || { echo "dry run: some checks failed, see above" >&2; exit 1; }
  echo "dry run: all checks passed"
  exit 0
fi

# ---- changes ----
tmp="$(mktemp)"
committed=0
# Any failure before the commit restores the files edited below.
cleanup() {
  rm -f "$tmp"
  if [[ $committed -eq 0 ]]; then
    git checkout -- "$manifest" "$changelog" Cargo.lock 2>/dev/null || true
  fi
}
trap cleanup EXIT

awk -v v="$version" '
  /^\[workspace\.package\]/ { on = 1 }
  /^\[/ && !/^\[workspace\.package\]/ { on = 0 }
  on && !done && /^version[[:space:]]*=/ { print "version = \"" v "\""; done = 1; next }
  { print }
' "$manifest" > "$tmp" && cat "$tmp" > "$manifest"

awk -v v="$version" -v d="$date_today" '
  /^## \[Unreleased\]/ && !done { print; print ""; print "## [" v "] - " d; done = 1; next }
  { print }
' "$changelog" > "$tmp" && cat "$tmp" > "$changelog"

cargo update -w --quiet

git add "$manifest" "$changelog" Cargo.lock
git commit --quiet -m "release $tag"
committed=1
git tag -a "$tag" -m "aks_whisper $version"
echo "Committed and tagged $tag."

echo "Push command: git push origin main $tag"
read -r -p "Push main + tag now? [y/N] " answer
if [[ "$answer" =~ ^[Yy]$ ]]; then
  git push origin main "$tag"
else
  echo "Not pushed. Run it yourself when ready: git push origin main $tag"
fi
