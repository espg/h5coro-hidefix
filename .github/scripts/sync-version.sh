#!/usr/bin/env bash
# Write the tag's version into Cargo.toml and Cargo.lock before building.
#
# Every build job checks out the tagged commit fresh, so this has to run in each
# of them. Without it the wheels carry whatever version the commit's Cargo.toml
# happened to hold: tag 0.3.2 was cut on a commit still saying 0.3.1, all builds
# went green, and the mislabeled artifacts only failed at the PyPI upload with
# "File already exists".
#
# Cargo.lock is rewritten too because it repeats this package's own version and
# the wheel builds pass --locked, which refuses to run against a stale lockfile.
#
# Usage: sync-version.sh [version]   (defaults to release-version.sh's output)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
version="${1:-$("$here/release-version.sh")}"

# mktemp + mv rather than `sed -i`, whose in-place spelling differs between GNU
# and BSD/macOS sed. Cargo.toml holds exactly one line-initial `version = `, in
# [package]; dependency versions live in inline tables and are not line-initial.
tmp="$(mktemp)"
sed -E 's/^version = ".*"/version = "'"$version"'"/' Cargo.toml > "$tmp"
mv "$tmp" Cargo.toml

# In Cargo.lock, rewrite only the [[package]] block for this crate.
tmp="$(mktemp)"
awk -v ver="$version" '
  /^\[\[package\]\]/ { in_pkg = 0 }
  /^name = "h5coro-hidefix"$/ { in_pkg = 1 }
  in_pkg && /^version = / { $0 = "version = \"" ver "\""; in_pkg = 0 }
  { print }
' Cargo.lock > "$tmp"
mv "$tmp" Cargo.lock

# Fail loudly if either rewrite was a no-op, so a stale version cannot ship.
grep -qxF "version = \"$version\"" Cargo.toml || {
  echo "::error::Cargo.toml version sync did not apply (expected version = \"$version\")." >&2
  exit 1
}
grep -A1 -xF 'name = "h5coro-hidefix"' Cargo.lock | grep -qxF "version = \"$version\"" || {
  echo "::error::Cargo.lock version sync did not apply (expected version = \"$version\")." >&2
  exit 1
}

echo "version synced to $version"
grep -m1 '^version = ' Cargo.toml
