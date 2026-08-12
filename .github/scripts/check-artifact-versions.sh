#!/usr/bin/env bash
# Fail before uploading if any built artifact is not named for the release tag.
#
# This is the backstop for the failure that motivated sync-version.sh: mislabeled
# wheels were only caught by PyPI itself, after the tag existed and the build had
# reported success.
#
# Usage: check-artifact-versions.sh <version> [dist-dir]
set -euo pipefail

version="${1:?usage: check-artifact-versions.sh <version> [dist-dir]}"
dist="${2:-dist}"

shopt -s nullglob
files=("$dist"/*.whl "$dist"/*.tar.gz)
if [ "${#files[@]}" -eq 0 ]; then
  echo "::error::no wheels or sdist found in '$dist'." >&2
  exit 1
fi

# PyPI normalizes the distribution name to h5coro_hidefix in artifact filenames.
status=0
for f in "${files[@]}"; do
  base="$(basename "$f")"
  case "$base" in
    h5coro_hidefix-"$version"-*.whl | h5coro_hidefix-"$version".tar.gz)
      echo "ok       $base"
      ;;
    *)
      echo "::error::artifact '$base' does not carry the tag version $version." >&2
      status=1
      ;;
  esac
done

[ "$status" -eq 0 ] || exit 1
echo "all ${#files[@]} artifacts carry version $version"
