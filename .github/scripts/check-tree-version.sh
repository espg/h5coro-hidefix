#!/usr/bin/env bash
# Warn -- never fail -- when the release tag and the checked-in Cargo.toml
# version disagree.
#
# sync-version.sh already makes a mislabeled artifact impossible: the build jobs
# rewrite Cargo.toml/Cargo.lock from the tag, and check-artifact-versions.sh
# refuses to upload anything named otherwise. So the checked-in version can no
# longer break a release -- but it is still what every from-source install reads
# (pip install git+..., a local pip install ., any cargo consumer of a
# checkout), so letting it drift mislabels those. This is the nag for the
# `bump version to X` commit, not a gate.
#
# Usage: check-tree-version.sh [version] [manifest]
#   version defaults to release-version.sh's output, manifest to ./Cargo.toml.
#
# Unlike its sibling scripts this deliberately does not `set -e`: every path
# through it, including a failure to determine either version, exits 0 after
# saying what it saw.
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
manifest="${2:-Cargo.toml}"

if [ -n "${1:-}" ]; then
  version="$1"
elif ! version="$("$here/release-version.sh" 2>/dev/null)"; then
  # Its stderr is swallowed on purpose: it speaks in ::error:: annotations, and
  # nothing this script does should annotate a run as failing.
  echo "::warning::could not determine the release version from the tag; skipping the tag-vs-tree version check." >&2
  exit 0
fi

if [ ! -r "$manifest" ]; then
  echo "::warning::'$manifest' is not readable; skipping the tag-vs-tree version check." >&2
  exit 0
fi

# The [package] version is the only line-initial `version = ` in Cargo.toml;
# dependency versions live in inline tables. Same assumption sync-version.sh
# rewrites on.
tree_version="$(sed -n -E 's/^version = "(.*)"/\1/p' "$manifest" | head -n1)"

if [ -z "$tree_version" ]; then
  echo "::warning::no [package] version found in '$manifest'; skipping the tag-vs-tree version check." >&2
elif [ "$tree_version" = "$version" ]; then
  echo "checked-in version matches the release tag ($version)"
else
  echo "::warning::release tag is $version but the checked-in $manifest says $tree_version. The published artifacts carry $version (the build syncs them), but installs built from the tree -- pip install git+..., a local pip install ., cargo consumers -- will report $tree_version. Land a 'bump version to $version' commit on main." >&2
fi

exit 0
