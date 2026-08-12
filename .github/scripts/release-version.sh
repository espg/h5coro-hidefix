#!/usr/bin/env bash
# Print the release version carried by the pushed tag, or fail.
#
# The tag is the single source of truth for the released version: Cargo.toml's
# [package] version is rewritten from it at build time (sync-version.sh), and
# pyproject.toml declares dynamic = ["version"], so maturin takes the Python
# version from Cargo.toml as well.
#
# Usage: release-version.sh [tag]
#   tag defaults to $GITHUB_REF (must be a refs/tags/ ref). A leading "v" is
#   stripped; the remainder must be a plain three-component release version.
set -euo pipefail

tag="${1:-}"
if [ -z "$tag" ]; then
  ref="${GITHUB_REF:-}"
  case "$ref" in
    refs/tags/*) tag="${ref#refs/tags/}" ;;
    *)
      echo "::error::release-version.sh needs a tag ref (GITHUB_REF='$ref') or an explicit tag argument." >&2
      exit 1
      ;;
  esac
fi

version="${tag#v}"

# The workflow's tag filter is "*", so a scratch/docs tag also reaches the build
# and publish jobs. Reject anything that is not a release version here, before a
# single artifact is built. Pre-release forms are deliberately not accepted: the
# semver spelling Cargo needs (0.4.0-rc.1) and the PEP 440 spelling that lands in
# the wheel name (0.4.0rc1) differ, which the artifact-name guard would have to
# reconcile. Relax this regex (and check-artifact-versions.sh with it) if
# pre-release tags are ever wanted.
if ! printf '%s' "$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$'; then
  echo "::error::tag '$tag' is not a release version: expected N.N.N (optionally v-prefixed)." >&2
  exit 1
fi

printf '%s\n' "$version"
