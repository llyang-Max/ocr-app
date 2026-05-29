#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v gh >/dev/null 2>&1; then
  echo "GitHub CLI is required to trigger a Windows build from macOS."
  echo "Install gh, push this repo to GitHub, then run this script again."
  exit 1
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "This folder is not a git repository. Put it in a GitHub repo first."
  exit 1
fi

branch="$(git branch --show-current)"
if [ -z "$branch" ]; then
  echo "Could not detect current git branch."
  exit 1
fi

gh workflow run build-windows.yml --ref "$branch"
echo "Windows build started on GitHub Actions."
echo "Open the run list with: gh run list --workflow build-windows.yml"
