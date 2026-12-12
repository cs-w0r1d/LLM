#!/usr/bin/env bash
# Publish the tested static files without checking out a second branch.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
npm test
if [[ -n $(git status --porcelain) ]]; then
  echo '请先提交源码，保持工作区干净。' >&2
  exit 1
fi
remote=$(git ls-remote origin refs/heads/gh-pages)
parents=()
if [[ -n "$remote" ]]; then
  git fetch --no-tags origin refs/heads/gh-pages
  parents=(-p "$(git rev-parse FETCH_HEAD)")
fi
tmp=$(mktemp -d)
trap 'rm -f "$tmp/index"; rmdir "$tmp"' EXIT
tree=$(
  export GIT_INDEX_FILE="$tmp/index" GIT_DIR="$(git rev-parse --absolute-git-dir)"
  cd dist
  export GIT_WORK_TREE="$PWD"
  git -c core.fileMode=false add --force --all .
  git write-tree
)
git cat-file -e "$tree:index.html"
commit=$(git commit-tree "$tree" "${parents[@]}" -m "Build LLM Atlas from $(git rev-parse HEAD)")
git push origin "$commit:refs/heads/gh-pages"
