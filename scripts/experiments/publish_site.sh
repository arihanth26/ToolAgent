#!/bin/bash
# Build the static site (recorded artifacts + committed dashboard snapshot) and publish it to the gh-pages branch.
# GitHub Pages then serves it at https://<owner>.github.io/ToolAgent/ (Settings -> Pages -> Deploy from branch: gh-pages).
# No cluster access: it only uses files committed in this repository.
set -euo pipefail
cd "$(dirname "$0")/../.."
python scripts/experiments/render_dashboard.py
(cd frontend && npm ci --silent && npm run build --silent)
SRC=$(git rev-parse --short HEAD)
TMP=$(mktemp -d)
git worktree add -q --detach "$TMP"
(
  cd "$TMP"
  git checkout -q --orphan gh-pages-new
  git rm -rqf . >/dev/null 2>&1 || true
  cp -R "$OLDPWD/frontend/dist/." .
  touch .nojekyll
  git add -A
  git commit -qm "Publish site from $SRC"
  git push -qf origin HEAD:gh-pages
)
git worktree remove --force "$TMP"
git branch -D gh-pages-new >/dev/null 2>&1 || true
echo "published $SRC to gh-pages"
