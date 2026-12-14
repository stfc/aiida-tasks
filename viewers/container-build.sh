#!/bin/sh
# Runs INSIDE the node container (see README.md): build.sh <viewer-dir>
# Copies the viewer, shared/ and fixtures/ from /work into the throwaway volume /build, installs
# dependencies there from the committed lockfile (or creates it), builds, and copies the single
# HTML file into /work/dist. Nothing is installed on the host.
set -eu
name="$1"
out="$2"
mkdir -p /build/shared /build/fixtures "/build/$name"
rm -rf /build/shared /build/fixtures
cp -r /work/shared /build/shared
cp /transports/app_bridge.js /transports/app_common.css /build/shared/
cp -r /work/fixtures /build/fixtures
find "/build/$name" -mindepth 1 -maxdepth 1 ! -name node_modules -exec rm -rf {} +
(cd "/work/$name" && tar cf - --exclude=node_modules --exclude=dist .) | tar xf - -C "/build/$name"
cd "/build/$name"
if [ -f package-lock.json ]; then npm ci --no-audit --no-fund; else npm install --no-audit --no-fund --save-exact; cp package-lock.json "/work/$name/package-lock.json"; fi
npx vite build
mkdir -p /work/dist
cp dist/index.html "/work/dist/$out.html"
ls -l "/work/dist/$out.html"
echo "gzip bytes: $(gzip -9c "/work/dist/$out.html" | wc -c)"
