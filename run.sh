#!/usr/bin/env bash
# One-command reproduction (see README.md):
#
#   bash run.sh                      # environment + data + bunny pipeline
#   bash run.sh sphere teddy         # same, but run the pipeline (main.py) on these datasets
#   bash run.sh bunny --no-show      # no Plotly / Open3D windows at the end (e.g. on a server)
set -e
cd "$(dirname "$0")"

# 1. Python environment: the active virtualenv, otherwise ./.venv (created on first run)
if [ -n "$VIRTUAL_ENV" ]; then
    PY=python
else
    [ -d .venv ] || python3 -m venv .venv 2>/dev/null || python -m venv .venv
    PY=.venv/bin/python
    [ -x "$PY" ] || PY=.venv/Scripts/python.exe          # Windows
fi
"$PY" -m pip install -q -r requirements.txt

# 2. Data: TUM RGB-D fr1/teddy and the Stanford bunny (downloaded once)
if [ ! -f data/teddy/depth.txt ]; then
    mkdir -p data/teddy
    curl -L https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_teddy.tgz \
        | tar xz --strip-components=1 -C data/teddy
fi
"$PY" -c "import open3d as o3d; o3d.data.BunnyMesh(data_root='data/bunny')"

# 3. Pipeline: filter + Poisson meshes for the chosen datasets (default: bunny)
datasets=0
for a in "$@"; do case "$a" in --*) ;; *) datasets=1 ;; esac; done
[ "$datasets" -eq 1 ] || set -- bunny "$@"
"$PY" code/main.py "$@"
