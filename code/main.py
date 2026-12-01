"""
Run the filter and Poisson reconstruction on one or more datasets:

To run all three sphere, bunny, teddy:
    python code/main.py 
Can also add 'sphere', 'bunny' and/or 'teddy' as a specification to run just one of the datasets:
    eg. python code/main.py sphere
    or python code/main.py bunny teddy         
    note: add --no-show  flag if you want to only save the clouds and meshes, open no windows

Outputs go to results/out/<dataset>/: fused.ply, fused_filtered.ply, mesh.ply, mesh_filtered.ply.
"""
import os
import sys
import numpy as np
import open3d as o3d
import plotly.graph_objects as go
from utils import load_views, load_bunny, render_views, save_all_points, save_cloud, poisson, view
from filter import noiseRemoval, paper_params

ALL_DATASETS = ['sphere', 'bunny', 'teddy']
DATASETS = [a for a in sys.argv[1:] if not a.startswith("--")] or ALL_DATASETS
SHOW = "--no-show" not in sys.argv  # Plotly tabs + Open3D windows at the end
POISSON_D = 8
POISSON_TRIM = 0.05  # drop the 5 % of mesh vertices with the fewest points nearby (invented patches)

BASE_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DATA_DIR    = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
OUT         = os.path.join(RESULTS_DIR, 'out')

if __name__ == '__main__':
    unknown = [ds for ds in DATASETS if ds not in ALL_DATASETS]
    if unknown:
        sys.exit(f"unknown dataset(s) {unknown}, choose from {ALL_DATASETS}")

    samples = {}
    for ds in DATASETS:
        OUT_DS            = os.path.join(OUT, ds)
        FUSED_DS          = os.path.join(OUT_DS, 'fused.ply')
        FUSED_FILTERED_DS = os.path.join(OUT_DS, 'fused_filtered.ply')
        MESH_DS           = os.path.join(OUT_DS, 'mesh.ply')
        MESH_FILTERED_DS  = os.path.join(OUT_DS, 'mesh_filtered.ply')
        os.makedirs(OUT_DS, exist_ok=True)

        if ds == 'teddy':
            views = load_views(os.path.join(DATA_DIR, 'teddy'))
        elif ds == 'bunny':
            mesh = load_bunny(os.path.join(DATA_DIR, 'bunny'))
            views = render_views(mesh, dist=0.3, W=160, H=120, f=150.0) # for speed purposes the img is rendered at 160x120
        else:  # generate basic Open3D sphere mesh 
            mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.2, resolution=100)
            views = render_views(mesh, dist=0.8, W=160, H=120, f=150.0)
        print(ds, len(views), "views loaded")

        sigma, t_d, t_p, t_v = paper_params(views)
        filtered = noiseRemoval(views, sigma, t_d, t_p, t_v)[0]
        save_cloud(FUSED_FILTERED_DS, *(np.concatenate([f[k] for f in filtered]) for k in ("X", "N", "col")))

        save_all_points(views, FUSED_DS)

        samples[ds+"_unfiltered"] = poisson(FUSED_DS, MESH_DS, POISSON_D, trim=POISSON_TRIM)
        samples[ds+"_filtered"] = poisson(FUSED_FILTERED_DS, MESH_FILTERED_DS, POISSON_D, trim=POISSON_TRIM)

    print("meshes saved to", os.path.normpath(OUT))
    if SHOW:
        # show every mesh in Plotly (one browser tab each)
        for name, m in samples.items():
            V, T = np.asarray(m.vertices), np.asarray(m.triangles)
            go.Figure(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=T[:, 0], j=T[:, 1], k=T[:, 2],
                                color="lightsteelblue", flatshading=True),
                      layout=dict(title=name, scene_aspectmode="data")).show()
        view(samples)  # Open3D windows, blocks until they are closed