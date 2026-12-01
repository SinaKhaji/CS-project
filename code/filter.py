
import numpy as np

# --------------------------------------------------------------------------- #
#                Helper functions for the filter.py module
# --------------------------------------------------------------------------- #

def pca_normals(points, patch_size = 7):
    """
    Normals are estimated by PCA of a local neighborhood. The normal is
    taken as the eigenvector associated with the smallest eigenvalue of the
    neighborhood covariance matrix, following Hoppe et al. [1].

    [1] H. Hoppe et al., "Surface Reconstruction from Unorganized Points",
        ACM SIGGRAPH, 1992.
    """
    H, W, _ = points.shape
    r = patch_size // 2 # radius of patch 
    normals = np.full((H, W, 3), np.nan)
    for y in range(r, H - r):
        for x in range(r, W - r):
            if points[y, x, 2] <= 0: # skip invalid depth
                continue
            patch = points[y - r:y + r + 1, 
                           x - r:x + r + 1].reshape(-1, 3)
            valid_points = patch[patch[:, 2] > 0] # only keeping points with valid depth
            if len(valid_points) >= 3:
                centroid = np.mean(valid_points, axis=0)
                X_c = valid_points - centroid # centered pts
                cov = X_c.T @ X_c / len(valid_points) # cov matrix
                # PCA Calculation
                _, eigvecs = np.linalg.eigh(cov)
                normal = eigvecs[:, 0]  # eigh returns unit vectors, so no need to normalize
                # we need normal to point toward the camera, so we check the dot product with the point
                if normal @ points[y, x] > 0:  # camera is at the origin; the normal must point back towards it
                    normal = -normal

                normals[y, x] = normal

    return normals

def compute_weights(points, normals, valid):
    """
    From Eq(3) in the paper, we have:
         w_i(p) = n_i(p) · (c_i - p) / ||c_i - p||
    In camera coordinates c_i = 0, so (c_i - p) = -X.
    """
    w = np.zeros(points.shape[:2])  # invalid pixels keep weight 0
    X = points[valid]  # (M, 3), only valid points
    N = normals[valid]  # (M, 3)
    w[valid] = np.clip(-np.sum(N * X, axis=-1) / np.linalg.norm(X, axis=-1), 0, 1)
    return w

def min_angle_ok(A, B, C, min_deg=1.0):
    """
    The alg skips triangles whose smallest angle is below min_deg (1 degree).
    The angle at each corner is the angle between the two edges leaving it.
    Returns
        A, B, C: (K, 3) arrays with the 3D corners of K triangles.
    """
    cos_max = np.cos(np.deg2rad(min_deg))  # angle < min_deg  <=>  cos(angle) > cos_max
    ok = np.ones(len(A), dtype=bool)
    for P0, P1, P2 in ((A, B, C), (B, C, A), (C, A, B)):
        e1, e2 = P1 - P0, P2 - P0  # the two edges leaving corner P0
        cos = np.sum(e1 * e2, axis=-1) / (np.linalg.norm(e1, axis=-1) * np.linalg.norm(e2, axis=-1))
        ok &= cos < cos_max
    return ok

def interpolate(image, rows, cols, bary):
    """
    Barycentric interpolation inside a triangle of the depth-map mesh.
    rows, cols are (K, 3) corner pixels (column 0 = corner a, 1 = b, 2 = c) and
    bary is (K, 3) with the weight of each corner (each row sums to 1).
    Works for single-channel images (H, W) -> (K,) and color images (H, W, 3) -> (K, 3).
    """
    corners = image[rows, cols]  # (K, 3) or (K, 3, 3): value at the 3 corners
    if corners.ndim == 3:
        bary = bary[..., None]  # broadcast the weights over the colour channels
    return np.sum(bary * corners, axis=1)

def find_triangles(u, v, z, view, min_deg=1.0):
    """
    Every pixel square is split into two triangles along its top-right / bottom-left diagonal.
    (r0, c0) ─────────── (r0, c0+1)
          │ ·             ╱  │
          │    upper-left╱   │
          │     (A)     ╱    │
          │            ╱     │
          │           ╱ lower│
          │          ╱ -right│
          │         ╱   (B)  │
      (r0+1, c0) ───────── (r0+1, c0+1)
    Returns
        p_idx  (K,)   which of the M points lie in a usable triangle
        rows (K, 3) row of each triangle corner     (column 0 = corner a, 1 = b, 2 = c)
        cols (K, 3) column of each triangle corner
        bary (K, 3) barycentric weight of each corner (each row sums to 1)
    """
    depth = view["D"]
    H, W = depth.shape

    # (u, v) must be in front of the camera and inside the image
    in_image = (z > 0) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    p_idx = np.nonzero(in_image)[0]
    u, v = u[p_idx], v[p_idx]

    # top-left corner of the square that contains (u, v), and the position inside it
    c0 = np.floor(u).astype(int)
    r0 = np.floor(v).astype(int)
    fu = u - c0  # distance from the left edge of the square
    fv = v - r0  # distance from the top edge of the square

    upper = (fu + fv) <= 1
    rows = np.stack([np.where(upper, r0, r0 + 1), r0,     r0 + 1], axis=1)
    cols = np.stack([np.where(upper, c0, c0 + 1), c0 + 1, c0    ], axis=1)
    bary = np.stack([np.where(upper, 1 - fu - fv, fu + fv - 1),
                     np.where(upper, fu,          1 - fv),
                     np.where(upper, fv,          1 - fu)], axis=1)

    # (u, v) lies in no triangle if one of the corners has no depth
    has_tri = np.all(depth[rows, cols] > 0, axis=1)
    # smallest angle of the triangle must be >= min_deg (measured on the view's 3D points)
    corners_3d = view["X"][rows[has_tri], cols[has_tri]]
    tri_ok = has_tri.copy()
    tri_ok[has_tri] = min_angle_ok(corners_3d[:, 0], corners_3d[:, 1], corners_3d[:, 2], min_deg)

    return p_idx[tri_ok], rows[tri_ok], cols[tri_ok], bary[tri_ok]

def camera_matrix(view):
    """
    Camera matrix P = K [R | t] (3x4) of a view. It maps homogeneous world points
    to homogeneous pixel coordinates
    """
    fx, fy, cx, cy = view["K"]
    K = np.array([[fx, 0, cx], # intrinsics need to be in 3x3 matrix form
                  [0, fy, cy],
                  [0,  0,  1]])
    R_t = np.hstack([view["R"], view["t"][:, None]]) # this is [R | t] (3x4 matrix)
    return K @ R_t

def backproject(D, K):
    """
    Back-project every pixel of a depth map D (H, W) to a 3D point in camera coordinates:
        X = (u - cx) * Z / fx,   Y = (v - cy) * Z / fy,   Z = D[v, u]
    Returns an (H, W, 3) array. Pixels without depth (D = 0) end up at (0, 0, 0).
    """
    fx, fy, cx, cy = K
    H, W = D.shape
    # returns two arrays u and v of shape (H, W) containing the pixel coordinates
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    Z = D
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    return np.stack((X, Y, Z), axis=-1)

def prepare_view(view):
    """
    Per-view preprocessing (first pass of the filter). Adds to the view dictionary:
        P     (3, 4)    camera matrix, so other views can project into this one
        X     (H, W, 3) back-projected points in camera coordinates
        N     (H, W, 3) PCA normals (7x7 patch), NaN where no normal could be computed
        valid (H, W)    pixel has a depth and a normal
        wgt   (H, W)    Eq. 3 weight, 0 for invalid pixels
    """
    view["P"] = camera_matrix(view)
    view["X"] = backproject(view["D"], view["K"])
    view["N"] = pca_normals(view["X"])

    # this just checks if the point is valid (has depth and has a normal)
    has_depth  = view["D"] > 0
    has_normal = np.isfinite(view["N"]).all(axis=-1)
    view["valid"] = has_depth & has_normal

    view["wgt"] = compute_weights(view["X"], view["N"], view["valid"])

def project(points_world, P):
    """
    Project world points (M, 3) into a view with its camera matrix P (3x4).
    Returns u (column), v (row) and z (depth in that camera), each (M,).
    Points behind the camera have z <= 0; their u, v are meaningless (and inf for z = 0).
    """
    # (M, 4) homogeneous coordinates
    P_h = np.hstack([points_world, np.ones((len(points_world), 1))])
    # P_h @ P.T is the same as P · [X Y Z 1]ᵀ for every row at once.
    projected = P_h @ P.T # (M, 3)
    z = projected[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):  # z = 0 gives inf / nan, filtered out later
        u = projected[:, 0] / z
        v = projected[:, 1] / z
    return u, v, z

def paper_params(views):
    """
    Default parameters from the paper (Sec. 4), returned as sigma, t_d, t_p, t_v:
        sigma = 1 % of the depth range, i.e. the length of the scene's bounding box along the z-axis
        t_d   = 0.1 sigma
        t_p   = 0.2
        t_v   = 7.5 % of the number of depth maps
    The bounding box is taken over the world points of all views, from the 1st to the
    99th percentile so that a few outliers don't stretch it.
    """
    z_world = []
    for view in views:
        has_depth = view["D"] > 0
        X = backproject(view["D"], view["K"])[has_depth]  # camera coords of the pixels with depth
        z_world.append(((X - view["t"]) @ view["R"])[:, 2])  # camera -> world, keep z
    z_lo, z_hi = np.percentile(np.concatenate(z_world), [1, 99])
    sigma = 0.01 * (z_hi - z_lo)
    return sigma, 0.1 * sigma, 0.2, 0.075 * len(views)

# --------------------------------------------------------------------------- #
#                     Main filter function
# --------------------------------------------------------------------------- #

def denoise(views, sigma, t_d, t_p, t_v):
    """
    Point cloud noise and outlier removal, Wolff et al. 3DV 2016 (Algorithm 1).
    Keeps a point only if it agrees with the other depth maps in depth, colour and visibility.

    views : list of view dicts (D, col, K, R, t); P, X, N, valid, wgt are added in place
    sigma : truncation distance        
    t_d   : keep if -t_d < d(p) < 0   
    t_p   : max colour std in [0, 1]   
    t_v   : min number of views     

    Returns
        filtered_views : one dict per view with the kept X, N, col in world coordinates
        d_p, photo_p, v_p : scores d(p), p(p), v(p) of every valid point of every view, concatenated
                            in view order (the points of view i are its valid pixels in row-major order)
    """
    for view_i in views:
        prepare_view(view_i)

    filtered_views = []
    scores = []  # (d(p), p(p), v(p)) of every valid point, one entry per view
    for i, view_i in enumerate(views):
        valid = view_i["valid"]

        #-----------------------------------------------------------------------------#
        # 1. Set up the world-space points for the valid pixels of view i
        #-----------------------------------------------------------------------------#

        # camera -> world for the valid points of view i (M, 3)
        # X_world = R^T (X_cam - t), written as (X_cam - t) @ R because points are rows
        P_world = (view_i["X"][valid] - view_i["t"]) @ view_i["R"]
        M = len(P_world)

        # Per-point values of Algorithm 1, one entry per point p. Instead of starting at zero, each p
        # starts with its own view i's contribution: distance 0, own weight, own colour, seen once.
        d_p = np.zeros(M)                                    # d(p), fused signed distance
        w_p = view_i["wgt"][valid].copy()                    # w(p), sum of weights
        v_p = np.ones(M)                                     # v(p), number of views close to p
        col_i = view_i["col"][valid].astype(np.float64)      # colour of view i's valid points
        s  = col_i.copy()                                    # s,   sum of colours
        s2 = np.sum(col_i * col_i, axis=-1)                  # s2,  sum of c^T c

        #-----------------------------------------------------------------------------#
        # 2. For every other view j, project the points of view i into view j
        #-----------------------------------------------------------------------------#

        for j, view_j in enumerate(views):
            if i == j:
                continue
            # skip view j if it looks in the opposite direction
            if view_i["R"][2] @ view_j["R"][2] < 0:
                continue
            u_j, v_j, z_j = project(P_world, view_j["P"])

            #----------------------------------------------------------------------------#
            # 2a. Find the triangle of view j's depth-map mesh that contains each 
            #     projected point
            #----------------------------------------------------------------------------#
            p_idx, rows, cols, bary = find_triangles(u_j, v_j, z_j, view_j)
            z_j = z_j[p_idx]  # keep only the points that lie in a usable triangle

            #----------------------------------------------------------------------------#
            # 2b. Interpolate weight and depth inside triangle and compute signed dist 
            #     from p to view j's surface.
            #----------------------------------------------------------------------------#
            w = interpolate(view_j["wgt"], rows, cols, bary)
            z_interp = interpolate(view_j["D"], rows, cols, bary)
            d = z_interp - z_j  # Eq. 1: > 0 means p is in front of view j's surface

            #----------------------------------------------------------------------------#
            # 2c. Depth test and fused distance (Eq. 2, 4). Every point appears at most
            #     once in p_idx, so the masks below do the per-point "if" of Algorithm 1.
            #----------------------------------------------------------------------------#
            # if d < -sigma then continue, p cannot be seen from here
            observed = d >= -sigma
            p_idx, w, d = p_idx[observed], w[observed], d[observed]
            rows, cols, bary = rows[observed], cols[observed], bary[observed]

            # truncate d
            d = np.minimum(d, sigma)

            # d(p) = (w(p) d(p) + w d) / (w(p) + w),  w(p) = w(p) + w   (running weighted mean)
            d_p[p_idx] = (w_p[p_idx] * d_p[p_idx] + w * d) / (w_p[p_idx] + w)
            w_p[p_idx] = w_p[p_idx] + w

            #----------------------------------------------------------------------------#
            # 2d. Update photo-consistency 
            #----------------------------------------------------------------------------#
            # if d != sigma: update only for range surfaces close to p (d was not truncated)
            close = d != sigma
            p_idx, rows, cols, bary = p_idx[close], rows[close], cols[close], bary[close]
            c = interpolate(view_j["col"], rows, cols, bary)  # (K, 3) interpolated colour
            s[p_idx] += c                               # s = s + c
            s2[p_idx] += np.sum(c * c, axis=-1)         # s2 = s2 + c^T c
            v_p[p_idx] += 1                             # v(p) = v(p) + 1

        #-----------------------------------------------------------------------------#
        # 3. Photo-consistency score (Eq. 7), scaled to [0, 1]:
        #    p(p) = sqrt((s2 - s^T s / v(p)) / v(p)) * 2 / (255 sqrt(3))
        #    np.maximum clips tiny negative values from floating-point rounding
        #-----------------------------------------------------------------------------#
        photo_p = np.sqrt(np.maximum(s2 - np.sum(s * s, axis=-1) / v_p, 0) / v_p) * 2 / (255 * np.sqrt(3))

        #-----------------------------------------------------------------------------#
        # 4. Keep test, p stays if it is slightly behind the fused surface,
        #    photo-consistent and seen by enough views
        #-----------------------------------------------------------------------------#
        filtered = (-t_d < d_p) & (d_p < 0) & (photo_p < t_p) & (v_p > t_v)
        scores.append((d_p, photo_p, v_p))

        #-----------------------------------------------------------------------------#
        # 5. Store the filtered points, normals and colours of view i (world coordinates)
        #-----------------------------------------------------------------------------#
        N_world = view_i["N"][valid] @ view_i["R"]
        filtered_views.append({"X": P_world[filtered], "N": N_world[filtered], "col": view_i["col"][valid][filtered]})
        print(f"[{i + 1}/{len(views)}] kept {filtered.sum()} / {M} points", flush=True)

    # scores of all valid points of all views, in the same order as the views and their valid pixels
    d_all, photo_all, v_all = (np.concatenate(x) for x in zip(*scores))
    return filtered_views, d_all, photo_all, v_all
