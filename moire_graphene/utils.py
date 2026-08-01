import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh
from numpy.linalg import eigh
from .constants import alpha, gamma, d_z, t_0, a, hbar, v_f, delta3

def rotation_matrix(theta):
    """Returns 2D clockwise rotation matrix for angle theta."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])

def interlayer_hopping_parameter_ft(q):
    """Fourier transform of interlayer hopping parameter."""
    q_norm = np.linalg.norm(q)
    return t_0 * np.exp(-alpha * (q_norm * d_z)**gamma)

def bm_q_vectors(theta_deg, a=a):
    """Return q1,q2,q3 with |qj| = k_theta = 2 k_D sin(theta/2)."""
    theta_rad = np.deg2rad(theta_deg)
    kD = 4*np.pi/(3*a)
    kt = 2*kD*np.sin(theta_rad/2)
    q1 = np.array([0.0, -kt])
    q2 = np.array([np.sqrt(3)/2*kt, 0.5*kt])
    q3 = np.array([-np.sqrt(3)/2*kt, 0.5*kt])
    return q1, q2, q3

def rotate(vec2, angle_rad):
    return rotation_matrix(angle_rad) @ vec2

def dirac_block(vF, kvec):
    """2x2 Dirac block vF * [[0, k_-],[k_+, 0]] with k± = kx ± i ky (valley K)."""
    kx, ky = kvec
    kp = kx + 1j*ky
    km = kx - 1j*ky
    return vF * np.array([[0.0, km],[kp, 0.0]], dtype=complex)

def bm_T_matrices(w0, w1):
    """AA/BB (w0) and AB/BA (w1) tunneling with C3 phases."""
    omega = np.exp(1j*2*np.pi/3)
    T1 = np.array([[w0, w1],[w1, w0]], dtype=complex)
    T2 = np.array([[w0, w1*omega.conjugate()],[w1*omega, w0]], dtype=complex)
    T3 = np.array([[w0, w1*omega],[w1*omega.conjugate(), w0]], dtype=complex)
    return T1, T2, T3

def H_BM_8x8(kx, ky, theta_deg, vF, w0, w1, valley=+1):
    """Minimal 8×8 BM Hamiltonian (Eq. 8). valley = +1(K) or -1(K')."""
    q1, q2, q3 = bm_q_vectors(theta_deg)
    T1, T2, T3 = bm_T_matrices(w0, w1)

    th2 = np.deg2rad(theta_deg)/2
    k = np.array([kx, ky if valley >= 0 else -ky])
    k1     = rotate(k, +th2)
    k2_q1  = rotate(k - q1, -th2)
    k2_q2  = rotate(k - q2, -th2)
    k2_q3  = rotate(k - q3, -th2)

    H = np.zeros((8,8), dtype=complex)
    H[0:2, 0:2] = dirac_block(vF, k1)
    H[2:4, 2:4] = dirac_block(vF, k2_q1)
    H[4:6, 4:6] = dirac_block(vF, k2_q2)
    H[6:8, 6:8] = dirac_block(vF, k2_q3)

    H[0:2, 2:4] = T1; H[2:4, 0:2] = T1.conj().T
    H[0:2, 4:6] = T2; H[4:6, 0:2] = T2.conj().T
    H[0:2, 6:8] = T3; H[6:8, 0:2] = T3.conj().T
    return H

def eigvals_8x8(kx, ky, theta_deg, vF, w0, w1, valley=+1):
    """Dense diagonalization for 8x8."""
    H = H_BM_8x8(kx, ky, theta_deg, vF, w0, w1, valley)
    vals = np.sort(eigh(H)[0].real)
    return vals

def moire_basis(theta_deg, a=a):
    q1, q2, q3 = bm_q_vectors(theta_deg, a)
    return q2 - q1, q3 - q1

def high_symmetry_points(theta_deg, a=a):
    """Return high-symmetry points in moiré BZ."""
    b1, b2 = moire_basis(theta_deg, a)
    return {
        "G": np.array([0.0, 0.0]),
        "K1": (2*b1 + b2)/3,
        "K2": (b1 + 2*b2)/3,
        "M1": 0.5*b1,
        "M2": 0.5*b2,
        "M3": 0.5*(b1 + b2)
    }

def k_path(vertices, n_per_edge, continuous=False):
    pts = [np.array(v, dtype=float) for v in vertices]
    ks, idx = [], []
    
    if continuous:
        cursor = 0
        for i in range(len(pts) - 5): # Standard continuous handling
            p1, p2 = pts[i], pts[i+1]
            seg = np.linspace(p1, p2, n_per_edge, endpoint=False)
            ks.append(seg)
            idx.append(cursor)
            cursor += len(seg)
        ks.append(pts[-1][None, :])
        idx.append(cursor)
        return np.vstack(ks), idx
    else:
        if len(pts) % 2 != 0:
            raise ValueError("Discontinuous path requires pairs of start/end points.")
        cursor = 0
        for i in range(0, len(pts), 2):
            p1, p2 = pts[i], pts[i+1]
            seg = np.linspace(p1, p2, n_per_edge, endpoint=True)
            idx.append(cursor)
            cursor += len(seg)
            ks.append(seg)
        return np.vstack(ks), idx
    
# def k_path(vertices, n_per_edge, continuous=True):
#     """
#     Build a k-space path.
 
#     continuous=True (default): vertices form a single chained path
#         v[0]->v[1]->v[2]->..., matching the original behavior.
 
#     continuous=False: vertices are grouped into consecutive PAIRS
#         (v[0],v[1]), (v[2],v[3]), ... and each pair is sampled as an
#         INDEPENDENT segment. Segments are simply concatenated on the
#         output x-axis with no requirement that they connect in k-space --
#         this reproduces multi-cut plots like mb_pnas.ipynb's, where each
#         segment is its own physically-meaningful ray rather than a single
#         continuous loop.
#     """
#     pts = [np.array(v, dtype=float) for v in vertices]
#     ks, idx = [], []
 
#     if continuous:
#         idx = [0]
#         ref_dist = np.linalg.norm(pts[1] - pts[0])
#         for i in range(len(pts)-1):
#             p1, p2 = pts[i], pts[i+1]
#             dist = np.linalg.norm(p2 - p1)
#             # Scale number of points dynamically based on segment length
#             n_seg = max(2, int(n_per_edge * dist / ref_dist))
#             seg = np.linspace(p1, p2, n_seg, endpoint=False)
#             ks.append(seg)
#             idx.append(idx[-1] + len(seg))
#         ks.append(pts[-1][None, :])
#         return np.vstack(ks), idx
 
#     else:
#         if len(pts) % 2 != 0:
#             raise ValueError("continuous=False needs an even number of vertices (start,end pairs)")
#         pairs = [(pts[i], pts[i+1]) for i in range(0, len(pts), 2)]
#         ref_dist = np.linalg.norm(pairs[0][1] - pairs[0][0])
#         idx = []
#         cursor = 0
#         for p1, p2 in pairs:
#             dist = np.linalg.norm(p2 - p1)
#             n_seg = max(2, int(round(n_per_edge * dist / ref_dist))) if ref_dist > 0 else n_per_edge
#             seg = np.linspace(p1, p2, n_seg, endpoint=True)  # include endpoint: no shared next segment
#             idx.append(cursor)                 # tick at this segment's start
#             idx.append(cursor + len(seg) - 1)  # tick at this segment's end
#             cursor += len(seg)
#             ks.append(seg)
#         return np.vstack(ks), idx
 
import numpy as np

def custom_vertices(bilayer, path, continuous=True, plot=False):
    """
    Build vertices + tick labels for a moiré-BZ k-path.
 
    Parameters
    ----------
    bilayer : TwistedBilayerGraphene
        Needs .qb, .K1, .K2, .b1m, .b2m attributes.
    path : str or list
        continuous=True:  an ordered chain, e.g. 'GKMG' or ['G','K1','M','G'].
            Consecutive points are connected into one continuous path.
        continuous=False: a flat list of (start, end) tokens taken two at a
            time as INDEPENDENT segments, e.g.
                ['B','C', 'A','G', 'G','B1M', 'G','F']
            reproduces mb_pnas.ipynb's 4-cut reference path exactly.
        Each token is either:
          - a string key into the lookup below ('G','A'..'F','K','K1','K2','M','B1M','B2M'), or
          - a raw 2-vector (tuple/list/np.ndarray) for an arbitrary (kx,ky) point.
    continuous : bool
    plot : bool
        If True, shows a diagnostic scatter of the chosen points/segments.
 
    Returns
    -------
    vertices : list[np.ndarray]   -- feed straight into k_path / compute_band_structure
    labels   : list[str]          -- tick labels, same length/order as vertices
    """
    lookup = {
        'A': bilayer.qb, 'B': -bilayer.K2, 'C': -bilayer.K1, 'D': -bilayer.qb,
        'F': bilayer.K1, 'E': bilayer.K2, 'G': np.array([0.0, 0.0]),
        'K': bilayer.K1, 'K1': bilayer.K1, 'K2': bilayer.K2,
        'M': (bilayer.K1 + bilayer.K2) / 2.0,
        'B1M': bilayer.b1m, 'B2M': bilayer.b2m,
    }
 
    def resolve(token):
        if isinstance(token, str):
            return np.asarray(lookup[token], dtype=float), token
        return np.asarray(token, dtype=float), 'pt'
 
    tokens = list(path)  # works for a plain string (single-char tokens) or a list of tokens
    pts, labels = [], []
    for tok in tokens:
        p, lab = resolve(tok)
        pts.append(p)
        labels.append(lab)
 
    if plot:
        x_coords = [p[0] for p in pts]
        y_coords = [p[1] for p in pts]
        plt.figure(figsize=(6, 6))
        if continuous:
            plt.plot(x_coords, y_coords, 'bo-', linewidth=2, markersize=8)
        else:
            for i in range(0, len(pts), 2):
                plt.plot(x_coords[i:i+2], y_coords[i:i+2], 'bo-', linewidth=2, markersize=8)
        for i, lab in enumerate(labels):
            plt.annotate(lab, (x_coords[i], y_coords[i]),
                         textcoords="offset points", xytext=(5, 10), ha='center', fontsize=12)
        plt.axis('equal')
        plt.grid(True, alpha=0.5)
        plt.xlabel("$k_x$")
        plt.ylabel("$k_y$")
        plt.title(f"K-space path ({'continuous' if continuous else 'discontinuous'}): {' -> '.join(labels)}")
        plt.show()
 
    return pts, labels
 
 
def bands_along_path(model, vertices, n_per_edge=50, nbands=None):
    """Compute bands along k-path."""
    ks, idx = k_path(vertices, n_per_edge)
    nbands = 8 if nbands is None and not model.use_sparse else nbands or (model.G.shape[0] * 4 // 2)
    return np.array([model.compute_eigenvalues(k, nbands=nbands) for k in ks]), ks, idx
 

# def k_path(vertices, n_per_edge):
#     """Linear path through vertices, returns (ks, idx_edges)."""
#     pts = [np.array(v) for v in vertices]
#     ks = []
#     idx = [0]

#     for i in range(len(pts)-1):
#         p1, p2 = pts[i], pts[i+1]
#         dist = np.linalg.norm(p2 - p1)

#         # Scale number of points dynamically based on segment length
#         n_seg = max(2, int(n_per_edge * dist / np.linalg.norm(pts[1] - pts[0])))
#         seg = np.linspace(p1, p2, n_seg, endpoint=False)
#         ks.append(seg)
#         idx.append(idx[-1] + len(seg))

#         # seg = np.linspace(pts[i], pts[i+1], n_per_edge, endpoint=False)
#         # ks.append(seg)
#         # idx.append(idx[-1] + len(seg))

#     ks.append(pts[-1][None, :])
#     return np.vstack(ks), idx

# import numpy as np

# def custom_vertices(theta_deg, labels):
#     """
#     Return vertices for moiré BZ path (A-F, G, K, M) using the exact 
#     moiré reciprocal lattice vectors.
#     """
#     # Assuming moire_basis is available in your utils.py
#     b1, b2 = moire_basis(theta_deg)
    
#     # The exact 6 corners of the Moiré Brillouin zone (Wigner-Seitz cell)
#     A = 1/3 * (2*b1 + b2)
#     B = 1/3 * (b1 + 2*b2)
#     C = 1/3 * (-b1 + b2)
#     D = -A
#     E = -B
#     F = -C
    
#     lookup = {
#         'A': A, 'B': B, 'C': C, 'D': D, 'E': E, 'F': F,
#         'G': np.array([0.0, 0.0]),
#         'K': A,                     # Standard Moire K point
#         'M': (A + B) / 2.0          # Midpoint between K and K'
#     }
    
#     return [lookup[ch] for ch in labels]

# import numpy as np

# def custom_vertices(bilayer, labels, plot=True):
#     """
#     Return vertices for moiré BZ path using the exact coordinate system 
#     defined inside the TwistedBilayerGraphene Hamiltonian.
    
#     A-F: Hexagon corners, in true counter-clockwise order starting at the bottom.
#     G: Center (Gamma). K/K1/K2: aliases for the two inequivalent corner types. M: edge midpoint.
#     """
#     lookup = {
#         'A': bilayer.qb,
#         'B': -bilayer.K2,
#         'C': -bilayer.K1,
#         'D': -bilayer.qb,
#         'F': bilayer.K1,     # was 'E' -- swapped, this is the corner adjacent to D
#         'E': bilayer.K2,     # was 'F' -- swapped, this is the corner adjacent to A
#         'G': np.array([0.0, 0.0]),
#         'K': bilayer.K1,     # alias so default paths like 'GKMG' work
#         'K1': bilayer.K1,
#         'K2': bilayer.K2,
#         'M': (bilayer.K1 + bilayer.K2) / 2.0,
#     }

#     pts = [lookup[ch] for ch in labels]

#     if plot:
#         x_coords = [p[0] for p in pts]
#         y_coords = [p[1] for p in pts]
#         plt.figure(figsize=(6, 6))
#         plt.plot(x_coords, y_coords, 'bo-', linewidth=2, markersize=8)
#         for i, ch in enumerate(labels):
#             plt.annotate(ch, (x_coords[i], y_coords[i]),
#                          textcoords="offset points", xytext=(5, 10), ha='center', fontsize=12)
#         plt.axis('equal')
#         plt.grid(True, alpha=0.5)
#         plt.xlabel("$k_x$")
#         plt.ylabel("$k_y$")
#         plt.title(f"K-Space Path: {' -> '.join(labels)}")
#         plt.show()

#     return pts

# def bands_along_path(model, vertices, n_per_edge=50, nbands=None):
#     """Compute bands along k-path."""
#     ks, idx = k_path(vertices, n_per_edge)
#     nbands = 8 if nbands is None and not model.use_sparse else nbands or (model.G.shape[0] * 4 // 2)
#     return np.array([model.compute_eigenvalues(k, nbands=nbands) for k in ks]), ks, idx

def dos_on_grid(model, Nk=40, Egrid=None, eta=0.002, nbands=None, broadening='gaussian'):
    """DOS via broadening over moiré BZ."""
    if Egrid is None:
        Egrid = np.linspace(-0.2, 0.2, 600)
    nbands = 8 if nbands is None and not model.use_sparse else nbands or (model.G.shape[0] * 4 // 2)
    b1, b2 = moire_basis(model.theta)
    u = np.linspace(0, 1, Nk, endpoint=False)
    v = np.linspace(0, 1, Nk, endpoint=False)
    dos = np.zeros_like(Egrid, dtype=float)
    w_k = (2*np.pi)**2 / (Nk*Nk)
    for uu in u:
        for vv in v:
            k = uu*b1 + vv*b2
            ev = model.compute_eigenvalues(k, nbands=nbands)
            for e in ev:
                if broadening == 'gaussian':
                    dos += np.exp(-0.5*((Egrid - e)/eta)**2) / (eta*np.sqrt(2*np.pi)) * w_k
                elif broadening == 'lorentzian':
                    dos += (eta / np.pi) / ((Egrid - e)**2 + eta**2) * w_k
    return Egrid, dos

def energy_vs_twist(model_params, thetas_deg, k_points, nbands=8):
    """Track eigenvalues vs twist angle at k-points."""
    from .models.bilayer import BilayerBM
    out = {}
    for i, k in enumerate(k_points):
        curves = [BilayerBM(th, **model_params).compute_eigenvalues(k, nbands=nbands) for th in thetas_deg]
        out[i] = (np.array(thetas_deg, float), np.vstack(curves))
    return out