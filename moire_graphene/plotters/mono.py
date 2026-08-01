import numpy as np
import matplotlib.pyplot as plt
from itertools import cycle
from ..constants import a, t

def plot_electronic_dispersion(monolayer, regime, num_samples=200, labels=False, bounds=None):
    """
        Plot 3D electronic dispersion for monolayer graphene.
    """

    if regime not in ['NN', 'NN+NNN']:
        raise ValueError("Regime must be 'NN' or 'NN+NNN'.")
    k_x = np.linspace(bounds[0][0], bounds[0][1], num_samples) if bounds else np.linspace(-2*np.pi/(3*a), 2*np.pi/(3*a), num_samples)
    k_y = np.linspace(bounds[1][0], bounds[1][1], num_samples) if bounds else np.linspace(-2*np.pi/(3*a), 2*np.pi/(3*a), num_samples)
    K_X, K_Y = np.meshgrid(k_x, k_y, sparse=True)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    conduction, valence = monolayer.electronic_dispersion(regime, K_X, K_Y)
    ax.plot_surface(K_X, K_Y, conduction, cmap='viridis', alpha=0.8)
    ax.plot_surface(K_X, K_Y, valence, cmap='inferno' if labels else 'viridis', alpha=0.8)
    if labels:
        ax.text2D(0.05, 0.95, 'Conduction band', color='green', transform=ax.transAxes)
        ax.text2D(0.05, 0.90, 'Valence band', color='orange', transform=ax.transAxes)
    ax.set_xlabel('$k_x$')
    ax.set_ylabel('$k_y$')
    ax.set_zlabel('Energy (eV)')
    ax.set_title(f'Electronic Dispersion ({regime})')
    plt.show()

def plot_low_energy_spectrum_2d(monolayer, n_samples=200):
    """
    2D plot of Dirac cone spectrum near Dirac point.
    """

    q = np.linspace(-2*a, 2*a, n_samples)
    conduction, valence = monolayer.low_energy_spectrum(q)
    plt.figure(figsize=(6, 4))
    plt.plot(q, conduction, label='Conduction band')
    plt.plot(q, valence, label='Valence band')
    plt.xlabel('$q$')
    plt.ylabel('Energy (eV)')
    plt.title('Low Energy Dirac Spectrum ($q \\ll K$)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

def plot_low_energy_spectrum_3d(monolayer, n_samples=200, labels=False):
    q_x = np.linspace(-2*a, 2*a, n_samples)
    q_y = np.linspace(-2*a, 2*a, n_samples)
    Q_X, Q_Y = np.meshgrid(q_x, q_y, sparse=True)
    Q = np.sqrt(Q_X**2 + Q_Y**2)
    conduction, valence = monolayer.low_energy_spectrum(Q)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(Q_X, Q_Y, conduction, cmap='viridis', alpha=0.8)
    ax.plot_surface(Q_X, Q_Y, valence, cmap='inferno' if labels else 'viridis', alpha=0.8)
    if labels:
        ax.text2D(0.05, 0.95, 'Conduction band', color='green', transform=ax.transAxes)
        ax.text2D(0.05, 0.90, 'Valence band', color='orange', transform=ax.transAxes)
    ax.set_xlabel('$q_x$')
    ax.set_ylabel('$q_y$')
    ax.set_zlabel('Energy (eV)')
    ax.set_title('Low Energy Dirac Spectrum ($q \\ll K$)')
    plt.show()

def plot_lattice(monolayer, N=5, show_unit_cell=True):
    a1, a2 = monolayer.vectors
    deltas = monolayer.NN_vecs
    offset = monolayer.bravais_offset
    lattice_points = np.array([i * a1 + j * a2 - offset for i in range(-N, N+1) for j in range(-N, N+1)])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(lattice_points[:, 0], lattice_points[:, 1], c='black', s=20, label=f'{monolayer.sublattices[0]} sites')
    for delta in deltas:
        displaced = lattice_points + delta
        ax.scatter(displaced[:, 0], displaced[:, 1], c='red', s=20, alpha=0.7, label=f'{monolayer.sublattices[1]} sites' if delta is deltas[0] else '')
        for R in lattice_points:
            ax.plot([R[0], R[0] + delta[0]], [R[1], R[1] + delta[1]], c='gray', lw=0.5, alpha=0.7)
    if show_unit_cell:
        origin = np.array([0.0, 0.0])
        cell = np.vstack([origin, a1, a1 + a2, a2, origin])
        ax.plot(cell[:, 0], cell[:, 1], c='blue', lw=1.5, label='Unit cell')
    ax.set_aspect('equal')
    ax.set_xlabel('$x$ (nm)')
    ax.set_ylabel('$y$ (nm)')
    ax.set_title('Graphene Lattice (Real Space)')
    ax.legend(loc='upper right')
    plt.show()

def plot_brillouin_zone(monolayer, show_points=True, show_M=True):
    bz = monolayer._brillouin_hex_from_K()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(bz[:, 0], bz[:, 1], lw=2, label='1st BZ')
    ax.scatter(0, 0, s=60, c='k', marker='o', label='Γ')
    if show_points:
        Ks, Kps = bz[0::2], bz[1::2]
        ax.scatter(Ks[:,0], Ks[:,1], s=80, c='b', marker='^', label='K')
        ax.scatter(Kps[:,0], Kps[:,1], s=80, c='r', marker='s', label='K′')
        if show_M:
            Ms = monolayer._M_points()
            ax.scatter(Ms[:,0], Ms[:,1], s=100, c='g', marker='o', label='M')
    ax.set_aspect('equal')
    ax.set_xlabel('$k_x$')
    ax.set_ylabel('$k_y$')
    ax.set_title('1st Brillouin Zone')
    ax.legend(loc='upper right')
    plt.show()

def plot_dirac_points(monolayer, N=5, show_ws_cell=False, show_qj=True):
    """Plot Dirac points K and K' in reciprocal space."""
    b1, b2 = monolayer.rvectors
    K = monolayer.diracs[0] 
    scale_cst = (4*np.pi)/(monolayer.a*3*np.sqrt(3)) ## scaling / modulus of q_i vectors joining K to K'
    qs = np.array(monolayer.qs) * scale_cst
    lattice_points = K + np.array([i * b1 + j * b2 for i in range(-N, N+1) for j in range(-N, N+1)]) #start at K
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(lattice_points[:, 0], lattice_points[:, 1], c='black', s=20, label='K')
    for q in qs:
        displaced = lattice_points + q
 
        ax.scatter(displaced[:, 0], displaced[:, 1], c='red', s=20, alpha=0.7, label="$K'$" if np.array_equal(q, qs[0]) else '') #if q is qs[0] else '' avoids having 3 different K' in legend
        for L in lattice_points:
            ax.plot([L[0], L[0] + q[0]], [L[1], L[1] + q[1]], c='gray', lw=0.5, alpha=0.7)

    if show_ws_cell:
        bz = monolayer._brillouin_hex_from_K()
        ax.plot(bz[:, 0], bz[:, 1], color='green', ls='-', lw=2, label='Wigner-Seitz cell')
    
    if show_qj:
        for q in qs:
            plt.arrow(K[0], K[1], q[0], q[1], color='black', width=0.3) #plot 3 q_j joining vectors
    

    ax.set_aspect('equal')
    ax.set_xlabel('$k_x$')
    ax.set_ylabel('$k_y$')
    ax.set_title('Dirac Points for Monolayer Graphene')
    ax.legend(loc='upper right')
    plt.show()

def plot_bandstructure_path(monolayer, regime='NN+NNN', n_per=200, labels=False, demarcations=False, path_type='GKMG'):
    """Plots the band structure along the path Γ-K-M-Γ
       G is Γ #gamma
       Can also specify 'AGCDA' path which goes from A->Γ->C->D->A where letters are vertices of wigner seitz cell
    """
    if regime not in ['NN', 'NN+NNN']:
        raise ValueError("Invalid regime. Choose either 'NN' or 'NN+NNN'")
    
    if path_type =='GKMG':
        gamma = np.zeros(2)
        Kpt = monolayer.diracs[0]
        Mpts = monolayer._M_points()
        Mpt = Mpts[np.argmin(np.linalg.norm(Mpts - Kpt, axis=1))]
        path = [gamma, Kpt, Mpt, gamma]
        path_labels = ['G', 'K', 'M', 'G']
    elif path_type == 'AGCDA':
        bz = monolayer._brillouin_hex_from_K()[:-1] #gets brillouin zone vertices/vectors, removes last repeated vertex#
        angles = np.arctan2(bz[:,1], bz[:,0]) #gets angles of each vertex vector (from center of BZ) wrt x axis
        indices = np.argsort(angles) #returns indices that sort array 
        sorted_verts = bz[indices]
        i_min = np.argmin(sorted_verts[:,1])
        A = sorted_verts[i_min]
        C = sorted_verts[(i_min+3)%6]
        D = sorted_verts[(i_min+1)%6]
        path = [A, np.zeros(2), C, D, A]
        path_labels = ['A','G', 'C', 'D', 'A']
    else:
        raise ValueError("Invalid path_type. Choose 'GKMG' or 'AGCDA'")

    kx_list, ky_list = [], []
    for P, Q in zip(path[:-1], path[1:]):
        t = np.linspace(0, 1, n_per, endpoint=False)
        seg = P + (Q - P) * t[:, None]
        kx_list.append(seg[:, 0])
        ky_list.append(seg[:, 1])
    KX = np.concatenate(kx_list + [[path[-1][0]]])
    KY = np.concatenate(ky_list + [[path[-1][1]]])
    
    dxy = np.sqrt(np.diff(KX)**2 + np.diff(KY)**2)
    s = np.concatenate([[0.0], np.cumsum(dxy)])
    tick_positions = np.array([0.0] + list(np.cumsum([np.linalg.norm(Q-P) for P, Q in zip(path[:-1], path[1:])])))
    
    conduction, valence = monolayer.electronic_dispersion(regime, KX, KY)
    
    plt.figure(figsize=(7, 5))
    plt.plot(s, conduction, lw=1.6, label='Conduction band' if labels else None)
    plt.plot(s, valence, lw=1.6, label='Valence band' if labels else None)
    plt.xticks(tick_positions, path_labels)
    plt.xlabel('k-path')
    plt.ylabel('Energy (eV)')
    plt.title(f'Band Structure ({regime}, path={path_type})')
    plt.grid(alpha=0.3)
    if demarcations:
        plt.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.8)
        for xpos in tick_positions[1:-1]:
            plt.axvline(x=xpos, color='black', linestyle='-', linewidth=1, alpha=0.8)
    if labels:
        plt.legend()
    plt.show()

def plot_band_structure(monolayer, regime='NN+NNN', path_type='BKMB', n_per=200, labels=False, demarcations=False):
    if path_type == 'BKMB':
        bz = monolayer._brillouin_hex_from_K()[:-1]
        B = bz[1]
        M = 0.5 * (bz[1] + bz[2])
        path = [B, np.zeros(2), M, B]
        path_labels = ['B', 'Γ', 'M', 'B']
    elif path_type == 'ABCDA':
        bz = monolayer._brillouin_hex_from_K()[:-1]
        angles = np.arctan2(bz[:,1], bz[:,0])
        indices = np.argsort(angles)
        sorted_verts = bz[indices]
        i_min = np.argmin(sorted_verts[:,1])
        A = sorted_verts[i_min]
        C = sorted_verts[(i_min+3)%6]
        D = sorted_verts[(i_min+1)%6]
        path = [A, np.zeros(2), C, D, A]
        path_labels = ['A', 'Γ', 'C', 'D', 'A']
    else:
        raise ValueError("Invalid path_type. Choose 'BKMB' or 'ABCDA'")
    kx_list, ky_list = [], []
    for P, Q in zip(path[:-1], path[1:]):
        t = np.linspace(0, 1, n_per, endpoint=False)
        seg = P + (Q - P) * t[:, None]
        kx_list.append(seg[:, 0])
        ky_list.append(seg[:, 1])
    KX = np.concatenate(kx_list + [[path[-1][0]]])
    KY = np.concatenate(ky_list + [[path[-1][1]]])
    dxy = np.sqrt(np.diff(KX)**2 + np.diff(KY)**2)
    s = np.concatenate([[0.0], np.cumsum(dxy)])
    tick_positions = np.array([0.0] + list(np.cumsum([np.linalg.norm(Q-P) for P, Q in zip(path[:-1], path[1:])])))
    conduction, valence = monolayer.electronic_dispersion(regime, KX, KY)
    plt.figure(figsize=(7, 5))
    plt.plot(s, conduction, lw=1.6, label='Conduction band' if labels else None)
    plt.plot(s, valence, lw=1.6, label='Valence band' if labels else None)
    plt.xticks(tick_positions, path_labels)
    plt.xlabel('k-path')
    plt.ylabel('Energy (eV)')
    plt.title(f'Band Structure ({regime}, path={path_type})')
    plt.grid(alpha=0.3)
    if demarcations:
        plt.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.8)
        for xpos in tick_positions[1:-1]:
            plt.axvline(x=xpos, color='black', linestyle='-', linewidth=1, alpha=0.8)
    if labels:
        plt.legend()
    plt.show()

def plot_fermi_surface(monolayer, regime='NN+NNN', E_f=0.0, n=500, show_bz=True, labels=False, meshspan=1.1):
    KX, KY = monolayer._make_kgrid_parallelogram(n=n, span=meshspan)
    conduction, valence = monolayer.electronic_dispersion(regime, KX, KY)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.contour(KX, KY, conduction, levels=[E_f], linewidths=1.8)
    ax.contour(KX, KY, valence, levels=[E_f], linewidths=1.8)
    if show_bz:
        bz = monolayer._brillouin_hex_from_K()
        ax.plot(bz[:, 0], bz[:, 1], 'k--', lw=1.2, label='1st BZ' if labels else None)
    ax.set_aspect('equal')
    ax.set_xlabel('$k_x$')
    ax.set_ylabel('$k_y$')
    ax.set_title(f'Fermi Surface at $E_f={E_f:g}$ ({regime})')
    if labels:
        ax.legend(loc='upper right')
    plt.show()

def plot_dos_monolayer(monolayer, regime='NN+NNN', n_k=500, e_min=None, e_max=None, n_E=1200, gamma=None, mark_van_hove=True, show_hist=False, lorentzian=True):
    gamma = 0.03 * abs(t) if gamma is None else gamma
    KX, KY = monolayer._make_kgrid_parallelogram(n=n_k, span=0.55)
    bands = monolayer.electronic_dispersion(regime, KX, KY)
    all_E = np.concatenate([b.ravel() for b in bands])
    e_min = float(np.min(all_E)) if e_min is None else float(e_min)
    e_max = float(np.max(all_E)) if e_max is None else float(e_max)
    counts, edges = np.histogram(all_E, bins=n_E, range=(e_min, e_max))
    centers = 0.5 * (edges[:-1] + edges[1:])
    dE = centers[1] - centers[0]
    if lorentzian:
        x = centers - centers[centers.size // 2]
        kernel = (gamma / np.pi) / (x**2 + gamma**2)
        kernel /= kernel.sum()
        dos_counts = np.convolve(counts, kernel, mode='same')
        DOS = dos_counts / dos_counts.max() if dos_counts.max() > 0 else dos_counts
    else:
        DOS = counts / counts.max() if counts.max() > 0 else counts
    hist_norm = counts / counts.max() if counts.max() > 0 else counts
    plt.figure(figsize=(7, 5))
    plt.plot(centers, DOS, lw=1.8, label=f'DOS (γ={gamma:.3f})')
    if show_hist:
        plt.bar(centers, hist_norm, width=dE, alpha=0.4, label='Raw histogram')
    if mark_van_hove:
        M = monolayer._M_points()
        Emarkers = sorted(set(np.round([float(v) for m in M for v in monolayer.electronic_dispersion(regime, m[0], m[1]) if e_min <= v <= e_max], 6)))
        for e in Emarkers:
            plt.axvline(e, ls='--', lw=1.0, alpha=0.6, label='van Hove @ M' if e == Emarkers[0] else None)
    plt.xlabel('Energy (eV)')
    plt.ylabel('DOS (arb. units)')
    plt.title(f'Density of States ({regime})')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
    return centers, DOS