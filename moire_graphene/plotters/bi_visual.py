import numpy as np
import matplotlib.pyplot as plt
from itertools import cycle
from joblib import Parallel, delayed
from ..utils import high_symmetry_points, bands_along_path, dos_on_grid, custom_vertices, energy_vs_twist, moire_basis

def plot_individual_layer_lattices(bilayer, N=5, show_unit_cell=False):
    from .mono import plot_lattice
    plot_lattice(bilayer.layers[0], N=N, show_unit_cell=show_unit_cell)
    plot_lattice(bilayer.layers[1], N=N, show_unit_cell=show_unit_cell)

def plot_moire_pattern_2d(bilayer, N=5, diff_colours=False):
    colours = cycle(['purple', 'black', 'red', 'green'] if diff_colours else ['red', 'black', 'red', 'black'])
    fig, ax = plt.subplots(figsize=(6, 6))
    for layer in bilayer.layers:
        a1, a2 = layer.vectors
        deltas = layer.NN_vecs
        offset = layer.bravais_offset
        lattice_points = np.array([i * a1 + j * a2 - offset for i in range(-N, N+1) for j in range(-N, N+1)])
        ax.scatter(lattice_points[:, 0], lattice_points[:, 1], c=next(colours), s=20, label=f'{layer.sublattices[0]} sites')
        colour = next(colours)
        for delta in deltas:
            displaced = lattice_points + delta
            ax.scatter(displaced[:, 0], displaced[:, 1], c=colour, s=20, alpha=0.7, label=f'{layer.sublattices[1]} sites' if delta is deltas[0] else '')
            for R in lattice_points:
                ax.plot([R[0], R[0] + delta[0]], [R[1], R[1] + delta[1]], c='gray', lw=0.5, alpha=0.7)
    ax.set_aspect('equal')
    ax.set_xlabel('$x$ (nm)')
    ax.set_ylabel('$y$ (nm)')
    ax.set_title('Moiré Pattern (Real Space)')
    ax.legend(loc='upper right')
    plt.show()

def plot_moire_pattern_3d(bilayer, N=5, diff_colours=False):
    colours = cycle(['purple', 'black', 'red', 'green'] if diff_colours else ['red', 'black', 'red', 'black'])
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection='3d')
    for layer in bilayer.layers:
        a1, a2 = layer.vectors
        deltas = layer.NN_vecs
        offset = layer.bravais_offset
        d = layer.d
        lattice_points = np.array([i * a1 + j * a2 - offset for i in range(-N, N+1) for j in range(-N, N+1)])
        ax.scatter(lattice_points[:, 0], lattice_points[:, 1], d, c=next(colours), s=20, label=f'{layer.sublattices[0]} sites')
        colour = next(colours)
        for delta in deltas:
            displaced = lattice_points + delta
            ax.scatter(displaced[:, 0], displaced[:, 1], d, c=colour, s=20, alpha=0.7, label=f'{layer.sublattices[1]} sites' if delta is deltas[0] else '')
            for R in lattice_points:
                ax.plot([R[0], R[0] + delta[0]], [R[1], R[1] + delta[1]], [d, d], c='gray', lw=0.5, alpha=0.7)
        xy_extent = N * max(np.linalg.norm(a1), np.linalg.norm(a2))
        z_ratio = max(0.2, 1.0 / xy_extent)
        ax.set_box_aspect([1, 1, z_ratio])
    ax.set_xlabel('$x$ (nm)')
    ax.set_ylabel('$y$ (nm)')
    ax.set_zlabel('$z$ (nm)')
    ax.set_title('Moiré Pattern (Real Space)')
    ax.legend(loc='upper right')
    plt.show()

def plot_k_space(bilayer):
    q_vectors = bilayer.q
    G_list = bilayer.G if bilayer.use_sparse else np.zeros((1,2))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(G_list[:, 0], G_list[:, 1], c='black', s=20, label='Layer 1 Dirac points')
    for q in q_vectors:
        displaced = G_list + q
        ax.scatter(displaced[:, 0], displaced[:, 1], c='red', s=20, alpha=0.7, label='Layer 2 Dirac points' if q is q_vectors[0] else '')
        for R in G_list:
            ax.plot([R[0], R[0] + q[0]], [R[1], R[1] + q[1]], c='gray', lw=0.5, alpha=0.7)
        plt.arrow(0, 0, q[0], q[1], color='blue', width=0.01)
    ax.set_xlabel('$k_x$')
    ax.set_ylabel('$k_y$')
    ax.set_title('Reciprocal Space')
    ax.legend(loc='upper right')
    plt.show()

def plot_energy_vs_twist_angle(bilayer_class, thetas_deg, k_points, model_kwargs=None, nbands=8):
    """
    Fixed wrapper to calculate and plot energy evolution across multiple twist angles.
    """
    model_kwargs = model_kwargs or {}
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Evaluate twist angles iteratively to safely extract array shapes
    for kidx, k_pt in enumerate(k_points):
        energies_vs_theta = []
        for th in thetas_deg:
            tbg_model = bilayer_class(theta=th, **model_kwargs)
            ev = tbg_model.compute_eigenvalues(k_pt[0], k_pt[1])
            # Slice target bands around center (E=0)
            mid = len(ev) // 2
            half = nbands // 2
            energies_vs_theta.append(ev[mid - half : mid + half])
            
        energies_arr = np.array(energies_vs_theta) # shape: (len(thetas_deg), nbands)
        for nb in range(energies_arr.shape[1]):
            ax.plot(thetas_deg, energies_arr[:, nb], color='tab:blue', alpha=0.7, 
                    label=f'k-point {kidx}' if nb == 0 else "")

    ax.axhline(0, color='gray', ls='--', lw=0.8)
    ax.set_xlabel('Twist Angle (deg)', fontsize=12)
    ax.set_ylabel('Energy (meV)', fontsize=12)
    ax.set_title('Moiré Band Energies vs. Twist Angle', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_full_dispersion(bilayer, band_index=0, Nk=60, energy_window=None):
    """
    Fixed full 3D surface dispersion plot over the Moiré Brillouin zone grid.
    """
    b1, b2 = moire_basis(bilayer.theta_deg) if hasattr(bilayer, 'theta_deg') else moire_basis(bilayer.theta * 180 / np.pi)
    u = np.linspace(0, 1, Nk)
    v = np.linspace(0, 1, Nk)
    U, V = np.meshgrid(u, v)
    
    KX = U * b1[0] + V * b2[0]
    KY = U * b1[1] + V * b2[1]
    E = np.zeros((Nk, Nk))
    
    for i in range(Nk):
        for j in range(Nk):
            ev = bilayer.compute_eigenvalues(KX[i, j], KY[i, j])
            # Pick a specific band index relative to center (E=0)
            mid = len(ev) // 2
            target_idx = mid + band_index
            E[i, j] = ev[target_idx] if 0 <= target_idx < len(ev) else ev[0]

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(KX, KY, E, cmap='viridis', edgecolor='none', alpha=0.9)
    
    if energy_window:
        ax.set_zlim(energy_window)
        
    ax.set_xlabel(r'$k_x$ ($\AA^{-1}$)', fontsize=11)
    ax.set_ylabel(r'$k_y$ ($\AA^{-1}$)', fontsize=11)
    ax.set_zlabel('Energy (meV)', fontsize=11)
    ax.set_title(f'Full Moiré Dispersion (Band Offset {band_index}, θ = {bilayer.theta_deg:.2f}°)', fontsize=13)
    fig.colorbar(surf, shrink=0.5, aspect=10, label='Energy (meV)')
    plt.tight_layout()
    plt.show()