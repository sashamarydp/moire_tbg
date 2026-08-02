import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

def plot_band_structure(bilayer, path = 'PNAS', n_per_edge: int = 100, 
                        n_bands: int = None, energy_ylim: tuple = (-2000, 2000), 
                        zoom_flat_bands: bool = False):
    """
    Plots moiré band structures. Supports 'PNAS' (using MacDonald's exact cuts),
    standard hexagonal paths (like 'GKMG'), or a list of custom coordinate tuples/points.
    """
    kD = bilayer.kD

    # 1. Handle the classic PNAS multi-cut explicitly using zihaophys's exact loop formulas
    if isinstance(path, str) and path.upper() == 'PNAS':
        AtoB = np.arange(-1/2, 1/2, 1/n_per_edge)
        BtoC = np.arange(-1, 0, 1/n_per_edge)
        CtoD = np.arange(0, np.sqrt(3), 1/n_per_edge)
        DtoA = np.arange(0, 1, 1/n_per_edge)

        k_points = []
        for k in AtoB:
            k_points.append((np.sqrt(3)/2 * kD, k * kD))
        for k in BtoC:
            k_points.append((0.0, k * kD))
        for k in CtoD:
            k_points.append((1.0 / 2 * k * kD, -k * np.sqrt(3)/2 * kD))
        for k in DtoA:
            k_points.append((-np.sqrt(3)/2 * k * kD, -1/2 * k * kD))
            
        tick_positions = [0, len(AtoB), len(AtoB)+len(BtoC), len(AtoB)+len(BtoC)+len(CtoD), len(k_points)]
        tick_labels = ['A', 'B', 'C', 'D', 'A']
        x_axis_flat = np.arange(len(k_points))

    else:
        # 2. Handle standard string paths (e.g. 'GKMG') or custom user-defined paths (lists/tuples of coordinates or letters)
        b1, b2 = bilayer.b1m, bilayer.b2m
        G = np.array([0.0, 0.0])
        K = (2 * b1 + b2) / 3.0
        K_prime = (b1 + 2 * b2) / 3.0
        M = 0.5 * b1

        named_lookup = {
            'G': G, 'GAMMA': G,
            'K': K, 'K1': K,
            'K\'': K_prime, 'K2': K_prime,
            'M': M
        }

        # Resolve path input into a sequence of coordinate points
        if isinstance(path, str):
            clean_chars = [c.upper() for c in path if c.isalpha()]
            if len(clean_chars) < 2:
                raise ValueError("Path string must contain at least 2 characters (e.g., 'GKMG').")
            segment_keys = [(clean_chars[i], clean_chars[i+1]) for i in range(len(clean_chars) - 1)]
            tick_labels = clean_chars
        else:
            # User provided a custom list of points (letters or explicit (kx, ky) coordinate tuples/arrays)
            resolved_pts = []
            for item in path:
                if isinstance(item, str):
                    if item.upper() not in named_lookup:
                        raise KeyError(f"High-symmetry point '{item}' not recognized. Use G, K, M or provide explicit coordinates.")
                    resolved_pts.append(named_lookup[item.upper()])
                else:
                    resolved_pts.append(np.array(item, dtype=float))
            
            segment_keys = [(resolved_pts[i], resolved_pts[i+1]) for i in range(len(resolved_pts) - 1)]
            # Label ticks alphabetically or generically if coordinates were passed
            tick_labels = [f"P{i}" if not isinstance(path[i], str) else path[i].upper() for i in range(len(path))]

        ks = []
        x_coords = []
        tick_positions = [0.0]
        current_x = 0.0
        
        # Reference distance for consistent density scaling
        p1_ref = named_lookup[segment_keys[0][0]] if isinstance(segment_keys[0][0], str) else segment_keys[0][0]
        p2_ref = named_lookup[segment_keys[0][1]] if isinstance(segment_keys[0][1], str) else segment_keys[0][1]
        ref_dist = np.linalg.norm(p2_ref - p1_ref)

        for p_start, p_end in segment_keys:
            p1 = named_lookup[p_start] if isinstance(p_start, str) else p_start
            p2 = named_lookup[p_end] if isinstance(p_end, str) else p_end
            
            dist = np.linalg.norm(p2 - p1)
            n_seg = max(2, int(round(n_per_edge * dist / ref_dist))) if ref_dist > 0 else n_per_edge
            
            seg_points = np.linspace(p1, p2, n_seg, endpoint=True)
            ks.append(seg_points)
            
            segment_x = np.linspace(current_x, current_x + dist, n_seg, endpoint=True)
            if len(x_coords) > 0:
                x_coords.append(segment_x[1:])
                ks[-1] = seg_points[1:]
                current_x = segment_x[-1]
            else:
                x_coords.append(segment_x)
                current_x = segment_x[-1]
                
            tick_positions.append(current_x)

        k_points = np.vstack(ks)
        x_axis_flat = np.concatenate(x_coords)

    AllK = len(k_points)
    print(f"Computing band structure across {AllK} k-points in parallel...")
    
    eigenvalues_list = Parallel(n_jobs=-1)(
        delayed(bilayer.compute_eigenvalues)(k[0], k[1]) for k in k_points
    )
    E = np.array(eigenvalues_list)

    plt.figure(figsize=(10, 6))

    total_states = 4 * bilayer.siteN
    if zoom_flat_bands:
        start_idx = bilayer.siteN + 120 - 6
        end_idx = 3 * bilayer.siteN - 120 + 6
        band_indices = range(start_idx, end_idx)
        ylim = (-1870, 1870)
    else:
        band_indices = range(0, total_states)
        ylim = energy_ylim

    for j in band_indices:
        plt.plot(x_axis_flat, E[:, j], linestyle="-", linewidth=1.5)

    path_name = path if isinstance(path, str) else "Custom Path"
    plt.title(f"Moiré Bands of Twisted Bilayer Graphene ($\\theta$ = {bilayer.theta_deg}°, Path: {path_name})", fontsize=16)
    plt.xlim(0, x_axis_flat[-1])
    plt.ylim(ylim)
    plt.yticks(fontsize=12)
    plt.ylabel('E (meV)', fontsize=14)
    plt.xlabel('k-path', fontsize=14)
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.6)
    
    plt.xticks(tick_positions[:len(tick_labels)], tick_labels, fontsize=14)
    
    for pos in tick_positions[1:-1]:
        plt.axvline(pos, color='gray', linestyle=':', linewidth=0.8, alpha=0.7)

    plt.tight_layout()
    plt.show()

def plot_dos(bilayer, KDens: int = 60, energy_window: float = 200, n_bins: int = 300, 
             method: str = 'gaussian', broadening: float = 2.0):
    """
    Advanced Density of States (DOS) calculator.
    
    Parameters:
    -----------
    bilayer : object
    KDens : int
        Grid density in BZ (KDens x KDens k-points). Lower values like 50-60 run fast.
    energy_window : float
        Energy range boundary (-energy_window to +energy_window in meV).
    n_bins : int
        Resolution of the energy grid vector.
    method : str
        'histogram' for raw state counting (zihaophys style), 
        'gaussian' or 'lorentzian' for smooth kernel-broadened DOS curves.
    broadening : float
        Smearing width (eta/gamma) in meV for gaussian/lorentzian kernels.
    """
    print(f"Sampling 2D Brillouin zone grid ({KDens}x{KDens} = {KDens**2} k-points) for DOS...")
    kD = bilayer.kD
    
    k_grid_params = [
        ((m - n) * np.sqrt(3)/2 * kD, (m + n) * 3.0/2 * kD - kD) # aligned grid bounds
        for m in np.linspace(0, 1, KDens, endpoint=False)
        for n in np.linspace(0, 1, KDens, endpoint=False)
    ]

    all_E_raw = Parallel(n_jobs=-1)(
        delayed(bilayer.compute_eigenvalues)(kx, ky) for (kx, ky) in k_grid_params
    )
    
    EinBZ = np.concatenate(all_E_raw)
    
    # Energy grid evaluation vector
    Egrid = np.linspace(-energy_window, energy_window, n_bins)
    dos = np.zeros_like(Egrid, dtype=float)
    w_k = 1.0 / len(k_grid_params)  # Brillouin zone integration weight normalization

    plt.figure(figsize=(8, 5))

    if method.lower() == 'histogram':
        # Raw state-counting histogram (zihaophys style)
        filtered_data = EinBZ[(EinBZ < energy_window) & (EinBZ > -energy_window)]
        plt.hist(filtered_data, bins=n_bins, density=False, color='tab:blue', alpha=0.8, edgecolor='black', linewidth=0.3)
        plt.ylabel('DOS (Counts)', fontsize=14)

    else:
        # Smooth Kernel-Broadened DOS (Gaussian or Lorentzian)
        print(f"Computing smooth {method} broadened DOS...")
        for e in EinBZ:
            if abs(e) <= energy_window:
                if method.lower() == 'gaussian':
                    dos += np.exp(-0.5 * ((Egrid - e) / broadening)**2) / (broadening * np.sqrt(2 * np.pi)) * w_k
                elif method.lower() == 'lorentzian':
                    dos += (broadening / np.pi) / ((Egrid - e)**2 + broadening**2) * w_k

        plt.plot(Egrid, dos, lw=2.0, color='purple', label=rf"{method.capitalize()} ($\eta$={broadening} meV)")
        plt.ylabel('DOS (arb. units)', fontsize=14)
        plt.legend()

    plt.xlabel('$\\epsilon$ (meV)', fontsize=14)
    plt.title(f'Density of States ($\\theta$ = {bilayer.theta_deg}°)', fontsize=16)
    plt.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.6)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()