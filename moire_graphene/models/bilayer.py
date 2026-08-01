
import numpy as np
from scipy.sparse.linalg import eigsh
import matplotlib.pyplot as plt
from typing import Tuple, Optional
from joblib import Parallel, delayed

from ..utils import high_symmetry_points, bands_along_path, dos_on_grid
from ..constants import d_z, delta3, v_f, a, k_D, w0, w1
from .monolayer import MonolayerGraphene

counter = 0

class TwistedBilayerGraphene:
    """
    A class for computing moiré bands in twisted bilayer graphene using continuum model.
    
    Parameters:
    -----------
    theta : float
        Twist angle in degrees
    d : float
        Lattice constant in Angstrom (default: 1.420)
    coupling_type: str
        'AA' or 'AB' or 'both' makes the stacking formation of the bilayers explicit for hamiltonian computation
    phi0: float
        Hypermagic phase parameter (hypermagic regime for \pm \pi/2)
    hv : float
        Fermi velocity parameter in meV*Angstrom (default: 1.5*d*2970)
    N : int
        Truncation range for lattice (dynamic! Calculates safest/optimal cutoff automatically)
    valley : int
        Valley index (+1 for K, -1 for K', default: +1)
    """
    
    def __init__(self, theta: float, w_AA: float = w0, w_AB: float = w1, d: float = 1.420, 
                 coupling_type: str = 'both', phi0: float = 0,
                 hv: Optional[float] = None, N: Optional[int] = None, valley: int = -1):

        # Monolayers for lattice plotting (default AA or AB?? i forgot)
        self.layers = [MonolayerGraphene(theta / 2, sublatt1='A1', sublatt2='B1'), 
                       MonolayerGraphene(-theta / 2, sublatt1='A2', sublatt2='B2', d=d_z, bravais_offset=delta3)]
        
        # Store parameters
        self.theta_deg = theta
        self.theta = theta * np.pi / 180.0 #theta in radians
        self.phi0 = phi0
        self.d = d
        self.hv = hv if hv is not None else 1.5 * d * 2970
        self.N = N
        self.valley = valley

        # Dynamic Cutoff Logic
        if N is None:
            self.N = self._determine_dynamic_cutoff(theta)
            print(f"Auto-selected momentum cutoff N={self.N} for theta={theta}°")
        else:
            self.N = N

        # Coupling Type (Chiral limits)
        if coupling_type == 'AB': # Intra-sublattice (AB/BA)
            self.w_AA = 0.0
            self.w_AB = w_AB
        elif coupling_type == 'AA':# Intra-sublattice (AA/BB)
            self.w_AA = w_AA
            self.w_AB = 0.0
        else:
            self.w_AA = w_AA
            self.w_AB = w_AB

        # Initialize eigenvalue cache
        self._cache = {}

        # Initialize constants
        self._init_constants()
        
        # Generate lattice
        self.lattice, self.inv_lattice = self._generate_lattice()
        self.site_n = (2 * self.N + 1) ** 2

        # Precompute Gx and Gy for kinetic energy vectorization
        self.Gx = self.lattice[:, 0] * self.b1m[0] + self.lattice[:, 1] * self.b2m[0]
        self.Gy = self.lattice[:, 0] * self.b1m[1] + self.lattice[:, 1] * self.b2m[1]

        # Precompute tunneling matrices
        self._init_tunneling_matrices()

        # Precompute the static interlayer matrix
        self._build_static_interlayer_matrix()

    def _determine_dynamic_cutoff(self, theta_deg: float) -> int:
        """
        Calculates a safe momentum lattice truncation cutoff (N) 
        based on the kinetic energy scale of the twist angle.
        """
        abs_theta = abs(theta_deg)
        if abs_theta < 1.2: return 5  # Magic angle regime requires large cutoff
        elif abs_theta < 2.0: return 4
        elif abs_theta < 3.5: return 3
        elif abs_theta < 7.0: return 2
        else: return 1  # Large angles (like 38.2) converge perfectly with N=1
    
    def _init_constants(self):
        """Initialize geometric constants and wave vectors."""
        # Complex unit and phase factors
        self.I = 1j
        self.ei120 = np.cos(2*np.pi/3) + self.valley * self.I * np.sin(2*np.pi/3)
        self.ei240 = np.cos(2*np.pi/3) - self.valley * self.I * np.sin(2*np.pi/3)
        
        # Moiré reciprocal lattice vectors
        prefactor = 8 * np.pi * np.sin(self.theta/2) / (3 * self.d)
        self.b1m = prefactor * np.array([0.5, -np.sqrt(3)/2])
        self.b2m = prefactor * np.array([0.5, np.sqrt(3)/2])
        
        # Important wave vectors
        qb_prefactor = 8 * np.pi * np.sin(self.theta/2) / (3 * np.sqrt(3) * self.d)
        self.qb = qb_prefactor * np.array([0, -1])
        self.K1 = qb_prefactor * np.array([-np.sqrt(3)/2, -0.5])
        self.K2 = qb_prefactor * np.array([-np.sqrt(3)/2, 0.5])
        
        # For band structure plotting
        self.kD = -self.qb[1]

    def _init_tunneling_matrices(self):
        phase = np.exp(1j * self.phi0)
        
        self.Tqb = self.w_AB * np.array([[1, 1], [1, 1]], dtype=complex) + self.w_AA * phase * np.eye(2, dtype=complex)
        self.Tqtr = self.w_AB * np.array([[self.ei120, 1], [self.ei240, self.ei120]], dtype=complex) + self.w_AA * phase * np.eye(2, dtype=complex)
        self.Tqtl = self.w_AB * np.array([[self.ei240, 1], [self.ei120, self.ei240]], dtype=complex) + self.w_AA * phase * np.eye(2, dtype=complex)
        
        self.TqbD = self.Tqb.conj().T
        self.TqtrD = self.Tqtr.conj().T
        self.TqtlD = self.Tqtl.conj().T

    # def _init_tunneling_matrices(self):
    #     """Initialize interlayer tunneling matrices with optional hypermagic phase."""
    #     # Calculate the complex phase factor for AA hopping
    #     phase = np.exp(1j * self.phi0)
        
    #     # Tunneling matrices
    #     self.Tb = np.array([
    #         [self.w_AA * phase, self.w_AB], 
    #         [self.w_AB, self.w_AA * np.conj(phase)]
    #     ], dtype=complex)
        
    #     self.Ttr = np.array([
    #         [self.w_AA * phase, self.w_AB * self.ei120.conjugate()], 
    #         [self.w_AB * self.ei120, self.w_AA * np.conj(phase)]
    #     ], dtype=complex)
        
    #     self.Ttl = np.array([
    #         [self.w_AA * phase, self.w_AB * self.ei240.conjugate()], 
    #         [self.w_AB * self.ei240, self.w_AA * np.conj(phase)]
    #     ], dtype=complex)
        
    #     # Hermitian conjugates
    #     self.TbD = self.Tb.conj().T
    #     self.TtrD = self.Ttr.conj().T
    #     self.TtlD = self.Ttl.conj().T
    
    def _generate_lattice(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate lattice points and inverse lookup table."""
        lattice = []
        inv_lattice = np.zeros((2*self.N+1, 2*self.N+1), dtype=int)
        
        count = 0
        for i in range(-self.N, self.N+1):
            for j in range(-self.N, self.N+1):
                lattice.append([i, j])
                inv_lattice[i+self.N, j+self.N] = count
                count += 1
        
        return np.array(lattice), inv_lattice

    def _build_full_hamiltonian_structure(self):
        siteN = self.site_n
        H = np.zeros((4*siteN, 4*siteN), dtype=complex)
        
        for i in range(siteN):
            ix, iy = self.lattice[i]
            j = i + siteN
            H[2*j:2*j+2, 2*i:2*i+2] = self.TqbD
            if iy != self.valley * self.N:
                j_idx = self.inv_lattice[ix + self.N, iy + self.valley * 1 + self.N] + siteN
                H[2*j_idx:2*j_idx+2, 2*i:2*i+2] = self.TqtrD
            if ix != -self.valley * self.N:
                j_idx = self.inv_lattice[ix - self.valley * 1 + self.N, iy + self.N] + siteN
                H[2*j_idx:2*j_idx+2, 2*i:2*i+2] = self.TqtlD

        for i in range(siteN, 2*siteN):
            j = i - siteN
            ix, iy = self.lattice[j]
            H[2*j:2*j+2, 2*i:2*i+2] = self.Tqb
            if iy != -self.valley * self.N:
                j_idx = self.inv_lattice[ix + self.N, iy - self.valley * 1 + self.N]
                H[2*j_idx:2*j_idx+2, 2*i:2*i+2] = self.Tqtr
            if ix != self.valley * self.N:
                j_idx = self.inv_lattice[ix + self.valley * 1 + self.N, iy + self.N]
                H[2*j_idx:2*j_idx+2, 2*i:2*i+2] = self.Tqtl

        self.H_inter = H

    def hamiltonian(self, kx: float, ky: float) -> np.ndarray:
        H = self.H_inter.copy()
        siteN = self.site_n
        
        for i in range(siteN):
            ix, iy = self.lattice[i]
            ax = kx - self.valley * self.K1[0] + ix * self.b1m[0] + iy * self.b2m[0]
            ay = ky - self.valley * self.K1[1] + ix * self.b1m[1] + iy * self.b2m[1]
            qx = np.cos(self.theta/2) * ax + np.sin(self.theta/2) * ay
            qy = -np.sin(self.theta/2) * ax + np.cos(self.theta/2) * ay
            
            H[2*i, 2*i+1] = self.hv * (self.valley * qx - self.I * qy)
            H[2*i+1, 2*i] = self.hv * (self.valley * qx + self.I * qy)

        for i in range(siteN, 2*siteN):
            j = i - siteN
            ix, iy = self.lattice[j]
            ax = kx - self.valley * self.K2[0] + ix * self.b1m[0] + iy * self.b2m[0]
            ay = ky - self.valley * self.K2[1] + ix * self.b1m[1] + iy * self.b2m[1]
            qx = np.cos(self.theta/2) * ax - np.sin(self.theta/2) * ay
            qy = np.sin(self.theta/2) * ax + np.cos(self.theta/2) * ay
            
            H[2*i, 2*i+1] = self.hv * (self.valley * qx - self.I * qy)
            H[2*i+1, 2*i] = self.hv * (self.valley * qx + self.I * qy)
            
        return H

    def compute_eigenvalues(self, kx: float, ky: float) -> np.ndarray:
        H = self.hamiltonian(kx, ky)
        eigenvalues = np.linalg.eigvalsh(H)
        return np.sort(np.real(eigenvalues))

    def compute_band_structure(self, vertices: list, n_per_edge: int = 100, n_bands: Optional[int] = None, continuous: bool = False) -> Tuple[np.ndarray, np.ndarray, list]:
        from ..utils import k_path
        ks, edge_idx = k_path(vertices, n_per_edge, continuous=continuous)
        energies = np.array([self.compute_eigenvalues(k[0], k[1]) for k in ks])
        
        if n_bands is not None:
            total_bands = energies.shape[1]
            mid = total_bands // 2
            half = n_bands // 2
            energies = energies[:, mid - half : mid + half]
            
        return np.arange(len(ks)), energies, edge_idx

    # def _build_static_interlayer_matrix(self):
    #     """Precomputes the momentum-independent interlayer hopping blocks."""
    #     H_inter = np.zeros((4*self.site_n, 4*self.site_n), dtype=complex)
        
    #     # Layer 1 to Layer 2 coupling
    #     for i in range(self.site_n):
    #         ix, iy = self.lattice[i]
            
    #         j = i + self.site_n
    #         H_inter[2*j:2*j+2, 2*i:2*i+2] = self.TbD
            
    #         if iy != self.valley*self.N:
    #             j = self.inv_lattice[ix+self.N, iy+self.valley+self.N] + self.site_n
    #             H_inter[2*j:2*j+2, 2*i:2*i+2] = self.TtrD
                
    #         if ix != -self.valley*self.N:
    #             j = self.inv_lattice[ix-self.valley+self.N, iy+self.N] + self.site_n
    #             H_inter[2*j:2*j+2, 2*i:2*i+2] = self.TtlD
                
    #     # Layer 2 to Layer 1 coupling
    #     for i in range(self.site_n, 2*self.site_n):
    #         j = i - self.site_n
    #         ix, iy = self.lattice[j]
            
    #         H_inter[2*j:2*j+2, 2*i:2*i+2] = self.Tb
            
    #         if iy != -self.valley*self.N:
    #             j = self.inv_lattice[ix+self.N, iy-self.valley+self.N]
    #             H_inter[2*j:2*j+2, 2*i:2*i+2] = self.Ttr
                
    #         if ix != self.valley*self.N:
    #             j = self.inv_lattice[ix+self.valley+self.N, iy+self.N]
    #             H_inter[2*j:2*j+2, 2*i:2*i+2] = self.Ttl
                
    #     self.H_interlayer = H_inter
    
    # def hamiltonian(self, kx: float, ky: float) -> np.ndarray:
    #     """
    #     Construct the Hamiltonian matrix for given k-point using precomputed interlayer hoppings.
        
    #     Parameters:
    #     -----------
    #     kx, ky : float
    #         Components of k-vector
            
    #     Returns:
    #     --------
    #     np.ndarray
    #         Hamiltonian matrix (4*site_n x 4*site_n)
    #     """
    #     H = self.H_interlayer.copy()
        
    #     cos_half = np.cos(self.theta/2)
    #     sin_half = np.sin(self.theta/2)
        
    #     # Layer 1 Kinetic Energy (Vectorized)
    #     ax1 = kx - self.valley * self.K1[0] + self.Gx
    #     ay1 = ky - self.valley * self.K1[1] + self.Gy
    #     qx1 = cos_half * ax1 + sin_half * ay1
    #     qy1 = -sin_half * ax1 + cos_half * ay1
        
    #     offdiag1 = self.hv * (self.valley * qx1 - self.I * qy1)
    #     offdiag1_conj = self.hv * (self.valley * qx1 + self.I * qy1)
        
    #     idx_A1 = 2 * np.arange(self.site_n)
    #     idx_B1 = idx_A1 + 1
        
    #     H[idx_A1, idx_B1] = offdiag1
    #     H[idx_B1, idx_A1] = offdiag1_conj
        
    #     # Layer 2 Kinetic Energy (Vectorized)
    #     ax2 = kx - self.valley * self.K2[0] + self.Gx
    #     ay2 = ky - self.valley * self.K2[1] + self.Gy
    #     qx2 = cos_half * ax2 - sin_half * ay2
    #     qy2 = sin_half * ax2 + cos_half * ay2
        
    #     offdiag2 = self.hv * (self.valley * qx2 - self.I * qy2)
    #     offdiag2_conj = self.hv * (self.valley * qx2 + self.I * qy2)
        
    #     idx_A2 = 2 * (np.arange(self.site_n) + self.site_n)
    #     idx_B2 = idx_A2 + 1
        
    #     H[idx_A2, idx_B2] = offdiag2
    #     H[idx_B2, idx_A2] = offdiag2_conj
            
    #     return H
    
    # def solve_eigenvalues(self, kx: float, ky: float,) -> np.ndarray:
    #     """
    #     Solve for eigenvalues at given k-point.
        
    #     Parameters:
    #     -----------
    #     kx, ky : float
    #         Components of k-vector
            
    #     Returns:
    #     --------
    #     np.ndarray
    #         Sorted eigenvalues (real part)
    #     """
    #     k_key = (round(kx, 15), round(ky, 15)) #Creates a rounded tuple key to ensure stable hashing in self.cache dictionary
        
    #     # Check cache first
    #     if k_key in self._cache:
    #         return self._cache[k_key]

    #     # Eigensolver
    #     H = self.hamiltonian(kx, ky) 
    #     eigenvalues = np.linalg.eigvalsh(H) 
    #     vals = np.sort(np.real(eigenvalues))
        
    #     # Store in cache before returning
    #     self._cache[k_key] = vals
    #     return vals
        
    # def clear_cache(self):
    #     """Clears the stored eigenvalues to free up memory if needed."""
    #     self._cache.clear()
    
    # # def compute_band_structure(self, k_density: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    # #     """
    # #     Compute band structure along high-symmetry path.
        
    # #     Parameters:
    # #     -----------
    # #     k_density : int
    # #         Number of k-points per segment (default: 100)
            
    # #     Returns:
    # #     --------
    # #     Tuple[np.ndarray, np.ndarray]
    # #         k_points array and energy eigenvalues array
    # #     """
    # #     # Define high-symmetry path segments
    # #     KtoKp = np.linspace(-0.5, 0.5, k_density, endpoint=False)
    # #     KptoG = np.linspace(0.5, 0, k_density//2, endpoint=False)
    # #     GtoM = np.linspace(0, np.sqrt(3)/2, k_density, endpoint=False)
    # #     MtoK = np.linspace(-np.sqrt(3)/4, -np.sqrt(3)/2, k_density//4)
        
    # #     all_k_points = len(KtoKp) + len(KptoG) + len(GtoM) + len(MtoK)
    # #     energies = np.zeros((all_k_points, 4*self.site_n))
        
    # #     # K to K'
    # #     for i, k in enumerate(KtoKp):
    # #         energies[i] = self.solve_eigenvalues(np.sqrt(3)/2 * self.kD, k * self.kD)
        
    # #     # K' to Γ
    # #     offset = len(KtoKp)
    # #     for i, k in enumerate(KptoG):
    # #         energies[offset + i] = self.solve_eigenvalues(np.sqrt(3) * k * self.kD, k * self.kD)
        
    # #     # Γ to M
    # #     offset += len(KptoG)
    # #     for i, k in enumerate(GtoM):
    # #         energies[offset + i] = self.solve_eigenvalues(-0.5 * k * self.kD, -np.sqrt(3)/2 * k * self.kD)
        
    # #     # M to K
    # #     offset += len(GtoM)
    # #     for i, k in enumerate(MtoK):
    # #         energies[offset + i] = self.solve_eigenvalues(k * self.kD, (-k/np.sqrt(3) - 1.0) * self.kD)
        
    # #     return np.arange(all_k_points), energies

    # def compute_band_structure(self, vertices: list, n_per_edge: int = 50, n_bands: Optional[int] = None, continuous: bool = True) -> Tuple[np.ndarray, np.ndarray, list]:

    #     """

    #     Compute band structure along a dynamic high-symmetry path.



    #     continuous=True: vertices form a single chained path (v0->v1->v2->...).

    #     continuous=False: vertices are (start,end) pairs, each an independent

    #         segment concatenated with no forced k-space connection between

    #         them .

    #     """


    #     from ..utils import k_path
        
    #     ks, edge_idx = k_path(vertices, n_per_edge, continuous = continuous)
    #     all_k_points = len(ks)
        
    #     # Calculate total number of eigenvalues
    #     total_bands = 4 * self.site_n
        
    #     # Determine number of output bands
    #     num_cols = n_bands if n_bands is not None else total_bands
    #     energies = np.zeros((all_k_points, num_cols))
        
        # # Calculate indices for centering around E=0
        # if n_bands is not None:
        #     mid_idx = total_bands // 2
        #     half = n_bands // 2
        #     start_idx = mid_idx - half
        #     end_idx = mid_idx + half
        # else:
        #     start_idx = 0
        #     end_idx = total_bands

        # for i, k in enumerate(ks):
        #     # Get all eigenvalues
        #     all_evals = self.solve_eigenvalues(k[0], k[1])
        #     # Slice and store only the physical, low-energy bands
        #     energies[i] = all_evals[start_idx:end_idx]


        #energies = np.zeros((all_k_points, 4 * self.site_n))
        
        # for i, k in enumerate(ks):
        #     energies[i] = self.solve_eigenvalues(k[0], k[1])
            
        # if n_bands is not None:
        #     center = (4 * self.site_n) // 2
        #     half = n_bands // 2
        #     energies = energies[:, center - half : center - half + n_bands]
            
        mid_idx = total_bands // 2
        half = n_bands // 2 if n_bands is not None else total_bands // 2
        start_idx = mid_idx - half
        end_idx = mid_idx + half
        
        for i, k_pt in enumerate(ks):
            # Evaluates the Hamiltonian dynamically at each point along your custom path
            all_evals = self.solve_eigenvalues(k_pt[0], k_pt[1])
            energies[i] = all_evals[start_idx:end_idx]
            
        return np.arange(all_k_points), energies, edge_idx

    def get_info(self) -> dict:
        """Return system parameters and info."""
        return {
            'theta_degrees': self.theta_deg,
            'theta_radians': self.theta,
            'omega': self.omega,
            'lattice_constant_angstrom': self.d,
            'fermi_velocity_param': self.hv,
            'truncation_N': self.N,
            'valley': self.valley,
            'lattice_sites': self.N,
            'hamiltonian_size': 4 * self.N
        }

