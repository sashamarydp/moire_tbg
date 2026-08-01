import numpy as np
from scipy.sparse.linalg import eigsh
from moire_graphene.models.monolayer import MonolayerGraphene
from moire_graphene.constants import delta3, d_z

class TwistedBilayerGraphene:
    """
    Optimized BM 2011 Continuum Model for Twisted Bilayer Graphene 
    using partial/sparse eigensolvers for high-speed band structure calculations.
    
    Parameters:
        -----------
        theta : float
            Twist angle in degrees
        d : float
            Lattice constant in Angstrom (default: 1.420)
        TO BE IMPLEMENTED: coupling_type: str
            'AA' or 'AB' or 'both' makes the stacking formation of the bilayers explicit for hamiltonian computation
        omega : float
            Interlayer tunneling parameter (default: 110.7 meV)
        phi0: float
            Hypermagic phase parameter (hypermagic regime for \pm \pi/2)
        hv : float
            Fermi velocity parameter in meV*Angstrom (default: 1.5*d*2970)
        N : int
            Truncation range for lattice (dynamic! Calculates safest/optimal cutoff automatically)
        valley : int
            Valley index (+1 for K, -1 for K', default: -1)
    """
    def __init__(self, theta: float = 5.00, omega: float = 110.7, d: float = 1.420, 
                 N: int = 0, valley: int = -1):

        if N == 0:
            self.N = self._determine_dynamic_cutoff(theta)
            print(f"Auto-selected momentum cutoff N={self.N} for theta={theta}°")
        else:
            self.N = N

        
        # Monolayers for lattice plotting (default AA or AB?? i forgot)
        self.layers = [MonolayerGraphene(theta / 2, sublatt1='A1', sublatt2='B1'), 
                        MonolayerGraphene(-theta / 2, sublatt1='A2', sublatt2='B2', d=d_z, bravais_offset=delta3)]

        self.theta_deg = theta
        self.theta = theta / 180.0 * np.pi
        self.omega = omega
        self.d = d
        self.N = N
        self.valley = valley
        self.hv = 1.5 * d * 2970

        # Constants & Phases
        self.I = complex(0, 1)
        self.ei120 = np.cos(2 * np.pi / 3) + self.valley * self.I * np.sin(2 * np.pi / 3)
        self.ei240 = np.cos(2 * np.pi / 3) - self.valley * self.I * np.sin(2 * np.pi / 3)

        self.b1m = 8 * np.pi * np.sin(self.theta / 2) / (3 * self.d) * np.array([0.5, -np.sqrt(3) / 2])
        self.b2m = 8 * np.pi * np.sin(self.theta / 2) / (3 * self.d) * np.array([0.5, np.sqrt(3) / 2])
        self.qb = 8 * np.pi * np.sin(self.theta / 2) / (3 * np.sqrt(3) * self.d) * np.array([0, -1])
        self.K1 = 8 * np.pi * np.sin(self.theta / 2) / (3 * np.sqrt(3) * self.d) * np.array([-np.sqrt(3) / 2, -0.5])
        self.K2 = 8 * np.pi * np.sin(self.theta / 2) / (3 * np.sqrt(3) * self.d) * np.array([-np.sqrt(3) / 2, 0.5])
        self.kD = -self.qb[1]

        # Tunneling matrices
        Tqb = self.omega * np.array([[1, 1], [1, 1]], dtype=complex)
        Tqtr = self.omega * np.array([[self.ei120, 1], [self.ei240, self.ei120]], dtype=complex)
        Tqtl = self.omega * np.array([[self.ei240, 1], [self.ei120, self.ei240]], dtype=complex)
        
        self.TqbD = np.array(np.matrix(Tqb).H)
        self.TqtrD = np.array(np.matrix(Tqtr).H)
        self.TqtlD = np.array(np.matrix(Tqtl).H)
        self.Tqb = Tqb
        self.Tqtr = Tqtr
        self.Tqtl = Tqtl

        # Lattice setup
        self.L, self.invL, self.siteN = self._build_lattice(N)

    
    def _determine_dynamic_cutoff(self, theta_deg: float) -> int:
        """
        Calculates a safe momentum lattice truncation cutoff (N) 
        based on the kinetic energy scale of the twist angle.
        """
        abs_theta = abs(theta_deg)
        if abs_theta < 1.06: return 10 # Magic angle regime requires large cutoff
        elif abs_theta < 7.0: return 5
        else: return 1  # Large angles (like 38.2) converge perfectly with N=1

    def _build_lattice(self, n):
        L = []
        invL = np.zeros((2 * n + 1, 2 * n + 1), dtype=int)
        count = 0
        for i in np.arange(-n, n + 1):
            for j in np.arange(-n, n + 1):
                L.append([i, j])
                invL[i + n, j + n] = count
                count += 1
        for i in np.arange(-n, n + 1):
            for j in np.arange(-n, n + 1):
                L.append([i, j])
        return np.array(L), invL, (2 * n + 1) * (2 * n + 1)

    def hamiltonian(self, kx: float, ky: float) -> np.ndarray:
        siteN = self.siteN
        H = np.array(np.zeros((4 * siteN, 4 * siteN)), dtype=complex)

        # Layer 1
        for i in np.arange(siteN):
            ix, iy = self.L[i, 0], self.L[i, 1]
            ax = kx - self.valley * self.K1[0] + ix * self.b1m[0] + iy * self.b2m[0]
            ay = ky - self.valley * self.K1[1] + ix * self.b1m[1] + iy * self.b2m[1]

            qx = np.cos(self.theta / 2) * ax + np.sin(self.theta / 2) * ay
            qy = -np.sin(self.theta / 2) * ax + np.cos(self.theta / 2) * ay
             
            H[2 * i, 2 * i + 1] = self.hv * (self.valley * qx - self.I * qy)
            H[2 * i + 1, 2 * i] = self.hv * (self.valley * qx + self.I * qy)

            j = i + siteN
            H[2 * j, 2 * i]     = self.TqbD[0, 0]
            H[2 * j, 2 * i + 1] = self.TqbD[0, 1]
            H[2 * j + 1, 2 * i] = self.TqbD[1, 0]
            H[2 * j + 1, 2 * i + 1] = self.TqbD[1, 1]
            if (iy != self.valley * self.N):
                j = self.invL[ix + self.N, iy + self.valley * 1 + self.N] + siteN
                H[2 * j, 2 * i]     = self.TqtrD[0, 0]
                H[2 * j, 2 * i + 1] = self.TqtrD[0, 1]
                H[2 * j + 1, 2 * i] = self.TqtrD[1, 0]
                H[2 * j + 1, 2 * i + 1] = self.TqtrD[1, 1]
            if (ix != -self.valley * self.N):
                j = self.invL[ix - self.valley * 1 + self.N, iy + self.N] + siteN
                H[2 * j, 2 * i]     = self.TqtlD[0, 0]
                H[2 * j, 2 * i + 1] = self.TqtlD[0, 1]
                H[2 * j + 1, 2 * i] = self.TqtlD[1, 0]
                H[2 * j + 1, 2 * i + 1] = self.TqtlD[1, 1]

        # Layer 2
        for i in np.arange(siteN, 2 * siteN):
            j = i - siteN
            ix, iy = self.L[j, 0], self.L[j, 1]
            ax = kx - self.valley * self.K2[0] + ix * self.b1m[0] + iy * self.b2m[0] 
            ay = ky - self.valley * self.K2[1] + ix * self.b1m[1] + iy * self.b2m[1]

            qx = np.cos(self.theta / 2) * ax - np.sin(self.theta / 2) * ay
            qy = np.sin(self.theta / 2) * ax + np.cos(self.theta / 2) * ay

            H[2 * i, 2 * i + 1] = self.hv * (self.valley * qx - self.I * qy)
            H[2 * i + 1, 2 * i] = self.hv * (self.valley * qx + self.I * qy)

            H[2 * j, 2 * i]     = self.Tqb[0, 0]
            H[2 * j, 2 * i + 1] = self.Tqb[0, 1]
            H[2 * j + 1, 2 * i] = self.Tqb[1, 0]
            H[2 * j + 1, 2 * i + 1] = self.Tqb[1, 1]
            if (iy != (-self.valley * self.N)):
                j = self.invL[ix + self.N, iy - self.valley * 1 + self.N]
                H[2 * j, 2 * i]     = self.Tqtr[0, 0]
                H[2 * j, 2 * i + 1] = self.Tqtr[0, 1]
                H[2 * j + 1, 2 * i] = self.Tqtr[1, 1]
                H[2 * j + 1, 2 * i + 1] = self.Tqtr[1, 1]
            if (ix != self.valley * self.N):
                j = self.invL[ix + self.valley * 1 + self.N, iy + self.N]
                H[2 * j, 2 * i]     = self.Tqtl[0, 0]
                H[2 * j, 2 * i + 1] = self.Tqtl[0, 1]
                H[2 * j + 1, 2 * i] = self.Tqtl[1, 0]
                H[2 * j + 1, 2 * i + 1] = self.Tqtl[1, 1]

        return H

    def compute_eigenvalues(self, kx: float, ky: float, n_bands: int = None) -> np.ndarray:
        """
        Computes eigenvalues. If n_bands is specified, uses eigsh to solve 
        only for the subset around E=0, giving a massive speedup.
        """
        H = self.hamiltonian(kx, ky)
        total_dim = H.shape[0]
        
        if n_bands is not None and n_bands < total_dim:
            # eigsh solves for extreme eigenvalues. sigma=0.0 targets energies closest to E=0 (Fermi level)
            vals, _ = eigsh(H, k=n_bands, sigma=0.0, which='LM')
            return np.sort(np.real(vals))
        else:
            eigenvalue = np.linalg.eigvalsh(H)
            return np.sort(np.real(eigenvalue))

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

