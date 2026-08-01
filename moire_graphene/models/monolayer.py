import numpy as np
from numpy import pi
from ..utils import rotation_matrix
from ..constants import a1, a2, b1, b2, a, delta1, delta2, delta3, t, t_, v_f, hbar, K, K_, q_1, q_2, q_3

class MonolayerGraphene:
    """Monolayer graphene tight-binding model."""
    def __init__(self, theta_deg=0, sublatt1='A', sublatt2='B', d=0, bravais_offset=np.array([0, 0])):
        
        self.d = d #vertical position
        self.a = a #carbon-carbon distance
        self.theta = theta_deg #angle
        
        self.sublattices = [sublatt1, sublatt2] #sublattice names
   
        self.rot = rotation_matrix(theta_deg * pi / 180) #layer rotation matrix
        
        self.vectors = [self.rot @ a1, self.rot @ a2] if theta_deg else [a1, a2] #primitive lattice vectors (basis)
        self.rvectors = [self.rot @ b1, self.rot @ b2] if theta_deg else [b1, b2] #reciprocal lattice vectors (basis)
        self.NN_vecs = [self.rot @ delta1, self.rot @ delta2, self.rot @ delta3] if theta_deg else [delta1, delta2, delta3] #Nearest-neighbour vectors
        self.NNN_vecs = [self.rot @ v for v in [a1, a2, -a1, -a2, a2-a1, a1-a2]] if theta_deg else [a1, a2, -a1, -a2, a2-a1, a1-a2] #Next-nearest neighbour vectors
        self.qs = [self.rot @ q for q in [q_1, q_2, q_3]] if theta_deg else [q_1, q_2, q_3] #reciprocal lattice vectors connecting dirac points
        self.diracs = [self.rot @ K, self.rot @ K_] if theta_deg else [K, K_] #Dirac points
        self.bravais_offset = self.rot @ bravais_offset if theta_deg else bravais_offset

    def _make_kgrid_parallelogram(self, n=400, span=0.55):
        b1, b2 = self.rvectors
        u = np.linspace(-span, span, n)
        v = np.linspace(-span, span, n)
        U, V = np.meshgrid(u, v, sparse=True)
        return U * b1[0] + V * b2[0], U * b1[1] + V * b2[1]

    def _brillouin_hex_from_K(self):
        K0, Kp0 = self.diracs
        rot = rotation_matrix(2 * pi / 3)
        verts = [K0, Kp0]
        for i in range(2):
            K_1 = rot @ verts[2*i+1]
            K_2 = rot @ verts[2*i]
            verts.extend([K_2, K_1])
        verts.append(K0)
        return np.vstack(verts)

    def _M_points(self):
        hexv = self._brillouin_hex_from_K()[:-1]
        M = 0.5 * (hexv + np.roll(hexv, -1, axis=0))
        return np.vstack((M[0], M[2], M[4]))

    def characteristic_f(self, k_x, k_y):
        return 2 * np.cos(a * np.sqrt(3) * k_y) + 4 * np.cos(1.5 * a * k_x) * np.cos(a * np.sqrt(3) * k_y / 2)

    def low_energy_spectrum(self, q):
        abs_val = hbar * v_f * q
        return [abs_val, -abs_val]

    def electronic_dispersion(self, regime, k_x, k_y):
        f_k = self.characteristic_f(k_x, k_y)
        abs_val = t * np.sqrt(3 + f_k)
        if regime == 'NN':
            return [abs_val, -abs_val]
        if regime == 'NN+NNN':
            return [abs_val - t_ * f_k, -abs_val - t_ * f_k]
        raise ValueError("Regime must be 'NN' or 'NN+NNN'.")