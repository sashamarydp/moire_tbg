from math import pi
import numpy as np

# Physical constants
eps_0 = 8.854e-12  # Vacuum permittivity [F/m]
hbar = 6.58211899e-16  # Reduced Planck constant [eV*s]
c = 299792458  # Speed of light [m/s]
e = 1.6e-19  # Electron Charge [C]

# Graphene parameters
a = 1.420  # Carbon-carbon distance [A]
a0 = 2.4595  # Unit cell length [A]
t = 2.8  # Nearest neighbour hopping energy [eV]
t_ = 0.1  # Next-nearest neighbour hopping energy [eV]
t_0 = 2  # [eV Angstrom^2]
v_f = 3/(2) * abs(t) * a  # Fermi velocity [A/s]
d_z = 3.35  # Graphene inter-layer distance [A]
alpha = 0.13
gamma = 1.25
beta = 3.37  # Strain hopping modulation

w0=0.1107 #Intra-sublattice (AA/BB)
w1=0.1107 #Intra-sublattice (AB/BA)

# Lattice vectors (2D)
a1 = a/2 * np.array([3, np.sqrt(3)])  # Primitive lattice vector 1
a2 = a/2 * np.array([3, -np.sqrt(3)])  # Primitive lattice vector 2
delta1 = (a/2) * np.array([1, np.sqrt(3)])  # Nearest neighbor vector 1
delta2 = (a/2) * np.array([1, -np.sqrt(3)])  # Nearest neighbor vector 2
delta3 = a * np.array([-1, 0])  # Nearest neighbor vector 3

# Reciprocal lattice vectors and Dirac points (2D)
K = (2*np.pi/(3*a)) * np.array([1, 1/np.sqrt(3)])  # Dirac point 1
K_ = (2*np.pi/(3*a)) * np.array([1, -1/np.sqrt(3)])  # Dirac point 2
k_D = (4*np.pi)/(3*a)
b1 = (2*np.pi/(3*a)) * np.array([1, np.sqrt(3)])  # Reciprocal lattice vector 1, monolayer
b2 = (2*np.pi/(3*a)) * np.array([1, -np.sqrt(3)])  # Reciprocal lattice vector 2, monolayer
q_1 = np.array([0, -1])
q_2 = np.array([-np.sqrt(3)/2, 0.5])
q_3 = np.array([np.sqrt(3)/2, 0.5])

# Numerical values
#i = complex(0, 1)

class Pauli:
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.array([[1, 0], [0, -1]])

    def __repr__(self):
        return "Pauli matrices:\nx: [[0, 1], [1, 0]]\ny: [[0, -1j], [1j, 0]]\nz: [[1, 0], [0, -1]]"

pauli = Pauli()


K1_x = K[0]*np.cos(np.radians(5)/2) + K[1]*np.sin(np.radians(5)/2)
K1_y = -K[0]*np.sin(np.radians(5)/2) + K[1]*np.cos(np.radians(5)/2)
