import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 18,
    'axes.titleweight': 'bold',
    'axes.labelsize': 16,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'lines.linewidth': 5,
    'legend.fontsize': 13,
})

# ==========================================
# CONFIGURATION: Early Mars Lake Parameters
# ==========================================

# Wavelength grid (nm) - trimmed to match Rugheimer data range
uv_wav = np.linspace(200, 269, 100)

# =============================================================
# STEP 1: Define ion concentrations from my Mars data (mol/kg)
# =============================================================
# If structure is correct, later I will add lower bound concentration value.
conc_Cl_high = 0.12e-3  
conc_I_high = 0.1e-3   
conc_Br_high = 0.0 
conc_Fe2_high = 5.9e-2 
conc_NO3_high = 1e-7    
conc_HCO3_high = 6.03e-3   
conc_CO3_high = 1.1e-5     

# =================================================
# STEP 2: Define physics-based absorption spectra
# =================================================

def get_absorption_Fe2(wavelength, species='BF4'):
    """
    Experimental molar decadic absorption coefficient for Fe2+.
    Updated with high-resolution Fontana (2007) data.
    """
    obs_wav = np.array([
        200, 205, 210, 215, 220, 225, 230, 235, 240, 245, 250, 
        255, 260, 265, 270, 275, 280, 285, 290, 295, 300, 305, 
        310, 315, 320, 325, 330, 335, 340, 345, 350, 355, 360, 
        365, 370, 375, 380, 385, 390, 395, 400
    ])
    
    # 1. Fe(BF4)2 data
    eps_BF4 = np.array([
        246.128, 343.246, 372.218, 301.185, 210.445, 136.653, 101.986, 82.512, 
        70.269, 59.841, 48.767, 38.59, 27.156, 18.693, 12.046, 7.056, 3.198, 
        0.899, 0.592, 0.354, 0.268, 0.212, 0.199, 0.194, 0.190, 0.186, 0.180, 
        0.178, 0.176, 0.174, 0.172, 0.172, 0.163, 0.154, 0.151, 0.152, 0.159, 
        0.167, 0.166, 0.145, 0.133
    ])
    
    # 2. FeCl2 data
    eps_Cl2 = np.array([
        152.168, 133.905, 134.306, 130.168, 128.198, 125.241, 119.426, 113.878,
        105.146, 99.460, 91.087, 81.433, 63.484, 51.938, 39.523, 28.658, 21.116,
        16.594, 14.019, 12.331, 12.139, 12.542, 13.820, 15.227, 17.328, 18.941,
        20.373, 20.544, 20.719, 19.907, 18.522, 16.687, 14.096, 12.100, 10.091,
        8.435, 6.616, 5.280, 4.190, 3.048, 2.336
    ])

    # 3. FeSO4 data
    eps_SO4 = np.array([
        200.915, 152.375, 143.398, 141.335, 139.282, 136.220, 133.203, 127.274,
        120.753, 109.150, 97.541, 79.629, 65.001, 51.579, 41.393, 35.352, 33.809,
        36.199, 39.873, 43.934, 46.886, 47.929, 47.742, 46.343, 43.089, 38.873,
        33.882, 29.403, 23.614, 19.293, 15.230, 12.074, 10.254, 7.523, 5.989,
        4.048, 2.702, 2.132, 1.619, 1.053, 0.715
    ])

    if species == 'BF4':
        data = eps_BF4  # isolated Fe2+ (no competing ions)
    elif species == 'Cl2':
        data = eps_Cl2 # Fe2+ in salty/briny water
    else:
        data = eps_SO4 # Fe2+ in volcanic/sulfate water

    return np.interp(wavelength, obs_wav, data)
 

# Placeholder functions for other ions
# Exponential Decay Equations
def get_absorption_Cl(wavelength): return 1000 * np.exp(-(wavelength - 200) / 10)
def get_absorption_Br(wavelength): return 3000 * np.exp(-(wavelength - 200)/12)
def get_absorption_I(wavelength): return 8000 * np.exp(-(wavelength - 200)/20)
def get_absorption_NO3(wavelength): return 5000 * np.exp(-(wavelength - 200) / 15)
def get_absorption_H2O(wavelength): return 0.01 * np.exp(-(wavelength - 200) / 40)
# ===================================================
# STEP 3: Calculate total absorption for Early Mars
# ===================================================

# Choose environment: 'BF4' (Isolated), 'Cl2' (Briny), or 'SO4' (Volcanic)
current_species = 'BF4' 

alpha_Fe2 = get_absorption_Fe2(uv_wav, species=current_species)
alpha_Cl  = get_absorption_Cl(uv_wav)
alpha_Br  = get_absorption_Br(uv_wav) # Fixed from previous version
alpha_I   = get_absorption_I(uv_wav)  # Fixed from previous version
alpha_NO3 = get_absorption_NO3(uv_wav)
alpha_H2O = get_absorption_H2O(uv_wav)

# Alpha calculation for Iron only
alpha_eff = (conc_Fe2_high * alpha_Fe2)

# =====================================
# STEP 4: Apply Beer-Lambert and Plot
# =====================================

# Early Earth surface UV flux from Rugheimer et al. (erg/s/nm/cm2)
# Columns: bin center (nm), Total Surface Flux
rug_wav = np.array([
    1.325e+02, 1.375e+02, 1.425e+02, 1.475e+02, 1.525e+02, 1.575e+02,
    1.625e+02, 1.675e+02, 1.725e+02, 1.762e+02, 1.778e+02, 1.794e+02,
    1.810e+02, 1.827e+02, 1.844e+02, 1.861e+02, 1.878e+02, 1.896e+02,
    1.914e+02, 1.933e+02, 1.952e+02, 1.971e+02, 1.990e+02, 2.010e+02,
    2.031e+02, 2.052e+02, 2.073e+02, 2.094e+02, 2.117e+02, 2.140e+02,
    2.163e+02, 2.187e+02, 2.211e+02, 2.235e+02, 2.260e+02, 2.286e+02,
    2.313e+02, 2.340e+02, 2.367e+02, 2.396e+02, 2.425e+02, 2.454e+02,
    2.485e+02, 2.516e+02, 2.548e+02, 2.581e+02, 2.615e+02, 2.650e+02,
    2.685e+02
])
rug_flux = np.array([
    1.112e-148, 6.599e-143, 1.531e-137, 1.527e-132, 7.125e-128, 1.671e-123,
    2.099e-119, 1.494e-115, 6.333e-112, 2.249e-109, 2.641e-108, 2.966e-107,
    3.191e-106, 3.538e-105, 4.031e-104, 4.392e-103, 4.902e-102, 5.591e-101,
    6.081e-100, 6.733e-99,  7.578e-98,  8.161e-97,  3.838e-24,  4.250e-03,
    2.093e-01,  6.277e-01,  6.918e-01,  1.010e+00,  1.432e+00,  1.634e+00,
    1.572e+00,  2.145e+00,  2.240e+00,  3.221e+00,  2.629e+00,  2.796e+00,
    3.213e+00,  3.018e+00,  3.650e+00,  3.299e+00,  4.739e+00,  4.244e+00,
    4.080e+00,  4.142e+00,  6.185e+00,  1.203e+01,  1.003e+01,  2.641e+01,
    2.914e+01
])

rug_surface = np.array([
    1.112e-148, 6.599e-143, 1.531e-137, 1.527e-132, 7.125e-128, 1.671e-123,
    2.099e-119, 1.494e-115, 6.333e-112, 2.249e-109, 2.641e-108, 2.966e-107,
    3.191e-106, 3.538e-105, 4.031e-104, 4.392e-103, 4.902e-102, 5.591e-101,
    6.081e-100, 6.733e-99,  7.578e-98,  8.161e-97,  3.838e-24,  4.250e-03,
    2.093e-01,  6.277e-01,  6.918e-01,  1.010e+00,  1.432e+00,  1.634e+00,
    1.572e+00,  2.145e+00,  2.240e+00,  3.221e+00,  2.629e+00,  2.796e+00,
    3.213e+00,  3.018e+00,  3.650e+00,  3.299e+00,  4.739e+00,  4.244e+00,
    4.080e+00,  4.142e+00,  6.185e+00,  1.203e+01,  1.003e+01,  2.641e+01,
    2.914e+01
])

uv_surface = np.interp(uv_wav, rug_wav, rug_surface, left=0, right=0)
cos_theta = 0.5 # 60 degree slant angle 

T_1   = uv_surface * 10.0**(-alpha_eff * 1.0 / cos_theta)
T_10  = uv_surface * 10.0**(-alpha_eff * 10.0 / cos_theta)
T_100 = uv_surface * 10.0**(-alpha_eff * 100.0 / cos_theta)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(uv_wav, uv_surface, color='purple', label='Mars Surface')
ax.plot(uv_wav, T_1, color='blue', label='1 cm')
ax.plot(uv_wav, T_10, color='cyan', label='10 cm')
ax.plot(uv_wav, T_100, color='green', label='100 cm')

ax.set_yscale('log')
ax.set_ylim(bottom=1e-12, top=1e9) 
ax.set_title("Early Mars Lake UV Transmission for Iron species only")
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Intensity")
ax.legend()
plt.show()
ax.text(0.99, 0.01, 'Ranjan et al. 2022; This work',
        transform=ax.transAxes,
        fontsize=11, color='gray',
        ha='right', va='bottom')
plt.tight_layout()