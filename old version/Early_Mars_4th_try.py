import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION: Early Mars Lake Parameters
# ==========================================

# Wavelength grid (nm)
uv_wav = np.linspace(200, 300, 100)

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
        data = eps_BF4
    elif species == 'Cl2':
        data = eps_Cl2
    else:
        data = eps_SO4

    return np.interp(wavelength, obs_wav, data)
 
 # I- from Guenther 2001
# Wavelength (nm), Molar Absorptivities (M^-1 cm^-1)
obs_wav_I = np.array([
    206.0, 208.0, 210.0, 212.0, 213.0, 215.0, 216.0, 217.0, 218.0, 219.0, 
    221.0, 223.0, 225.0, 228.0, 230.0, 231.0, 233.0, 235.0, 237.0, 238.0, 
    240.0, 241.0, 242.0, 244.0, 246.0, 248.0, 251.0, 253.0, 255.0, 257.0, 
    259.0, 261.0, 264.0, 268.0, 272.0, 275.0, 279.0
])

eps_I = np.array([
    5.0040e+03, 4.3076e+03, 3.9490e+03, 4.3344e+03, 4.9692e+03, 5.7068e+03, 
    6.6300e+03, 7.5754e+03, 8.3450e+03, 9.4146e+03, 1.06676e+04, 1.18964e+04, 
    1.28472e+04, 1.26796e+04, 1.20722e+04, 1.1410e+04, 1.0478e+04, 8.0742e+03, 
    7.1424e+03, 6.0214e+03, 4.9596e+03, 4.1624e+03, 3.3674e+03, 2.4908e+03, 
    1.7152e+03, 1.1336e+03, 6.9420e+02, 3.8400e+02, 1.3820e+02, 4.7800e+01, 
    3.4800e+01, 0.0000e+00, 0.0000e+00, 0.0000e+00, 0.0000e+00, 0.0000e+00, 0.0000e+00
])
def get_absorption_I(wavelength):
    """
    Experimental molar decadic absorption coefficient for I-.
    Data from Guenther (2001).
    """
    return np.interp(wavelength, obs_wav_I, eps_I)

# Br- from Johnson 2002
# Wavelength (nm), Molar Absorptivities (M^-1 cm^-1)
obs_wav_Br = np.array([
    200.0, 202.0, 204.0, 206.0, 208.0, 210.0, 212.0, 214.0, 216.0, 218.0,
    220.0, 222.0, 224.0, 226.0, 228.0, 230.0, 232.0, 234.0, 236.0, 238.0,
    240.0, 242.0, 244.0, 246.0, 248.0, 250.0, 252.0, 254.0, 256.0, 258.0,
    260.0, 262.0, 264.0
])

eps_Br = np.array([
    2.631786e+03, 2.713810e+03, 2.742500e+03, 2.676905e+03, 2.443214e+03,
    1.914286e+03, 1.299286e+03, 8.154762e+02, 4.710714e+02, 2.660714e+02,
    1.471429e+02, 7.750000e+01, 4.059524e+01, 2.011905e+01, 7.857143e+00,
    7.857143e+00, 3.690476e+00, 3.690476e+00, 3.571429e-01, 3.571429e-01,
    0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00,
    0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00,
    0.000000e+00, 0.000000e+00, 0.000000e+00
])

def get_absorption_Br(wavelength):
    """
    Experimental molar decadic absorption coefficient for Br-.
    Data from Johnson (2002).
    """
    return np.interp(wavelength, obs_wav_Br, eps_Br)


# NO3- from Mack 1999
# Wavelength (nm), Molar Absorptivities (M^-1 cm^-1)
obs_wav_NO3 = np.array([
    201.0, 205.0, 207.0, 209.0, 210.0, 211.0, 212.0, 213.0, 214.0, 216.0,
    217.0, 218.0, 219.0, 220.0, 222.0, 223.0, 225.0, 227.0, 229.0, 232.0,
    237.0, 241.0, 250.0, 251.0, 253.0, 254.0, 256.0, 260.0, 265.0, 270.0,
    275.0, 280.0, 285.0, 290.0, 295.0, 300.0, 305.0, 310.0, 315.0, 320.0,
    325.0, 330.0, 335.0, 340.0, 345.0, 350.0, 355.0, 360.0, 365.0, 370.0, 375.0
])

eps_NO3 = np.array([
    9.929500e+03, 9.660850e+03, 9.263730e+03, 8.697240e+03, 8.241710e+03,
    7.751140e+03, 7.272250e+03, 6.799200e+03, 6.372870e+03, 5.794700e+03,
    5.105570e+03, 4.449410e+03, 3.923520e+03, 3.369360e+03, 2.837820e+03,
    2.402400e+03, 1.899140e+03, 1.390210e+03, 9.208700e+02, 4.515300e+02,
    1.801100e+02, 4.439000e+01, 1.261020e+01, 1.004290e+01, 7.475600e+00,
    5.238400e+00, 3.074600e+00, 1.570900e+00, 1.240800e+00, 1.534200e+00,
    2.157700e+00, 3.001200e+00, 4.028100e+00, 5.055100e+00, 5.986000e+00,
    6.819700e+00, 6.949900e+00, 6.507100e+00, 5.282700e+00, 3.745700e+00,
    2.339000e+00, 1.140600e+00, 4.633000e-01, 1.247000e-01, 8.770000e-02,
    8.770000e-02, 8.770000e-02, 8.770000e-02, 8.770000e-02, 8.770000e-02, 8.770000e-02
])

def get_absorption_NO3(wavelength):
    """
    Experimental molar decadic absorption coefficient for NO3-.
    Data from Mack (1999).
    """
    return np.interp(wavelength, obs_wav_NO3, eps_NO3)

# Placeholder functions for other ions
def get_absorption_Cl(wavelength): return 1000 * np.exp(-(wavelength - 200) / 10)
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

# Total Alpha calculation 
alpha_eff = (conc_Fe2_high * alpha_Fe2) + \
            (conc_Cl_high * alpha_Cl) + \
            (conc_Br_high * alpha_Br) + \
            (conc_I_high * alpha_I) + \
            (conc_NO3_high * alpha_NO3) + \
            alpha_H2O

# =====================================
# STEP 4: Apply Beer-Lambert and Plot
# =====================================

uv_surface = 8e11 / (1 + np.exp(-(uv_wav - 205) / 4))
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
ax.set_ylim(bottom=1e-20) # sets the lower bound to 10^-20
ax.set_title("Early Mars Lake UV Transmission")
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Intensity")
ax.legend()
plt.show()