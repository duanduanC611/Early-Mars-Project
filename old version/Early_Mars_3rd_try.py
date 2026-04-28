import numpy as np
import matplotlib.pyplot as plt

# ========================================================================
# CONFIGURATION: Early Mars Lake Parameters
# ========================================================================

# Wavelength grid (nm)
uv_wav = np.linspace(200, 300, 100)

# ========================================================================
# STEP 1: Define ion concentrations from my Mars data (mol/kg)
# ========================================================================
conc_Cl_high = 0.12e-3  
conc_I_high = 0.1e-3   
conc_Br_high = 0.0 
conc_Fe2_high = 5.9e-2 
conc_NO3_high = 1e-7    
conc_HCO3_high = 6.03e-3   
conc_CO3_high = 1.1e-5     

# ========================================================================
# STEP 2: Define physics-based absorption spectra
# ========================================================================

def get_absorption_Fe2(wavelength, species='BF4'):
    """
    Experimental molar decadic absorption coefficient for Fe2+.
    Values extracted from Ranjan et al. (2022) Appendix Figs A5 & A12.
    """
    # Wavelength grid from the Early Earth paper (Ranjan. 2022)
    obs_wav = np.array([200, 210, 220, 230, 240, 250, 260, 270, 280, 290, 300])
    
    # These represent the THREE lines from Early Earth File, from line 327 - 329:
    # 1. Fe(BF4)2: Standard Mars lake with isolated iron. The "lower bound" for isolated Fe2+
    #
    eps_BF4 = np.array([398, 316, 200, 112, 63, 32, 16, 6.3, 2.0, 0.79, 0.32])
    
    # 2. FeCl2: A salty Martian ocean or saline lake. Iron in salty/oceanic environments 
    eps_Cl2 = np.array([150, 140, 130, 130, 110, 90, 50, 35, 20, 13, 12])
    
    # 3. FeSO4: A lake influenced by volcanic sulfur. Iron in volcanic/sulfate environments
    eps_SO4 = np.array([200, 150, 140, 130, 120, 90, 65, 45, 33, 40, 45])

    if species == 'BF4':
        data = eps_BF4
    elif species == 'Cl2':
        data = eps_Cl2
    else:
        data = eps_SO4

    return np.interp(wavelength, obs_wav, data)

# Placeholder functions for other ions (simplified from Early_Mars_2nd_try.py)
def get_absorption_Cl(wavelength): return 1000 * np.exp(-(wavelength - 200) / 10)
def get_absorption_Br(wavelength): return 3000 * np.exp(-(wavelength - 200)/12)
def get_absorption_I(wavelength): return 8000 * np.exp(-(wavelength - 200)/20)
def get_absorption_NO3(wavelength): return 5000 * np.exp(-(wavelength - 200) / 15)
def get_absorption_H2O(wavelength): return 0.01 * np.exp(-(wavelength - 200) / 40)
 

# ========================================================================
# STEP 3: Calculate total absorption for Early Mars
# ========================================================================

# You can change species to 'Cl2' or 'SO4' to see how the Mars chemistry shifts
alpha_Fe2 = get_absorption_Fe2(uv_wav, species='BF4')
alpha_Cl = get_absorption_Cl(uv_wav)
alpha_Br = get_absorption_Cl(uv_wav)
alpha_I = get_absorption_Cl(uv_wav)
alpha_NO3 = get_absorption_NO3(uv_wav)
alpha_H2O = get_absorption_H2O(uv_wav)

# Total Alpha calculation 
alpha_eff = (conc_Fe2_high * alpha_Fe2) + (conc_Cl_high * alpha_Cl) + (conc_Br_high * alpha_Br) + (conc_I_high * alpha_I) + (conc_NO3_high * alpha_NO3) + alpha_H2O

# ========================================================================
# STEP 4: Apply Beer-Lambert and Plot
# ========================================================================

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
ax.set_title("Early Mars Lake UV Transmission (Experimental Fe Values)")
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Intensity")
ax.legend()
plt.show()