import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({
    'font.size': 8,
    'axes.titlesize': 12,
    'axes.titleweight': 'normal',
    'axes.labelsize': 11,
    'axes.labelweight': 'normal',
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'lines.linewidth': 2,
    'legend.fontsize': 8,
})

# ==========================================
# CONFIGURATION: Early Mars Lake Parameters
# ==========================================

# Wavelength grid (nm) - trimmed to avoid Rugheimer data edge artifacts
uv_wav = np.linspace(200, 265, 100)

# =============================================================
# STEP 1: Define ion concentrations from my Mars data (mol/kg)
# =============================================================
conc_Fe2_high  = 5.9e-2
conc_NO3_high  = 1e-7
conc_HCO3_high = 6.03e-3
conc_CO3_high  = 1.1e-5
conc_Cl_high   = 0.12e-3

# =============================================================
# STEP 2: Load real absorption data from literature
# =============================================================

# Fe2+ (BF4 species): from Fontana 2007, hardcoded from Azra's processed data
fe2_obs_wav = np.array([
    200, 205, 210, 215, 220, 225, 230, 235, 240, 245, 250,
    255, 260, 265, 270, 275, 280, 285, 290, 295, 300, 305,
    310, 315, 320, 325, 330, 335, 340, 345, 350, 355, 360,
    365, 370, 375, 380, 385, 390, 395, 400
])
fe2_eps_BF4 = np.array([
    246.128, 343.246, 372.218, 301.185, 210.445, 136.653, 101.986, 82.512,
    70.269, 59.841, 48.767, 38.59, 27.156, 18.693, 12.046, 7.056, 3.198,
    0.899, 0.592, 0.354, 0.268, 0.212, 0.199, 0.194, 0.190, 0.186, 0.180,
    0.178, 0.176, 0.174, 0.172, 0.172, 0.163, 0.154, 0.151, 0.152, 0.159,
    0.167, 0.166, 0.145, 0.133
])
alpha_Fe2 = np.interp(uv_wav, fe2_obs_wav, fe2_eps_BF4, left=0, right=0)

# NO3-: from Mack & Bolton 1999
no3_data      = np.genfromtxt('./mack_no3.dat', skip_header=2)
alpha_NO3     = np.interp(uv_wav, no3_data[:, 0], no3_data[:, 1], left=0, right=0)

# HCO3- and CO3(2-): from Birkmann+2018
birk          = pd.read_excel('./birkmann_2018_data.xlsx', sheet_name='SO4-HCO3-CO3')
birk_wav      = birk['Wavelength (nm)'].values
alpha_HCO3    = np.interp(uv_wav, birk_wav, birk['HCO3- (M**-1 cm**-1)'].values, left=0, right=0)
alpha_CO3     = np.interp(uv_wav, birk_wav, birk['CO3(2-) (M**-1 cm**-1)'].values, left=0, right=0)

# NaCl: from Lozano-Kufner lab data
lk            = pd.read_excel('./2020-08-23_Extinktion-coefficients-Sukrit-V7_mod.xlsx', sheet_name='Tabelle1')
lk_wav        = np.nan_to_num(lk['Wavelength'].values)
alpha_Cl      = np.interp(uv_wav, lk_wav, np.nan_to_num(lk['NaCl'].values), left=0, right=0)

# Pure water: from Quickenden 1980
h2o_data      = np.genfromtxt('./quickenden_with_uncerts.dat', skip_header=2)
alpha_H2O     = np.interp(uv_wav, h2o_data[:, 0], h2o_data[:, 1], left=0, right=0)

# =============================================================
# STEP 3: Load Early Earth surface UV (Rugheimer et al.)
# =============================================================
# Hardcoded from rugheimer_earth_epoch0.dat to avoid file path dependency
# Columns: bin center (nm), Total Surface Flux (erg/s/nm/cm2)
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

# =============================================================
# STEP 4: Define four lake scenarios (alpha_eff for each)
# =============================================================
cos_theta = 0.5  # 60 degree slant angle

scenarios = {
    # Fe2+-dominated lake (current main scenario)
    'Ferrous Lake': conc_Fe2_high  * alpha_Fe2,

    # Carbonate-dominated lake (HCO3 + CO3 as main absorbers)
    'Carbonate Lake': conc_HCO3_high * alpha_HCO3 + conc_CO3_high * alpha_CO3,

    # Nitrate-rich lake
    'Nitrate Lake': conc_NO3_high  * alpha_NO3,

    # Freshwater lake (all ions at low concentration + water)
    'Freshwater Lake': conc_Cl_high   * alpha_Cl + alpha_H2O,
}

colors = {
    'Ferrous Lake':    'red',
    'Carbonate Lake':  'blue',
    'Nitrate Lake':    'green',
    'Freshwater Lake': 'orange',
}

# =============================================================
# STEP 5: Plot — one subplot per scenario, showing 3 depths
# =============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes = axes.flatten()

for idx, (name, alpha_eff) in enumerate(scenarios.items()):
    ax = axes[idx]

    T_1   = uv_surface * 10.0**(-alpha_eff * 1.0   / cos_theta)
    T_10  = uv_surface * 10.0**(-alpha_eff * 10.0  / cos_theta)
    T_100 = uv_surface * 10.0**(-alpha_eff * 100.0 / cos_theta)

    ax.plot(uv_wav, uv_surface, color='purple', label='Surface')
    ax.plot(uv_wav, T_1,        color='blue',   label='1 cm')
    ax.plot(uv_wav, T_10,       color='cyan',   label='10 cm')
    ax.plot(uv_wav, T_100,      color='green',  label='100 cm')

    ax.set_yscale('log')
    ax.set_ylim(bottom=1e-12, top=1e2)
    ax.set_title(name)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Intensity (erg/s/nm/cm²)')
    ax.legend(fontsize=11)


fig.suptitle('Early Mars Lake UV Transmission — Four Scenarios', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()