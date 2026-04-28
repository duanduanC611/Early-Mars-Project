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



# STEP 1: Ion concentrations from literature (mol/kg)
# Low  = groundwater / dilute endmember
# High = 15–50% RW / evaporated endmember


# Fe2+
conc_Fe2_low   = 5.2e-8    # mol/kg  (5.2e-5 mmol/kg)
conc_Fe2_high  = 5.9e-2    # mol/kg  (5.9e-2 mmol/kg → already mol/kg)

# NO3-
conc_NO3_low   = 3e-10     # mol/kg
conc_NO3_high  = 1e-7      # mol/kg

# HCO3-
conc_HCO3_low  = 0.39e-3   # mol/kg  (0.39 mmol/kg)
conc_HCO3_high = 6.03e-3   # mol/kg  (6.03 mmol/kg)

# CO3(2-)
conc_CO3_low   = 3.6e-8    # mol/kg  (3.6e-5 mmol/kg)
conc_CO3_high  = 1.1e-5    # mol/kg  (1.1e-2 mmol/kg)

# Cl-
conc_Cl_low    = 0.12e-3   # mol/kg  (same low and high in your table)
conc_Cl_high   = 0.12e-3   # mol/kg


# STEP 2: Load real absorption data from literature

# Fe2+ species: from Fontana 2007
fe2_bf4  = np.genfromtxt('./fontana_fe2bf4.dat', skip_header=2)
fe2_feso4 = np.genfromtxt('./fontana_feso4.dat',  skip_header=2)
fe2_fecl2 = np.genfromtxt('./fontana_fecl2.dat',  skip_header=2)

alpha_Fe2      = np.interp(uv_wav, fe2_bf4[:,0],  fe2_bf4[:,1],  left=0, right=0)
alpha_Fe2_SO4  = np.interp(uv_wav, fe2_feso4[:,0], fe2_feso4[:,1], left=0, right=0)
alpha_Fe2_Cl2  = np.interp(uv_wav, fe2_fecl2[:,0], fe2_fecl2[:,1], left=0, right=0)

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


# STEP 3: Load Early Earth surface UV (Rugheimer et al.)
rug_data    = np.genfromtxt('./rugheimer_earth_epoch0.dat', skip_header=1)
rug_wav     = rug_data[:, 2]   # Bin Center (nm)
rug_surface = rug_data[:, 4]   # Total Surface Flux (erg/s/nm/cm2)
uv_surface  = np.interp(uv_wav, rug_wav, rug_surface, left=0, right=0)



# STEP 4: alpha_eff = Σ(cᵢ × εᵢ) for ALL ions in each scenario
# Each scenario uses low or high concentrations depending on lake chemistry

cos_theta = 0.5  # 60 degree slant angle

scenarios = {

    # Fe2+-rich: high Fe2+, other ions at low
    'Ferrous Lake': (
          conc_Fe2_high  * alpha_Fe2
        + conc_NO3_low   * alpha_NO3
        + conc_HCO3_low  * alpha_HCO3
        + conc_CO3_low   * alpha_CO3
        + conc_Cl_low    * alpha_Cl
        + 1.0            * alpha_H2O
    ),

    # Carbonate-rich: high HCO3+CO3, other ions at low
    'Carbonate Lake': (
          conc_Fe2_low   * alpha_Fe2
        + conc_NO3_low   * alpha_NO3
        + conc_HCO3_high * alpha_HCO3
        + conc_CO3_high  * alpha_CO3
        + conc_Cl_low    * alpha_Cl
        + 1.0            * alpha_H2O
    ),

    # Nitrate-rich: high NO3, other ions at low
    'Nitrate Lake': (
          conc_Fe2_low   * alpha_Fe2
        + conc_NO3_high  * alpha_NO3
        + conc_HCO3_low  * alpha_HCO3
        + conc_CO3_low   * alpha_CO3
        + conc_Cl_low    * alpha_Cl
        + 1.0            * alpha_H2O
    ),

    # Freshwater: everything at low, water dominates
    'Freshwater Lake': (
          conc_Fe2_low   * alpha_Fe2
        + conc_NO3_low   * alpha_NO3
        + conc_HCO3_low  * alpha_HCO3
        + conc_CO3_low   * alpha_CO3
        + conc_Cl_low    * alpha_Cl
        + 1.0            * alpha_H2O
    ),
}


# STEP 5: Plot — one subplot per scenario, showing 3 depths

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
    ax.set_ylim(bottom=1e-6, top=1e2)
    ax.set_title(name)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Intensity (erg/s/nm/cm²)')
    ax.legend(fontsize=11)


fig.suptitle('Early Mars Lake UV Transmission — Four Scenarios', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()