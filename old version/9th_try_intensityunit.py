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
# Step 1: ALL INPUT DATA — edit only this block
# ==========================================

ion_concentrations = {
    'Fe2+':    {'low': 5.2e-8,  'high': 5.9e-2},   # mol/kg
    'NO3-':    {'low': 3e-10,   'high': 1e-7},      # mol/kg
    'HCO3-':   {'low': 0.39e-3, 'high': 6.03e-3},   # mol/kg
    'CO3(2-)': {'low': 3.6e-8,  'high': 1.1e-5},    # mol/kg
    'Cl-':     {'low': 0.12e-3, 'high': 0.12e-3},   # mol/kg (low=high)
}
# Low = groundwater / most dilute / least evaporated endmember
# High = 15–50% RW (River Water mixed with Groundwater), more evaporated

absorption_files = {
    'Fe2+': {
        'path':        './fontana_fe2bf4.dat',
        'type':        'dat',
        'skip_header': 2,
    },
    'NO3-': {
        'path':        './mack_no3.dat',
        'type':        'dat',
        'skip_header': 2,
    },
    'HCO3-': {
        'path':        './birkmann_2018_data.xlsx',
        'type':        'xlsx',
        'sheet':       'SO4-HCO3-CO3',
        'wav_col':     'Wavelength (nm)',
        'val_col':     'HCO3- (M**-1 cm**-1)',
    },
    'CO3(2-)': {
        'path':        './birkmann_2018_data.xlsx',
        'type':        'xlsx',
        'sheet':       'SO4-HCO3-CO3',
        'wav_col':     'Wavelength (nm)',
        'val_col':     'CO3(2-) (M**-1 cm**-1)',
    },
    'Cl-': {
        'path':        './2020-08-23_Extinktion-coefficients-Sukrit-V7_mod.xlsx',
        'type':        'xlsx',
        'sheet':       'Tabelle1',
        'wav_col':     'Wavelength',
        'val_col':     'NaCl',
        'nan_to_num':  True,
    },
    'H2O': {
        'path':        './quickenden_with_uncerts.dat',
        'type':        'dat',
        'skip_header': 2,
    },
}

surface_flux_file = {
    'path':        './rugheimer_earth_epoch0.dat',
    'skip_header': 1,
    'wav_col':     2,   # column index: Bin Center (nm)
    'toa_col':     3,   # column index: Top of Atmosphere flux
    'surface_col': 4,   # column index: Total Surface Flux
}

# Scenario definitions: list which ion(s) use 'high', all others use 'low'

# Each scenario is an independent endmember analysis: we ask "if one ion
# dominates this lake's chemistry, how much does it shield UV?" This is not claiming these four conditions co-occur simultaneously on Mars.

# Low/high concentrations come from the same geochemical gradient:
#   Low  = groundwater / dilute endmember (least evaporated)
#   High = 15-50% River Water mixed with Groundwater (more evaporated/concentrated)

# Ferrous Lake:    Fe2+ at high (50% RW evaporation), all others at low.
#                  in reality, some carbonate elevation would also occur at this evaporation level, but here we isolate Fe2+ dominance.

# Carbonate Lake:  HCO3- and CO3(2-) at high, Fe2+ at low.
#                  Geochemically self-consistent: high carbonate tends to
#                  precipitate Fe2+ out of solution as FeCO3 (siderite), so low Fe2+ is physically expected here.

# Nitrate Lake:    NO3- at high (from Fifer & Wong 2024, personal communication), all others at low. 
#                  Represents nitrate-accumulating environment.

# Freshwater Lake: All ions at low. Baseline/control case — minimal dissolved
#                  ions, UV attenuation dominated by pure water absorption.

scenario_definitions = [
    {'name': 'Ferrous Lake',    'high_ions': ['Fe2+']},
    {'name': 'Carbonate Lake',  'high_ions': ['HCO3-', 'CO3(2-)']},
    {'name': 'Nitrate Lake',    'high_ions': ['NO3-']},
    {'name': 'Freshwater Lake', 'high_ions': []},        # all low
]

# Model parameters
wavelength_range = (200, 265)   # nm
wavelength_npts  = 100
cos_theta        = 0.5          # 60 degree solar slant angle
depths_cm        = [1, 10, 100] # water depths to compute transmission
depth_colors     = ['blue', 'cyan', 'green']

#creates an evenly spaced array of numbers. Using my input block values 200,265,100
uv_wav = np.linspace(wavelength_range[0], wavelength_range[1], wavelength_npts)
hc     = 1.98645e-9  # erg·nm, for converting erg/s/nm/cm2 -> photons/cm2/s/nm


# STEP 2: Load absorption coefficients for all ions

def load_alpha(info, uv_wav):
    """Load absorption coefficient data and interpolate onto uv_wav grid."""
    if info['type'] == 'dat':
        d = np.genfromtxt(info['path'], skip_header=info['skip_header'])
        wav = d[:, 0]
        val = d[:, 1]
    elif info['type'] == 'xlsx':
        df  = pd.read_excel(info['path'], sheet_name=info['sheet'])
        wav = df[info['wav_col']].values
        val = df[info['val_col']].values
        if info.get('nan_to_num', False):
            wav = np.nan_to_num(wav)
            val = np.nan_to_num(val)
    return np.interp(uv_wav, wav, val, left=0, right=0)

alpha = {}  # will hold interpolated absorption coefficients for each ion
for ion, info in absorption_files.items():
    alpha[ion] = load_alpha(info, uv_wav)

# STEP 3: Load surface UV flux (Rugheimer et al.)

rug_data    = np.genfromtxt(surface_flux_file['path'], skip_header=surface_flux_file['skip_header'])
rug_wav     = rug_data[:, surface_flux_file['wav_col']]
rug_toa     = rug_data[:, surface_flux_file['toa_col']]
rug_surface = rug_data[:, surface_flux_file['surface_col']]

uv_toa     = np.interp(uv_wav, rug_wav, rug_toa,     left=0, right=0) * (uv_wav / hc)
uv_surface = np.interp(uv_wav, rug_wav, rug_surface, left=0, right=0) * (uv_wav / hc)


# STEP 4: Compute alpha_eff for each scenario
scenarios = {}
for sc in scenario_definitions:
    alpha_eff = np.zeros(len(uv_wav))
    for ion in ion_concentrations:
        conc_key  = 'high' if ion in sc['high_ions'] else 'low'
        #is this ion in the high_ions list for this scenario?" 
        #If yes → conc_key = 'high', if no → conc_key = 'low'.
        conc      = ion_concentrations[ion][conc_key]
        alpha_eff = alpha_eff + conc * alpha[ion]
    alpha_eff = alpha_eff + 1.0 * alpha['H2O']   # pure water always included
    scenarios[sc['name']] = alpha_eff


# STEP 5: Plot — one subplot per scenario

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes = axes.flatten()

for idx, (name, alpha_eff) in enumerate(scenarios.items()):
    ax = axes[idx]

    ax.plot(uv_wav, uv_toa,     color='black',  label='Stellar Irradiation')
    ax.plot(uv_wav, uv_surface, color='purple', label='Surface')

    for depth, color in zip(depths_cm, depth_colors):
        #zip can pair two lists together element by element.
        T = uv_surface * 10.0**(-alpha_eff * depth / cos_theta) #10 to the power of
        ax.plot(uv_wav, T, color=color, label=f'{depth} cm')

    ax.set_yscale('log')
    ax.set_ylim(bottom=1e8, top=1e14)
    ax.set_title(name)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Intensity (photons cm$^{-2}$ s$^{-1}$ nm$^{-1}$)')
    ax.legend(fontsize=11)

fig.suptitle('Early Mars Lake UV Transmission — Four Scenarios', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()