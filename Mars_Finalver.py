import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({
    'font.size': 8,
    'axes.titlesize': 11,
    'axes.titleweight': 'normal',
    'axes.labelsize': 10,
    'axes.labelweight': 'normal',
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'lines.linewidth': 2,
    'legend.fontsize': 7,
})


# STEP 1: DATA INPUT
#
# Changes:
#   Ranjan 2022's "low" endmember is the less-absorptive end of what's realistic FOR THAT
#   LAKE TYPE — not absolute groundwater. A carbonate lake is still carbonate-rich in its
#   low endmember. Applied to each defining ion so the four low panels differ meaningfully:
#     1. Ferrous Lake    / Fe2+   / low:  5.2e-8  -> 1e-6   mol/kg  (~2 orders below high)
#     2. Carbonate Lake  / HCO3-  / low:  3.9e-4  -> 1.0e-3 mol/kg  (~0.8 orders below high)
#     3. Carbonate Lake  / CO3(2-)/ low:  3.6e-8  -> 1e-6   mol/kg  (~1 order below high)
#     4. Nitrate Lake    / NO3-   / low:  3e-10   -> 1e-9   mol/kg  (~2 orders below high)
#   These four new values are interpolations — not from a specific paper.
#   They bracket the existing high values, following the style of Ranjan 2022 Table 2.

# Sources:
#   - Mars groundwater/15%RW/50%RW: High Carbonate Alkalinity Lakes on Mars paper
#   - NO3-: Fifer & Wong 2024, personal communication with Dr. Lucas Fifer
#   - Structure template: Ranjan et al. 2022 Table 2

scenario_concentrations = {
    'Ferrous Lake': {
        # Fe2+ is the defining ion — wide bracketing range
        # Fe2+ low raised from 5.2e-8 to 1e-6 mol/kg (= 1e-3 mmol/kg).
        # Rationale: in Ranjan 2022-style bracketing, the defining ion of a lake stays
        # elevated even in the low endmember. Old value was absolute groundwater, which
        # collapsed the Ferrous low panel into the Freshwater low panel. New value is
        # ~2 orders below the high, still characteristic of a Fe2+-rich lake. PROPOSED.
        'Fe2+':    {'low': 1e-6,    'high': 5.9e-5},   # mol/kg (= 1e-3 and 5.9e-2 mmol/kg)
        # HCO3- and CO3(2-) held LOW — high carbonate would precipitate Fe2+ as siderite
        'HCO3-':   {'low': 3.9e-4,  'high': 3.9e-4},   # mol/kg
        'CO3(2-)': {'low': 3.6e-8,  'high': 3.6e-8},   # mol/kg
        'NO3-':    {'low': 3e-10,   'high': 3e-10},    # mol/kg
        'Cl-':     {'low': 1.2e-4,  'high': 1.2e-4},   # mol/kg (conservative)
    },
    'Carbonate Lake': {
        # HCO3- and CO3(2-) are the defining ions — wide bracketing range
        #  HCO3- low raised from 3.9e-4 to 1.0e-3 mol/kg (= 1.0 mmol/kg).
        # Still carbonate-rich but at the lower end of the range; brackets high ~0.8 orders.
        'HCO3-':   {'low': 1.0e-3,  'high': 6.03e-3},  # mol/kg (= 1.0 and 6.03 mmol/kg)
        #  CO3(2-) low raised from 3.6e-8 to 1e-6 mol/kg (= 1e-3 mmol/kg).
        # Still elevated carbonate; brackets high ~1 order.
        'CO3(2-)': {'low': 1e-6,    'high': 1.1e-5},   # mol/kg (= 1e-3 and 1.1e-2 mmol/kg)
        # Fe2+ suppressed to 0 — siderite precipitation (following Ranjan 2022 convention)
        'Fe2+':    {'low': 0.0,     'high': 0.0},
        'NO3-':    {'low': 3e-10,   'high': 3e-10},
        'Cl-':     {'low': 1.2e-4,  'high': 1.2e-4},
    },
    'Nitrate Lake': {
        # NO3- is the defining ion — wide bracketing range from Fifer personal comm.
        #  NO3- low raised from 3e-10 to 1e-9 mol/kg (= 1e-6 mmol/kg).
        # Still elevated NO3- (characteristic of a nitrate-accumulating lake) but at lower end;
        # brackets Fifer's high ~2 orders. PROPOSED — check with Fifer.
        'NO3-':    {'low': 1e-9,    'high': 1e-7},     # mol/kg (= 1e-6 and 1e-4 mmol/kg)
        'Fe2+':    {'low': 5.2e-8,  'high': 5.2e-8},   # baseline (not specifically suppressed)
        'HCO3-':   {'low': 3.9e-4,  'high': 3.9e-4},
        'CO3(2-)': {'low': 3.6e-8,  'high': 3.6e-8},
        'Cl-':     {'low': 1.2e-4,  'high': 1.2e-4},
    },
    'Freshwater Lake': {
        # All ions at their most dilute endmember (Mars groundwater)
        'Fe2+':    {'low': 5.2e-8,  'high': 5.2e-8},
        'NO3-':    {'low': 3e-10,   'high': 3e-10},
        'HCO3-':   {'low': 3.9e-4,  'high': 3.9e-4},
        'CO3(2-)': {'low': 3.6e-8,  'high': 3.6e-8},
        'Cl-':     {'low': 1.2e-4,  'high': 1.2e-4},
    },
}

# Order in which to plot scenarios (rows of the 4x2 grid)
scenario_order = ['Ferrous Lake', 'Carbonate Lake', 'Nitrate Lake', 'Freshwater Lake']


# Absorption data file locations — unchanged from 10th_try

absorption_files = {
    'Fe2+': {
        'path': './fontana_fe2bf4.dat',
        'type': 'dat',
        'skip_header': 2,
    },
    'NO3-': {
        'path': './mack_no3.dat',
        'type': 'dat',
        'skip_header': 2,
    },
    'HCO3-': {
        'path': './birkmann_2018_data.xlsx',
        'type': 'xlsx',
        'sheet':  'SO4-HCO3-CO3',
        'wav_col': 'Wavelength (nm)',
        'val_col': 'HCO3- (M**-1 cm**-1)',
    },
    'CO3(2-)': {
        'path': './birkmann_2018_data.xlsx',
        'type': 'xlsx',
        'sheet': 'SO4-HCO3-CO3',
        'wav_col': 'Wavelength (nm)',
        'val_col': 'CO3(2-) (M**-1 cm**-1)',
    },
    'Cl-': {
        'path': './2020-08-23_Extinktion-coefficients-Sukrit-V7_mod.xlsx',
        'type': 'xlsx',
        'sheet': 'Tabelle1',
        'wav_col': 'Wavelength',
        'val_col': 'NaCl',
        'nan_to_num': True,
    },
    'H2O': {
        'path': './quickenden_with_uncerts.dat',
        'type': 'dat',
        'skip_header': 2,
    },
}

surface_flux_file = {
    'path':        './rugheimer_earth_epoch0.dat',
    'skip_header': 1,
    'wav_col':     2,
    'toa_col':     3,
    'surface_col': 4,
}


# Model parameters
wavelength_range = (200, 265)     # nm
wavelength_npts  = 100
cos_theta        = 0.5            # 60 degree solar slant angle
depths_cm        = [1, 10, 100]   # water depths to compute transmission
depth_colors     = ['blue', 'cyan', 'green']

uv_wav = np.linspace(wavelength_range[0], wavelength_range[1], wavelength_npts)
hc     = 1.98645e-9   # erg·nm, for unit conversion


# STEP 2: Load absorption coefficients for all ions
def load_alpha(info, uv_wav):
    """Load absorption coefficient data and interpolate onto uv_wav grid."""
    if info['type'] == 'dat':
        d   = np.genfromtxt(info['path'], skip_header=info['skip_header'])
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

alpha = {}
for ion, info in absorption_files.items():
    alpha[ion] = load_alpha(info, uv_wav)


# STEP 3: Load surface UV flux (Rugheimer et al., Early Earth epoch 0)
rug_data    = np.genfromtxt(surface_flux_file['path'],
                            skip_header=surface_flux_file['skip_header'])
rug_wav     = rug_data[:, surface_flux_file['wav_col']]
rug_toa     = rug_data[:, surface_flux_file['toa_col']]
rug_surface = rug_data[:, surface_flux_file['surface_col']]

# Convert from erg/s/cm2/nm to photons/cm2/s/nm (photon energy = hc/lambda)
uv_toa     = np.interp(uv_wav, rug_wav, rug_toa,     left=0, right=0) * (uv_wav / hc)
uv_surface = np.interp(uv_wav, rug_wav, rug_surface, left=0, right=0) * (uv_wav / hc)


# STEP 4: Compute alpha_eff for each (scenario, endmember)
# alpha_eff(lambda) = sum_i [c_i * eps_i(lambda)]   (Beer-Lambert, decadic)
# We compute 8 alpha_eff spectra total: 4 scenarios * 2 endmembers (low, high)

alpha_eff_all = {}   # keyed by (scenario_name, endmember) -> alpha_eff array

for sc_name, ion_dict in scenario_concentrations.items():
    for endmember in ['low', 'high']:
        alpha_eff = np.zeros(len(uv_wav))
        for ion, conc_pair in ion_dict.items():
            conc = conc_pair[endmember]
            alpha_eff = alpha_eff + conc * alpha[ion]
        # pure water absorption always added (coefficient = 1 because alpha['H2O']
        # is already the bulk linear decadic absorption of water)
        alpha_eff = alpha_eff + 1.0 * alpha['H2O']
        alpha_eff_all[(sc_name, endmember)] = alpha_eff


# STEP 5: Plot — 4x2 grid (rows = lakes, columns = low | high)
# Layout tricks to avoid a cramped figure:
#   - No per-panel titles (redundant with row labels + column headers)
#   - Row labels on the left (one per lake)
#   - Column headers on top ("Low-Absorption Endmember" / "High-Absorption Endmember")
#   - One shared y-label on the figure (not per-row)
#   - Legend placed OUTSIDE the grid (to the right) so it never covers data
#   - Portrait aspect ratio (taller than wide) to give each row enough vertical room
#   - tight_layout with rect= leaves space for suptitle + legend

fig, axes = plt.subplots(4, 2, figsize=(10, 13), sharex=True, sharey=True)

for row_idx, sc_name in enumerate(scenario_order):
    for col_idx, endmember in enumerate(['low', 'high']):
        ax = axes[row_idx, col_idx]
        alpha_eff = alpha_eff_all[(sc_name, endmember)]

        # Surface and TOA reference curves
        ax.plot(uv_wav, uv_toa,     color='black',  label='Stellar Irradiation')
        ax.plot(uv_wav, uv_surface, color='purple', label='Surface')

        # Transmission at each depth
        for depth, color in zip(depths_cm, depth_colors):
            T = uv_surface * 10.0**(-alpha_eff * depth / cos_theta)
            ax.plot(uv_wav, T, color=color, label=f'{depth} cm')

        ax.set_yscale('log')
        ax.set_ylim(bottom=1e8, top=1e14)
        ax.grid(True, which='major', alpha=0.3)

        # x-axis label only on the bottom row
        if row_idx == len(scenario_order) - 1:
            ax.set_xlabel('Wavelength (nm)')

# Column headers (on top of each column, not per-panel titles)
axes[0, 0].set_title('Low-Absorption Endmember',  fontsize=11, fontweight='bold', pad=10)
axes[0, 1].set_title('High-Absorption Endmember', fontsize=11, fontweight='bold', pad=10)

# Row labels on the left (one per lake) using annotate so they don't collide with tick labels
for row_idx, sc_name in enumerate(scenario_order):
    axes[row_idx, 0].annotate(
        sc_name,
        xy=(-0.28, 0.5), xycoords='axes fraction',
        ha='center', va='center', rotation=90,
        fontsize=11, fontweight='bold',
    )

# One shared y-label for the whole figure (not per-row)
fig.supylabel('Intensity (photons cm$^{-2}$ s$^{-1}$ nm$^{-1}$)', fontsize=11)

# Legend OUTSIDE the plotting grid, to the right — grab handles from the first panel
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels,
           loc='center right',
           bbox_to_anchor=(1.0, 0.5),
           fontsize=9,
           frameon=True)

fig.suptitle('Early Mars Lake UV Transmission — Four Scenarios × Two Endmembers',
             fontsize=13, fontweight='bold', y=0.995)

# Leave room on the right for the legend, on the top for the suptitle, and on the left for the row labels.
plt.tight_layout(rect=(0.04, 0, 0.88, 0.98))
plt.show()