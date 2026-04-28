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


# ============================================================================
# Ions: Fe2+, Cl-, Br-, I-, NO3-, HCO3-, CO3(2-),
#       Fe(CN)6(4-), HS-, HSO3-, SO3(2-)   (+ pure H2O)
#
# Data sources (file → ion):
#   Tabelle1 sheet of 2020-08-23_Extinktion-coefficients-Sukrit-V7_mod.xlsx
#       → NaCl (Cl-), NaBr (Br-), NaI/KI (I-, spliced at 260 nm),
#         K4[Fe(CN)6] (Fe(CN)6 4-), Fe(BF4)2 (Fe2+ — already loaded),
#         NaNO3 (NO3- — though we use mack_no3.dat for consistency with prior runs)
#   guenther_2001_HSm.csv  → HS- (absorbance, needs ÷ (50e-6 × 1.0) to get ε)
#   fischer_1996_siv_data.csv  → short-wavelength HSO3- and SO3(2-)
#   beyad_conc_spectra_sulfurIV.xlsx (sheet 'Spectra')  → long-wavelength HSO3- and SO3(2-)
#   For HSO3- and SO3(2-): a composite spectrum is built by splicing Fischer
#       (short λ) with Beyad (long λ), with log-linear interpolation across the
#       gap for HSO3-. Following Ranjan's plot_selected_molecules_forpaper_v4.py
#       lines 488–502.
# ============================================================================


# STEP 1: DATA INPUT — Ranjan 2022 Table 2 verbatim, all 11 species

scenario_concentrations = {
    'Ocean': {
        'Fe2+':         {'low': 1e-9,     'high': 0.1e-3},
        'Cl-':          {'low': 0.3,      'high': 1.2},
        'Br-':          {'low': 0.45e-3,  'high': 1.8e-3},
        'I-':           {'low': 0.25e-6,  'high': 1e-6},
        'NO3-':         {'low': 2e-15,    'high': 0.5e-6},
        'HCO3-':        {'low': 2e-3,     'high': 0.2},
        'CO3(2-)':      {'low': 0.2e-6,   'high': 1e-3},
        'Fe(CN)6(4-)':  {'low': 0.0,      'high': 0.0},
        'HS-':          {'low': 0.0,      'high': 0.0},
        'HSO3-':        {'low': 0.0,      'high': 0.0},
        'SO3(2-)':      {'low': 0.0,      'high': 0.0},
    },
    'Freshwater pond': {
        'Fe2+':         {'low': 0.1e-6,   'high': 0.1e-3},
        'Cl-':          {'low': 0.2e-3,   'high': 0.2e-3},
        'Br-':          {'low': 0.15e-6,  'high': 0.15e-6},
        'I-':           {'low': 40e-9,    'high': 600e-9},
        'NO3-':         {'low': 0.05e-9,  'high': 10e-6},
        'HCO3-':        {'low': 1e-3,     'high': 1e-3},
        'CO3(2-)':      {'low': 100e-9,   'high': 100e-9},
        'Fe(CN)6(4-)':  {'low': 0.0,      'high': 0.0},
        'HS-':          {'low': 0.0,      'high': 8e-11},
        'HSO3-':        {'low': 0.0,      'high': 200e-6},
        'SO3(2-)':      {'low': 0.0,      'high': 100e-6},
    },
    'Carbonate lake': {
        'Fe2+':         {'low': 0.0,      'high': 0.0},
        'Cl-':          {'low': 0.1,      'high': 6.0},
        'Br-':          {'low': 1e-3,     'high': 10e-3},
        'I-':           {'low': 40e-9,    'high': 600e-9},
        'NO3-':         {'low': 5e-9,     'high': 1e-3},
        'HCO3-':        {'low': 50e-3,    'high': 0.1},
        'CO3(2-)':      {'low': 7e-6,     'high': 7e-3},
        'Fe(CN)6(4-)':  {'low': 0.0,      'high': 0.0},
        'HS-':          {'low': 0.0,      'high': 8e-9},
        'HSO3-':        {'low': 0.0,      'high': 200e-6},
        'SO3(2-)':      {'low': 0.0,      'high': 400e-6},
    },
    'Ferrous lake': {
        'Fe2+':         {'low': 0.0,      'high': 0.0},      # 0 per Table 2
        'Cl-':          {'low': 0.2e-3,   'high': 0.2e-3},
        'Br-':          {'low': 0.15e-6,  'high': 0.15e-6},
        'I-':           {'low': 40e-9,    'high': 600e-9},
        'NO3-':         {'low': 0.05e-9,  'high': 10e-6},
        'HCO3-':        {'low': 1e-3,     'high': 1e-3},
        'CO3(2-)':      {'low': 100e-9,   'high': 100e-9},
        'Fe(CN)6(4-)':  {'low': 0.1e-6,   'high': 0.1e-3},  # KEY absorber
        'HS-':          {'low': 0.0,      'high': 8e-11},
        'HSO3-':        {'low': 0.0,      'high': 200e-6},
        'SO3(2-)':      {'low': 0.0,      'high': 100e-6},
    },
}

scenario_order = ['Ocean', 'Freshwater pond', 'Carbonate lake', 'Ferrous lake']


# Absorption data file locations.
# Cl-, Br-, I-, Fe(CN)6(4-) all live in Tabelle1; HS-, HSO3-, SO3(2-)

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
    'Br-': {
        'path': './2020-08-23_Extinktion-coefficients-Sukrit-V7_mod.xlsx',
        'type': 'xlsx',
        'sheet': 'Tabelle1',
        'wav_col': 'Wavelength',
        'val_col': 'NaBr',
        'nan_to_num': True,
    },
    'Fe(CN)6(4-)': {
        'path': './2020-08-23_Extinktion-coefficients-Sukrit-V7_mod.xlsx',
        'type': 'xlsx',
        'sheet': 'Tabelle1',
        'wav_col': 'Wavelength',
        'val_col': 'K4[Fe(CN)6]',
        'nan_to_num': True,
    },
    'I-': {
        # NaI for wavelength <=260 nm, KI for wavelength >260 nm
        # See Ranjan plot_selected_molecules_forpaper_v4.py lines 481-482
        'path': './2020-08-23_Extinktion-coefficients-Sukrit-V7_mod.xlsx',
        'type': 'xlsx_iodide_splice',
        'sheet': 'Tabelle1',
        'wav_col': 'Wavelength',
    },
    'HS-': {
        # Guenther 2001. CSV file stores absorbance (not ε); convert by
        # dividing by (concentration × pathlength) = 50e-6 M × 1.0 cm.
        # See Ranjan plot_selected_molecules_forpaper_v4.py lines 325-326
        'path': './guenther_2001_HSm.csv',
        'type': 'guenther_hsm',
        'concentration_M': 50e-6,
        'pathlength_cm': 1.0,
    },
    'HSO3-': {
        # Composite: Fischer 1996 (short λ) + Beyad (long λ) with log-linear
        # interpolation across the gap.
        # See Ranjan plot_selected_molecules_forpaper_v4.py lines 496-502
        'type': 'hso3_composite',
        'fischer_path': './fischer_1996_siv_data.csv',
        'beyad_path':   './beyad_conc_spectra_sulfurIV.xlsx',
    },
    'SO3(2-)': {
        # Composite: Fischer 1996 (short λ) + Beyad (long λ), no interpolation
        # gap (Beyad data overlaps Fischer endpoint).
        # See Ranjan plot_selected_molecules_forpaper_v4.py lines 488-493
        'type': 'so3_composite',
        'fischer_path': './fischer_1996_siv_data.csv',
        'beyad_path':   './beyad_conc_spectra_sulfurIV.xlsx',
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
wavelength_range = (200, 300)
wavelength_npts  = 200
cos_theta        = 0.5
depths_cm        = [1, 10, 100]
depth_colors     = ['blue', 'cyan', 'green']

uv_wav = np.linspace(wavelength_range[0], wavelength_range[1], wavelength_npts)
hc     = 1.98645e-9


# ----------------------------------------------------------------------------
# Helper: build Fischer 1996 sulfite/bisulfite spectrum.
# Fischer's CSV has 4 paired (wav, abs) columns per ion, in m^2/mol units.
# Need to splice short+long arms, drop NaNs, sort, and convert to M^-1 cm^-1
# (×10). Following Ranjan plot_selected_molecules_forpaper_v4.py lines 406-437.
# ----------------------------------------------------------------------------
def load_fischer_siv(path):
    """Returns (so3_wav, so3_abs, hso3_wav, hso3_abs) in nm and M^-1 cm^-1."""
    cols = np.genfromtxt(path, skip_header=1, unpack=True, delimiter=',')
    (so3_short_w, so3_short_a,
     so3_long_w,  so3_long_a,
     hso3_short_w, hso3_short_a,
     hso3_long_w,  hso3_long_a) = cols

    # Drop NaNs (ragged columns)
    def clean(w, a):
        m = np.logical_not(np.isnan(w))
        return w[m], a[m]

    so3_short_w,  so3_short_a  = clean(so3_short_w,  so3_short_a)
    so3_long_w,   so3_long_a   = clean(so3_long_w,   so3_long_a)
    hso3_short_w, hso3_short_a = clean(hso3_short_w, hso3_short_a)
    hso3_long_w,  hso3_long_a  = clean(hso3_long_w,  hso3_long_a)

    # Concatenate long+short, then flip to ascending wavelength
    so3_wav  = np.flip(np.concatenate((so3_long_w,  so3_short_w)))
    so3_abs  = np.flip(np.concatenate((so3_long_a,  so3_short_a)))
    hso3_wav = np.flip(np.concatenate((hso3_long_w, hso3_short_w)))
    hso3_abs = np.flip(np.concatenate((hso3_long_a, hso3_short_a)))

    # Convert m^2/mol → M^-1 cm^-1 (factor of 10)
    return so3_wav, so3_abs * 10.0, hso3_wav, hso3_abs * 10.0


def load_beyad(path):
    """Returns (wav, hso3_abs, so3_abs) in nm and M^-1 cm^-1 (already)."""
    df = pd.read_excel(path, sheet_name='Spectra', skiprows=0)
    wav      = np.flip(np.nan_to_num(df['Wavelength'].values))
    hso3_abs = np.flip(np.nan_to_num(df['HSO3'].values))
    so3_abs  = np.flip(np.nan_to_num(df['SO3'].values))
    return wav, hso3_abs, so3_abs


# STEP 2: Load absorption coefficients for all ions
def load_alpha(info, uv_wav):
    """Load ε(λ) data and interpolate onto uv_wav grid."""

    #  standard tabular files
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

    # I-: NaI ≤260 nm spliced with KI >260 nm 
    elif info['type'] == 'xlsx_iodide_splice':
        df = pd.read_excel(info['path'], sheet_name=info['sheet'])
        wav = np.nan_to_num(df[info['wav_col']].values)
        nai = np.nan_to_num(df['NaI'].values)
        ki  = np.nan_to_num(df['KI'].values)
        val = np.copy(nai)
        val[wav > 260.0] = ki[wav > 260.0]

    # HS-: Guenther 2001 absorbance → ε via Beer-Lambert
    elif info['type'] == 'guenther_hsm':
        d = np.genfromtxt(info['path'], skip_header=1, delimiter=',',
                          usecols=(0, 1))
        wav        = d[:, 0]
        absorbance = d[:, 1]
        # ε = A / (c × L)  with c in M, L in cm  → ε in M^-1 cm^-1
        val = absorbance / (info['concentration_M'] * info['pathlength_cm'])

    # HSO3-: Fischer (short λ) + log-linear gap interp + Beyad (long λ)
    elif info['type'] == 'hso3_composite':
        _, _, fischer_wav, fischer_abs = load_fischer_siv(info['fischer_path'])
        beyad_wav, beyad_hso3, _       = load_beyad(info['beyad_path'])
        # Log-linear interp across the gap between Fischer's last point and
        # Beyad's first point (10 points, drop endpoints to avoid duplication)
        interp_wav = np.linspace(fischer_wav[-1], beyad_wav[0],
                                 num=10, endpoint=True)[1:-1]
        interp_abs = 10.0**(np.interp(
            interp_wav,
            np.array([fischer_wav[-1], beyad_wav[0]]),
            np.log10(np.array([fischer_abs[-1], beyad_hso3[0]]))
        ))
        wav = np.concatenate((fischer_wav, interp_wav, beyad_wav))
        val = np.concatenate((fischer_abs, interp_abs, beyad_hso3))

    # SO3(2-): Fischer (short λ) + Beyad (long λ), no gap 
    elif info['type'] == 'so3_composite':
        fischer_wav, fischer_abs, _, _ = load_fischer_siv(info['fischer_path'])
        beyad_wav, _, beyad_so3        = load_beyad(info['beyad_path'])
        # Use Fischer only for wavelengths < min(beyad wavelengths)
        min_beyad = np.min(beyad_wav)
        mask = fischer_wav < min_beyad
        wav = np.concatenate((fischer_wav[mask], beyad_wav))
        val = np.concatenate((fischer_abs[mask], beyad_so3))

    return np.interp(uv_wav, wav, val, left=0, right=0)

alpha = {}
for ion, info in absorption_files.items():
    alpha[ion] = load_alpha(info, uv_wav)


# STEP 3: Load surface UV flux
rug_data    = np.genfromtxt(surface_flux_file['path'],
                            skip_header=surface_flux_file['skip_header'])
rug_wav     = rug_data[:, surface_flux_file['wav_col']]
rug_toa     = rug_data[:, surface_flux_file['toa_col']]
rug_surface = rug_data[:, surface_flux_file['surface_col']]

uv_toa     = np.interp(uv_wav, rug_wav, rug_toa,     left=0, right=0) * (uv_wav / hc)
uv_surface = np.interp(uv_wav, rug_wav, rug_surface, left=0, right=0) * (uv_wav / hc)


# STEP 4: Compute alpha_eff for each (scenario, endmember)
alpha_eff_all = {}

for sc_name, ion_dict in scenario_concentrations.items():
    for endmember in ['low', 'high']:
        alpha_eff = np.zeros(len(uv_wav))
        for ion, conc_pair in ion_dict.items():
            conc = conc_pair[endmember]
            if conc == 0.0:
                continue
            alpha_eff = alpha_eff + conc * alpha[ion]
        alpha_eff = alpha_eff + alpha['H2O']
        alpha_eff_all[(sc_name, endmember)] = alpha_eff


# STEP 5: Plot — 4×2 grid (rows = scenarios, columns = low | high)
fig, axes = plt.subplots(4, 2, figsize=(10, 13), sharex=True, sharey=True)

for row_idx, sc_name in enumerate(scenario_order):
    for col_idx, endmember in enumerate(['low', 'high']):
        ax = axes[row_idx, col_idx]
        alpha_eff = alpha_eff_all[(sc_name, endmember)]

        ax.plot(uv_wav, uv_toa,     color='black',  label='Stellar Irradiation')
        ax.plot(uv_wav, uv_surface, color='purple', label='Surface')

        for depth, color in zip(depths_cm, depth_colors):
            T = uv_surface * 10.0**(-alpha_eff * depth / cos_theta)
            ax.plot(uv_wav, T, color=color, label=f'{depth} cm')

        ax.set_yscale('log')
        ax.set_ylim(bottom=1e8, top=1e14)
        ax.grid(True, which='major', alpha=0.3)

        if row_idx == len(scenario_order) - 1:
            ax.set_xlabel('Wavelength (nm)')

axes[0, 0].set_title('Low-Absorption Endmember',  fontsize=11, fontweight='bold', pad=10)
axes[0, 1].set_title('High-Absorption Endmember', fontsize=11, fontweight='bold', pad=10)

for row_idx, sc_name in enumerate(scenario_order):
    axes[row_idx, 0].annotate(
        sc_name,
        xy=(-0.28, 0.5), xycoords='axes fraction',
        ha='center', va='center', rotation=90,
        fontsize=11, fontweight='bold',
    )

fig.supylabel('Intensity (photons cm$^{-2}$ s$^{-1}$ nm$^{-1}$)', fontsize=11)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels,
           loc='center right',
           bbox_to_anchor=(1.0, 0.5),
           fontsize=9,
           frameon=True)

fig.suptitle('Table 2 - full 11-ion coverage',
             fontsize=13, fontweight='bold', y=0.995)

plt.tight_layout(rect=(0.04, 0, 0.88, 0.98))
plt.show()