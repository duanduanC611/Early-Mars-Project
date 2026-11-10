import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Run from anywhere: data files are read from this script's folder
os.chdir(os.path.dirname(os.path.abspath(__file__)))

plt.rcParams.update({
    'font.size': 8,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'lines.linewidth': 2,
    'legend.fontsize': 7,
})

# OCEAN RESULTS
#   Figure 1: UV transmission, early Mars ocean vs early Earth ocean (2x2)

# 1. CONCENTRATIONS (mol/kg)

mars_ocean = {
    # Fe2+: Fairen 2004 range (Holland 1973 lower, Catling 1999 upper)
    'Fe2+':    {'low': 5.0e-5,   'high': 8.0e-4},
    # Catling 1999 single values
    'HCO3-':   {'low': 4.49e-3,  'high': 4.49e-3},
    'Cl-':     {'low': 6.5e-4,   'high': 6.5e-4},
    'SO4(2-)': {'low': 1.8e-4,   'high': 1.8e-4},
    # CO3(2-) from HCO3- at pH 5.3 (low) and 6.2 (high), pKa2 = 10.63
    'CO3(2-)': {'low': 2.1e-8,   'high': 1.7e-7},
    # Br-, I- scaled from Cl- with modern seawater ratios (Br/Cl = 1.5e-3, I/Cl = 8.3e-7)
    'Br-':     {'low': 9.75e-7,  'high': 9.75e-7},
    'I-':      {'low': 5.42e-10, 'high': 5.42e-10},
}

# Early Earth ocean, Ranjan et al. 2022 Table 2 (Earth-scaled halides)
earth_ocean = {
    'Br-':     {'low': 4.5e-4,  'high': 1.8e-3},
    'Cl-':     {'low': 0.3,     'high': 1.2},
    'I-':      {'low': 2.5e-7,  'high': 1e-6},
    'Fe2+':    {'low': 1e-9,    'high': 1e-4},
    'NO3-':    {'low': 2e-15,   'high': 5e-7},
    'HCO3-':   {'low': 2e-3,    'high': 0.2},
    'CO3(2-)': {'low': 2e-7,    'high': 1e-3},
}


# 2. INPUT FILES AND MODEL PARAMETERS

lab_file = './2020-08-23_Extinktion-coefficients-Sukrit-V7_mod.xlsx'
birkmann_file = './birkmann_2018_data.xlsx'

# Fe2+ absorption data: 'fontana' (fontana_fe2bf4.dat, used in all your scripts so far)
# or 'lab' (Fe(BF4)2 column in the lab Excel = what Ranjan et al. 2022 used, with uncertainties)
fe2_source = 'fontana'

mars_flux_path  = './colddrymars_0.02bar_250K_z=0_A=desert_noTD_noDS_noparticles.dat'
earth_flux_path = './rugheimer_earth_epoch0.dat'
flux_wav_col     = 2   # Bin Center (nm)
flux_toa_col     = 3   # Top of Atm Intensity
flux_surface_col = 6   # Total Surface Intensity

wav = np.arange(200.0, 265.5, 0.5)   # nm
cos_theta = 0.5                      # 60 degree slant angle
depths_cm = [1, 10, 100]
depth_colors = ['blue', 'cyan', 'green']
hc = 1.98645e-9                      # erg nm


# 3. LOAD ABSORPTION DATA

def interp_clean(w, v):
    good = np.isfinite(w) & np.isfinite(v) & (w > 0)
    w, v = w[good], v[good]
    order = np.argsort(w)
    return np.interp(wav, w[order], v[order], left=0, right=0)

def load_dat(path):
    d = np.genfromtxt(path, skip_header=2)
    return interp_clean(d[:, 0], d[:, 1])

lab = pd.read_excel(lab_file, sheet_name='Tabelle1')
birk = pd.read_excel(birkmann_file, sheet_name='SO4-HCO3-CO3')
lab_wav = lab['Wavelength'].values.astype(float)
birk_wav = birk['Wavelength (nm)'].values.astype(float)
iodide_spliced = np.where(lab_wav < 260, lab['NaI'].values, lab['KI'].values).astype(float)

eps = {   # molar decadic absorption coefficient, M^-1 cm^-1
    'Fe2+':    load_dat('./fontana_fe2bf4.dat') if fe2_source == 'fontana'
               else interp_clean(lab_wav, lab['Fe(BF4)2'].values.astype(float)),
    'NO3-':    load_dat('./mack_no3.dat'),
    'HCO3-':   interp_clean(birk_wav, birk['HCO3- (M**-1 cm**-1)'].values.astype(float)),
    'CO3(2-)': interp_clean(birk_wav, birk['CO3(2-) (M**-1 cm**-1)'].values.astype(float)),
    'SO4(2-)': interp_clean(birk_wav, birk['SO4(2-) (M**-1 cm**-1)'].values.astype(float)),
    'Cl-':     interp_clean(lab_wav, lab['NaCl'].values.astype(float)),
    'Br-':     interp_clean(lab_wav, lab['NaBr'].values.astype(float)),
    'I-':      interp_clean(lab_wav, iodide_spliced),
}
water = load_dat('./quickenden_with_uncerts.dat')   # already linear decadic, cm^-1


# 4. LOAD SURFACE FLUX (photons/cm2/s/nm)

def load_flux(path):
    d = np.genfromtxt(path, skip_header=1)
    to_photons = wav / hc
    toa     = np.interp(wav, d[:, flux_wav_col], d[:, flux_toa_col]) * to_photons
    surface = np.interp(wav, d[:, flux_wav_col], d[:, flux_surface_col]) * to_photons
    return toa, surface

mars_toa, mars_surface = load_flux(mars_flux_path)
earth_toa, earth_surface = load_flux(earth_flux_path)


# 5. ABSORPTION: per ion and total
# Previous: alpha_eff = alpha_eff + conc * alpha[ion]

def ion_absorption(conc, endmember):
    """Linear decadic absorption (cm^-1) of each component."""
    parts = {ion: conc[ion][endmember] * eps[ion] for ion in conc} # per-ion absorption
    parts['H2O'] = water
    return parts

def total_absorption(conc, endmember):
    return sum(ion_absorption(conc, endmember).values())  # add them, total = my previous alpha_eff

def depth_tau1(alpha):
    """Depth (cm) where optical depth = 1 (flux down by 1/e).
    Same convention as Ranjan et al. 2022 (no slant factor), so numbers are comparable."""
    return 1.0 / (np.log(10) * alpha)
# from Ranjan 2022, 


# 6. FIGURE: transmission, Mars ocean vs Earth ocean

cases = [('Early Mars Ocean',  mars_ocean,  mars_toa,  mars_surface),
         ('Early Earth Ocean', earth_ocean, earth_toa, earth_surface)]

fig1, axes1 = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
for row, (label, conc, toa, surface) in enumerate(cases):
    for col, endmember in enumerate(['low', 'high']):
        ax = axes1[row, col]
        alpha = total_absorption(conc, endmember)
        ax.plot(wav, toa, color='black', label='Stellar Irradiation')
        ax.plot(wav, surface, color='purple', label='Surface')
        for depth, color in zip(depths_cm, depth_colors):
            ax.plot(wav, surface * 10.0**(-alpha * depth / cos_theta), color=color, label=f'{depth} cm')
        ax.set_yscale('log')
        ax.set_ylim(1e8, 1e14)
        ax.grid(True, which='major', alpha=0.3)
    axes1[row, 0].annotate(label, xy=(-0.28, 0.5), xycoords='axes fraction', ha='center',
                           va='center', rotation=90, fontsize=11, fontweight='bold')
axes1[0, 0].set_title('Low-Absorption Endmember', fontsize=11, fontweight='bold')
axes1[0, 1].set_title('High-Absorption Endmember', fontsize=11, fontweight='bold')
for ax in axes1[-1, :]:
    ax.set_xlabel('Wavelength (nm)')
fig1.supylabel('Intensity (photons cm$^{-2}$ s$^{-1}$ nm$^{-1}$)', fontsize=11)
handles, labels = axes1[0, 0].get_legend_handles_labels()
fig1.legend(handles, labels, loc='center right', fontsize=9)
fig1.tight_layout(rect=(0.04, 0, 0.86, 1))
fig1.savefig('Fig_Ocean_Transmission_Mars_vs_Earth.png', dpi=200)


# NEW PART
# 7. NUMBERS FOR THE RESUlTS TEXT
# new function, at(), returns the value of an array at the wavelength closest to w (nm)
# argmin(), find the position of smallest number, arr[], find absolute value from (wav-w)
def at(arr, w):
    return arr[np.argmin(np.abs(wav - w))]


# Depth table 
# For each cutoff X, find how deep you need to go before ALL wavelengths <= X nm
# are optically thick (flux down by 1/e).
# Shorter wavelengths are absorbed faster, so the deepest one (max) sets the depth.
print('Depth (cm) beyond which ALL wavelengths <= X nm are optically thick:')
print(f'{"X (nm)":>8} {"Mars low":>10} {"Mars high":>10} {"Earth low":>10} {"Earth high":>10}')
for X in [210, 220, 230, 240, 265]:
    sel = wav <= X
    row = [depth_tau1(total_absorption(c, em)[sel]).max()
           for c in (mars_ocean, earth_ocean) for em in ('low', 'high')]
    print(f'{X:>8} ' + ' '.join(f'{v:10.1f}' for v in row))


# Depth at 260 nm only
# 260 nm is the wavelength most relevant for nucleotide photolysis
print('\nDepth (cm) where 260 nm becomes optically thick:')
for label, conc, _, _ in cases:
    print(f'  {label}: low {depth_tau1(at(total_absorption(conc, "low"), 260)):.0f}, '
          f'high {depth_tau1(at(total_absorption(conc, "high"), 260)):.0f}')


# Dominant absorbers
# At each wavelength, find the ion with the largest c * eps,
# then divide by the total absorption to get its share (%)
print('\nDominant absorbers (share of total absorption):')
for label, conc, _, _ in cases:
    for em in ['low', 'high']:
        parts = ion_absorption(conc, em)
        total = sum(parts.values())
        line = []
        for w in [200, 210, 220, 240, 260]:
            top = max(parts, key=lambda k: at(parts[k], w))
            line.append(f'{w}:{top} {at(parts[top], w)/at(total, w)*100:.0f}%')
        print(f'  {label} {em}: ' + ' | '.join(line))

# Compare Surface flux between early earth and mars
print('\nMars / Earth surface intensity:',
      ', '.join(f'{w} nm {at(mars_surface, w)/at(earth_surface, w):.1f}x' for w in [210, 220, 240, 260]))

plt.show()
