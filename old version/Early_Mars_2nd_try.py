import numpy as np
import matplotlib.pyplot as plt

# ========================================================================
# CONFIGURATION: Early Mars Lake Parameters
# ========================================================================

# Wavelength grid
uv_wav = np.linspace(200, 300, 100)

# ========================================================================
# STEP 1: Define ion concentrations from your data (mol/kg)
# ========================================================================

# Your measured concentrations for Early Mars
conc_Br_low = 0.0       # No data yet (set to 0 for now)
conc_Br_high = 0.0      # No data yet

conc_Cl_low = 0.12e-3   # 0.12 mmol/kg → mol/kg
conc_Cl_high = 0.12e-3  # Same for both bounds

conc_I_low = 0.001e-3   # 0.001 mmol/kg (dissolved Fe(II))
conc_I_high = 0.1e-3    # 0.1 mmol/kg

conc_Fe2_low = 5.2e-5   # mol/kg
conc_Fe2_high = 5.9e-2  # mol/kg

conc_NO3_low = 3e-10    # mol/kg
conc_NO3_high = 1e-7    # mol/kg

conc_HCO3_low = 0.39e-3    # 0.39 mmol/kg → mol/kg
conc_HCO3_high = 6.03e-3   # 6.03 mmol/kg → mol/kg

conc_CO3_low = 3.6e-8      # 3.6 × 10⁻⁵ mmol/kg → 3.6 × 10⁻⁸ mol/kg
conc_CO3_high = 1.1e-5     # 1.1 × 10⁻² mmol/kg → 1.1 × 10⁻⁵ mol/kg

# ========================================================================
# STEP 2: Define absorption coefficient spectra α(λ) for each ion
# These are molar absorption coefficients from literature
# Units: cm^-1 per (mol/kg) OR can think of as M^-1 cm^-1
# ========================================================================

def get_absorption_Cl(wavelength):
    """
    Absorption coefficient for Cl- as a function of wavelength
    Based on typical UV absorption spectra
    Cl- absorbs strongly below 220 nm
    """
    alpha = np.zeros_like(wavelength)
    mask = wavelength < 220
    # Typical molar absorption: ~1000 M^-1 cm^-1 at 200 nm
    alpha[mask] = 1000 * np.exp(-(wavelength[mask] - 200) / 10)
    return alpha

def get_absorption_Br(wavelength):
    """
    Absorption coefficient for Br-
    Br- absorbs below 230 nm, stronger than Cl-
    """
    alpha = np.zeros_like(wavelength)
    mask = wavelength < 230
    alpha[mask] = 3000 * np.exp(-(wavelength[mask] - 200) / 12)
    return alpha

def get_absorption_I(wavelength):
    """
    Absorption coefficient for I- (or dissolved Fe(II) in your case)
    I- absorbs below 250 nm, much stronger than Cl- or Br-
    """
    alpha = np.zeros_like(wavelength)
    mask = wavelength < 250
    alpha[mask] = 8000 * np.exp(-(wavelength[mask] - 200) / 20)
    return alpha

def get_absorption_Fe2(wavelength):
    """
    Absorption coefficient for Fe2+ (ferrous iron)
    Fe2+ can absorb UV, especially in complexed forms
    This is a simplified model - actual absorption depends on pH, ligands
    """
    alpha = np.zeros_like(wavelength)
    mask = wavelength < 240
    alpha[mask] = 500 * np.exp(-(wavelength[mask] - 200) / 18)
    return alpha

def get_absorption_NO3(wavelength):
    """
    Absorption coefficient for NO3-
    NO3- strongly absorbs below 240 nm with peak around 200-210 nm
    """
    alpha = np.zeros_like(wavelength)
    mask = wavelength < 240
    # NO3- has strong absorption: ~10,000 M^-1 cm^-1 at 200 nm
    alpha[mask] = 5000 * np.exp(-(wavelength[mask] - 200) / 15)
    return alpha

def get_absorption_HCO3(wavelength):
    """
    Absorption coefficient for HCO3- (bicarbonate)
    Very weak absorption in this wavelength range
    """
    return 100 * np.exp(-(wavelength - 200) / 25)

def get_absorption_CO3(wavelength):
    """
    Absorption coefficient for CO3 2- (carbonate)
    Moderate absorption below 230 nm
    """
    alpha = np.zeros_like(wavelength)
    mask = wavelength < 230
    alpha[mask] = 2000 * np.exp(-(wavelength[mask] - 200) / 15)
    return alpha

def get_absorption_H2O(wavelength):
    """
    Absorption coefficient for pure water
    Water has very weak absorption in UV, increases at shorter wavelengths
    """
    return 0.01 * np.exp(-(wavelength - 200) / 40)

# ========================================================================
# STEP 3: Calculate total absorption coefficient for both scenarios
# Total α = Σ(concentration × molar_absorption_coefficient)
# ========================================================================

# Get molar absorption coefficients for each species
alpha_Cl = get_absorption_Cl(uv_wav)
alpha_Br = get_absorption_Br(uv_wav)
alpha_I = get_absorption_I(uv_wav)
alpha_Fe2 = get_absorption_Fe2(uv_wav)
alpha_NO3 = get_absorption_NO3(uv_wav)
alpha_HCO3 = get_absorption_HCO3(uv_wav)
alpha_CO3 = get_absorption_CO3(uv_wav)
alpha_H2O = get_absorption_H2O(uv_wav)

# LOW-ABSORPTION SCENARIO (lower bounds)
mars_lake_absorption_low = (
    conc_Cl_low * alpha_Cl +
    conc_Br_low * alpha_Br +
    conc_I_low * alpha_I +
    conc_Fe2_low * alpha_Fe2 +
    conc_NO3_low * alpha_NO3 +
    conc_HCO3_low * alpha_HCO3 +
    conc_CO3_low * alpha_CO3 +
    alpha_H2O
)

# HIGH-ABSORPTION SCENARIO (upper bounds)
mars_lake_absorption_high = (
    conc_Cl_high * alpha_Cl +
    conc_Br_high * alpha_Br +
    conc_I_high * alpha_I +
    conc_Fe2_high * alpha_Fe2 +
    conc_NO3_high * alpha_NO3 +
    conc_HCO3_high * alpha_HCO3 +
    conc_CO3_high * alpha_CO3 +
    alpha_H2O
)

# ========================================================================
# STEP 4: Define stellar and surface UV spectra for Early Mars
# ========================================================================

# Stellar irradiation at top of atmosphere
# Young Sun was ~30% dimmer, but more UV-active
# Light from the Sun at top of Mars atmosphere
uv_toa_intensity = 1e13 * (1 + 0.2 * (uv_wav - 200) / 100)

# Surface intensity after atmospheric attenuation
# Early Mars had thicker atmosphere than today, but thinner than Earth
# Atmospheric cutoff around 200-210 nm
# How much light makes it through the atmosphere (sigmoid function)
atmospheric_transmission = 1 / (1 + np.exp(-(uv_wav - 205) / 4))
# Light that reaches the water surface
uv_surface_intensity = 8e11 * atmospheric_transmission

# ========================================================================
# STEP 5: Apply Beer-Lambert Law with 60° slant angle correction
# I(d) = I₀ × 10^(-α × d_effective)
# d_effective = d / cos(60°) = d / 0.5 = 2d
# ========================================================================

# Use high-absorption scenario for main plot
alpha_eff = mars_lake_absorption_high

# Calculate transmitted intensity at different depths
T_1   = uv_surface_intensity * 10.0**(-alpha_eff * 1.0 / 0.5)
T_10  = uv_surface_intensity * 10.0**(-alpha_eff * 10.0 / 0.5)
T_100 = uv_surface_intensity * 10.0**(-alpha_eff * 100.0 / 0.5)

# Calculate error bars (estimated 10% uncertainty in absorption)
uncertainty = 0.1
T_1_err   = T_1   * ((1.0/0.5)   * np.log(10.0)) * alpha_eff * uncertainty
T_10_err  = T_10  * ((10.0/0.5)  * np.log(10.0)) * alpha_eff * uncertainty
T_100_err = T_100 * ((100.0/0.5) * np.log(10.0)) * alpha_eff * uncertainty

# ========================================================================
# STEP 6: Plotting
# ========================================================================

fig, ax = plt.subplots(1, figsize=(10, 7))
ax.set_title('Upper Bounds on Early Mars Lake UV', fontsize=14, fontweight='bold')

# Plot all curves
ax.plot(uv_wav, uv_toa_intensity, linewidth=2, linestyle='-', marker='o', 
        markersize=3, color='black', label='Stellar Irradiation')
ax.plot(uv_wav, uv_surface_intensity, linewidth=2, linestyle='-', marker='o', 
        markersize=3, color='purple', label='Surface')
ax.errorbar(uv_wav, T_1, yerr=T_1_err, linewidth=2, linestyle='-', marker='o', 
            markersize=3, errorevery=10, color='blue', label='1 cm')
ax.errorbar(uv_wav, T_10, yerr=T_10_err, linewidth=2, linestyle='-', marker='o', 
            markersize=3, errorevery=10, color='cyan', label='10 cm')
ax.errorbar(uv_wav, T_100, yerr=T_100_err, linewidth=2, linestyle='-', marker='o', 
            markersize=3, errorevery=10, color='green', label='100 cm')

# Format axes
ax.legend(ncol=1, loc='lower right', fontsize=11)
ax.set_xscale('linear')
ax.set_xlabel('Wavelength (nm)', fontsize=12)
ax.set_yscale('log')
ax.set_ylabel(r'Intensity (photons cm$^{-2}$ s$^{-1}$ nm$^{-1}$)', fontsize=12)
ax.set_ylim([1e8, 1e14])
ax.set_xlim([200, 300])
ax.grid(True, alpha=0.3, which='both')

plt.tight_layout()
plt.show()

# ========================================================================
# STEP 7: Print diagnostic information
# ========================================================================

print("="*70)
print("EARLY MARS LAKE UV ABSORPTION ANALYSIS")
print("="*70)
print("\nIon Concentrations (mol/kg):")
print(f"  Cl⁻:     {conc_Cl_low:.2e} (both bounds)")
print(f"  I⁻:      {conc_I_low:.2e} (low) to {conc_I_high:.2e} (high)")
print(f"  Fe²⁺:    {conc_Fe2_low:.2e} (low) to {conc_Fe2_high:.2e} (high)")
print(f"  NO₃⁻:    {conc_NO3_low:.2e} (low) to {conc_NO3_high:.2e} (high)")
print(f"  HCO₃⁻:   {conc_HCO3_low:.2e} (low) to {conc_HCO3_high:.2e} (high)")
print(f"  CO₃²⁻:   {conc_CO3_low:.2e} (low) to {conc_CO3_high:.2e} (high)")

print("\n" + "="*70)
print("Total Absorption Coefficients (cm⁻¹):")
print("="*70)
idx_220 = np.argmin(np.abs(uv_wav - 220))
idx_240 = np.argmin(np.abs(uv_wav - 240))
idx_260 = np.argmin(np.abs(uv_wav - 260))
idx_280 = np.argmin(np.abs(uv_wav - 280))

print(f"At 220 nm: {alpha_eff[idx_220]:.4f} cm⁻¹")
print(f"At 240 nm: {alpha_eff[idx_240]:.4f} cm⁻¹")
print(f"At 260 nm: {alpha_eff[idx_260]:.4f} cm⁻¹")
print(f"At 280 nm: {alpha_eff[idx_280]:.4f} cm⁻¹")

print("\n" + "="*70)
print("UV Intensity at 100 cm Depth:")
print("="*70)
print(f"At 220 nm: {T_100[idx_220]:.2e} photons cm⁻² s⁻¹ nm⁻¹")
print(f"At 240 nm: {T_100[idx_240]:.2e} photons cm⁻² s⁻¹ nm⁻¹")
print(f"At 260 nm: {T_100[idx_260]:.2e} photons cm⁻² s⁻¹ nm⁻¹")
print(f"At 280 nm: {T_100[idx_280]:.2e} photons cm⁻² s⁻¹ nm⁻¹")

# Calculate contribution of each ion at 220 nm
print("\n" + "="*70)
print("Contribution to Total Absorption at 220 nm:")
print("="*70)
total_at_220 = alpha_eff[idx_220]
if total_at_220 > 0:
    print(f"Cl⁻:     {(conc_Cl_high * alpha_Cl[idx_220] / total_at_220 * 100):.1f}%")
    print(f"I⁻:      {(conc_I_high * alpha_I[idx_220] / total_at_220 * 100):.1f}%")
    print(f"Fe²⁺:    {(conc_Fe2_high * alpha_Fe2[idx_220] / total_at_220 * 100):.1f}%")
    print(f"NO₃⁻:    {(conc_NO3_high * alpha_NO3[idx_220] / total_at_220 * 100):.1f}%")
    print(f"HCO₃⁻:   {(conc_HCO3_high * alpha_HCO3[idx_220] / total_at_220 * 100):.1f}%")
    print(f"CO₃²⁻:   {(conc_CO3_high * alpha_CO3[idx_220] / total_at_220 * 100):.1f}%")
    print(f"H₂O:     {(alpha_H2O[idx_220] / total_at_220 * 100):.1f}%")
else:
    print("Total absorption is zero - check your concentrations!")
print("="*70)