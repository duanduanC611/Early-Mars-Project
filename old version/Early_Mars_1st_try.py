# my goal: Reproduce Fig.5-style UV attenuation curves for an Early Mars lake.
#   Output curves:
#     - TOA UV spectrum
#     - Surface UV spectrum
#     - UV at depths: 1 cm, 10 cm, 100 cm
#equation I should use: I(λ, d) = I0(λ) * 10^(-a(λ) * d / cos(60°))

# STEP 1: Define ion concentrations from your data (mol/kg)

# convert
MMOL = 1e-3   # mmol/kg -> mol/kg
UMOL = 1e-6   # umol/kg -> mol/kg
NMOL = 1e-9   # nmol/kg -> mol/kg

# Enter concentrations here using their ORIGINAL units ---
# Format: (value, unit_factor)

# Halides
Cl_low,  Cl_high  = 0.12*MMOL, 0.12*MMOL         # 0.12 mmol/kg
Br_low,  Br_high  = 0.0,      0.0                # unknown -> 0 for now
I_low,   I_high   = 0.001*MMOL, 0.1*MMOL         # 0.001–0.1 mmol/kg  (ONLY if this is iodide!)

# Iron
Fe2_low, Fe2_high = 5.2e-5,   5.9e-2             # mol/kg (already in mol/kg)

# Nitrate
NO3_low, NO3_high = 3e-10,    1e-7               # mol/kg (already in mol/kg)

# Carbonate system
HCO3_low, HCO3_high = 0.39*MMOL, 6.03*MMOL       # 0.39–6.03 mmol/kg
CO3_low,  CO3_high  = 3.6e-5*MMOL, 1.1e-2*MMOL    # (3.6e-5–1.1e-2) mmol/kg

# Pack into dictionaries 
conc_low = {
    "Cl": Cl_low,
    "Br": Br_low,
    "I":  I_low,
    "Fe2": Fe2_low,
    "NO3": NO3_low,
    "HCO3": HCO3_low,
    "CO3": CO3_low,
}

conc_high = {
    "Cl": Cl_high,
    "Br": Br_high,
    "I":  I_high,
    "Fe2": Fe2_high,
    "NO3": NO3_high,
    "HCO3": HCO3_high,
    "CO3": CO3_high,
}