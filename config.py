from pathlib import Path

TP_BASE = Path("/Users/jeehyuny/Google Drive/My Drive/Papers/manuscripts/Accepted/Soot_factory/Chemical_Network_Analysis/TP_HELIOS_updated")
#TP_BASE = Path("/Users/jeehyuny/Google Drive/My Drive/Papers/manuscripts/Soot_factory/Chemical_Network_Analysis/diseq_grid")
# TP profile base directory
MECH = "/Users/jeehyuny/Google Drive/My Drive/Papers/manuscripts/Accepted/Soot_factory/Chemical_Network_Analysis/Jupyter_scripts/Chemical_Network/soot_network_v1.yaml"
# Chemical network in Cantera format
SPECIES_DICT = "/Users/jeehyuny/Google Drive/My Drive/Papers/manuscripts/Accepted/Soot_factory/Chemical_Network_Analysis/Jupyter_scripts/Chemical_Network/soot_network_v1.txt"
# species_dictionary

# element-to-species mapping for the current mechanism
ELEMENT_SPECIES = {
    "C": "C(1)",
    "H": "H(2)",
    "O": "O(3)",
    "N": "N(4)",
    "S": "S(5)",
    "He": "He",
}
#TARGET_SPECIES = ["CO(21)","CH4(27)","C2H6(43)","hcch(19)","HCN(675)"] # target species for analysis
#TARGET_SPECIES = ["CO(21)","CH4(27)","C2H6(43)","hcch(19)","HCN(675)","CO2(22)", "H2O(9)","N2(42)","NH3(687)", "H2S(661)","H2(8)"] # target species for analysis
TARGET_SPECIES = ["CH4(27)","CO2(22)", "H2O(9)","CO(21)"] # target species for analysis
#TARGET_SPECIES = ["CO2(22)"] # target species for analysis
P_TARGET_BAR = 1e-3                                         # Pressure [bar] at which to pick the dominant AH / PAH species
KZZ_UNIFORM_CM2_S = 1e6                                     # uniform Kzz (cm^2/s)
G_PLANET = 8.83                                             # GJ 9827 d #GJ 1214 b gravitational constant 10.65 [m/s2] Cloutier et al.,2021   
F_EFF    = 0.100                                            # mixing length scale assumption in Smith, 1998; Jupiter and Neptunes;
OUTDIR_ROOT = "outputs"                                     # root outputs folder
TP_PLOTS_DIRNAME = "tp_plots"                               # subfolder for TP PNGs
CASE_WORKERS = 5                                           # Max useful cores on M4 Pro is 14
LAYER_WORKERS = 2                                           # run each layer of the TP profile in parallel
FD_REL_STEP = 0.5
FD_ABS_MIN = 1e-12
FD_SCHEME = "centered"