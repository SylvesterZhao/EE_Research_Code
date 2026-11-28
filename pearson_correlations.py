import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# =========================================================
# 1. TRAINING CHORDS
# =========================================================

training_chords = {
    "C":               (1,0,0,0,1,0,0,1,0,0,0,0),
    "Cm":              (1,0,0,1,0,0,0,1,0,0,0,0),
    "Cdim":            (1,0,0,1,0,0,1,0,0,0,0,0),
    "Csus2":           (1,0,1,0,0,0,0,1,0,0,0,0),
    "C6":              (1,0,0,0,1,0,0,1,0,1,0,0),
    "C7":              (1,0,0,0,1,0,0,1,0,0,1,0),
    "Cmaj7":           (1,0,0,0,1,0,0,1,0,0,0,1),
    "Cm7":             (1,0,0,1,0,0,0,1,0,0,1,0),
    "Cm(maj7)":        (1,0,0,1,0,0,0,1,0,0,0,1),
    "Cdim7":           (1,0,0,1,0,0,1,0,0,1,0,0),
    "Cadd9":           (1,0,1,0,1,0,0,1,0,0,0,0),
    "Quartal":         (1,0,0,0,0,1,0,0,0,0,1,0),
    "Cluster":         (1,1,1,0,0,0,0,0,0,0,0,0)
}

# =========================================================
# 2. HUMAN PERCEPTUAL PROBABILITIES
# =========================================================

probability_labels = {
    "C":               (0.96, 0.02, 0.98),
    "Cm":              (0.62, 0.34, 0.12),
    "Cdim":            (0.06, 0.94, 0.02),
    "Csus2":           (0.66, 0.30, 0.62),
    "C6":              (0.46, 0.34, 0.84),
    "C7":              (0.54, 0.76, 0.50),
    "Cmaj7":           (0.90, 0.24, 0.88),
    "Cm7":             (0.74, 0.42, 0.34),
    "Cm(maj7)":        (0.30, 0.82, 0.18),
    "Cdim7":           (0.10, 0.96, 0.04),
    "Cadd9":           (0.48, 0.22, 0.86),
    "Quartal":         (0.48, 0.56, 0.46),
    "Cluster":         (0.00, 1.00, 0.02)
}

# =========================================================
# 3. COMPUTE DFT FEATURES
# =========================================================

def compute_dft_features(chord_vector):

    X = np.fft.fft(chord_vector)

    features = []

    for component in X:

        features.append(np.real(component))
        features.append(np.imag(component))

    return np.array(features)

# =========================================================
# 4. BUILD FEATURE MATRIX
# =========================================================

X_features = []

for chord_name, vector in training_chords.items():

    features = compute_dft_features(vector)

    X_features.append(features)

X_features = np.array(X_features)

# =========================================================
# 5. FEATURE NAMES
# =========================================================

feature_names = []

for k in range(12):

    feature_names.append(f"Re(X{k})")
    feature_names.append(f"Im(X{k})")

# =========================================================
# 6. HUMAN LABEL ARRAYS
# =========================================================

consonance_values = []
tension_values = []
positive_values = []

for chord_name in training_chords.keys():

    consonance, tension, positive = probability_labels[chord_name]

    consonance_values.append(consonance)
    tension_values.append(tension)
    positive_values.append(positive)

consonance_values = np.array(consonance_values)
tension_values = np.array(tension_values)
positive_values = np.array(positive_values)

# =========================================================
# 7. COMPUTE PEARSON CORRELATIONS
# =========================================================

consonance_r = []
tension_r = []
positive_r = []

for i in range(X_features.shape[1]):

    feature_column = X_features[:, i]

    r1, _ = pearsonr(feature_column, consonance_values)
    r2, _ = pearsonr(feature_column, tension_values)
    r3, _ = pearsonr(feature_column, positive_values)

    consonance_r.append(r1)
    tension_r.append(r2)
    positive_r.append(r3)

# =========================================================
# 8. CREATE DATAFRAMES
# =========================================================

df_consonance = pd.DataFrame({
    "Feature": feature_names,
    "r (Correlation)": np.round(consonance_r, 3)
})

df_tension = pd.DataFrame({
    "Feature": feature_names,
    "r (Correlation)": np.round(tension_r, 3)
})

df_positive = pd.DataFrame({
    "Feature": feature_names,
    "r (Correlation)": np.round(positive_r, 3)
})

# =========================================================
# 9. PRINT TABLES
# =========================================================

print("\n================================================")
print("CONSONANCE CORRELATION TABLE")
print("================================================")
print(df_consonance)

print("\n================================================")
print("TENSION CORRELATION TABLE")
print("================================================")
print(df_tension)

print("\n================================================")
print("POSITIVE VALENCE CORRELATION TABLE")
print("================================================")
print(df_positive)

# =========================================================
# 10. VISUALIZE TABLES AS ONE IMAGE
# =========================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 10))

# ---------------------------------------------------------
# TABLE 1 : CONSONANCE
# ---------------------------------------------------------

axes[0].axis('off')

table1 = axes[0].table(
    cellText=df_consonance.values,
    colLabels=df_consonance.columns,
    loc='center'
)

table1.auto_set_font_size(False)
table1.set_fontsize(8)
table1.scale(1.2, 1.4)

axes[0].set_title("Consonance Correlation")

# ---------------------------------------------------------
# TABLE 2 : TENSION
# ---------------------------------------------------------

axes[1].axis('off')

table2 = axes[1].table(
    cellText=df_tension.values,
    colLabels=df_tension.columns,
    loc='center'
)

table2.auto_set_font_size(False)
table2.set_fontsize(8)
table2.scale(1.2, 1.4)

axes[1].set_title("Tension Correlation")

# ---------------------------------------------------------
# TABLE 3 : POSITIVE VALENCE
# ---------------------------------------------------------

axes[2].axis('off')

table3 = axes[2].table(
    cellText=df_positive.values,
    colLabels=df_positive.columns,
    loc='center'
)

table3.auto_set_font_size(False)
table3.set_fontsize(8)
table3.scale(1.2, 1.4)

axes[2].set_title("Positive Valence Correlation")

# =========================================================
# 11. FINAL DISPLAY
# =========================================================

plt.tight_layout()

plt.show()
