import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from mpl_toolkits.mplot3d import Axes3D

# =========================================================
# 1. NOTE → PITCH CLASS MAPPING
# =========================================================

note_mapping = {
    "C":0,
    "C#":1, "Db":1,
    "D":2,
    "D#":3, "Eb":3,
    "E":4,
    "F":5,
    "F#":6, "Gb":6,
    "G":7,
    "G#":8, "Ab":8,
    "A":9,
    "A#":10, "Bb":10,
    "B":11
}

# =========================================================
# 2. TRAINING CHORDS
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
# 3. PERCEPTUAL LABELS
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
# 4. BUILD BINARY CHORD VECTOR
# =========================================================

def build_vector(note_list):

    vector = np.zeros(12)

    for note in note_list:

        pc = note_mapping[note]

        vector[pc] = 1

    return vector

# =========================================================
# 5. COMPUTE DFT FEATURES
# =========================================================

def compute_dft_features(chord_vector):

    X = np.fft.fft(chord_vector)

    features = []

    for component in X:

        features.append(np.real(component))
        features.append(np.imag(component))

    return np.array(features)

# =========================================================
# 6. BUILD TRAINING DATASET
# =========================================================

X_features = []

y_consonance = []
y_tension = []
y_positive = []

for chord_name, vector in training_chords.items():

    features = compute_dft_features(vector)

    X_features.append(features)

    consonance, tension, positive = probability_labels[chord_name]

    # Binary labels
    y_consonance.append(1 if consonance >= 0.5 else 0)
    y_tension.append(1 if tension >= 0.5 else 0)
    y_positive.append(1 if positive >= 0.5 else 0)

X_features = np.array(X_features)

# =========================================================
# 7. TRAIN LOGISTIC REGRESSION MODELS
# =========================================================

consonance_model = LogisticRegression(max_iter=1000)
tension_model = LogisticRegression(max_iter=1000)
positive_model = LogisticRegression(max_iter=1000)

consonance_model.fit(X_features, y_consonance)
tension_model.fit(X_features, y_tension)
positive_model.fit(X_features, y_positive)

# =========================================================
# 8. FEATURE NAMES
# =========================================================

feature_names = []

for k in range(12):

    feature_names.append(f"Re(X{k})")
    feature_names.append(f"Im(X{k})")

# =========================================================
# 9. PRINT MODEL WEIGHTS
# =========================================================

def print_weights(model, title):

    print("\n" + "="*60)
    print(title)
    print("="*60)

    weights = model.coef_[0]

    for name, weight in zip(feature_names, weights):

        print(f"{name:10s}: {weight:.4f}")

print_weights(consonance_model, "CONSONANCE MODEL WEIGHTS")
print_weights(tension_model, "TENSION MODEL WEIGHTS")
print_weights(positive_model, "POSITIVE VALENCE MODEL WEIGHTS")

# =========================================================
# 10. VISUALIZE MODEL WEIGHTS
# =========================================================

def plot_weights(model, title):

    weights = model.coef_[0]

    plt.figure(figsize=(14,5))

    plt.bar(feature_names, weights)

    plt.xticks(rotation=90)

    plt.ylabel("Weight")

    plt.title(title)

    plt.tight_layout()

    plt.show()

plot_weights(consonance_model, "Consonance Feature Weights")
plot_weights(tension_model, "Tension Feature Weights")
plot_weights(positive_model, "Positive Valence Feature Weights")

# =========================================================
# 11. CHORD PREDICTION FUNCTION
# =========================================================

def predict_chord(note_names):

    # Convert notes to binary vector
    chord_vector = build_vector(note_names)

    # Compute DFT features
    features = compute_dft_features(chord_vector)

    features_reshaped = features.reshape(1, -1)

    # Predict probabilities
    consonance_prob = consonance_model.predict_proba(features_reshaped)[0][1]
    tension_prob = tension_model.predict_proba(features_reshaped)[0][1]
    positive_prob = positive_model.predict_proba(features_reshaped)[0][1]

    print("\n" + "="*60)
    print("CHORD ANALYSIS")
    print("="*60)

    print(f"Input Notes: {note_names}")

    print("\nBinary Chord Vector:")
    print(chord_vector)

    print("\nPredicted Probabilities:")
    print(f"Consonance Probability      : {consonance_prob:.3f}")
    print(f"Tension Probability         : {tension_prob:.3f}")
    print(f"Positive Emotional Valence  : {positive_prob:.3f}")

    return consonance_prob, tension_prob, positive_prob

# =========================================================
# 12. 3D CHORD COLOR SPACE VISUALIZATION
# =========================================================

def visualize_chord_space(note_names):

    consonance_prob, tension_prob, positive_prob = predict_chord(note_names)

    x = consonance_prob
    y = tension_prob
    z = positive_prob

    fig = plt.figure(figsize=(9,9))

    ax = fig.add_subplot(111, projection='3d')

    # =====================================================
    # Better viewing angle
    # =====================================================

    ax.view_init(elev=25, azim=35)

    # =====================================================
    # Transparent coordinate planes
    # =====================================================

    ax.xaxis.pane.set_alpha(0.15)
    ax.yaxis.pane.set_alpha(0.15)
    ax.zaxis.pane.set_alpha(0.15)

    # =====================================================
    # Plot chord point
    # =====================================================

    ax.scatter(
        x,
        y,
        z,
        s=120
    )

    # =====================================================
    # Projection dashed lines
    # =====================================================

    # To XY plane (z = 0)
    ax.plot(
        [x, x],
        [y, y],
        [z, 0],
        linestyle='--',
        linewidth=1.8
    )

    # To XZ plane (y = 0)
    ax.plot(
        [x, x],
        [y, 0],
        [z, z],
        linestyle='--',
        linewidth=1.8
    )

    # To YZ plane (x = 0)
    ax.plot(
        [x, 0],
        [y, y],
        [z, z],
        linestyle='--',
        linewidth=1.8
    )

    # =====================================================
    # Projection points
    # =====================================================

    ax.scatter(x, y, 0, s=40)
    ax.scatter(x, 0, z, s=40)
    ax.scatter(0, y, z, s=40)

    # =====================================================
    # Add label
    # =====================================================

    chord_label = " ".join(note_names)

    ax.text(
        x,
        y,
        z,
        chord_label,
        fontsize=11
    )

    # =====================================================
    # Axis labels
    # =====================================================

    ax.set_xlabel("Consonance")
    ax.set_ylabel("Tension")
    ax.set_zlabel("Positive Emotional Valence")

    # =====================================================
    # Axis limits
    # =====================================================

    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.set_zlim(0,1)

    # =====================================================
    # Grid
    # =====================================================

    ax.grid(True)

    # =====================================================
    # Title
    # =====================================================

    ax.set_title("3D Chord Color Space")

    plt.tight_layout()

    plt.show()

# =========================================================
# 13. USER INPUT LOOP
# =========================================================

while True:

    print("\nEnter chord notes separated by spaces.")
    print("Example: C E G Bb")
    print("Type 'quit' to exit.\n")

    user_input = input("Chord: ")

    if user_input.lower() == "quit":
        break

    try:

        notes = user_input.split()

        visualize_chord_space(notes)

    except Exception as e:

        print("\nInvalid input.")
        print("Error:", e)
