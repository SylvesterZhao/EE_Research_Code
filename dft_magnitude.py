import numpy as np
import matplotlib.pyplot as plt

def note_to_pitch_class(note: str) -> int:
    """
    Convert a note name to its pitch class number (0–11) in 12-TET.
    Handles both sharps and flats (e.g., C# = 1, Db = 1).
    """
    mapping = {
        'C': 0, 'C#': 1, 'Db': 1,
        'D': 2, 'D#': 3, 'Eb': 3,
        'E': 4,
        'F': 5, 'F#': 6, 'Gb': 6,
        'G': 7, 'G#': 8, 'Ab': 8,
        'A': 9, 'A#': 10, 'Bb': 10,
        'B': 11
    }
    # Normalise: first letter uppercase, second character (if any) unchanged
    norm_note = note.strip().capitalize()
    if norm_note not in mapping:
        raise ValueError(f"Unknown note name: '{note}'")
    return mapping[norm_note]

def create_chord_vector(chord_notes: list) -> np.ndarray:
    """
    Create a 12-dimensional binary vector where 1 indicates the presence
    of a pitch class in the chord.
    """
    vec = np.zeros(12, dtype=int)
    for note in chord_notes:
        pc = note_to_pitch_class(note)
        vec[pc] = 1
    return vec

def compute_dft(vector: np.ndarray) -> np.ndarray:
    """Compute the DFT of the input vector using NumPy's FFT."""
    return np.fft.fft(vector)

def print_magnitudes(magnitudes: np.ndarray) -> None:
    """Print the magnitude spectrum |X[k]| for k = 0..11."""
    print("\nMagnitude spectrum |X[k]| for k = 0 to 11:")
    for k, mag in enumerate(magnitudes):
        print(f"  k={k:2d}: {mag:.4f}")

def print_complex_dft(dft: np.ndarray) -> None:
    """Print the full complex DFT values (real + imaginary parts)."""
    print("\nComplex DFT values (real and imaginary parts):")
    for k, val in enumerate(dft):
        print(f"  k={k:2d}: {val.real:8.4f} + {val.imag:8.4f}i")

def plot_spectrum(magnitudes: np.ndarray, chord_notes: list) -> None:
    """Plot a bar chart of the magnitude spectrum, including chord notes in the title."""
    plt.figure()
    k_vals = np.arange(12)
    plt.bar(k_vals, magnitudes)
    plt.xlabel('Frequency index (k)')
    plt.ylabel('Magnitude |X[k]|')
    # Build title with chord notes
    notes_str = ' '.join(chord_notes)
    plt.title(f'DFT Magnitude Spectrum of Chord: {notes_str}')
    plt.xticks(k_vals)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

def main():
    # 1. User input
    user_input = input("Enter chord notes separated by spaces (e.g., C E G Bb): ")
    chord_notes = user_input.strip().split()
    if not chord_notes:
        print("No notes entered. Exiting.")
        return

    try:
        # 2. Create binary pitch class vector
        vector = create_chord_vector(chord_notes)
        print("\nBinary pitch class vector (C=0 to B=11):")
        print(vector)

        # 3. Compute DFT
        dft_result = compute_dft(vector)
        magnitudes = np.abs(dft_result)

        # 4. Print magnitude and complex DFT results
        print_magnitudes(magnitudes)
        print_complex_dft(dft_result)

        # 5. Plot the magnitude spectrum with chord notes in title
        plot_spectrum(magnitudes, chord_notes)

    except ValueError as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
