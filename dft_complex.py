import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 1. 音名 → pitch class
# -----------------------------
def note_to_pitch_class(note):
    mapping = {
        "C": 0, "C#": 1, "Db": 1,
        "D": 2, "D#": 3, "Eb": 3,
        "E": 4,
        "F": 5, "F#": 6, "Gb": 6,
        "G": 7, "G#": 8, "Ab": 8,
        "A": 9, "A#": 10, "Bb": 10,
        "B": 11
    }
    return mapping[note]


# -----------------------------
# 2. 构建12维向量
# -----------------------------
def build_vector(chord_notes):
    vector = np.zeros(12)
    for note in chord_notes:
        pc = note_to_pitch_class(note)
        vector[pc] = 1
    return vector


# -----------------------------
# 3. 计算DFT
# -----------------------------
def compute_dft(vector):
    X = np.fft.fft(vector)
    magnitude = np.abs(X)
    real = np.real(X)
    imag = np.imag(X)
    phase = np.angle(X)
    return X, magnitude, real, imag, phase


# -----------------------------
# 4. 打印结果
# -----------------------------
def print_results(magnitude, real, imag, phase):
    print("\nDFT Results:")
    print("k | Magnitude | Real | Imag | Phase")
    print("----------------------------------------")
    for k in range(len(magnitude)):
        print(f"{k:2d} | {magnitude[k]:8.3f} | {real[k]:6.3f} | {imag[k]:6.3f} | {phase[k]:6.3f}")


# -----------------------------
# 5. 绘图
# -----------------------------
def plot_results(magnitude, real, imag):
    k = np.arange(len(magnitude))

    # --- (A) Magnitude 柱状图 ---
    plt.figure()
    plt.bar(k, magnitude)
    plt.xlabel("Frequency Index k")
    plt.ylabel("|X[k]|")
    plt.title("DFT Magnitude Spectrum")

    # --- (B) Re/Im 散点图 ---
    plt.figure()
    plt.scatter(real, imag)

    # 标注每个点的 k
    for i in range(len(real)):
        plt.text(real[i], imag[i], str(i))

    plt.xlabel("Real Part")
    plt.ylabel("Imaginary Part")
    plt.title("DFT Complex Components (Re vs Im)")

    plt.axhline(0)
    plt.axvline(0)

    plt.show()


# -----------------------------
# 主程序
# -----------------------------
def main():
    print("Enter chord notes separated by space (e.g. C E G Bb):")
    user_input = input().split()

    vector = build_vector(user_input)
    print("\n12D Vector:")
    print(vector)

    X, magnitude, real, imag, phase = compute_dft(vector)

    print_results(magnitude, real, imag, phase)

    plot_results(magnitude, real, imag)


if __name__ == "__main__":
    main()
