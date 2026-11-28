# Chord color analysis

Python code for the DFT and logistic regression chord color investigation. The implementations were generated with ChatGPT (OpenAI).

## Scripts

- [dft_magnitude.py](dft_magnitude.py): Calculate and plot DFT magnitudes.
- [dft_complex.py](dft_complex.py): Calculate and plot real and imaginary DFT components.
- [chord_color_logistic_regression.py](chord_color_logistic_regression.py): Fit three logistic models and visualize predicted chord color.
- [pearson_correlations.py](pearson_correlations.py): Calculate Pearson correlations for the three perceptual dimensions.
- [plot_fifths_dft.py](plot_fifths_dft.py): Reproduce the circle-of-fifths and complex-plane figures.
- [plot_selected_correlations.py](plot_selected_correlations.py): Reproduce the selected-correlation chart.

## Run

Install the dependencies with python -m pip install -r requirements.txt and run the desired Python file. The supplementary figure scripts use the Windows Calibri font paths.

## Pearson output

The original analysis scripts are preserved. Im(X[0]) and Im(X[6]) are constant zero for a real length-12 input, so their Pearson correlations are undefined. A finite result for either term is a numerical artifact.
