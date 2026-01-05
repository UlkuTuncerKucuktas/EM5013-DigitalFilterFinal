import numpy as np
import matplotlib.pyplot as plt
import pywt
import mne
import os

# --- 1. Setup Output Directory ---
output_dir = 'data/q1/'
os.makedirs(output_dir, exist_ok=True)

# --- 2. Load Data ---
filename = 'chb01_03.edf' 

try:
    data = mne.io.read_raw_edf(filename, preload=True, verbose=False)
    fs = int(data.info['sfreq'])
except ValueError:
    print("Error: File not found or corrupt. Please ensure 'chb01_01.edf' is in the folder.")
    exit()


start_sample = 2996 * fs
end_sample = 3036 * fs
signal = data.get_data()[0, start_sample:end_sample]
time = np.linspace(0, 30, len(signal))

# ==========================================
# PART A: SAVE CWT SCALOGRAM (The "Spectrogram")
# ==========================================
print("Generating CWT Scalogram...")

# Use 'cmor' (Complex Morlet) wavelet for smooth time-frequency visualization
scales = np.arange(1, 128) 
coeffs, freqs = pywt.cwt(signal, scales, 'cmor', sampling_period=1/fs)

plt.figure(figsize=(12, 6))
# Plot the magnitude of coefficients
plt.imshow(abs(coeffs), extent=[0, 30, 1, 128], aspect='auto', cmap='jet', 
           vmax=abs(coeffs).max()/2) # Cap max brightness for better contrast

plt.colorbar(label="Magnitude")
plt.ylabel("Scale (a) / Approx Frequency")
plt.xlabel("Time (s)")
plt.title("Q1 Part 1: Continuous Wavelet Transform (Scalogram)")

# Save CWT
save_path_cwt = os.path.join(output_dir, 'cwt_scalogram.png')
plt.savefig(save_path_cwt)
print(f"CWT Scalogram saved to: {save_path_cwt}")
plt.close()

# ==========================================
# PART B: SAVE DWT DECOMPOSITIONS
# ==========================================
print("Generating DWT Graphs...")
wavelet_types = ['db4', 'sym5', 'coif1']

for wavelet_name in wavelet_types:
    
    # Decompose
    coeffs = pywt.wavedec(signal, wavelet_name, level=5)
    cA5, cD5, cD4, cD3, cD2, cD1 = coeffs
    
    # Reconstruct bands
    beta_band  = pywt.upcoef('d', cD3, wavelet_name, level=3, take=len(signal)) # 16-32 Hz
    alpha_band = pywt.upcoef('d', cD4, wavelet_name, level=4, take=len(signal)) # 8-16 Hz
    theta_band = pywt.upcoef('d', cD5, wavelet_name, level=5, take=len(signal)) # 4-8 Hz
    delta_band = pywt.upcoef('a', cA5, wavelet_name, level=5, take=len(signal)) # 0-4 Hz
    
    # Plot
    fig, ax = plt.subplots(5, 1, figsize=(12, 12), sharex=True)
    fig.suptitle(f'Decomposition using Mother Wavelet: {wavelet_name}', fontsize=16)
    
    ax[0].plot(time, signal, color='black', linewidth=0.8)
    ax[0].set_title('Original EEG Signal')
    
    ax[1].plot(time, beta_band, color='blue', linewidth=0.8)
    ax[1].set_title('Beta Band (16-32 Hz)')
    
    ax[2].plot(time, alpha_band, color='green', linewidth=0.8)
    ax[2].set_title('Alpha Band (8-16 Hz)')
    
    ax[3].plot(time, theta_band, color='orange', linewidth=0.8)
    ax[3].set_title('Theta Band (4-8 Hz)')
    
    ax[4].plot(time, delta_band, color='red', linewidth=0.8)
    ax[4].set_title('Delta Band (0-4 Hz)')
    
    ax[4].set_xlabel('Time (s)')
    plt.tight_layout()
    
    # Save DWT
    save_path_dwt = os.path.join(output_dir, f'decomposition_{wavelet_name}.png')
    plt.savefig(save_path_dwt)
    print(f"DWT Graph saved to: {save_path_dwt}")
    plt.close()

print("All tasks completed.")