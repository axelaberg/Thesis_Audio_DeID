import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import os

def generate_thesis_visual(file_path, top_percentile=70):
    sr = 16000
    n_fft = 1024
    hop_length = 512
    
    y, _ = librosa.load(file_path, sr=sr)
    
    # Compute the dense STFT spectrogram
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    S_magnitude = np.abs(D)
    
    # Convert amplitude to Decibels (dB) for visualization
    S_db_dense = librosa.amplitude_to_db(S_magnitude, ref=np.max)
    
    # Calculate the threshold across ALL 2D time-frequency data points
    energy_threshold = np.percentile(S_magnitude, top_percentile)
    
    # Generate the sparse representation
    S_db_sparse = S_db_dense.copy()
    
    # Mask any pixel below the threshold to -80 dB (absolute silence/black)
    S_db_sparse[S_magnitude < energy_threshold] = -80
            
    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(14, 5))
    
    # Plot 1: The original dense audio recording
    img1 = librosa.display.specshow(S_db_dense, sr=sr, hop_length=hop_length, 
                                    x_axis='time', y_axis='hz', ax=ax[0], cmap='magma')
    ax[0].set_title('Dense Audio Recording', fontsize=14)
    ax[0].set_ylim([0, 8000]) # Constrain Y-axis to standard human vocal range
    fig.colorbar(img1, ax=ax[0], format="%+2.0f dB")
    
    # Plot 2: The sparsified point cloud representation
    img2 = librosa.display.specshow(S_db_sparse, sr=sr, hop_length=hop_length, 
                                    x_axis='time', y_axis='hz', ax=ax[1], cmap='magma')
    ax[1].set_title(f'Sparse Point Cloud ({top_percentile}% Sparsity)', fontsize=14)
    ax[1].set_ylim([0, 8000])
    fig.colorbar(img2, ax=ax[1], format="%+2.0f dB")
    
    plt.tight_layout()
    file_name = 'spectrogram_comparison.png'
    plt.savefig(file_name, dpi=300)
    
    print(f"SUCCESS: Spectrogram Generation Complete!")
    print(f"Saved output as: {file_name}")

if __name__ == "__main__":
    SAMPLE_FILE = "./archive/yes/00f0204f_nohash_0.wav" 
    
    if os.path.exists(SAMPLE_FILE):
        generate_thesis_visual(SAMPLE_FILE, top_percentile=70)
    else:
        print(f"File not found: {SAMPLE_FILE}. Please configure a valid sample path.")