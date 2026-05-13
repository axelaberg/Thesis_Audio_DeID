import os
import librosa
import numpy as np

def audio_to_point_cloud(file_path, sr=16000, n_fft=1024, hop_length=512, sparsity_percentile=70):
    """
    Transforms a continuous 1D audio signal into a sparse 3D point cloud.
    """
    # Load audio at the standard 16 kHz sampling rate
    y, sr = librosa.load(file_path, sr=sr)
    
    # Compute the Short-Time Fourier Transform (STFT)
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    
    # Extract magnitude from the complex STFT matrix
    S, phase = librosa.magphase(D) 
    
    # --- Extract Acoustic Features for 3D Coordinates ---
    # X-axis: Spectral Centroid represents the 'brightness' or center of mass of the spectrum
    x_centroid = librosa.feature.spectral_centroid(S=S, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    
    # Y-axis: Spectral Bandwidth represents the spectral richness
    y_bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    
    # Z-axis: Dominant frequency calculated as a highly efficient proxy for pitch
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    z_pitch = freqs[np.argmax(S, axis=0)]
    
    # T-axis: Map the STFT frame indices back to physical time (seconds)
    t_time = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop_length)
    
    # --- Energy Calculation and Sparsification ---
    # Calculate the Root Mean Square (RMS) energy for each frame
    rms_energy = librosa.feature.rms(S=S, frame_length=n_fft, hop_length=hop_length)[0]
    
    # Define the threshold value based on the target percentile
    energy_threshold = np.percentile(rms_energy, sparsity_percentile)
    
    # Find the indices of frames that survive the energy threshold
    valid_indices = np.where(rms_energy > energy_threshold)[0]
    
    # Construct the final array by stacking the valid features
    sparse_point_cloud = np.column_stack((
        x_centroid[valid_indices],
        y_bandwidth[valid_indices],
        z_pitch[valid_indices],
        t_time[valid_indices],
        rms_energy[valid_indices]
    ))
    
    return sparse_point_cloud

def process_dataset(input_dir, output_dir, target_words, sparsity_percentile=70):
    """
    Iterates through the dataset and converts .wav files to .npy point clouds.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for word in target_words:
        word_dir = os.path.join(input_dir, word)
        out_word_dir = os.path.join(output_dir, word)
        
        if not os.path.exists(word_dir):
            continue
            
        if not os.path.exists(out_word_dir):
            os.makedirs(out_word_dir)
            
        print(f"Processing: {word}...")
        
        for filename in os.listdir(word_dir):
            if filename.endswith('.wav'):
                file_path = os.path.join(word_dir, filename)
                
                try:
                    # Run the transformation algorithm
                    point_cloud = audio_to_point_cloud(file_path, sparsity_percentile=sparsity_percentile)
                    
                    # Save the resulting array as a numpy binary file
                    out_filename = filename.replace('.wav', '.npy')
                    out_filepath = os.path.join(out_word_dir, out_filename)
                    np.save(out_filepath, point_cloud)
                    
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
                    
        print(f"Completed {word}.")

if __name__ == "__main__":
    # --- Configuration ---
    RAW_DATA_DIR = "./archive"
    SPARSITY_PERCENTILE = 70
    PROCESSED_DATA_DIR = f"./point_clouds_{SPARSITY_PERCENTILE}_full"
    
    WORDS_TO_PROCESS = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']

    print("Starting Benchmark Data Transformation...")
    process_dataset(RAW_DATA_DIR, PROCESSED_DATA_DIR, WORDS_TO_PROCESS, sparsity_percentile=SPARSITY_PERCENTILE)
    print(f"SUCCESS: Data Transformation Complete!")
    print(f"All target words processed at {SPARSITY_PERCENTILE}% sparsity.")