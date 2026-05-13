import matplotlib.pyplot as plt
import numpy as np
import os

def generate_3d_normalization_plot(file_path):
    """
    Generates a side-by-side 3D scatter plot demonstrating the 
    Spatial Min-Max Normalization process for Section 3.2.
    """
    # 1. Load the raw sparse point cloud array
    raw_pc = np.load(file_path)
    
    # Extract coordinates (X: Centroid, Y: Bandwidth, Z: Pitch) and Energy for coloring
    x_raw = raw_pc[:, 0]
    y_raw = raw_pc[:, 1]
    z_raw = raw_pc[:, 2]
    energy = raw_pc[:, 4]
    
    # 2. Apply Min-Max Normalization (Identical to dataset_loader.py logic)
    pc_min = raw_pc.min(axis=0)
    pc_max = raw_pc.max(axis=0)
    denom = (pc_max - pc_min)
    
    epsilon = 1e-8
    
    norm_pc = (raw_pc - pc_min) / (denom + epsilon)
    
    x_norm = norm_pc[:, 0]
    y_norm = norm_pc[:, 1]
    z_norm = norm_pc[:, 2]
    
    # 3. Initialize the 3D plotting environment
    fig = plt.figure(figsize=(14, 6), constrained_layout=True)
    
    # Plot 1: Raw Coordinate Space
    ax1 = fig.add_subplot(121, projection='3d')
    scatter1 = ax1.scatter(x_raw, y_raw, z_raw, c=energy, cmap='viridis', s=15, alpha=0.8)
    ax1.set_title('Raw Acoustic Point Cloud\n(Unbounded Feature Space)', fontsize=14, pad=15)
    ax1.set_xlabel('Spectral Centroid (Hz)')
    ax1.set_ylabel('Spectral Bandwidth (Hz)')
    ax1.set_zlabel('Dominant Pitch (Hz)')
    
    # Plot 2: Normalized Coordinate Space
    ax2 = fig.add_subplot(122, projection='3d')
    scatter2 = ax2.scatter(x_norm, y_norm, z_norm, c=energy, cmap='viridis', s=15, alpha=0.8)
    ax2.set_title('Normalized Point Cloud\n(Bounded [0, 1] Manifold)', fontsize=14, pad=15)
    ax2.set_xlabel('Normalized X')
    ax2.set_ylabel('Normalized Y')
    ax2.set_zlabel('Normalized Z')
    
    # Enforce strict [0, 1] limits to visually prove the mathematical bounding
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1])
    ax2.set_zlim([0, 1])
    
    # Add a shared colorbar to represent Acoustic Energy
    cbar = fig.colorbar(scatter2, ax=[ax1, ax2], shrink=0.6, pad=0.1)
    cbar.set_label('Acoustic Energy (RMS)')
    
    file_name = 'normalization_scatter_3d.png'
    plt.savefig(file_name, dpi=300)
    
    # Terminal UI Acknowledgement
    print("SUCCESS: 3D Normalization Plot Generation Complete!")
    print(f"Saved output as: {file_name}")

if __name__ == "__main__":
    # Point this to any generated .npy file in your 70% sparsity folder
    # This uses a relative path, assuming the folder exists in your directory
    SAMPLE_FILE = "./point_clouds_70_full/stop/0bd689d7_nohash_2.npy"
    
    if os.path.exists(SAMPLE_FILE):
        generate_3d_normalization_plot(SAMPLE_FILE)
    else:
        print(f"Error: File not found at {SAMPLE_FILE}.")
        print("Please ensure you have run generate_point_clouds.py first,")
        print("or update the SAMPLE_FILE variable to a valid .npy path.")
