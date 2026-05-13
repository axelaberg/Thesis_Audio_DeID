import os
import numpy as np
import torch
from torch_geometric.data import Dataset, Data

class AudioPointCloudDataset(Dataset):
    def __init__(self, root_dir, target_words=['yes', 'no']):
        """
        Custom PyTorch Geometric Dataset for processing sparse audio graphs.
        """
        super().__init__(root_dir, transform=None, pre_transform=None)
        self.root_dir = root_dir
        self.target_words = target_words
        
        self.file_paths = []
        self.utility_labels = [] 
        self.privacy_labels = [] 
        
        self.word_to_idx = {word: idx for idx, word in enumerate(target_words)}
        self.speaker_to_idx = {}
        
        self._prepare_dataset()

    def _prepare_dataset(self):
        """Scans the directory structure and maps string identifiers to integer labels."""
        speaker_counter = 0
        
        for word in self.target_words:
            word_dir = os.path.join(self.root_dir, word)
            if not os.path.exists(word_dir):
                continue
                
            for filename in sorted(os.listdir(word_dir)):
                if filename.endswith('.npy'):
                    self.file_paths.append(os.path.join(word_dir, filename))
                    
                    # Map the spoken command (Utility Label)
                    self.utility_labels.append(self.word_to_idx[word])
                    
                    # Map the speaker ID (Privacy Label)
                    # Assumes Google Speech Commands format: e.g., "00b01445_nohash_0.npy"
                    speaker_id = filename.split('_')[0]
                    if speaker_id not in self.speaker_to_idx:
                        self.speaker_to_idx[speaker_id] = speaker_counter
                        speaker_counter += 1
                        
                    self.privacy_labels.append(self.speaker_to_idx[speaker_id])

    def len(self):
        return len(self.file_paths)

    def get(self, idx):
        """Retrieves and normalizes a graph representation at the specified index."""
        point_cloud = np.load(self.file_paths[idx])

        # Min-Max Normalization to bind coordinates and features between [0, 1]
        pc_min = point_cloud.min(axis=0)
        pc_max = point_cloud.max(axis=0)
        denom = (pc_max - pc_min)
        
        # Prevent division by zero on pure silence
        denom[denom == 0] = 1.0
        epsilon = 1e-8
        point_cloud = (point_cloud - pc_min) / (denom + epsilon)
        
        x = torch.tensor(point_cloud, dtype=torch.float)
        y_util = torch.tensor([self.utility_labels[idx]], dtype=torch.long)
        y_priv = torch.tensor([self.privacy_labels[idx]], dtype=torch.long)
        
        data = Data(x=x, y_util=y_util, y_priv=y_priv)
        
        return data

if __name__ == "__main__":
    PROCESSED_DATA_DIR = "./point_clouds_70_full"
    
    if os.path.exists(PROCESSED_DATA_DIR):
        dataset = AudioPointCloudDataset(root_dir=PROCESSED_DATA_DIR)
        print(f"Total point clouds loaded: {len(dataset)}")
        print(f"Unique speakers found: {len(dataset.speaker_to_idx)}")
    else:
        print(f"Error: Directory {PROCESSED_DATA_DIR} not found.")