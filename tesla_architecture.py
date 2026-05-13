import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, TransformerConv, global_max_pool

class AudioTeslaMPNN(torch.nn.Module):
    def __init__(self, num_node_features, num_utility_classes, num_privacy_classes):
        super(AudioTeslaMPNN, self).__init__()
        
        # Spatial Graph Convolutions: Expand the initial 5 features into high-dimensional space
        self.conv1 = GCNConv(num_node_features, 128)
        self.conv2 = GCNConv(128, 256)
        
        # Multi-Head Self-Attention Layer: Dynamically weights important acoustic nodes
        self.attention = TransformerConv(256, 128, heads=8, concat=False)
        
        # Utility Head: Linguistic Command Classification
        self.utility_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3), # Drops 30% of connections during training to prevent overfitting to noise
            nn.Linear(64, num_utility_classes)
        )
        
        # Privacy Head: Biometric Speaker Identification (The Adversary)
        self.privacy_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_privacy_classes)
        )

    def forward(self, x, edge_index, batch):
        """Forward pass defining data flow and graph propagation."""
        # Phase 1: Spatial Message Passing
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        # Phase 2: Attention propagation
        x = self.attention(x, edge_index)
        x = F.relu(x)
        
        # Phase 3: Global graph readout
        # Compresses the variable-length sparse graph into a fixed-size 1D vector
        x_pooled = global_max_pool(x, batch)
        
        # Phase 4: Dual classification outputs
        utility_logits = self.utility_head(x_pooled)
        privacy_logits = self.privacy_head(x_pooled)
        
        return utility_logits, privacy_logits