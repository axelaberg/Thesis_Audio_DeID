import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch.utils.data import random_split
from torch_geometric.nn import knn_graph
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import os

from dataset_loader import AudioPointCloudDataset
from tesla_architecture import AudioTeslaMPNN

# To reproduce Table 1 variance, manually execute this script using seeds: 42, 43, 44, 45.
torch.manual_seed(42)

# --- Configuration ---
RUN_MODE = 'FULL' 
SPARSITY = 70      

def evaluate_and_plot(model, test_loader, device, dataset):
    """Executes formal evaluation on the validation set and generates a confusion matrix."""
    print("Starting formal evaluation (10-word benchmark)")
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            
            # Generate the K-NN edges for the unseen test batch
            edge_index = knn_graph(batch.x[:, :4], k=4, batch=batch.batch)
            
            out_util, _ = model(batch.x, edge_index, batch.batch)
            pred_util = out_util.argmax(dim=1)
            
            all_preds.extend(pred_util.cpu().numpy())
            all_labels.extend(batch.y_util.view(-1).cpu().numpy())
            
    # Calculate global utility accuracy
    correct_predictions = sum(p == l for p, l in zip(all_preds, all_labels))
    actual_accuracy = (correct_predictions / len(all_labels)) * 100
    
    print(f"Final Test Utility Accuracy: {actual_accuracy:.2f}%")
    
    print("Generating confusion matrix graphic...")
    real_cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(10, 8))
    classes = dataset.target_words 
    
    sns.heatmap(real_cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Number of Predictions'})

    plt.title(f'AudioTeslaMPNN Confusion Matrix\nOverall Accuracy: {actual_accuracy:.2f}%', fontsize=14, pad=15)
    plt.ylabel('True Spoken Word', fontsize=12)
    plt.xlabel('Predicted Word', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    file_name = 'real_confusion_matrix.png'
    plt.savefig(file_name, dpi=300)
    print("SUCCESS: Evaluation Complete!")
    print(f"Saved output as: {file_name}")

def train_model():
    DATA_DIR = f"./point_clouds_{SPARSITY}_full"
    
    if not os.path.exists(DATA_DIR):
        print(f"Error: Directory {DATA_DIR} not found.")
        return
    
    BATCH_SIZE = 32
    EPOCHS = 20 if RUN_MODE == 'FULL' else 10
    LEARNING_RATE = 0.001
    
    # Initialize the compute device (cpu since my gpu is too old for this PyTorch version) 
    # use the following line if you have a more modern system
    # device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device('cpu')
    
    if RUN_MODE == 'BINARY':
        benchmark_words = ['yes', 'no']
        file_prefix = f'run_binary_{SPARSITY}'
    else:
        benchmark_words = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
        file_prefix = f'run_full_{SPARSITY}'
        
    dataset = AudioPointCloudDataset(root_dir=DATA_DIR, target_words=benchmark_words)
    
    num_node_features = 5
    num_utility_classes = len(dataset.word_to_idx)
    num_privacy_classes = len(dataset.speaker_to_idx)
    
    # Split dataset into Training (80%) and Testing (20%) partitions
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    
    # PyTorch Geometric DataLoaders automatically handle the complex graph batching
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = AudioTeslaMPNN(num_node_features, num_utility_classes, num_privacy_classes).to(device)
    criterion_utility = nn.CrossEntropyLoss()
    criterion_privacy = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
   
    history_utility = []
    history_privacy = []

    print("Starting Training...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = correct_util = correct_priv = total_samples = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            # Dynamically calculate K-Nearest Neighbors based on spatial proximity
            edge_index = knn_graph(batch.x[:, :4], k=4, batch=batch.batch)
            out_util, out_priv = model(batch.x, edge_index, batch.batch)
            
            loss_util = criterion_utility(out_util, batch.y_util.view(-1))
            loss_priv = criterion_privacy(out_priv, batch.y_priv.view(-1))
            
            # Combine losses to optimize the network for both tasks simultaneously
            loss = loss_util + loss_priv
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * batch.num_graphs
            
            pred_util = out_util.argmax(dim=1)
            pred_priv = out_priv.argmax(dim=1)
            
            correct_util += int((pred_util == batch.y_util.view(-1)).sum())
            correct_priv += int((pred_priv == batch.y_priv.view(-1)).sum())
            total_samples += batch.num_graphs
            
        # Calculate final metrics for the epoch
        train_util_acc = correct_util / total_samples
        train_priv_acc = correct_priv / total_samples
        avg_loss = total_loss / total_samples
        
        history_utility.append(train_util_acc)
        history_privacy.append(train_priv_acc)
        
        # --- RESTORED PRINT STATEMENT ---
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Loss: {avg_loss:.4f} | "
              f"Utility Acc: {train_util_acc:.4f} | Privacy Acc: {train_priv_acc:.4f}")

    print("Training Complete.")

    np.save(f'{file_prefix}_utility.npy', history_utility)
    np.save(f'{file_prefix}_privacy.npy', history_privacy)
    
    if RUN_MODE == 'FULL':
        evaluate_and_plot(model, test_loader, device, dataset)

if __name__ == '__main__':
    train_model()