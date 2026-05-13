import matplotlib.pyplot as plt
import numpy as np
import os

def load_run_data(sparsity_level):
    """Loads utility and privacy evaluation arrays for a given sparsity configuration."""
    util_file = f'run_binary_{sparsity_level}_utility.npy'
    priv_file = f'run_binary_{sparsity_level}_privacy.npy'
    
    if os.path.exists(util_file) and os.path.exists(priv_file):
        return np.load(util_file), np.load(priv_file)
    else:
        return [], []

# Load model evaluation arrays from disk
util_90, priv_90 = load_run_data(90)
util_80, priv_80 = load_run_data(80)
util_70, priv_70 = load_run_data(70)

if len(util_70) == 0:
    print("Error: Baseline 70% data missing. Execute train.py prior to plotting.")
    exit()
    
# Dynamically generate the X-axis based on the length of the data arrays
epochs = np.arange(1, len(util_70) + 1)

fig, ax1 = plt.subplots(figsize=(10, 6))

# Plot Utility on the primary (left) Y-axis
color = 'tab:blue'
ax1.set_xlabel('Training Epochs')
ax1.set_ylabel('Utility Accuracy (Word Recognition)', color=color)

if len(util_90) > 0:
    ax1.plot(epochs, util_90, color='lightblue', linestyle=':', label='Utility (90% Sparsity)')
if len(util_80) > 0:
    ax1.plot(epochs, util_80, color='cornflowerblue', linestyle='--', label='Utility (80% Sparsity)')
if len(util_70) > 0:
    ax1.plot(epochs, util_70, color=color, linewidth=2, label='Utility (70% Sparsity)')

ax1.tick_params(axis='y', labelcolor=color)
ax1.set_ylim([0.4, 1.0])

# Create a secondary (right) Y-axis for Privacy Risk
ax2 = ax1.twinx()  
color = 'tab:red'
ax2.set_ylabel('Privacy Risk (Attacker Accuracy)', color=color)  

if len(priv_90) > 0:
    ax2.plot(epochs, priv_90, color='lightpink', linestyle=':', label='Attacker (90% Sparsity)')
if len(priv_80) > 0:
    ax2.plot(epochs, priv_80, color='lightcoral', linestyle='--', label='Attacker (80% Sparsity)')
if len(priv_70) > 0:
    ax2.plot(epochs, priv_70, color=color, linewidth=2, label='Attacker (70% Sparsity)')

ax2.tick_params(axis='y', labelcolor=color)
ax2.set_ylim([0.0, 0.05])

plt.title('Privacy vs. Utility Trade-off in Audio Point Clouds')
fig.tight_layout()

# Combine handles and labels from both axes to generate a single, unified legend
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='center left')

# Save the image
plt.savefig('tradeoff_results_fully_automated.png', dpi=300)

print("SUCCESS: Trade-off Plotting Complete!")
print("Saved output as: tradeoff_results_fully_automated.png")