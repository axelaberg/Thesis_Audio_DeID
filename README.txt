================================================================================
README: Audio De-Identification Using Graph Convolutional Neural Networks
================================================================================

This repository contains the code for transforming 1D audio signals into 
sparse 3D point clouds and evaluating them using the AudioTeslaMPNN model 
(a Message Passing Neural Network) to analyze the privacy-utility trade-off.

--------------------------------------------------------------------------------
1. PREREQUISITES & SETUP
--------------------------------------------------------------------------------
Ensure you have Python 3.10+ installed. You will need the following libraries:
- torch (PyTorch)
- torch_geometric (PyTorch Geometric)
- librosa
- numpy
- matplotlib
- seaborn
- scikit-learn

You can install the primary dependencies via pip:
pip install torch torchvision torchaudio
pip install torch_geometric librosa matplotlib seaborn scikit-learn

Data Setup:
Download the Google Speech Commands dataset and extract it into a folder named 
"./archive" in the root directory. The subfolders should be named after the 
words (e.g., "./archive/yes/", "./archive/no/", etc.).

--------------------------------------------------------------------------------
2. EXECUTION WORKFLOW
--------------------------------------------------------------------------------
To replicate the thesis results, execute the scripts in the following order:

STEP 1: Generate Sparse Point Clouds
------------------------------------
Run `generate_point_clouds.py` to convert the raw .wav files into sparse 
.npy point clouds. 
Command: python generate_point_clouds.py

STEP 2: Train and Evaluate the Model
------------------------------------
Run `train.py` to load the generated point clouds, train the AudioTeslaMPNN, 
and evaluate its performance on both Utility (Word Recognition) and 
Privacy (Speaker Identification).
Command: python train.py

STEP 3: Generate Visualizations (Optional)
------------------------------------------
After training or data generation, you can run the plotting scripts to 
generate the thesis figures:
- python plot_spectrograms.py  -> Creates 'spectrogram_comparison.png'
- python plot_3d_scatter.py    -> Creates 'normalization_scatter_3d.png'
- python plot_results.py       -> Creates 'tradeoff_results_fully_automated.png'

--------------------------------------------------------------------------------
3. KEY VARIABLES TO CHANGE FOR DESIRED RESULTS
--------------------------------------------------------------------------------
To run different experiments, modify the global variables at the bottom of 
the respective scripts (usually under the `if __name__ == "__main__":` block).

A) Testing Different Sparsity Levels (The Pareto Frontier)
To test how much data you can delete before losing word recognition:
1. In `generate_point_clouds.py`, change `SPARSITY_PERCENTILE`. 
   (e.g., set to 70, 80, or 90). Run the script. This creates a new folder 
   like `./point_clouds_80_full`.
2. In `train.py`, change `SPARSITY` to match the number you just generated 
   (e.g., set to 80).
3. Run `train.py`. It will output the accuracy and save the history arrays 
   (e.g., `run_binary_80_utility.npy`).
4. Repeat for 70, 80, and 90, then run `plot_results.py` to see the trade-off graph.

B) Switching Between Binary and Full 10-Word Benchmarks
In `train.py`, change the `RUN_MODE` variable:
- RUN_MODE = 'BINARY' : Trains only on 'yes' and 'no'. Used to map the 
                        baseline Pareto frontier.
- RUN_MODE = 'FULL'   : Trains on the full 10-word benchmark ('yes', 'no', 
                        'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go'). 
                        This mode also automatically evaluates the test set 
                        and generates the confusion matrix graphic.

C) Tweaking Neural Network Hyperparameters
In `train.py`, inside the `train_model()` function, you can adjust:
- BATCH_SIZE = 32     : Increase for smoother gradients, decrease if out of memory.
- EPOCHS = 20         : Adjust training duration.
- LEARNING_RATE = 0.001 : Change the Adam optimizer learning step.

D) Visualizing Specific Audio Files
- In `plot_spectrograms.py`, change `SAMPLE_FILE` to point to a specific 
  raw .wav file you want to visualize as a dense vs. sparse spectrogram.
- In `plot_3d_scatter.py`, change `SAMPLE_FILE` to point to a specific 
  .npy file you generated to see how the Min-Max normalization bounded the 
  data to a 1x1x1 cube.

--------------------------------------------------------------------------------
4. TROUBLESHOOTING
--------------------------------------------------------------------------------
- "Directory not found": Ensure the `RAW_DATA_DIR` in `generate_point_clouds.py` 
  points to your downloaded dataset.
- "Baseline 70% data missing" when plotting: You must run `train.py` with 
  SPARSITY = 70, 80, and 90 (in BINARY mode) before `plot_results.py` can 
  stitch the trade-off graph together.