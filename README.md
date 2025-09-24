# Code for the paper "Making Clustering-based Decentralized Federated Learning Work for Heterogeneous and Sparse Networks"

- Python 3.11.11 (Recommended)
  - jupyter, tensorflow_cpu (2.18.1), matplotlib (3.10.0), scipy (1.15.3), scikit-learn (1.6.1), seaborn (0.13.2), torchvision (0.20.1), torch (2.5.1), numpy (2.0.1), ipyparallel (8.6.1), flwr_datasets

- To run notebooks in the background (e.g. inside a tmux session), go to the selected dataset folder and run:

  ```python3.11 -m nbconvert --to notebook --execute result_file --allow-errors --output result_file_1```

- To run the FedSPD baseline, follow their instructions inside the 'fedspd' folder or run the experiments with our given parameters in their original repository
