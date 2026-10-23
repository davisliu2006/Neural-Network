# Neural Network

This project implements a feed-forward neural network from scratch in C++ using gradient descent.

## Structure

`lin_alg` — A basic linear algebra library

- Operations are accelerated using OpenMP
- `matrix_view` supports viewing transformed matricies without materializing memory

`neural` — Core neural network

- Supports batched computation and training
- `TrainableNetwork` is the network type used for training

`test` — Tests

- Integration (`integration/`) + unit (everything else)

## Scripts

```sh
scripts/run_unit  # run unit tests (Powershell)
source scripts/run_unit.sh  # run unit tests (bash)
scripts/run_integration <name>  # run integration test (Powershell)
source scripts/run_integration <name>  # run integration test (bash)

# MNIST .idx files are sourced from Azure Open Datasets
scripts/download_mnist  # download MNIST dataset (Powershell)
source scripts/download_mnist.sh  # download MNIST dataset (bash)
```

## Integration Tests

`mnist` — Train MNIST on small dataset

`mnist_large` — Train MNIST on large dataset