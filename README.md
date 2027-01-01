# machine-learning-from-scratch

A small, PyTorch-style neural network library written from scratch in C++17. [Eigen](https://eigen.tuxfamily.org/) is used for matrix storage and operations. The layers, backpropagation, losses, training loop and data loading are implemented by hand.

It supports binary classification, multiclass classification and regression with fully connected networks.

## Features

- **Builder API** to define the data, hyperparameters and architecture in one chain
- **Layers:** fully connected (with bias) and ReLU
- **Outputs and losses:** Softmax + categorical cross-entropy, Sigmoid + binary cross-entropy, linear + mean squared error
- **Training:** mini-batch gradient descent with He weight initialization
- **Data loading:** reads CSV files in pools, so the whole dataset does not have to be held in RAM
- **Safety checks:** a shape check before training, and NaN/Inf detection during training
- **Apple Silicon build** that uses the Accelerate framework

## Quick start

```cpp
ml::Model m = ml::ModelBuilder()
                  .train_dataloader("../assets/multiclass_mnist/mnist_train.csv", 32, 10, 784, 255.0f, 7500)
                  .test_dataloader("../assets/multiclass_mnist/mnist_test.csv", 1, 10, 784, 255.0f, 200)
                  .shuffle()
                  .epoch(100)
                  .learning_rate(1e-2f)
                  .test_interval(5)
                  .LINEAR(784, 256)
                  .RELU()
                  .LINEAR(256, 128)
                  .RELU()
                  .LINEAR(128, 64)
                  .RELU()
                  .LINEAR(64, 10)
                  .SOFTMAX()
                  .CCE();

m.print_architecture();
m.shape_check();
m.train();
```

Edit `main.cpp` to change the model, then rebuild.

## Build and run

The paths in `main.cpp` are relative to the `build/` directory, so run the program from there.

### macOS (Apple Silicon)

Requires CMake 3.14+ and Git. Eigen 3.4.0 is downloaded automatically and the program is linked against Accelerate.

```bash
bash run.sh
```

### Linux

Requires CMake, a C++17 compiler and Eigen 3 (`libeigen3-dev` on Debian/Ubuntu).

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make
./ml
```

On Windows, `CMakeLists.txt` expects Eigen at `C:/eigen-3.4.1/`.

## Data format

Each row of the CSV is one sample: the label first, followed by the features.

```
label,feature_1,feature_2,...,feature_N
```

- **No header row.** Every line is read as a sample.
- All values must be numeric.
- For multiclass problems, labels are integers from `0` to `num_of_classes - 1`.
- For binary problems, labels are `0` or `1`.

The examples expect these files:

```
assets/
├── multiclass_mnist/
│   ├── mnist_train.csv
│   └── mnist_test.csv
└── binary_mnist/
    ├── mnist_train.csv
    └── mnist_test.csv
```

## API

### Data loaders

```cpp
.train_dataloader(filename, batch_size, num_of_classes, num_of_features, normalization_value, num_of_batches_in_pool)
.test_dataloader(filename, batch_size, num_of_classes, num_of_features, normalization_value, num_of_batches_in_pool)
```

| Parameter                | Meaning                                                                           |
| ------------------------ | --------------------------------------------------------------------------------- |
| `filename`               | Path to the CSV file                                                              |
| `batch_size`             | Samples per batch                                                                 |
| `num_of_classes`         | `1` for regression **and** binary classification, otherwise the number of classes |
| `num_of_features`        | Feature columns per row (784 for MNIST)                                           |
| `normalization_value`    | Features are divided by this value if it is greater than 1                        |
| `num_of_batches_in_pool` | Batches loaded into memory at a time                                              |

Both data loaders are required. Call `.shuffle()` after setting both; it shuffles the sample order once, before training.

### Hyperparameters

| Method               | Default | Meaning                                   |
| -------------------- | ------- | ----------------------------------------- |
| `.epoch(n)`          | 10      | Number of training epochs                 |
| `.learning_rate(lr)` | 0.1     | Gradient descent step size                |
| `.test_interval(n)`  | 2       | Evaluate on the test set every `n` epochs |

### Layers and losses

Add `.LINEAR(in, out)` and `.RELU()` layers in order, then end the network with one of these:

| Task       | Ending                            | Reported metrics               |
| ---------- | --------------------------------- | ------------------------------ |
| Multiclass | `.LINEAR(..., C).SOFTMAX().CCE()` | Loss, accuracy                 |
| Binary     | `.LINEAR(..., 1).SIGMOID().BCE()` | Loss, accuracy (threshold 0.5) |
| Regression | `.LINEAR(..., 1).MSE()`           | RMSE                           |

`SOFTMAX()` and `SIGMOID()` are output layers only: their backward pass assumes the matching loss comes right after. Do not use them as hidden activations.

## Results

All runs used MNIST (60,000 training and 10,000 test images), a `784 → 256 → 128 → 64 → out` network with ReLU, batch size 32, features divided by 255, and 100 epochs. Values below are on the test set after the final epoch.

| Task                     | Learning rate | Test accuracy | Test loss / RMSE |
| ------------------------ | ------------- | ------------- | ---------------- |
| Multiclass (10 digits)   | 1e-2          | **97.98%**    | loss 0.101       |
| Multiclass (10 digits)   | 1e-5          | 79.15%        | loss 0.917       |
| Binary (2 classes)       | 1e-2          | **98.02%**    | loss 0.115       |
| Binary (2 classes)       | 1e-5          | 81.18%        | loss 0.452       |
| Regression (digit value) | 1e-2          | n/a           | RMSE 0.645       |
| Regression (digit value) | 1e-6          | n/a           | RMSE 2.085       |

The regression task predicts the digit as a number. It is there to test the MSE path, not as a good way to classify digits.

### Observations

- **Low learning rates were still improving at epoch 100**, so those runs had not converged.
- **Higher learning rates overfit.** Multiclass test loss was lowest around epoch 30 (0.085) and binary around epoch 10 (0.075), then rose while training loss kept falling. Accuracy stayed roughly flat.
- **Regression shows the same gap:** final training RMSE was 0.10, against 0.645 on the test set.

## Project structure

```
├── main.cpp            # model definition and entry point
├── CMakeLists.txt
├── run.sh              # native build and run
└── src/
    ├── Model.h/.cpp        # builder, training and testing loops
    ├── Card.h/.cpp         # layers and losses ("cards")
    ├── Dataloader.h/.cpp   # pooled CSV loading and batching
    ├── Batch.h             # data passed between layers
    └── Optimizer.h/.cpp    # optimizer interface (placeholder)
```

## Current limitations

- Fully connected networks only, running on the CPU
- Plain gradient descent only; the `SGD` and `ADAM` classes are placeholders that have not been implemented yet
- `LEAKYRELU()` has no backward pass yet, so it should not be used for training
- Trained weights cannot be saved or loaded    

These limitations are somewhat of an open door for the future. They will be implemented when the project is expanded.  

