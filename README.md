# GoNN - Neural Network Library in Go

A from-scratch neural network implementation in Go with backpropagation, gradient descent optimizers, and BLAS-accelerated linear algebra.

## Features

- Neural networks with customizable layer architectures
- ReLU and Softmax activation functions
- Adam and standard gradient descent optimizers
- Full-batch and mini-batch training
- MNIST dataset support
- Optional BLAS acceleration for improved performance

## Performance Optimization

GoNN supports BLAS acceleration through OpenBLAS for significantly improved performance.

### Installing OpenBLAS (macOS)

```bash
brew install openblas
```

### Running with BLAS Acceleration

```bash
# Standard Go implementation (portable but slower)
go run ./cmd/train

# With OpenBLAS acceleration (faster)
go run -tags openblas ./cmd/train
```

The program will print which BLAS implementation is being used at startup.

## Training Examples

### Full-batch training (default)
```bash
go run -tags openblas ./cmd/train
```

### Mini-batch training
```bash
go run -tags openblas ./cmd/train --training-mode=batch --batch-size=100
```

### Custom configuration
```bash
go run -tags openblas ./cmd/train \
  --training-mode=batch \
  --epochs=20 \
  --samples=5000 \
  --learning-rate=0.001 \
  --optimizer=adam
```

## Testing

Run the integration tests to verify everything is working:

```bash
go test ./integration-tests -v
```

## Architecture

- **Neural Network**: Supports multiple hidden layers with configurable activation functions
- **Optimizers**: Adam and standard gradient descent with configurable learning rates
- **Data Loading**: MNIST dataset loader with normalization and one-hot encoding
- **Training**: Both full-batch and mini-batch gradient descent algorithms