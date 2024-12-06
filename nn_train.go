package gonn

import (
	"fmt"
	"time"

	"gonum.org/v1/gonum/mat"
)

// func (nn *NeuralNetwork) Train(
// 	trainImages [][]float64,
// 	trainLabels [][]float64,
// 	learningRate float64,
// 	epochs int,
// ) {
// 	for epoch := 0; epoch < epochs; epoch++ {
// 		for i := range trainImages {
// 			input := trainImages[i]
// 			expected := trainLabels[i]

// 			// Forward pass
// 			forwardResult := nn.FeedForwardWithCapture(input)
// 			zs := forwardResult.Zs
// 			as := forwardResult.As
// 			pred := as[len(as)-1]

// 			// Compute delta for the output layer
// 			delta := make([]float64, len(pred))
// 			for j := range pred {
// 				delta[j] = pred[j] - expected[j]
// 			}

// 			// Backpropagation
// 			for l := len(nn.Layers) - 1; l >= 0; l-- {
// 				grad := delta

// 				// Update weights using the standalone function
// 				UpdateWeights(&nn.Weights[l], learningRate, grad, as[l])

// 				// Update biases
// 				for j := range nn.Biases[l] {
// 					nn.Biases[l][j] -= learningRate * grad[j]
// 				}

// 				// Compute delta for the next layer (if not the input layer)
// 				if l > 0 {
// 					newDelta := make([]float64, len(nn.Weights[l-1].data))
// 					for k := range newDelta { // Iterate over neurons in the previous layer
// 						sum := float64(0.0)
// 						for j := range nn.Weights[l].data { // Iterate over neurons in the current layer
// 							sum += nn.Weights[l].data[j][k] * grad[j] // W[l]_{jk} * \delta[l]_j
// 						}
// 						// Check if the activation function implements ActivationDifferentiator
// 						if differentiator, ok := nn.Layers[l-1].ActivationFunction.(ActivationDifferentiator); ok {
// 							sum *= differentiator.Derivative(zs[l-1])[k] // \delta[l-1]_k = sum * \sigma'[l-1]_k
// 						}
// 						newDelta[k] = sum
// 					}
// 					delta = newDelta
// 				}
// 			}
// 		}
// 		if epoch % 10 == 0 {
// 			fmt.Printf("Epoch %d complete\n", epoch+1)
// 		}
// 	}
// }

// func (nn *NeuralNetwork) Train(trainImages, trainLabels [][]float64, epochs int) {
// 	for epoch := 0; epoch < epochs; epoch++ {
// 		for i := range trainImages {
// 			input := trainImages[i]
// 			expected := trainLabels[i]

// 			// Forward pass with capture
// 			result := nn.FeedForwardWithCapture(input)

// 			// Compute output layer error
// 			outputLayerIndex := len(nn.Layers) - 1
// 			outputError := make([]float64, nn.Layers[outputLayerIndex].Size)
// 			for j := range outputError {
// 				outputError[j] = result.As[outputLayerIndex+1][j] - expected[j]
// 			}

// 			// Backpropagation
// 			delta := outputError
// 			gradWeights := make([][][]float64, len(nn.Weights))
// 			gradBiases := make([][]float64, len(nn.Biases))
// 			for l := range nn.Weights {
// 				gradWeights[l] = make([][]float64, nn.Weights[l].rows)
// 				for i := range nn.Weights[l].data {
// 					gradWeights[l][i] = make([]float64, nn.Weights[l].cols)
// 				}
// 			}
// 			for l := range nn.Biases {
// 				gradBiases[l] = make([]float64, len(nn.Biases[l]))
// 			}

// 			for l := outputLayerIndex; l >= 0; l-- {
// 				for j := range gradBiases[l] {
// 					gradBiases[l][j] = delta[j]
// 				}
// 				for j := range gradWeights[l] {
// 					for k := range gradWeights[l][j] {
// 						gradWeights[l][j][k] = delta[j] * result.As[l][k]
// 					}
// 				}

// 				if l > 0 {
// 					prevDelta := make([]float64, nn.Layers[l-1].Size)
// 					for j := range prevDelta {
// 						for k := range nn.Weights[l].data {
// 							prevDelta[j] += nn.Weights[l].data[k][j] * delta[k]
// 						}
// 					}
// 					delta = prevDelta
// 				}
// 			}

// 			// Update weights and biases using the optimizer
// 			nn.Optimizer.UpdateWeights(nn, gradWeights)
// 			nn.Optimizer.UpdateBiases(nn, gradBiases)
// 		}
// 		if epoch%10 == 0 {
// 			fmt.Printf("Epoch %d complete\n", epoch+1)
// 		}
// 	}
// }

func (nn *NeuralNetwork) Train(trainImages, trainLabels []*mat.VecDense, epochs int) {
	t := time.Now()
	for epoch := 0; epoch < epochs; epoch++ {
		tEpoch := time.Now()
		nn.trainEpoch(trainImages, trainLabels)
		fmt.Printf("Epoch %d completed in %v\n", epoch+1, time.Since(tEpoch))
	}
	fmt.Printf("training complete: %d epochs in %v\n", epochs, time.Since(t))
}

// orig
// func (nn *NeuralNetwork) trainEpoch(trainImages, trainLabels [][]float64) {
// 	for i := range trainImages {
// 		input := trainImages[i]
// 		expected := trainLabels[i]

// 		// Forward pass with capture
// 		result := nn.FeedForwardWithCapture(input)

// 		// Compute output layer error
// 		outputLayerIndex := len(nn.Layers) - 1
// 		outputError := make([]float64, nn.Layers[outputLayerIndex].Size)
// 		for j := range outputError {
// 			outputError[j] = result.As[outputLayerIndex+1][j] - expected[j]
// 		}

// 		// Backpropagation
// 		delta := outputError
// 		gradWeights := make([]*Matrix, len(nn.Weights))
// 		gradBiases := make([][]float64, len(nn.Biases))
// 		for l := range nn.Weights {
// 			gradWeights[l] = NewMatrix(nn.Weights[l].rows, nn.Weights[l].cols)
// 		}
// 		for l := range nn.Biases {
// 			gradBiases[l] = make([]float64, len(nn.Biases[l]))
// 		}

// 		for l := outputLayerIndex; l >= 0; l-- {
// 			for j := range gradBiases[l] {
// 				gradBiases[l][j] = delta[j]
// 			}
// 			for j := 0; j < gradWeights[l].rows; j++ {
// 				for k := 0; k < gradWeights[l].cols; k++ {
// 					gradWeights[l].Set(j, k, delta[j]*result.As[l][k])
// 				}
// 			}

// 			if l > 0 {
// 				prevDelta := make([]float64, nn.Layers[l-1].Size)
// 				weightsTransposed := nn.Weights[l].Transpose()
// 				transposedVector, err := weightsTransposed.MultiplyVector(delta)
// 				if err != nil {
// 					panic(err) // Handle the error appropriately in production code
// 				}
// 				for j := range prevDelta {
// 					prevDelta[j] = transposedVector[j]
// 				}
// 				delta = prevDelta
// 			}
// 		}

// 		if nn.Optimizer != nil {
// 			// Get new weights and biases using the optimizer
// 			newWeights, newBiases := nn.Optimizer.UpdateWeightsAndBiases(nn.Weights, nn.Biases, gradWeights, gradBiases)

// 			// Update the network's weights and biases with mutex protection
// 			nn.mu.Lock() // I may not even need this now
// 			nn.Weights = newWeights
// 			nn.Biases = newBiases
// 			nn.mu.Unlock()
// 		} else if nn.MutOptimizer != nil {
// 			// Update weights and biases using the optimizer
// 			nn.mu.Lock()
// 			nn.MutOptimizer.UpdateWeightsAndBiases(nn, gradWeights, gradBiases)
// 			nn.mu.Unlock()
// 		}
// 	}
// }

// trainEpoch applies the gradients immediately after each training example.
// This method performs the forward pass, computes the gradients using backpropagation,
// and updates the weights and biases for each training example individually.
func (nn *NeuralNetwork) trainEpoch(trainImages, trainLabels []*mat.VecDense) {
	// Allocate memory for gradients once
	gradWeights := make([]*mat.Dense, len(nn.Weights))
	gradBiases := make([]*mat.VecDense, len(nn.Biases))
	for l := range nn.Weights {
		gradWeights[l] = mat.NewDense(nn.Weights[l].RawMatrix().Rows, nn.Weights[l].RawMatrix().Cols, nil)
	}
	for l := range nn.Biases {
		gradBiases[l] = mat.NewVecDense(nn.Biases[l].Len(), nil)
	}

	for i := range trainImages {
		input := trainImages[i]
		expected := trainLabels[i]

		// Forward pass with capture
		result := nn.FeedForwardWithCapture(input)

		// Compute output layer error
		outputLayerIndex := len(nn.Layers) - 1
		outputError := mat.NewVecDense(nn.Layers[outputLayerIndex].Size, nil)
		outputError.SubVec(result.As[outputLayerIndex+1], expected)

		// Backpropagation
		delta := outputError
		for l := range nn.Weights {
			gradWeights[l].Zero() // Clear previous gradients
		}
		for l := range nn.Biases {
			gradBiases[l].Zero() // Clear previous gradients
		}

		for l := outputLayerIndex; l >= 0; l-- {
			// Copy delta to gradBiases[l], as the gradient for biases is the same as the delta
			gradBiases[l].CopyVec(delta)

			// Compute gradient of weights using outer product
			gradWeights[l].Outer(1, delta, result.As[l])

			if l > 0 {
				// Allocate prevDelta with the correct size for the previous layer
				prevDelta := mat.NewVecDense(nn.Layers[l-1].Size, nil)
				weightsTransposed := nn.Weights[l].T()
				prevDelta.MulVec(weightsTransposed, delta)
				delta = prevDelta
			}
		}

		if nn.Optimizer != nil {
			// Get new weights and biases using the optimizer
			newWeights, newBiases := nn.Optimizer.UpdateWeightsAndBiases(nn.Weights, nn.Biases, gradWeights, gradBiases)

			// Update the network's weights and biases with mutex protection
			nn.mu.Lock() // This may not be needed now
			nn.Weights = newWeights
			nn.Biases = newBiases
			nn.mu.Unlock()
		} else if nn.MutOptimizer != nil {
			// Update weights and biases using the optimizer
			nn.mu.Lock()
			nn.MutOptimizer.UpdateWeightsAndBiases(nn, gradWeights, gradBiases)
			nn.mu.Unlock()
		}
	}
}

// trainEpochBatch accumulates gradients over a mini-batch and applies them only once after averaging.
// This method performs the forward pass, computes the gradients using backpropagation,
// accumulates the gradients for each mini-batch, averages them, and then updates the weights and biases.
func (nn *NeuralNetwork) trainEpochBatch(miniBatchImages, miniBatchLabels []*mat.VecDense) {
	// Allocate memory for accumulated gradients
	gradWeights := make([]*mat.Dense, len(nn.Weights))
	gradBiases := make([]*mat.VecDense, len(nn.Biases))
	for l := range nn.Weights {
		gradWeights[l] = mat.NewDense(nn.Weights[l].RawMatrix().Rows, nn.Weights[l].RawMatrix().Cols, nil)
	}
	for l := range nn.Biases {
		gradBiases[l] = mat.NewVecDense(nn.Biases[l].Len(), nil)
	}

	batchSize := float64(len(miniBatchImages))

	for i := range miniBatchImages {
		input := miniBatchImages[i]
		expected := miniBatchLabels[i]

		// Forward pass with capture
		result := nn.FeedForwardWithCapture(input)

		// Compute output layer error
		outputLayerIndex := len(nn.Layers) - 1
		outputError := mat.NewVecDense(nn.Layers[outputLayerIndex].Size, nil)
		outputError.SubVec(result.As[outputLayerIndex+1], expected)

		// Backpropagation
		delta := outputError

		for l := outputLayerIndex; l >= 0; l-- {
			gradBiases[l].AddVec(gradBiases[l], delta)

			tempGradWeights := mat.NewDense(nn.Weights[l].RawMatrix().Rows, nn.Weights[l].RawMatrix().Cols, nil)
			tempGradWeights.Outer(1, delta, result.As[l])
			gradWeights[l].Add(gradWeights[l], tempGradWeights)

			if l > 0 {
				prevDelta := mat.NewVecDense(nn.Layers[l-1].Size, nil)
				weightsTransposed := nn.Weights[l].T()
				prevDelta.MulVec(weightsTransposed, delta)
				delta = prevDelta
			}
		}
	}

	// Average gradients by dividing by the batch size
	for l := range gradWeights {
		gradWeights[l].Scale(1/batchSize, gradWeights[l])
	}
	for l := range gradBiases {
		gradBiases[l].ScaleVec(1/batchSize, gradBiases[l])
	}

	if nn.Optimizer != nil {
		newWeights, newBiases := nn.Optimizer.UpdateWeightsAndBiases(nn.Weights, nn.Biases, gradWeights, gradBiases)
		nn.mu.Lock()
		nn.Weights = newWeights
		nn.Biases = newBiases
		nn.mu.Unlock()
	} else if nn.MutOptimizer != nil {
		nn.mu.Lock()
		nn.MutOptimizer.UpdateWeightsAndBiases(nn, gradWeights, gradBiases)
		nn.mu.Unlock()
	}
}
