package gonn

import (
	"fmt"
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

func (nn *NeuralNetwork) Train(trainImages, trainLabels [][]float64, epochs int) {
	for epoch := 0; epoch < epochs; epoch++ {
		nn.trainEpoch(trainImages, trainLabels)
		fmt.Printf("Epoch %d complete\n", epoch+1)
		// if epoch%10 == 0 {
		// 	fmt.Printf("Epoch %d complete\n", epoch+1)
		// }
	}
}

func (nn *NeuralNetwork) trainEpoch(trainImages, trainLabels [][]float64) {
	for i := range trainImages {
		input := trainImages[i]
		expected := trainLabels[i]

		// Forward pass with capture
		result := nn.FeedForwardWithCapture(input)

		// Compute output layer error
		outputLayerIndex := len(nn.Layers) - 1
		outputError := make([]float64, nn.Layers[outputLayerIndex].Size)
		for j := range outputError {
			outputError[j] = result.As[outputLayerIndex+1][j] - expected[j]
		}

		// Backpropagation
		delta := outputError
		gradWeights := make([]*Matrix, len(nn.Weights))
		gradBiases := make([][]float64, len(nn.Biases))
		for l := range nn.Weights {
			gradWeights[l] = NewMatrix(nn.Weights[l].rows, nn.Weights[l].cols)
		}
		for l := range nn.Biases {
			gradBiases[l] = make([]float64, len(nn.Biases[l]))
		}

		for l := outputLayerIndex; l >= 0; l-- {
			for j := range gradBiases[l] {
				gradBiases[l][j] = delta[j]
			}
			for j := 0; j < gradWeights[l].rows; j++ {
				for k := 0; k < gradWeights[l].cols; k++ {
					gradWeights[l].Set(j, k, delta[j]*result.As[l][k])
				}
			}

			if l > 0 {
				prevDelta := make([]float64, nn.Layers[l-1].Size)
				weightsTransposed := nn.Weights[l].Transpose()
				transposedVector, err := weightsTransposed.MultiplyVector(delta)
				if err != nil {
					panic(err) // Handle the error appropriately in production code
				}
				for j := range prevDelta {
					prevDelta[j] = transposedVector[j]
				}
				delta = prevDelta
			}
		}

		if nn.Optimizer != nil {
			// Get new weights and biases using the optimizer
			newWeights, newBiases := nn.Optimizer.UpdateWeightsAndBiases(nn.Weights, nn.Biases, gradWeights, gradBiases)

			// Update the network's weights and biases with mutex protection
			nn.mu.Lock() // I may not even need this now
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
// 		gradWeights := make([][][]float64, len(nn.Weights))
// 		gradBiases := make([][]float64, len(nn.Biases))
// 		for l := range nn.Weights {
// 			gradWeights[l] = make([][]float64, nn.Weights[l].rows)
// 			for i := range nn.Weights[l].data {
// 				gradWeights[l][i] = make([]float64, nn.Weights[l].cols)
// 			}
// 		}
// 		for l := range nn.Biases {
// 			gradBiases[l] = make([]float64, len(nn.Biases[l]))
// 		}

// 		for l := outputLayerIndex; l >= 0; l-- {
// 			for j := range gradBiases[l] {
// 				gradBiases[l][j] = delta[j]
// 			}
// 			for j := range gradWeights[l] {
// 				for k := range gradWeights[l][j] {
// 					gradWeights[l][j][k] = delta[j] * result.As[l][k]
// 				}
// 			}

// 			if l > 0 {
// 				prevDelta := make([]float64, nn.Layers[l-1].Size)
// 				for j := range prevDelta {
// 					for k := range nn.Weights[l].data {
// 						prevDelta[j] += nn.Weights[l].data[k][j] * delta[k]
// 					}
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
