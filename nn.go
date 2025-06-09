package gonn

import (
	"fmt"
	"math"
	"math/rand/v2"
)

type NeuralNetwork struct {
	// InputSize is the size of (num neurons in) the input layer
	InputSize    int
	Layers       []LayerInfo
	Weights      []Matrix
	Biases       [][]float32
	MutOptimizer MutOptimizer
	Optimizer    Optimizer
}

type LayerInfo struct {
	Size int
	// Activator is nil for the input (0th) layer
	ActivationFunction Activator
}

type Coster interface {
	Cost(yTrue, yPred []float32) float32
	// CostDerivative(yTrue, yPred []float32) []float32
}

// NewNeuralNetwork creates a new NeuralNetwork
func NewNeuralNetwork(inputSize int, hiddenLayers []LayerInfo, outputLayer LayerInfo, initBiases bool) *NeuralNetwork {
	nn := &NeuralNetwork{
		InputSize: inputSize,
		Layers:    append(hiddenLayers, outputLayer),
	}

	// Initialize weights and biases
	nn.initializeWeightsAndBiases(initBiases)

	return nn
}

// Initialize weights and biases with Xavier initialization for weights
// and optional initialization for biases
func (nn *NeuralNetwork) initializeWeightsAndBiases(initBiases bool) {
	nn.Weights = make([]Matrix, len(nn.Layers))
	nn.Biases = make([][]float32, len(nn.Layers))

	for l := 0; l < len(nn.Layers); l++ {
		// Determine the size of the previous layer
		previousSize := nn.InputSize
		if l > 0 {
			previousSize = nn.Layers[l-1].Size
		}

		// Initialize weight matrix for the current layer
		rows := nn.Layers[l].Size
		cols := previousSize
		nn.Weights[l] = Matrix{
			data: make([][]float32, rows),
			rows: rows,
			cols: cols,
		}
		for i := range nn.Weights[l].data {
			nn.Weights[l].data[i] = make([]float32, cols)
			for j := range nn.Weights[l].data[i] {
				// Xavier initialization: Weights are initialized to small random values
				// scaled by the inverse of the square root of the number of neurons in the previous layer.
				// This helps maintain the variance of activations and gradients, promoting stable training.
				nn.Weights[l].data[i][j] = rand.Float32()*2/float32(previousSize) - 1/float32(previousSize)
			}
		}

		// Initialize bias vector for the current layer
		nn.Biases[l] = make([]float32, nn.Layers[l].Size)
		if initBiases {
			for i := range nn.Biases[l] {
				nn.Biases[l][i] = rand.Float32() * 0.01 // Small random values
			}
		}
	}
}

func clipValue(v float32) float32 {
	const maxFloat32 = 3.402823466e+38  // Maximum positive value for a float32
	const minFloat32 = -3.402823466e+38 // Minimum negative value for a float32

	if math.IsNaN(float64(v)) {
		return 0
	}
	if math.IsInf(float64(v), 1) {
		return maxFloat32
	}
	if math.IsInf(float64(v), -1) {
		return minFloat32
	}
	return v
}

func (nn *NeuralNetwork) FeedForward(input []float32) []float32 {
	a := input
	for l := range nn.Layers {
		z := nn.computeZ(a, nn.Weights[l], nn.Biases[l])
		a = nn.Layers[l].ActivationFunction.Activate(z)
		for i := range a {
			a[i] = clipValue(a[i]) // Clip the activation values
		}
	}
	return a
}

func (nn *NeuralNetwork) computeZ(a []float32, weights Matrix, biases []float32) []float32 {
	weightedInput := make([]float32, weights.rows)
	for i := 0; i < weights.rows; i++ {
		for j := 0; j < weights.cols; j++ {
			weightedInput[i] += weights.data[i][j] * a[j]
		}
		weightedInput[i] += biases[i]
		weightedInput[i] = clipValue(weightedInput[i]) // Clip the weighted input value
	}
	return weightedInput
}

func (nn *NeuralNetwork) isOutputLayer(l int) bool {
	return l == len(nn.Weights)-1
}

type ForwardResult struct {
	Zs [][]float32
	As [][]float32
}

func (nn *NeuralNetwork) FeedForwardWithCapture(input []float32) ForwardResult {
	a := input
	zs := make([][]float32, len(nn.Layers))
	as := make([][]float32, len(nn.Layers)+1)
	as[0] = input

	for l := range nn.Layers {
		z := nn.computeZ(a, nn.Weights[l], nn.Biases[l])
		a = nn.Layers[l].ActivationFunction.Activate(z)
		for i := range a {
			a[i] = clipValue(a[i])
		}
		zs[l] = z
		as[l+1] = a
	}

	return ForwardResult{Zs: zs, As: as}
}

// ValidationData holds validation dataset (can be empty to skip validation).
type ValidationData struct {
	Images [][]float32
	Labels [][]float32
}

// IsEmpty returns true if validation data is not provided
func (vd ValidationData) IsEmpty() bool {
	return len(vd.Images) == 0 || len(vd.Labels) == 0
}

func UpdateWeights(weights *Matrix, learningRate float32, grad []float32, activations []float32) {
	for r := range weights.data { // Iterate over rows
		for c := range weights.data[r] { // Iterate over columns within each row
			weights.data[r][c] -= learningRate * grad[r] * activations[c]
		}
	}
}

func (nn *NeuralNetwork) Cost(inputs, expected [][]float32) (float32, error) {
	if len(inputs) != len(expected) {
		return 0, fmt.Errorf("inputs and expected arrays must have the same length")
	}

	var totalLoss float32
	for i := range inputs {
		pred := nn.FeedForward(inputs[i])
		loss, err := CrossEntropyLoss(pred, expected[i])
		if err != nil {
			return 0, err
		}
		totalLoss += loss
		if math.IsNaN(float64(totalLoss)) {
			fmt.Println("i:", i)
			fmt.Println("inputs:", inputs[i])
			fmt.Println("pred:", pred)
			fmt.Println("expected:", expected[i])
			fmt.Println("loss:", loss)
			fmt.Println("totalLoss:", totalLoss)
			panic("NaN")
		}
	}

	return totalLoss / float32(len(inputs)), nil
}

// shuffle randomly reorders the training data and labels in place using the
// Fisher-Yates shuffle algorithm. This ensures that corresponding samples
// and labels remain paired while randomizing the order.
//
// Shuffling training data before each epoch is important for:
//   - Preventing the model from learning spurious patterns based on data order
//   - Ensuring different mini-batches in each epoch for better generalization
//   - Reducing variance in gradient estimates across epochs
//
// Parameters:
//   - data: Training input samples to shuffle
//   - labels: Training labels to shuffle (must have same length as data)
//
// Both slices are modified in place, maintaining the correspondence between
// data[i] and labels[i] after shuffling.
func shuffle(data, labels [][]float32) {
	for i := range data {
		j := rand.IntN(i + 1)
		data[i], data[j] = data[j], data[i]
		labels[i], labels[j] = labels[j], labels[i]
	}
}

// trainBatch performs a single training step on a batch of samples using
// backpropagation with gradient accumulation. This is the core training
// method used by both TrainFull and TrainMiniBatch.
//
// The method:
//  1. Computes gradients for each sample in the batch via backpropagation
//  2. Accumulates and averages gradients across all samples in the batch
//  3. Applies the averaged gradients to update network weights and biases
//
// This approach ensures mathematically correct mini-batch gradient descent
// where gradients are properly averaged before weight updates, leading to
// more stable training compared to sample-by-sample updates.
//
// Parameters:
//   - trainImages: Batch of training input data
//   - trainLabels: Batch of training labels corresponding to the input data
//
// The batch can be any size from 1 (single sample) to the full dataset.
// Returns immediately if the batch is empty.
func (nn *NeuralNetwork) trainBatch(trainImages, trainLabels [][]float32) {
	if len(trainImages) == 0 {
		return
	}

	batchSize := len(trainImages)

	// Initialize accumulated gradients
	accumulatedGradWeights := make([][][]float32, len(nn.Weights))
	accumulatedGradBiases := make([][]float32, len(nn.Biases))

	for l := range nn.Weights {
		accumulatedGradWeights[l] = make([][]float32, nn.Weights[l].rows)
		for i := range nn.Weights[l].data {
			accumulatedGradWeights[l][i] = make([]float32, nn.Weights[l].cols)
		}
	}
	for l := range nn.Biases {
		accumulatedGradBiases[l] = make([]float32, len(nn.Biases[l]))
	}

	// Accumulate gradients across all samples in the mini-batch
	for i := range trainImages {
		input := trainImages[i]
		expected := trainLabels[i]

		// Forward pass with capture
		result := nn.FeedForwardWithCapture(input)

		// Compute output layer error
		outputLayerIndex := len(nn.Layers) - 1
		outputError := make([]float32, nn.Layers[outputLayerIndex].Size)
		for j := range outputError {
			outputError[j] = result.As[outputLayerIndex+1][j] - expected[j]
		}

		// Backpropagation - compute gradients for this sample
		delta := outputError
		sampleGradWeights := make([][][]float32, len(nn.Weights))
		sampleGradBiases := make([][]float32, len(nn.Biases))

		for l := range nn.Weights {
			sampleGradWeights[l] = make([][]float32, nn.Weights[l].rows)
			for j := range nn.Weights[l].data {
				sampleGradWeights[l][j] = make([]float32, nn.Weights[l].cols)
			}
		}
		for l := range nn.Biases {
			sampleGradBiases[l] = make([]float32, len(nn.Biases[l]))
		}

		for l := outputLayerIndex; l >= 0; l-- {
			for j := range sampleGradBiases[l] {
				sampleGradBiases[l][j] = delta[j]
			}
			for j := range sampleGradWeights[l] {
				for k := range sampleGradWeights[l][j] {
					sampleGradWeights[l][j][k] = delta[j] * result.As[l][k]
				}
			}

			if l > 0 {
				prevDelta := make([]float32, nn.Layers[l-1].Size)
				for j := range prevDelta {
					for k := range nn.Weights[l].data {
						prevDelta[j] += nn.Weights[l].data[k][j] * delta[k]
					}
				}
				delta = prevDelta
			}
		}

		// Accumulate gradients
		for l := range accumulatedGradWeights {
			for j := range accumulatedGradWeights[l] {
				for k := range accumulatedGradWeights[l][j] {
					accumulatedGradWeights[l][j][k] += sampleGradWeights[l][j][k]
				}
			}
		}
		for l := range accumulatedGradBiases {
			for j := range accumulatedGradBiases[l] {
				accumulatedGradBiases[l][j] += sampleGradBiases[l][j]
			}
		}
	}

	// Average the accumulated gradients
	for l := range accumulatedGradWeights {
		for j := range accumulatedGradWeights[l] {
			for k := range accumulatedGradWeights[l][j] {
				accumulatedGradWeights[l][j][k] /= float32(batchSize)
			}
		}
	}
	for l := range accumulatedGradBiases {
		for j := range accumulatedGradBiases[l] {
			accumulatedGradBiases[l][j] /= float32(batchSize)
		}
	}

	// Apply the averaged gradients once
	if nn.Optimizer != nil {
		newWeights, newBiases := nn.Optimizer.UpdateWeightsAndBiases(nn.Weights, nn.Biases, accumulatedGradWeights, accumulatedGradBiases)
		nn.Weights = newWeights
		nn.Biases = newBiases
	} else if nn.MutOptimizer != nil {
		nn.MutOptimizer.UpdateWeightsAndBiases(nn, accumulatedGradWeights, accumulatedGradBiases)
	}
}

// TrainFull trains the neural network using full-batch gradient descent.
// The entire training dataset is processed as a single batch in each epoch,
// computing gradients across all samples before updating weights once per epoch.
//
// This method is suitable for smaller datasets where you want very stable
// gradient updates, but may be slower and use more memory than mini-batch
// training for larger datasets.
func (nn *NeuralNetwork) TrainFull(trainImages, trainLabels [][]float32, epochs int) {
	for epoch := 0; epoch < epochs; epoch++ {
		nn.trainBatch(trainImages, trainLabels) // Process entire dataset as one batch

		// Calculate training loss for monitoring
		trainLoss, err := nn.Cost(trainImages, trainLabels)
		if err != nil {
			fmt.Printf("Error calculating training loss: %v\n", err)
			continue
		}

		fmt.Printf("Epoch %d - Train Loss: %.6f\n", epoch+1, trainLoss)
	}
}

// TrainMiniBatch trains the neural network using mini-batch gradient descent.
// The training data is shuffled at the beginning of each epoch and split into
// mini-batches of the specified size. Gradients are accumulated across each
// mini-batch and averaged before applying weight updates.
//
// Parameters:
//   - trainImages: Training input data, where each slice represents one sample
//   - trainLabels: Training labels corresponding to the input data
//   - epochs: Number of complete passes through the training dataset
//   - batchSize: Number of samples to process before updating weights
//   - validation: Optional validation data for monitoring generalization.
//     Pass an empty ValidationData{} to skip validation monitoring.
func (nn *NeuralNetwork) TrainMiniBatch(trainImages, trainLabels [][]float32, epochs, batchSize int, validation ValidationData) {
	for epoch := 0; epoch < epochs; epoch++ {
		shuffle(trainImages, trainLabels)

		for i := 0; i < len(trainImages); i += batchSize {
			end := i + batchSize
			if end > len(trainImages) {
				end = len(trainImages)
			}

			miniBatchImages := trainImages[i:end]
			miniBatchLabels := trainLabels[i:end]

			nn.trainBatch(miniBatchImages, miniBatchLabels)
		}

		// Calculate training loss for monitoring
		trainLoss, err := nn.Cost(trainImages, trainLabels)
		if err != nil {
			fmt.Printf("Error calculating training loss: %v\n", err)
			continue
		}

		// Check if validation data is provided
		if validation.IsEmpty() {
			// No validation data - just show training loss
			fmt.Printf("Epoch %d - Train Loss: %.6f\n", epoch+1, trainLoss)
		} else {
			// Calculate validation loss
			valLoss, err := nn.Cost(validation.Images, validation.Labels)
			if err != nil {
				fmt.Printf("Error calculating validation loss: %v\n", err)
				fmt.Printf("Epoch %d - Train Loss: %.6f\n", epoch+1, trainLoss)
				continue
			}

			// Show both training and validation loss
			fmt.Printf("Epoch %d - Train Loss: %.6f, Val Loss: %.6f\n", epoch+1, trainLoss, valLoss)
		}
	}
}
