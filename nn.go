package gonn

import (
	"fmt"
	"math"
	"math/rand/v2"

	"gonum.org/v1/gonum/mat"
)

type NeuralNetwork struct {
	// InputSize is the size of (num neurons in) the input layer
	InputSize int
	// TrainableLayers contains all layers with trainable parameters (hidden + output layers).
	// Each TrainableLayer contains its own weights and biases.
	// For i=0: TrainableLayers[0].Weights transforms input layer (size InputSize) → TrainableLayers[0]
	// For i>0: TrainableLayers[i].Weights transforms TrainableLayers[i-1] → TrainableLayers[i]
	TrainableLayers []TrainableLayer
	MutOptimizer    MutOptimizer
}

// LayerSpec specifies the configuration for a layer (size and activation function).
// This is used when constructing a neural network to specify what layers you want.
type LayerSpec struct {
	// Size is the number of neurons in this layer
	Size int
	// ActivationFunction applies the activation function to this layer's pre-activations (z values)
	ActivationFunction Activator
}

// TrainableLayer defines a layer that receives inputs from the previous layer.
// Each TrainableLayer corresponds to weights/biases that transform the previous layer's
// outputs into this layer's inputs, then applies an activation function.
// The input layer has NO TrainableLayer since it just holds raw data.
type TrainableLayer struct {
	// Size is the number of neurons in this layer
	Size int
	// ActivationFunction applies the activation function to this layer's pre-activations (z values)
	ActivationFunction Activator
	// Weights are the connection weights from the previous layer to this layer.
	// Weights has shape (Size, previousLayerSize).
	Weights *mat.Dense
	// Biases are the bias values for this layer.
	// Biases has length Size.
	Biases *mat.VecDense
}

type Coster interface {
	Cost(yTrue, yPred []float64) float64
	// CostDerivative(yTrue, yPred []float64) []float64
}

// NewNeuralNetwork creates a new NeuralNetwork
func NewNeuralNetwork(inputSize int, hiddenLayers []LayerSpec, outputLayer LayerSpec, initBiases bool) *NeuralNetwork {
	// Create TrainableLayer objects from LayerSpec
	allLayerSpecs := append(hiddenLayers, outputLayer)
	trainableLayers := make([]TrainableLayer, len(allLayerSpecs))

	for i, spec := range allLayerSpecs {
		trainableLayers[i] = TrainableLayer{
			Size:               spec.Size,
			ActivationFunction: spec.ActivationFunction,
			// Weights and Biases will be initialized below
		}
	}

	nn := &NeuralNetwork{
		InputSize:       inputSize,
		TrainableLayers: trainableLayers,
	}

	// Initialize weights and biases
	nn.initializeWeightsAndBiases(initBiases)

	return nn
}

// Initialize weights and biases with Xavier initialization for weights
// and optional initialization for biases
func (nn *NeuralNetwork) initializeWeightsAndBiases(initBiases bool) {
	for l := 0; l < len(nn.TrainableLayers); l++ {
		// Determine the size of the previous layer
		previousSize := nn.InputSize
		if l > 0 {
			previousSize = nn.TrainableLayers[l-1].Size
		}

		// Initialize weight matrix for the current layer
		rows := nn.TrainableLayers[l].Size
		cols := previousSize

		rc := rows * cols
		d := make([]float64, rows*cols)
		for i := range rc {
			// Xavier initialization: Weights are initialized to small random values
			// scaled by the square root of 2/fan_in for ReLU, or sqrt(1/fan_in) for other activations.
			// This helps maintain the variance of activations and gradients, promoting stable training.
			scale := math.Sqrt(2.0 / float64(previousSize)) // He initialization for ReLU
			d[i] = (rand.Float64()*2 - 1) * scale
		}
		nn.TrainableLayers[l].Weights = mat.NewDense(rows, cols, d)

		// Initialize bias vector for the current layer
		biases := mat.NewVecDense(nn.TrainableLayers[l].Size, nil)
		if initBiases {
			for i := range biases.Len() {
				biases.SetVec(i, rand.Float64()*0.01) // Small random values
			}
		}
		nn.TrainableLayers[l].Biases = biases
	}
}

func clipValue(v float64) float64 {
	const maxFloat64 = 1.7976931348623157e+308  // Maximum positive value for a float64
	const minFloat64 = -1.7976931348623157e+308 // Minimum negative value for a float64

	if math.IsNaN(v) {
		return 0
	}
	if math.IsInf(v, 1) {
		return maxFloat64
	}
	if math.IsInf(v, -1) {
		return minFloat64
	}
	return v
}

func (nn *NeuralNetwork) FeedForward(input *mat.VecDense) *mat.VecDense {
	a := input
	for l := range nn.TrainableLayers {
		z := nn.computeZ(a, nn.TrainableLayers[l].Weights, nn.TrainableLayers[l].Biases)
		a = nn.TrainableLayers[l].ActivationFunction.Activate(z)
	}
	return a
}

func (nn *NeuralNetwork) computeZ(a *mat.VecDense, weights *mat.Dense, biases *mat.VecDense) *mat.VecDense {
	weightedSum := mat.NewVecDense(weights.RawMatrix().Rows, nil)
	weightedSum.MulVec(weights, a)
	weightedSum.AddVec(weightedSum, biases)

	for i := 0; i < weightedSum.Len(); i++ {
		weightedSum.SetVec(i, clipValue(weightedSum.AtVec(i)))
	}

	return weightedSum
}

// func (nn *NeuralNetwork) computeZ(a []float64, weights Matrix, biases []float64) []float64 {
// 	weightedInput := make([]float64, weights.rows)
// 	for i := 0; i < weights.rows; i++ {
// 		for j := 0; j < weights.cols; j++ {
// 			weightedInput[i] += weights.data[i][j] * a[j]
// 		}
// 		weightedInput[i] += biases[i]
// 		weightedInput[i] = clipValue(weightedInput[i]) // Clip the weighted input value
// 	}
// 	return weightedInput
// }

func (nn *NeuralNetwork) isOutputLayer(l int) bool {
	return l == len(nn.TrainableLayers)-1
}

// MatrixDims represents the dimensions of a matrix (rows x cols)
type MatrixDims struct {
	Rows int
	Cols int
}

// WeightShapes returns the dimensions of all weight matrices in the neural network.
// This is useful for optimizer initialization that needs to know matrix dimensions.
func (nn *NeuralNetwork) WeightShapes() []MatrixDims {
	shapes := make([]MatrixDims, len(nn.TrainableLayers))
	for i, layer := range nn.TrainableLayers {
		rows, cols := layer.Weights.Dims()
		shapes[i] = MatrixDims{Rows: rows, Cols: cols}
	}
	return shapes
}

// BiasShapes returns the sizes of all bias vectors in the neural network.
// This is useful for optimizer initialization that needs to know vector dimensions.
func (nn *NeuralNetwork) BiasShapes() []int {
	shapes := make([]int, len(nn.TrainableLayers))
	for i, layer := range nn.TrainableLayers {
		shapes[i] = layer.Biases.Len()
	}
	return shapes
}

type ForwardResult struct {
	Zs []*mat.VecDense
	As []*mat.VecDense
}

func (nn *NeuralNetwork) FeedForwardWithCapture(input *mat.VecDense) ForwardResult {
	a := input
	zs := make([]*mat.VecDense, len(nn.TrainableLayers))
	as := make([]*mat.VecDense, len(nn.TrainableLayers)+1)
	as[0] = input

	for l := range nn.TrainableLayers {
		z := nn.computeZ(a, nn.TrainableLayers[l].Weights, nn.TrainableLayers[l].Biases)
		a = nn.TrainableLayers[l].ActivationFunction.Activate(z)
		zs[l] = z
		as[l+1] = a
	}

	return ForwardResult{Zs: zs, As: as}
}

// ValidationData holds validation dataset (can be empty to skip validation).
type ValidationData struct {
	Images []*mat.VecDense
	Labels []*mat.VecDense
}

// IsEmpty returns true if validation data is not provided
func (vd ValidationData) IsEmpty() bool {
	return len(vd.Images) == 0 || len(vd.Labels) == 0
}

// func UpdateWeights(weights *Matrix, learningRate float64, grad []float64, activations []float64) {
// 	for r := range weights.data { // Iterate over rows
// 		for c := range weights.data[r] { // Iterate over columns within each row
// 			weights.data[r][c] -= learningRate * grad[r] * activations[c]
// 		}
// 	}
// }

func (nn *NeuralNetwork) Cost(inputs, expected []*mat.VecDense) (float64, error) {
	if len(inputs) != len(expected) {
		return 0, fmt.Errorf("inputs and expected arrays must have the same length")
	}

	var totalLoss float64
	for i := range inputs {
		pred := nn.FeedForward(inputs[i])
		loss, err := CategoricalCrossEntropyProb(pred, expected[i])
		if err != nil {
			return 0, err
		}
		totalLoss += loss
		if math.IsNaN(totalLoss) {
			fmt.Println("i:", i)
			fmt.Println("inputs:", inputs[i])
			fmt.Println("pred:", pred)
			fmt.Println("expected:", expected[i])
			fmt.Println("loss:", loss)
			fmt.Println("totalLoss:", totalLoss)
			panic("NaN")
		}
	}

	return totalLoss / float64(len(inputs)), nil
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
func shuffle(data, labels []*mat.VecDense) {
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
func (nn *NeuralNetwork) trainBatch(trainImages, trainLabels []*mat.VecDense) error {
	if len(trainImages) == 0 {
		return nil
	}

	batchSize := len(trainImages)

	// Initialize accumulated gradients
	accumulatedGradWeights := make([]*mat.Dense, len(nn.TrainableLayers))
	accumulatedGradBiases := make([]*mat.VecDense, len(nn.TrainableLayers))

	for l := range nn.TrainableLayers {
		rows, cols := nn.TrainableLayers[l].Weights.Dims()
		accumulatedGradWeights[l] = mat.NewDense(rows, cols, nil)
	}
	for l := range nn.TrainableLayers {
		accumulatedGradBiases[l] = mat.NewVecDense(nn.TrainableLayers[l].Biases.Len(), nil)
	}

	// Accumulate gradients across all samples in the mini-batch
	for i := range trainImages {
		input := trainImages[i]
		expected := trainLabels[i]

		// Forward pass with capture
		result := nn.FeedForwardWithCapture(input)

		// Compute output layer error
		// Note that this is a special case when using Softmax + Cross-Entropy Loss.
		// In this case, ∂L/∂z = a - y, where a is the output activation vector, and y is the correct/target training value.
		outputLayerIndex := len(nn.TrainableLayers) - 1
		outputError := mat.NewVecDense(nn.TrainableLayers[outputLayerIndex].Size, nil)
		for j := range outputError.Len() {
			outputError.SetVec(j, result.As[outputLayerIndex+1].AtVec(j)-expected.AtVec(j))
		}

		// Backpropagation - compute gradients for this sample
		delta := outputError
		sampleGradWeights := make([]*mat.Dense, len(nn.TrainableLayers))
		sampleGradBiases := make([]*mat.VecDense, len(nn.TrainableLayers))

		for l := range nn.TrainableLayers {
			rows, cols := nn.TrainableLayers[l].Weights.Dims()
			sampleGradWeights[l] = mat.NewDense(rows, cols, nil)
		}
		for l := range nn.TrainableLayers {
			sampleGradBiases[l] = mat.NewVecDense(nn.TrainableLayers[l].Biases.Len(), nil)
		}

		for l := outputLayerIndex; l >= 0; l-- {
			// Bias gradients = delta
			sampleGradBiases[l].CopyVec(delta)

			// Weight gradients = delta * activations^T
			for j := range delta.Len() {
				for k := 0; k < result.As[l].Len(); k++ {
					sampleGradWeights[l].Set(j, k, delta.AtVec(j)*result.As[l].AtVec(k))
				}
			}

			if l > 0 {
				// Compute delta for previous layer: prevDelta = (W^{(l)})ᵀ * delta^{(l)}
				prevDelta := mat.NewVecDense(nn.TrainableLayers[l-1].Size, nil)
				prevDelta.MulVec(nn.TrainableLayers[l].Weights.T(), delta)

				// todo: this will panic if the layer has a nil ActivationDifferentiator. Consider returning an error instead.
				activationDiff, ok := nn.TrainableLayers[l-1].ActivationFunction.(ActivationDifferentiator)
				if !ok {
					return fmt.Errorf("no ActivationDifferentiator defined on layer %d", l-1)
				}

				// Backprop step: delta_{l-1} = (W_l^T * delta_l) ⊙ σ'(z_{l-1})
				// Multiply by the activation derivative: prevDelta ⊙= σ'(z_{l-1})
				// where z_{l-1} are the pre-activations and a_{l-1} = σ(z_{l-1}).
				gPrime := activationDiff.Derivative(result.Zs[l-1])

				// In-place Hadamard product (element-wise multiply): prevDelta = prevDelta ⊙ g'(z_{l-1})
				prevDelta.MulElemVec(prevDelta, gPrime)

				// In the end, this does:
				// δ^{(l−1)} = (W^{(l)})ᵀ δ^{(l)} ⊙ σ′(z^{(l−1)})
				delta = prevDelta
			}
		}

		// Accumulate gradients
		for l := range accumulatedGradWeights {
			accumulatedGradWeights[l].Add(accumulatedGradWeights[l], sampleGradWeights[l])
		}
		for l := range accumulatedGradBiases {
			accumulatedGradBiases[l].AddVec(accumulatedGradBiases[l], sampleGradBiases[l])
		}
	}

	// Average the accumulated gradients
	for l := range accumulatedGradWeights {
		accumulatedGradWeights[l].Scale(1.0/float64(batchSize), accumulatedGradWeights[l])
	}
	for l := range accumulatedGradBiases {
		accumulatedGradBiases[l].ScaleVec(1.0/float64(batchSize), accumulatedGradBiases[l])
	}

	// Apply the averaged gradients once
	if nn.MutOptimizer != nil {
		nn.MutOptimizer.UpdateWeightsAndBiases(nn, accumulatedGradWeights, accumulatedGradBiases)
	}

	return nil
}

// TrainFull trains the neural network using full-batch gradient descent.
// The entire training dataset is processed as a single batch in each epoch,
// computing gradients across all samples before updating weights once per epoch.
//
// This method is suitable for smaller datasets where you want very stable
// gradient updates, but may be slower and use more memory than mini-batch
// training for larger datasets.
func (nn *NeuralNetwork) TrainFull(trainImages, trainLabels []*mat.VecDense, epochs int) error {
	for epoch := range epochs {
		err := nn.trainBatch(trainImages, trainLabels) // Process entire dataset as one batch
		if err != nil {
			return fmt.Errorf("training a batch: %w", err)
		}

		// Calculate training loss for monitoring
		trainLoss, err := nn.Cost(trainImages, trainLabels)
		if err != nil {
			fmt.Printf("Error calculating training loss: %v\n", err)
			continue
		}

		fmt.Printf("Epoch %d - Train Loss: %.6f\n", epoch+1, trainLoss)
	}

	return nil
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
func (nn *NeuralNetwork) TrainMiniBatch(trainImages, trainLabels []*mat.VecDense, epochs, batchSize int, validation ValidationData) error {
	for epoch := 0; epoch < epochs; epoch++ {
		shuffle(trainImages, trainLabels)

		for i := 0; i < len(trainImages); i += batchSize {
			end := i + batchSize
			if end > len(trainImages) {
				end = len(trainImages)
			}

			miniBatchImages := trainImages[i:end]
			miniBatchLabels := trainLabels[i:end]

			err := nn.trainBatch(miniBatchImages, miniBatchLabels)
			if err != nil {
				return fmt.Errorf("training a batch: %w", err)
			}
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

	return nil
}
