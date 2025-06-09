package gonn

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"sync"
)

type NeuralNetwork struct {
	// InputSize is the size of (num neurons in) the input layer
	InputSize    int
	Layers       []LayerInfo
	Weights      []Matrix
	Biases       [][]float32
	MutOptimizer MutOptimizer
	Optimizer    Optimizer
	mu           sync.RWMutex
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

// Feed forward function
// func (nn *NeuralNetwork) FeedForward(input []float32) []float32 {
// 	a := input
// 	for l := range nn.Layers {
// 		z := nn.computeZ(a, nn.Weights[l], nn.Biases[l])
// 		a = nn.Layers[l].ActivationFunction.Activate(z)
// 	}
// 	return a
// }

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

// Compute the weighted input for a layer
// func (nn *NeuralNetwork) computeZ(a []float32, weights Matrix, biases []float32) []float32 {
// 	weightedInput := make([]float32, weights.rows)
// 	for i := 0; i < weights.rows; i++ {
// 		for j := 0; j < weights.cols; j++ {
// 			weightedInput[i] += weights.data[i][j] * a[j]
// 		}
// 		weightedInput[i] += biases[i]
// 	}
// 	return weightedInput
// }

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
	if l == len(nn.Weights)-1 {
		return true
	}
	return false
}

type ForwardResult struct {
	Zs [][]float32
	As [][]float32
}

// func (nn *NeuralNetwork) FeedForwardWithCapture(input []float32) ForwardResult {
// 	a := input
// 	zs := make([][]float32, len(nn.Layers))
// 	as := make([][]float32, len(nn.Layers)+1)
// 	as[0] = input

// 	for l := range nn.Layers {
// 		z := nn.computeZ(a, nn.Weights[l], nn.Biases[l])
// 		a = nn.Layers[l].ActivationFunction.Activate(z)
// 		zs[l] = z
// 		as[l+1] = a
// 	}

// 	return ForwardResult{Zs: zs, As: as}
// }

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

// func Train(inputs [][]float32, y [][]float32) error {
// 	return nil
// }

type TrainConfig struct {
	BatchSize  int
	Epocs      int
	StopOnCost float32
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

	// res := totalLoss / float32(len(inputs))
	// if math.IsNaN(float64(res)) {
	// 	fmt.Println("got NaN")
	// 	fmt.Println(" - totalLoss:", totalLoss)
	// 	fmt.Println(" - len(inputs):", len(inputs))
	// }

	return totalLoss / float32(len(inputs)), nil
}

// func (nn *NeuralNetwork) TrainStochastic(trainImages, trainLabels [][]float32, epochs, batchSize int) {
// 	rand.Seed(42)

// 	for epoch := 0; epoch < epochs; epoch++ {
// 		numBatches := len(trainImages) / batchSize
// 		if len(trainImages)%batchSize != 0 {
// 			numBatches++
// 		}
// 		for batch := 0; batch < numBatches; batch++ {
// 			startIndex := rand.Intn(len(trainImages) - batchSize + 1)
// 			miniBatchImages := trainImages[startIndex : startIndex+batchSize]
// 			miniBatchLabels := trainLabels[startIndex : startIndex+batchSize]
// 			nn.trainEpoch(miniBatchImages, miniBatchLabels)
// 		}

// 		fmt.Printf("Epoch %d complete\n", epoch+1)
// 		// if epoch%10 == 0 {
// 		// }
// 	}
// }

func shuffle(data, labels [][]float32) {
	for i := range data {
		j := rand.IntN(i + 1)
		data[i], data[j] = data[j], data[i]
		labels[i], labels[j] = labels[j], labels[i]
	}
}

func (nn *NeuralNetwork) TrainStochastic(trainImages, trainLabels [][]float32, epochs, batchSize int) {
	numCPUs := runtime.NumCPU()
	semaphore := make(chan struct{}, numCPUs*2) // Limit to 2 times the number of CPUs

	for epoch := 0; epoch < epochs; epoch++ {
		// Shuffle the training data at the beginning of each epoch
		shuffle(trainImages, trainLabels)

		var wg sync.WaitGroup

		for i := 0; i < len(trainImages); i += batchSize {
			end := i + batchSize
			if end > len(trainImages) {
				end = len(trainImages)
			}
			miniBatchImages := trainImages[i:end]
			miniBatchLabels := trainLabels[i:end]
			wg.Add(1)
			semaphore <- struct{}{} // Acquire a slot
			go func(miniBatchImages, miniBatchLabels [][]float32) {
				defer wg.Done()
				// fmt.Println("another go routine")
				nn.trainEpoch(miniBatchImages, miniBatchLabels)
				// fmt.Println("minibatch done")
				<-semaphore // Release the slot
			}(miniBatchImages, miniBatchLabels)
		}
		wg.Wait()

		fmt.Printf("Epoch %d complete\n", epoch+1)

		// if epoch%10 == 0 {
		// 	fmt.Printf("Epoch %d complete\n", epoch+1)
		// }
	}
}


func (nn *NeuralNetwork) Train(trainImages, trainLabels [][]float32, epochs int) {
	for epoch := 0; epoch < epochs; epoch++ {
		nn.trainEpoch(trainImages, trainLabels)
		fmt.Printf("Epoch %d complete\n", epoch+1)
		// if epoch%10 == 0 {
		// 	fmt.Printf("Epoch %d complete\n", epoch+1)
		// }
	}
}

func (nn *NeuralNetwork) trainEpoch(trainImages, trainLabels [][]float32) {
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

		// Backpropagation
		delta := outputError
		gradWeights := make([][][]float32, len(nn.Weights))
		gradBiases := make([][]float32, len(nn.Biases))
		for l := range nn.Weights {
			gradWeights[l] = make([][]float32, nn.Weights[l].rows)
			for i := range nn.Weights[l].data {
				gradWeights[l][i] = make([]float32, nn.Weights[l].cols)
			}
		}
		for l := range nn.Biases {
			gradBiases[l] = make([]float32, len(nn.Biases[l]))
		}

		for l := outputLayerIndex; l >= 0; l-- {
			for j := range gradBiases[l] {
				gradBiases[l][j] = delta[j]
			}
			for j := range gradWeights[l] {
				for k := range gradWeights[l][j] {
					gradWeights[l][j][k] = delta[j] * result.As[l][k]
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
