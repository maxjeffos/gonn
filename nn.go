package gonn

import (
	"fmt"
	"math"
	"math/rand"

	"gonum.org/v1/gonum/mat"
	"runtime"
	"sync"
)

type NeuralNetwork struct {
	// InputSize is the size of (num neurons in) the input layer
	InputSize    int
	Layers       []LayerInfo
	Weights      []*mat.Dense
	Biases       []*mat.VecDense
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
	Cost(yTrue, yPred []float64) float64
	// CostDerivative(yTrue, yPred []float64) []float64
}

// NewNeuralNetwork creates a new NeuralNetwork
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

func (nn *NeuralNetwork) initializeWeightsAndBiases(initBiases bool) {
	rand.Seed(42)

	// Allocate slices for weights and biases
	nn.Weights = make([]*mat.Dense, len(nn.Layers))
	nn.Biases = make([]*mat.VecDense, len(nn.Layers))

	for l := 0; l < len(nn.Layers); l++ {
		// Determine the size of the previous layer
		previousSize := nn.InputSize
		if l > 0 {
			previousSize = nn.Layers[l-1].Size
		}

		// Initialize weight matrix for the current layer
		rows := nn.Layers[l].Size
		cols := previousSize
		weights := mat.NewDense(rows, cols, nil)
		for i := 0; i < rows; i++ {
			for j := 0; j < cols; j++ {
				weights.Set(i, j, rand.Float64()*2/float64(previousSize)-1/float64(previousSize))
			}
		}
		nn.Weights[l] = weights

		// Initialize bias vector for the current layer
		biases := mat.NewVecDense(nn.Layers[l].Size, nil)
		if initBiases {
			for i := 0; i < biases.Len(); i++ {
				biases.SetVec(i, rand.Float64()*0.01) // Small random values
			}
		}
		nn.Biases[l] = biases
	}
}

// // Initialize weights and biases with Xavier initialization for weights
// // and optional initialization for biases
// func (nn *NeuralNetwork) initializeWeightsAndBiases(initBiases bool) {
// 	// Seed the random number generator to ensure different random values each run
// 	// rand.Seed(time.Now().UnixNano())

// 	// seed with fixed value for consistent experimenting
// 	rand.Seed(42)

// 	// Allocate slices for weights and biases
// 	nn.Weights = make([]Matrix, len(nn.Layers))
// 	nn.Biases = make([][]float64, len(nn.Layers))

// 	for l := 0; l < len(nn.Layers); l++ {
// 		// Determine the size of the previous layer
// 		previousSize := nn.InputSize
// 		if l > 0 {
// 			previousSize = nn.Layers[l-1].Size
// 		}

// 		// Initialize weight matrix for the current layer
// 		rows := nn.Layers[l].Size
// 		cols := previousSize
// 		nn.Weights[l] = Matrix{
// 			data: make([][]float64, rows),
// 			rows: rows,
// 			cols: cols,
// 		}
// 		for i := range nn.Weights[l].data {
// 			nn.Weights[l].data[i] = make([]float64, cols)
// 			for j := range nn.Weights[l].data[i] {
// 				// Xavier initialization: Weights are initialized to small random values
// 				// scaled by the inverse of the square root of the number of neurons in the previous layer.
// 				// This helps maintain the variance of activations and gradients, promoting stable training.
// 				nn.Weights[l].data[i][j] = rand.Float64()*2/float64(previousSize) - 1/float64(previousSize)
// 			}
// 		}

// 		// Initialize bias vector for the current layer
// 		nn.Biases[l] = make([]float64, nn.Layers[l].Size)
// 		if initBiases {
// 			for i := range nn.Biases[l] {
// 				nn.Biases[l][i] = rand.Float64() * 0.01 // Small random values
// 			}
// 		}
// 	}
// }

func clipValue(value float64) float64 {
	const min = -1e10
	const max = 1e10

	if value < min {
		return min
	}
	if value > max {
		return max
	}
	return value
}

// Feed forward function
// func (nn *NeuralNetwork) FeedForward(input []float64) []float64 {
// 	a := input
// 	for l := range nn.Layers {
// 		z := nn.computeZ(a, nn.Weights[l], nn.Biases[l])
// 		a = nn.Layers[l].ActivationFunction.Activate(z)
// 	}
// 	return a
// }

// func (nn *NeuralNetwork) FeedForward(input []float64) []float64 {
// 	a := input
// 	for l := range nn.Layers {
// 		z := nn.computeZ(a, nn.Weights[l], nn.Biases[l])
// 		a = nn.Layers[l].ActivationFunction.Activate(z)
// 		for i := range a {
// 			a[i] = clipValue(a[i]) // Clip the activation values
// 		}
// 	}
// 	return a
// }

func (nn *NeuralNetwork) FeedForward(input *mat.VecDense) []*mat.VecDense {
	activations := make([]*mat.VecDense, len(nn.Layers)+1)
	activations[0] = input

	for l := range nn.Layers {
		z := nn.computeZ(input, nn.Weights[l], nn.Biases[l])
		input = nn.Layers[l].ActivationFunction.Activate(z)
		activations[l+1] = input
	}

	return activations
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

// Compute the weighted input for a layer
// func (nn *NeuralNetwork) computeZ(a []float64, weights Matrix, biases []float64) []float64 {
// 	weightedInput := make([]float64, weights.rows)
// 	for i := 0; i < weights.rows; i++ {
// 		for j := 0; j < weights.cols; j++ {
// 			weightedInput[i] += weights.data[i][j] * a[j]
// 		}
// 		weightedInput[i] += biases[i]
// 	}
// 	return weightedInput
// }

// func (nn *NeuralNetwork) computeZ(a []float64, weights *Matrix, biases []float64) []float64 {
// 	weightedInput := make([]float64, weights.rows)
// 	for i := 0; i < weights.rows; i++ {
// 		for j := 0; j < weights.cols; j++ {
// 			weightedInput[i] += weights.At(i, j) * a[j]
// 		}
// 		weightedInput[i] += biases[i]
// 		weightedInput[i] = clipValue(weightedInput[i]) // Clip the weighted input value
// 	}
// 	return weightedInput
// }

func (nn *NeuralNetwork) isOutputLayer(l int) bool {
	if l == len(nn.Weights)-1 {
		return true
	}
	return false
}

type ForwardResult struct {
	Zs []*mat.VecDense
	As []*mat.VecDense
}

// func (nn *NeuralNetwork) FeedForwardWithCapture(input []float64) ForwardResult {
// 	a := input
// 	zs := make([][]float64, len(nn.Layers))
// 	as := make([][]float64, len(nn.Layers)+1)
// 	as[0] = input

// 	for l := range nn.Layers {
// 		z := nn.computeZ(a, nn.Weights[l], nn.Biases[l])
// 		a = nn.Layers[l].ActivationFunction.Activate(z)
// 		zs[l] = z
// 		as[l+1] = a
// 	}

// 	return ForwardResult{Zs: zs, As: as}
// }

func (nn *NeuralNetwork) FeedForwardWithCapture(input *mat.VecDense) ForwardResult {
	zs := make([]*mat.VecDense, len(nn.Layers))
	as := make([]*mat.VecDense, len(nn.Layers)+1)
	as[0] = input

	for l := range nn.Layers {
		z := nn.computeZ(input, nn.Weights[l], nn.Biases[l])
		input = nn.Layers[l].ActivationFunction.Activate(z)
		for i := 0; i < input.Len(); i++ {
			input.SetVec(i, clipValue(input.AtVec(i)))
		}
		zs[l] = z
		as[l+1] = input
	}

	return ForwardResult{Zs: zs, As: as}
}

// func (nn *NeuralNetwork) FeedForwardWithCapture(input []float64) ForwardResult {
// 	a := input
// 	zs := make([][]float64, len(nn.Layers))
// 	as := make([][]float64, len(nn.Layers)+1)
// 	as[0] = input

// 	for l := range nn.Layers {
// 		z := nn.computeZ(a, nn.Weights[l], nn.Biases[l])
// 		a = nn.Layers[l].ActivationFunction.Activate(z)
// 		for i := range a {
// 			a[i] = clipValue(a[i])
// 		}
// 		zs[l] = z
// 		as[l+1] = a
// 	}

// 	return ForwardResult{Zs: zs, As: as}
// }

type TrainConfig struct {
	BatchSize  int
	Epocs      int
	StopOnCost float64
}

// func (nn *NeuralNetwork) Cost(inputs, expected [][]float64) (float64, error) {
// 	if len(inputs) != len(expected) {
// 		return 0, fmt.Errorf("inputs and expected arrays must have the same length")
// 	}

// 	var totalLoss float64
// 	for i := range inputs {
// 		pred := nn.FeedForward(inputs[i])
// 		loss, err := CrossEntropyLoss(pred, expected[i])
// 		if err != nil {
// 			return 0, err
// 		}
// 		totalLoss += loss
// 		if math.IsNaN(totalLoss) {
// 			fmt.Println("i:", i)
// 			fmt.Println("inputs:", inputs[i])
// 			fmt.Println("pred:", pred)
// 			fmt.Println("expected:", expected[i])
// 			fmt.Println("loss:", loss)
// 			fmt.Println("totalLoss:", totalLoss)
// 			panic("NaN")
// 		}
// 	}

// 	// res := totalLoss / float64(len(inputs))
// 	// if math.IsNaN(float64(res)) {
// 	// 	fmt.Println("got NaN")
// 	// 	fmt.Println(" - totalLoss:", totalLoss)
// 	// 	fmt.Println(" - len(inputs):", len(inputs))
// 	// }

// 	return totalLoss / float64(len(inputs)), nil
// }

func (nn *NeuralNetwork) Cost(inputs []*mat.VecDense, expected []*mat.VecDense) (float64, error) {
	if len(inputs) != len(expected) {
		return 0, fmt.Errorf("inputs and expected arrays must have the same length")
	}

	var totalLoss float64
	for i := range inputs {
		pred := nn.FeedForward(inputs[i])
		loss, err := CrossEntropyLoss(pred[len(pred)-1], expected[i])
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

// func (nn *NeuralNetwork) TrainStochastic(trainImages, trainLabels [][]float64, epochs, batchSize int) {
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

func shuffle(images, labels []*mat.VecDense) {
	r := rand.New(rand.NewSource(42))
	for i := range images {
		j := r.Intn(i + 1)
		images[i], images[j] = images[j], images[i]
		labels[i], labels[j] = labels[j], labels[i]
	}
}

func (nn *NeuralNetwork) TrainStochastic(trainImages, trainLabels []*mat.VecDense, epochs, batchSize int) {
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
			go func(miniBatchImages, miniBatchLabels []*mat.VecDense) {
				defer wg.Done()
				nn.trainEpoch(miniBatchImages, miniBatchLabels)
				<-semaphore // Release the slot
			}(miniBatchImages, miniBatchLabels)
		}
		wg.Wait()

		fmt.Printf("Epoch %d complete\n", epoch+1)
	}
}
