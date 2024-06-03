package main

import (
	"fmt"
	"log"

	mnist "github.com/petar/GoMNIST"
	"gonum.org/v1/gonum/blas/blas64"
	// "gonum.org/v1/gonum/blas/gonum"

	"github.com/maxjeffos/gonn"

	"gonum.org/v1/gonum/mat"
	"math/rand"
	"time"
)

func PerfTest() {
	const size = 4000 // Adjust this for larger matrices

	// Print the BLAS implementation being used
	fmt.Printf("In main, Using BLAS implementation: %T\n", blas64.Implementation())

	// Create random matrices
	dataA := make([]float64, size*size)
	dataB := make([]float64, size*size)
	for i := range dataA {
		dataA[i] = rand.Float64()
		dataB[i] = rand.Float64()
	}
	A := mat.NewDense(size, size, dataA)
	B := mat.NewDense(size, size, dataB)

	// Time the multiplication
	start := time.Now()
	var result mat.Dense
	result.Mul(A, B)
	elapsed := time.Since(start)
	fmt.Println("Matrix multiplication time:", elapsed)
}

func main() {
	PerfTest()

	// blas64.Use(gonum.Implementation{})
	// impl := blas64.Use(blas64.Implementation())
	// fmt.Printf("Using BLAS implementation: %T\n", impl)

	// Print the BLAS implementation being used
	fmt.Printf("In main, Using BLAS implementation: %T\n", blas64.Implementation())

	relu := gonn.ReLU{}

	hiddenLayers := []gonn.LayerInfo{
		// {Size: 128, ActivationFunction: relu},
		{Size: 1000, ActivationFunction: relu},
		{Size: 64, ActivationFunction: relu},
	}
	outputLayer := gonn.LayerInfo{Size: 10, ActivationFunction: gonn.Softmax{}}
	nn := gonn.NewNeuralNetwork(
		784,          // input size
		hiddenLayers, // hidden layers
		outputLayer,  // output layer
		true,         // initialize biases
	)

	// fmt.Printf("Neural Network: %+v\n", nn)

	// nn := gonn.NeuralNetwork{
	// 	Sizes: []int{
	// 		784,
	// 		500,
	// 		500,
	// 		10,
	// 	},
	// }

	x := make([]float64, 784)
	fmt.Println("feed forward:")
	a := nn.FeedForward(x)
	fmt.Println(a)

	trainImages, trainLabels, testImages, testLabels, err := loadMNIST()
	if err != nil {
		log.Fatalf("Failed to load MNIST data: %v", err)
	}

	fmt.Printf("Loaded %d training images and %d test images\n", len(trainImages), len(testImages))

	_ = trainLabels // satisfy compiler
	_ = testLabels  // satisfy compiler

	numExamples := 500
	// for now, just use numExamples training examples
	trainImages = trainImages[:numExamples]
	trainLabels = trainLabels[:numExamples]

	// for now, just use numExamples test examples
	testImages = testImages[:numExamples]
	testLabels = testLabels[:numExamples]

	// Initialize the Adam optimizer
	// nn.Optimizer = gonn.NewAdamOptimizer(nn.Weights, nn.Biases, 0.001, 0.9, 0.999, 1e-8)
	// numEpochs := 100

	// nn.MutOptimizer = gonn.NewMutAdamOptimizer(nn.Weights, nn.Biases, 0.001, 0.9, 0.999, 1e-8)
	nn.Optimizer = gonn.NewAdamOptimizer(nn.Weights, nn.Biases, 0.001, 0.9, 0.999, 1e-8)

	numEpochs := 8
	// nn.Optimizer = gonn.NewStandardOptimizer(0.001)
	// nn.Optimizer = gonn.NewStandardOptimizer(0.008)

	// Calculate and show initial cost across training data
	initTrainingSetCost := doCost(nn, "training", trainImages, trainLabels)
	fmt.Println("initTrainingSetCost:", initTrainingSetCost)

	initTestSetCost := doCost(nn, "test", testImages, testLabels)
	fmt.Println("initTestSetCost:", initTestSetCost)

	////////////
	// Train the neural network
	////////////
	nn.Train(trainImages, trainLabels, numEpochs)

	fmt.Println("training complete")

	fmt.Println("initTrainingSetCost was:", initTrainingSetCost)
	fmt.Println("initTestSetCost was:", initTestSetCost)

	_ = doCost(nn, "training", trainImages, trainLabels)

	// fmt.Println("len test set:", len(testImages))
	_ = doCost(nn, "test", testImages, testLabels)
}

func mustGetCost(nn *gonn.NeuralNetwork, inputs [][]float64, labels [][]float64) float64 {
	cost, err := nn.Cost(inputs, labels)
	if err != nil {
		log.Fatal("failed to compute cost: ", err)
	}
	return cost
}

func doCost(nn *gonn.NeuralNetwork, setName string, inputs [][]float64, labels [][]float64) float64 {
	cost := mustGetCost(nn, inputs, labels)
	fmt.Printf("Cost for %s set: %f\n", setName, cost)
	return cost
}

func loadMNIST() (trainImages [][]float64, trainLabels [][]float64, testImages [][]float64, testLabels [][]float64, err error) {
	train, test, err := mnist.Load("../../data")
	if err != nil {
		return nil, nil, nil, nil, err
	}

	// Prepare training images and labels
	for i := 0; i < len(train.Images); i++ {
		image := train.Images[i]
		label := int(train.Labels[i])
		trainImages = append(trainImages, normalize(image))
		trainLabels = append(trainLabels, oneHotEncode(label, 10))
	}

	// Prepare test images and labels
	for i := 0; i < len(test.Images); i++ {
		image := test.Images[i]
		label := int(test.Labels[i])
		testImages = append(testImages, normalize(image))
		testLabels = append(testLabels, oneHotEncode(label, 10))
	}

	return trainImages, trainLabels, testImages, testLabels, nil
}

// Normalize the image data to the range [0, 1]
func normalize(image mnist.RawImage) []float64 {
	normalized := make([]float64, len(image))
	for i, v := range image {
		normalized[i] = float64(v) / 255.0
	}
	return normalized
}

// One-hot encode the labels using float64
func oneHotEncode(label int, numClasses int) []float64 {
	oneHot := make([]float64, numClasses)
	oneHot[label] = 1.0
	return oneHot
}
