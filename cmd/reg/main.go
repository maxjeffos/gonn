package main

import (
	"fmt"
	"log"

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
	// PerfTest()

	// blas64.Use(gonum.Implementation{})
	// impl := blas64.Use(blas64.Implementation())
	// fmt.Printf("Using BLAS implementation: %T\n", impl)

	// Print the BLAS implementation being used
	fmt.Printf("In main, Using BLAS implementation: %T\n", blas64.Implementation())

	relu := gonn.ReLU{}

	hiddenLayers := []gonn.LayerInfo{
		{Size: 128, ActivationFunction: relu},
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

	trainImages, trainLabels, testImages, testLabels, err := gonn.LoadMNIST()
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
	t := time.Now()
	initTrainingSetCost := doCost(nn, "training", trainImages, trainLabels)
	fmt.Printf("time do calculate cost on training set: %f s\n", time.Since(t).Seconds())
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

func mustGetCost(nn *gonn.NeuralNetwork, inputs, labels []*mat.VecDense) float64 {
	cost, err := nn.Cost(inputs, labels)
	if err != nil {
		log.Fatal("failed to compute cost: ", err)
	}
	return cost
}

func doCost(nn *gonn.NeuralNetwork, setName string, inputs, labels []*mat.VecDense) float64 {
	cost := mustGetCost(nn, inputs, labels)
	fmt.Printf("Cost for %s set: %f\n", setName, cost)
	return cost
}
