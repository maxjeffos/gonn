package main

import (
	"fmt"
	"log"

	"github.com/maxjeffos/gonn"
	"github.com/maxjeffos/gonn/mnist"
)

func main() {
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

	x := make([]float32, 784)
	fmt.Println("feed forward:")
	a := nn.FeedForward(x)
	fmt.Println(a)

	trainImages, trainLabels, testImages, testLabels, err := mnist.LoadMNIST()
	if err != nil {
		log.Fatalf("Failed to load MNIST data: %v", err)
	}

	fmt.Printf("Loaded %d training images and %d test images\n", len(trainImages), len(testImages))

	_ = trainLabels // satisfy compiler
	_ = testLabels  // satisfy compiler

	numExamples := 5000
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
	initTrainingSetCost, err := nn.Cost(trainImages, trainLabels)
	if err != nil {
		log.Fatalf("Failed to calculate initial training cost: %v", err)
	}
	fmt.Printf("Cost for training set: %f\n", initTrainingSetCost)
	fmt.Println("initTrainingSetCost:", initTrainingSetCost)

	initTestSetCost, err := nn.Cost(testImages, testLabels)
	if err != nil {
		log.Fatalf("Failed to calculate initial test cost: %v", err)
	}
	fmt.Printf("Cost for test set: %f\n", initTestSetCost)
	fmt.Println("initTestSetCost:", initTestSetCost)

	////////////
	// Train the neural network
	////////////
	nn.TrainFull(trainImages, trainLabels, numEpochs)

	fmt.Println("training complete")

	fmt.Println("initTrainingSetCost was:", initTrainingSetCost)
	fmt.Println("initTestSetCost was:", initTestSetCost)

	finalTrainingCost, err := nn.Cost(trainImages, trainLabels)
	if err != nil {
		log.Fatalf("Failed to calculate final training cost: %v", err)
	}
	fmt.Printf("Cost for training set: %f\n", finalTrainingCost)

	// fmt.Println("len test set:", len(testImages))
	finalTestCost, err := nn.Cost(testImages, testLabels)
	if err != nil {
		log.Fatalf("Failed to calculate final test cost: %v", err)
	}
	fmt.Printf("Cost for test set: %f\n", finalTestCost)
}
