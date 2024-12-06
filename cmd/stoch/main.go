package main

import (
	"fmt"
	"log"
	"time"

	"github.com/maxjeffos/gonn"
	"github.com/maxjeffos/gonn/internal/cli"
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

	trainImages, trainLabels, testImages, testLabels, err := gonn.LoadMNIST()
	if err != nil {
		log.Fatalf("Failed to load MNIST data: %v", err)
	}

	fmt.Printf("Loaded %d training images and %d test images\n", len(trainImages), len(testImages))

	_ = trainLabels // satisfy compiler
	_ = testLabels  // satisfy compiler

	numExamples := 60000
	// for now, just use numExamples training examples
	trainImages = trainImages[:numExamples]
	trainLabels = trainLabels[:numExamples]
	// testImages = testImages[:numExamples]
	// testLabels = testLabels[:numExamples]

	// Initialize the Adam optimizer
	// nn.MutOptimizer = gonn.NewMutStandardOptimizer(0.008)
	// nn.Optimizer = gonn.NewAdamOptimizer(nn.Weights, nn.Biases, 0.001, 0.9, 0.999, 1e-8)
	// nn.Optimizer = gonn.NewAdamOptimizer(nn.Weights, nn.Biases, 0.008, 0.9, 0.999, 1e-8)

	// use a lower learning rate when using mini-batch (trainEpochBatch)
	learningRate := 0.0004
	nn.Optimizer = gonn.NewAdamOptimizer(nn.Weights, nn.Biases, learningRate, 0.9, 0.999, 1e-8)

	// Calculate and show initial cost across training data
	t := time.Now()
	initTrainingSetCost := cli.DoCost(nn, "training", trainImages, trainLabels)
	fmt.Printf("time do calculate cost on training set: %f s\n", time.Since(t).Seconds())
	fmt.Println("initTrainingSetCost:", initTrainingSetCost)

	initTestSetCost := cli.DoCost(nn, "test", testImages, testLabels)
	fmt.Println("initTestSetCost:", initTestSetCost)

	////////////////////////////////////
	// Train the neural network
	////////////////////////////////////
	batchSize := 100
	numEpochs := 40
	fmt.Printf("training using %d training examples, %d epochs, and a batchSize of %d, learning rate %f\n", numExamples, numEpochs, batchSize, learningRate)
	nn.TrainStochastic(trainImages, trainLabels, numEpochs, batchSize, true)

	fmt.Println("training complete")

	fmt.Println("initTrainingSetCost was:", initTrainingSetCost)
	fmt.Println("initTestSetCost was:", initTestSetCost)

	_ = cli.DoCost(nn, "training", trainImages, trainLabels)
	_ = cli.DoCost(nn, "test", testImages, testLabels)
}
