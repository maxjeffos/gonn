package main

import (
	"fmt"
	"log"

	mnist "github.com/petar/GoMNIST"

	"github.com/maxjeffos/gonn"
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

	trainImages, trainLabels, testImages, testLabels, err := loadMNIST()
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
	initTrainingSetCost := doCost(nn, "training", trainImages, trainLabels)
	fmt.Println("initTrainingSetCost:", initTrainingSetCost)

	initTestSetCost := doCost(nn, "test", testImages, testLabels)
	fmt.Println("initTestSetCost:", initTestSetCost)

	////////////
	// Train the neural network
	////////////
	nn.TrainFull(trainImages, trainLabels, numEpochs)

	fmt.Println("training complete")

	fmt.Println("initTrainingSetCost was:", initTrainingSetCost)
	fmt.Println("initTestSetCost was:", initTestSetCost)

	_ = doCost(nn, "training", trainImages, trainLabels)

	// fmt.Println("len test set:", len(testImages))
	_ = doCost(nn, "test", testImages, testLabels)
}

func mustGetCost(nn *gonn.NeuralNetwork, inputs [][]float32, labels [][]float32) float32 {
	cost, err := nn.Cost(inputs, labels)
	if err != nil {
		log.Fatal("failed to compute cost: ", err)
	}
	return cost
}

func doCost(nn *gonn.NeuralNetwork, setName string, inputs [][]float32, labels [][]float32) float32 {
	cost := mustGetCost(nn, inputs, labels)
	fmt.Printf("Cost for %s set: %f\n", setName, cost)
	return cost
}

func loadMNIST() (trainImages [][]float32, trainLabels [][]float32, testImages [][]float32, testLabels [][]float32, err error) {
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
func normalize(image mnist.RawImage) []float32 {
	normalized := make([]float32, len(image))
	for i, v := range image {
		normalized[i] = float32(v) / 255.0
	}
	return normalized
}

// One-hot encode the labels using float32
func oneHotEncode(label int, numClasses int) []float32 {
	oneHot := make([]float32, numClasses)
	oneHot[label] = 1.0
	return oneHot
}
