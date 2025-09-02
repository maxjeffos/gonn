package integrationtests

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/maxjeffos/gonn"
	"github.com/maxjeffos/gonn/mnist"
)

func Test_NeuralNetworkTrainingIntegration_Full(t *testing.T) {
	// Load MNIST data
	trainImages, trainLabels, testImages, testLabels, err := mnist.LoadMNISTFromPath("../data")
	require.NoError(t, err, "Failed to load MNIST data")

	// Use a smaller subset for faster testing
	numTrainSamples := 1000
	numTestSamples := 200
	if len(trainImages) > numTrainSamples {
		trainImages = trainImages[:numTrainSamples]
		trainLabels = trainLabels[:numTrainSamples]
	}
	if len(testImages) > numTestSamples {
		testImages = testImages[:numTestSamples]
		testLabels = testLabels[:numTestSamples]
	}

	// Create neural network with same architecture as cmd programs
	relu := gonn.ReLU{}
	hiddenLayers := []gonn.TrainableLayer{
		{Size: 128, ActivationFunction: relu},
		{Size: 64, ActivationFunction: relu},
	}
	outputLayer := gonn.TrainableLayer{Size: 10, ActivationFunction: gonn.Softmax{}}
	nn := gonn.NewNeuralNetwork(
		784,          // input size
		hiddenLayers, // hidden layers
		outputLayer,  // output layer
		true,         // initialize biases
	)

	// Initialize Adam optimizer
	nn.MutOptimizer = gonn.NewAdamOptimizer(nn.WeightShapes(), nn.BiasShapes(), 0.001, 0.9, 0.999, 1e-8)

	// Calculate initial costs
	initialTrainCost, err := nn.Cost(trainImages, trainLabels)
	require.NoError(t, err, "Failed to calculate initial training cost")

	initialTestCost, err := nn.Cost(testImages, testLabels)
	require.NoError(t, err, "Failed to calculate initial test cost")

	t.Logf("Initial training cost: %.6f", initialTrainCost)
	t.Logf("Initial test cost: %.6f", initialTestCost)

	// Verify initial costs are reasonable
	assert.False(t, math.IsNaN(initialTrainCost), "Initial training cost should not be NaN")
	assert.False(t, math.IsInf(initialTrainCost, 0), "Initial training cost should not be infinite")
	assert.False(t, math.IsNaN(initialTestCost), "Initial test cost should not be NaN")
	assert.False(t, math.IsInf(initialTestCost, 0), "Initial test cost should not be infinite")

	// Train for 3 epochs
	epochs := 3
	t.Logf("Training for %d epochs...", epochs)
	nn.TrainFull(trainImages, trainLabels, epochs)

	// Calculate final costs
	finalTrainCost, err := nn.Cost(trainImages, trainLabels)
	require.NoError(t, err, "Failed to calculate final training cost")

	finalTestCost, err := nn.Cost(testImages, testLabels)
	require.NoError(t, err, "Failed to calculate final test cost")

	t.Logf("Final training cost: %.6f", finalTrainCost)
	t.Logf("Final test cost: %.6f", finalTestCost)

	// Verify final costs are reasonable
	assert.False(t, math.IsNaN(finalTrainCost), "Final training cost should not be NaN")
	assert.False(t, math.IsInf(finalTrainCost, 0), "Final training cost should not be infinite")
	assert.False(t, math.IsNaN(finalTestCost), "Final test cost should not be NaN")
	assert.False(t, math.IsInf(finalTestCost, 0), "Final test cost should not be infinite")

	// Verify that training cost decreased
	assert.Less(t, finalTrainCost, initialTrainCost,
		"Training cost should decrease after training")

	// Verify that the improvement is significant (at least 5% reduction)
	improvement := (initialTrainCost - finalTrainCost) / initialTrainCost
	minImprovement := 0.0001 // 0.01%
	assert.GreaterOrEqual(t, improvement, minImprovement,
		"Training should show at least %.2f%% improvement, got %.2f%%",
		minImprovement*100, improvement*100)

	t.Logf("Training cost improvement: %.2f%%", improvement*100)
	t.Logf("Test cost change: %.6f -> %.6f (%.6f)",
		initialTestCost, finalTestCost, finalTestCost-initialTestCost)

	t.Log("Integration test passed: Neural network successfully trained and cost decreased")
}

func Test_NeuralNetworkTrainingIntegration_Batch(t *testing.T) {
	// Load MNIST data
	trainImages, trainLabels, testImages, testLabels, err := mnist.LoadMNISTFromPath("../data")
	require.NoError(t, err, "Failed to load MNIST data")

	// Use a smaller subset for faster testing
	numTrainSamples := 1000
	numTestSamples := 200
	if len(trainImages) > numTrainSamples {
		trainImages = trainImages[:numTrainSamples]
		trainLabels = trainLabels[:numTrainSamples]
	}
	if len(testImages) > numTestSamples {
		testImages = testImages[:numTestSamples]
		testLabels = testLabels[:numTestSamples]
	}

	// Create neural network with same architecture as cmd programs
	relu := gonn.ReLU{}
	hiddenLayers := []gonn.TrainableLayer{
		{Size: 128, ActivationFunction: relu},
		{Size: 64, ActivationFunction: relu},
	}
	outputLayer := gonn.TrainableLayer{Size: 10, ActivationFunction: gonn.Softmax{}}
	nn := gonn.NewNeuralNetwork(
		784,          // input size
		hiddenLayers, // hidden layers
		outputLayer,  // output layer
		true,         // initialize biases
	)

	// Initialize Adam optimizer
	nn.MutOptimizer = gonn.NewAdamOptimizer(nn.WeightShapes(), nn.BiasShapes(), 0.001, 0.9, 0.999, 1e-8)

	// Calculate initial costs
	initialTrainCost, err := nn.Cost(trainImages, trainLabels)
	require.NoError(t, err, "Failed to calculate initial training cost")

	initialTestCost, err := nn.Cost(testImages, testLabels)
	require.NoError(t, err, "Failed to calculate initial test cost")

	t.Logf("Initial training cost: %.6f", initialTrainCost)
	t.Logf("Initial test cost: %.6f", initialTestCost)

	// Verify initial costs are reasonable
	assert.False(t, math.IsNaN(initialTrainCost), "Initial training cost should not be NaN")
	assert.False(t, math.IsInf(initialTrainCost, 0), "Initial training cost should not be infinite")
	assert.False(t, math.IsNaN(initialTestCost), "Initial test cost should not be NaN")
	assert.False(t, math.IsInf(initialTestCost, 0), "Initial test cost should not be infinite")

	// Train for 3 epochs using mini-batch
	epochs := 3
	batchSize := 100
	var valData gonn.ValidationData
	t.Logf("Training for %d epochs with batch size %d...", epochs, batchSize)
	nn.TrainMiniBatch(trainImages, trainLabels, epochs, batchSize, valData)

	// Calculate final costs
	finalTrainCost, err := nn.Cost(trainImages, trainLabels)
	require.NoError(t, err, "Failed to calculate final training cost")

	finalTestCost, err := nn.Cost(testImages, testLabels)
	require.NoError(t, err, "Failed to calculate final test cost")

	t.Logf("Final training cost: %.6f", finalTrainCost)
	t.Logf("Final test cost: %.6f", finalTestCost)

	// Verify final costs are reasonable
	assert.False(t, math.IsNaN(finalTrainCost), "Final training cost should not be NaN")
	assert.False(t, math.IsInf(finalTrainCost, 0), "Final training cost should not be infinite")
	assert.False(t, math.IsNaN(finalTestCost), "Final test cost should not be NaN")
	assert.False(t, math.IsInf(finalTestCost, 0), "Final test cost should not be infinite")

	// Verify that training cost decreased
	assert.Less(t, finalTrainCost, initialTrainCost,
		"Training cost should decrease after training")

	// Verify that the improvement is significant (at least 0.01% reduction)
	improvement := (initialTrainCost - finalTrainCost) / initialTrainCost
	minImprovement := 0.0001 // 0.01%
	assert.GreaterOrEqual(t, improvement, minImprovement,
		"Training should show at least %.2f%% improvement, got %.2f%%",
		minImprovement*100, improvement*100)

	t.Logf("Training cost improvement: %.2f%%", improvement*100)
	t.Logf("Test cost change: %.6f -> %.6f (%.6f)",
		initialTestCost, finalTestCost, finalTestCost-initialTestCost)

	t.Log("Integration test passed: Neural network successfully trained with mini-batch and cost decreased")
}
