package main

import (
	"fmt"

	"github.com/spf13/cobra"
	"gonum.org/v1/gonum/mat"

	"github.com/maxjeffos/gonn"
	"github.com/maxjeffos/gonn/mnist"
)

var (
	trainingMode        string
	batchSize           int
	epochs              int
	samples             int
	optimizer           string
	learningRate        float64
	optGradientChecking bool
)

var rootCmd = &cobra.Command{
	Use:   "train",
	Short: "Train a neural network on MNIST data",
	Long:  `Train a neural network on MNIST data using either full batch or mini-batch gradient descent.`,
	RunE:  runTraining,
}

func init() {
	rootCmd.Flags().StringVar(&trainingMode, "training-mode", "full", "Training mode: 'full' or 'batch'")
	rootCmd.Flags().IntVar(&batchSize, "batch-size", 100, "Batch size for mini-batch training (only used in batch mode)")
	rootCmd.Flags().IntVar(&epochs, "epochs", 10, "Number of training epochs")
	rootCmd.Flags().IntVar(&samples, "samples", 0, "Limit number of training samples (0 = use all)")
	rootCmd.Flags().StringVar(&optimizer, "optimizer", "adam", "Optimizer type: 'adam' or 'standard'")
	rootCmd.Flags().Float64Var(&learningRate, "learning-rate", 0.001, "Learning rate")
	rootCmd.Flags().BoolVar(&optGradientChecking, "grad-check", false, "With gradient checking on each training epoch")
}

func runTraining(cmd *cobra.Command, args []string) error {
	// Validate training mode
	if trainingMode != "full" && trainingMode != "batch" {
		return fmt.Errorf("invalid training mode: %s. Must be 'full' or 'batch'", trainingMode)
	}

	// Validate optimizer
	if optimizer != "adam" && optimizer != "standard" {
		return fmt.Errorf("invalid optimizer: %s. Must be 'adam' or 'standard'", optimizer)
	}

	// Set default samples based on training mode if not specified
	if samples == 0 {
		if trainingMode == "full" {
			samples = 5000
		}
		// For batch mode, samples = 0 means use all data
	}

	// Adjust learning rate for standard optimizer if using default
	if optimizer == "standard" && learningRate == 0.001 {
		learningRate = 0.008
	}

	fmt.Printf("Training Configuration:\n")
	fmt.Printf("  Mode: %s\n", trainingMode)
	fmt.Printf("  Optimizer: %s\n", optimizer)
	fmt.Printf("  Learning Rate: %.4f\n", learningRate)
	fmt.Printf("  Epochs: %d\n", epochs)
	if trainingMode == "batch" {
		fmt.Printf("  Batch Size: %d\n", batchSize)
	}
	if samples > 0 {
		fmt.Printf("  Training Samples: %d\n", samples)
	} else {
		fmt.Printf("  Training Samples: all\n")
	}
	fmt.Println()

	// Create neural network
	hiddlenLayerActivationFn := gonn.ReLU{}

	hiddenLayers := []gonn.LayerSpec{
		{Size: 128, ActivationFunction: hiddlenLayerActivationFn},
		{Size: 64, ActivationFunction: hiddlenLayerActivationFn},
	}
	outputLayer := gonn.LayerSpec{Size: 10, ActivationFunction: gonn.Softmax{}}
	nn := gonn.NewNeuralNetwork(
		784,          // input size
		hiddenLayers, // hidden layers
		outputLayer,  // output layer
		true,         // initialize biases
	)

	// Test feed forward
	// TODO this seems pointless with a zero vector
	x := mat.NewVecDense(784, nil)
	fmt.Println("feed forward:")
	a := nn.FeedForward(x)
	fmt.Println(a)

	// Load MNIST data
	trainImages, trainLabels, testImages, testLabels, err := mnist.LoadMNIST()
	if err != nil {
		return fmt.Errorf("failed to load MNIST data: %w", err)
	}

	fmt.Printf("Loaded %d training images and %d test images\n", len(trainImages), len(testImages))

	// Limit training data if specified
	if samples > 0 && samples < len(trainImages) {
		trainImages = trainImages[:samples]
		trainLabels = trainLabels[:samples]
	}

	// Always limit test data for faster evaluation
	numTestSamples := 1000
	if numTestSamples < len(testImages) {
		testImages = testImages[:numTestSamples]
		testLabels = testLabels[:numTestSamples]
	}

	// Initialize optimizer
	if optimizer == "adam" {
		nn.MutOptimizer = gonn.NewAdamOptimizer(nn.WeightShapes(), nn.BiasShapes(), learningRate, 0.9, 0.999, 1e-8)
	} else {
		nn.MutOptimizer = gonn.NewMutStandardOptimizer(learningRate)
	}

	// Calculate and show initial costs
	initTrainingCost, err := nn.Cost(trainImages, trainLabels)
	if err != nil {
		return fmt.Errorf("failed to calculate initial training cost: %w", err)
	}
	fmt.Printf("Initial training cost: %.6f\n", initTrainingCost)

	initTestCost, err := nn.Cost(testImages, testLabels)
	if err != nil {
		return fmt.Errorf("failed to calculate initial test cost: %w", err)
	}
	fmt.Printf("Initial test cost: %.6f\n", initTestCost)
	fmt.Println()

	var gradCheckCfg *gonn.GradCheckConfig
	if optGradientChecking {
		gradCheckCfg = &gonn.GradCheckConfig{
			KinkAware: true, // true for ReLU
		}
	}

	// Train the neural network
	fmt.Printf("Starting %s training...\n", trainingMode)
	if trainingMode == "full" {
		err := nn.TrainFull(trainImages, trainLabels, epochs, gradCheckCfg)
		if err != nil {
			return fmt.Errorf("error in TrainFull: %w", err)
		}
	} else {
		var valData gonn.ValidationData
		err := nn.TrainMiniBatch(trainImages, trainLabels, epochs, batchSize, valData, gradCheckCfg)
		if err != nil {
			return fmt.Errorf("error in TrainFull: %w", err)
		}
	}

	fmt.Println("Training complete!")
	fmt.Println()

	// Calculate and show final costs
	finalTrainingCost, err := nn.Cost(trainImages, trainLabels)
	if err != nil {
		return fmt.Errorf("failed to calculate final training cost: %w", err)
	}
	fmt.Printf("Final training cost: %.6f\n", finalTrainingCost)

	finalTestCost, err := nn.Cost(testImages, testLabels)
	if err != nil {
		return fmt.Errorf("failed to calculate final test cost: %w", err)
	}
	fmt.Printf("Final test cost: %.6f\n", finalTestCost)

	// Show improvement
	fmt.Println()
	trainCostImprovementPercent := ((initTrainingCost - finalTrainingCost) / initTrainingCost) * 100
	fmt.Printf("Training cost improvement: %.6f -> %.6f (down by %.6f or %.2f%%)\n",
		initTrainingCost, finalTrainingCost, initTrainingCost-finalTrainingCost, trainCostImprovementPercent)

	testCostImprovementPercent := ((initTestCost - finalTestCost) / initTestCost) * 100
	fmt.Printf("Test cost improvement: %.6f -> %.6f (down by %.6f or %.2f%%)\n",
		initTestCost, finalTestCost, initTestCost-finalTestCost, testCostImprovementPercent)

	return nil
}

func main() {
	if err := rootCmd.Execute(); err != nil {
		// Cobra will print the error and exit with code 1
		return
	}
}
