package gonn

import (
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"time"

	"gonum.org/v1/gonum/mat"
)

var (
	// eps (short for epsilon) is used in gradient checking
	eps = 1e-4 // 10^-4 = 0.0001

	// debugTiming enables detailed timing output for performance analysis
	debugTiming = false

	// debugLogger is used for timing output when debugTiming is enabled
	debugLogger = createDebugLogger()
)

// createDebugLogger creates a logger that outputs to stdout when debugging is enabled,
// or discards output when disabled
func createDebugLogger() *log.Logger {
	if debugTiming {
		return log.New(os.Stdout, "", 0) // No timestamp prefix for cleaner output
	}
	return log.New(io.Discard, "", 0)
}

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

// NewNeuralNetwork creates a new NeuralNetwork. Inference supports any Activator;
// training and Cost require Softmax (or a non-nil *Softmax) as the output activation
// because they use categorical cross-entropy.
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
	for l := range nn.TrainableLayers {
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
	for _, tl := range nn.TrainableLayers {
		z := nn.computeZ(a, tl.Weights, tl.Biases)
		a = tl.ActivationFunction.Activate(z)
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

// validateOutputActivation checks the activation/loss pairing at the point of use,
// since callers can change the exported TrainableLayers after construction.
func (nn *NeuralNetwork) validateOutputActivation() error {
	if len(nn.TrainableLayers) == 0 {
		return fmt.Errorf("categorical cross-entropy requires a Softmax output layer; network has no output layer")
	}

	activation := nn.TrainableLayers[len(nn.TrainableLayers)-1].ActivationFunction
	switch a := activation.(type) {
	case Softmax:
		return nil
	case *Softmax:
		if a != nil {
			return nil
		}
	}
	return fmt.Errorf("categorical cross-entropy requires output activation Softmax or non-nil *Softmax; got %T", activation)
}

// Cost returns the mean categorical cross-entropy. It requires a Softmax output
// activation and targets representing probability distributions (e.g. one-hot labels).
func (nn *NeuralNetwork) Cost(inputs, expected []*mat.VecDense) (float64, error) {
	if err := nn.validateOutputActivation(); err != nil {
		return 0, err
	}
	if len(inputs) != len(expected) {
		return 0, fmt.Errorf("inputs and expected arrays must have the same length")
	}

	var totalLoss float64
	var totalFeedForwardTime time.Duration
	var totalLossTime time.Duration

	costStart := time.Now()

	for i := range inputs {
		ffStart := time.Now()
		pred := nn.FeedForward(inputs[i])
		ffTime := time.Since(ffStart)
		totalFeedForwardTime += ffTime

		lossStart := time.Now()
		loss, err := CategoricalCrossEntropyProb(pred, expected[i])
		lossTime := time.Since(lossStart)
		totalLossTime += lossTime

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

	totalCostTime := time.Since(costStart)
	debugLogger.Printf("    Cost breakdown: total=%v, feedforward=%v (%.1f%%), loss=%v (%.1f%%), samples=%d\n",
		totalCostTime, totalFeedForwardTime, float64(totalFeedForwardTime)/float64(totalCostTime)*100,
		totalLossTime, float64(totalLossTime)/float64(totalCostTime)*100, len(inputs))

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
// Returns immediately if the batch is empty, after validating the output activation.
//
// If gradCheckCfg is nil, gradient checking is disabled. Otherwise, gradient checking
// is performed using the configuration specified in gradCheckCfg.
func (nn *NeuralNetwork) trainBatch(trainImages, trainLabels []*mat.VecDense, gradCheckCfg *GradCheckConfig) error {
	if err := nn.validateOutputActivation(); err != nil {
		return err
	}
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
		// The validated Softmax + categorical cross-entropy pairing permits this
		// simplification for target distributions whose entries sum to one.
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

	if gradCheckCfg != nil {
		fmt.Println("begin gradient checking")

		gradVec := nn.unrollGradients(accumulatedGradWeights, accumulatedGradBiases)

		fmt.Println("computing approximateGradients (this may take a bit)...")
		gradApprox, err := nn.approximateGradients(trainImages, trainLabels) // uses central diff with eps=1e-4
		if err != nil {
			return fmt.Errorf("approximating gradients in gradient check: %w", err)
		}

		cos := cosSim(gradVec, gradApprox)
		scale := scaleRatio(gradVec, gradApprox)
		rel, abs := relL2(gradVec, gradApprox)
		fmt.Printf("cos=%.6f, scale=%.6f, relL2=%.3e\n", cos, scale, rel)
		printLayerDiffs(gradVec, gradApprox, nn.layerSpans())

		cosTol := 0.9999
		absTol := 1e-12 // tiny absolute floor for zero-ish cases

		if gradCheckCfg.KinkAware {
			// ReLU-style default: loosen relative tol, allow larger rel if vectors align
			relTol := math.Max(1e-6, 10*eps) // ~1e-3 for eps=1e-4
			pass := (rel <= relTol) || (cos >= cosTol && rel <= 5e-3) || (abs <= absTol)
			if !pass {
				return fmt.Errorf("failed gradient check (kink-aware): relL2=%.3e (tol=%.3e), cos=%.6f (tol=%.4f)",
					rel, relTol, cos, cosTol)
			}
		} else {
			// Smooth activations (Softplus, etc.): be strict
			relTol := 1e-6
			pass := (rel <= relTol) || (abs <= absTol)
			if !pass {
				return fmt.Errorf("failed gradient check: relL2=%.3e (tol=%.3e)", rel, relTol)
			}
		}

		fmt.Println("gradient check passed")
	}

	// Apply the averaged gradients once
	if nn.MutOptimizer != nil {
		nn.MutOptimizer.UpdateWeightsAndBiases(nn, accumulatedGradWeights, accumulatedGradBiases)
	}

	return nil
}

type GradCheckConfig struct {
	KinkAware bool
}

func (nn *NeuralNetwork) layerSpans() [][2]int {
	spans := make([][2]int, 0, len(nn.TrainableLayers)*2)
	off := 0
	for _, L := range nn.TrainableLayers {
		r, c := L.Weights.Dims()
		wN := r * c
		spans = append(spans, [2]int{off, off + wN})
		off += wN

		bN := L.Biases.Len()
		spans = append(spans, [2]int{off, off + bN})
		off += bN
	}
	return spans
}

func printLayerDiffs(ga, gn *mat.VecDense, spans [][2]int) {
	for i, s := range spans {
		a := ga.SliceVec(s[0], s[1])
		n := gn.SliceVec(s[0], s[1])
		diff := mat.NewVecDense(s[1]-s[0], nil)
		diff.SubVec(a, n)

		na := mat.Norm(a, 2)
		nb := mat.Norm(n, 2)
		nd := mat.Norm(diff, 2)
		rel := nd / math.Max(1, math.Max(na, nb))

		// Even indices = weights for layer i/2, odd = biases
		kind := "W"
		li := i / 2
		if i%2 == 1 {
			kind = "b"
		}
		fmt.Printf("L%02d.%s: |ga|=%.3e |gn|=%.3e |diff|=%.3e rel=%.3e\n",
			li, kind, na, nb, nd, rel)
	}
}

func dot(a, b *mat.VecDense) float64 {
	var s float64
	for i := 0; i < a.Len(); i++ {
		s += a.AtVec(i) * b.AtVec(i)
	}
	return s
}

func cosSim(a, b *mat.VecDense) float64 {
	na, nb := mat.Norm(a, 2), mat.Norm(b, 2)
	if na == 0 || nb == 0 {
		return 0
	}
	return dot(a, b) / (na * nb)
}

func scaleRatio(a, b *mat.VecDense) float64 { // ≈ ||a||/||b||
	return mat.Norm(a, 2) / math.Max(1e-12, mat.Norm(b, 2))
}

// relL2 returns (relativeL2, absL2) between vectors a and b.
func relL2(a, b *mat.VecDense) (float64, float64) {
	if a.Len() != b.Len() {
		panic("relL2: length mismatch")
	}
	diff := mat.NewVecDense(a.Len(), nil)
	diff.SubVec(a, b)

	na := mat.Norm(a, 2)
	nb := mat.Norm(b, 2)
	nd := mat.Norm(diff, 2)

	denom := math.Max(1.0, math.Max(na, nb))
	return nd / denom, nd
}

// EuclideanDistance computes ||a - b||_2 via a temporary diff.
func EuclideanDistance(a, b *mat.VecDense) (float64, error) {
	if a == nil || b == nil || a.Len() != b.Len() {
		return 0, errors.New("nil or length mismatch")
	}
	var diff mat.VecDense
	diff.SubVec(a, b)              // diff = a - b
	return mat.Norm(&diff, 2), nil // 2-norm (Euclidean) for vectors
}

func (nn *NeuralNetwork) approximateGradients(trainImages, trainLabels []*mat.VecDense) (*mat.VecDense, error) {
	totalParams := nn.paramCount()
	debugLogger.Printf("Starting gradient approximation for %d parameters...\n", totalParams)

	gradApprox := make([]float64, totalParams)

	// Get pointers to actual parameter locations for direct modification
	startPointers := time.Now()
	paramPtrs := nn.getParameterPointers()
	pointersTime := time.Since(startPointers)
	debugLogger.Printf("Getting parameter pointers took: %v\n", pointersTime)

	var totalCostTime time.Duration
	var totalModifyTime time.Duration

	overallStart := time.Now()

	for i, paramPtr := range paramPtrs {
		if i%100 == 0 || i < 10 {
			elapsed := time.Since(overallStart)
			avgPerParam := elapsed / time.Duration(i+1)
			remaining := avgPerParam * time.Duration(totalParams-i-1)
			debugLogger.Printf("Processing parameter %d/%d (%.1f%%) - elapsed: %v, avg/param: %v, est remaining: %v\n",
				i+1, totalParams, float64(i+1)/float64(totalParams)*100, elapsed, avgPerParam, remaining)
		}

		modifyStart := time.Now()
		orig := *paramPtr

		// Compute cost with parameter + eps
		*paramPtr = orig + eps
		modifyTime1 := time.Since(modifyStart)

		costStart := time.Now()
		costPlus, err := nn.Cost(trainImages, trainLabels)
		costTime1 := time.Since(costStart)
		if err != nil {
			return nil, err
		}

		modifyStart2 := time.Now()
		// Compute cost with parameter - eps
		*paramPtr = orig - eps
		modifyTime2 := time.Since(modifyStart2)

		costStart2 := time.Now()
		costMinus, err := nn.Cost(trainImages, trainLabels)
		costTime2 := time.Since(costStart2)
		if err != nil {
			return nil, err
		}

		modifyStart3 := time.Now()
		// Calculate gradient approximation
		dApprox := (costPlus - costMinus) / (2 * eps)
		gradApprox[i] = dApprox

		// Restore original value
		*paramPtr = orig
		modifyTime3 := time.Since(modifyStart3)

		totalCostTime += costTime1 + costTime2
		totalModifyTime += modifyTime1 + modifyTime2 + modifyTime3

		// Print detailed timing for first few parameters
		if i < 3 {
			debugLogger.Printf("  Param %d: modify=%v, cost1=%v, cost2=%v, total=%v\n",
				i, modifyTime1+modifyTime2+modifyTime3, costTime1, costTime2, costTime1+costTime2)
		}
	}

	totalElapsed := time.Since(overallStart)
	debugLogger.Printf("Completed gradient approximation for all %d parameters\n", totalParams)
	debugLogger.Printf("Total time: %v\n", totalElapsed)
	debugLogger.Printf("Time breakdown: cost computations=%v (%.1f%%), modifications=%v (%.1f%%), other=%v\n",
		totalCostTime, float64(totalCostTime)/float64(totalElapsed)*100,
		totalModifyTime, float64(totalModifyTime)/float64(totalElapsed)*100,
		totalElapsed-totalCostTime-totalModifyTime)

	return mat.NewVecDense(len(gradApprox), gradApprox), nil
}

func (nn *NeuralNetwork) fromParams(params []float64) *NeuralNetwork {
	// Create layer specs from existing layers
	layerSpecs := make([]LayerSpec, len(nn.TrainableLayers))
	for i, layer := range nn.TrainableLayers {
		layerSpecs[i] = LayerSpec{
			Size:               layer.Size,
			ActivationFunction: layer.ActivationFunction,
		}
	}

	// Create new neural network with same structure
	newNN := &NeuralNetwork{
		InputSize:       nn.InputSize,
		TrainableLayers: make([]TrainableLayer, len(nn.TrainableLayers)),
		MutOptimizer:    nn.MutOptimizer,
	}

	// Copy layer structure
	for i, spec := range layerSpecs {
		newNN.TrainableLayers[i] = TrainableLayer{
			Size:               spec.Size,
			ActivationFunction: spec.ActivationFunction,
		}
	}

	// Populate weights and biases from params in the same order as unroll()
	paramIndex := 0
	for l := range newNN.TrainableLayers {
		// Determine previous layer size for weight dimensions
		previousSize := newNN.InputSize
		if l > 0 {
			previousSize = newNN.TrainableLayers[l-1].Size
		}

		// Set up weight matrix dimensions
		rows := newNN.TrainableLayers[l].Size
		cols := previousSize

		// Extract weights from params
		weightData := make([]float64, rows*cols)
		copy(weightData, params[paramIndex:paramIndex+rows*cols])
		newNN.TrainableLayers[l].Weights = mat.NewDense(rows, cols, weightData)
		paramIndex += rows * cols

		// Extract biases from params
		biasSize := newNN.TrainableLayers[l].Size
		biasData := make([]float64, biasSize)
		copy(biasData, params[paramIndex:paramIndex+biasSize])
		newNN.TrainableLayers[l].Biases = mat.NewVecDense(biasSize, biasData)
		paramIndex += biasSize
	}

	return newNN
}

// TrainFull trains the neural network using full-batch gradient descent.
// It requires a Softmax output activation and probability-distribution targets.
// The entire training dataset is processed as a single batch in each epoch,
// computing gradients across all samples before updating weights once per epoch.
//
// This method is suitable for smaller datasets where you want very stable
// gradient updates, but may be slower and use more memory than mini-batch
// training for larger datasets.
//
// If gradCheckCfg is nil, gradient checking is disabled. Otherwise, gradient checking
// is performed using the configuration specified in gradCheckCfg.
func (nn *NeuralNetwork) TrainFull(trainImages, trainLabels []*mat.VecDense, epochs int, gradCheckCfg *GradCheckConfig) error {
	if err := nn.validateOutputActivation(); err != nil {
		return err
	}
	for epoch := range epochs {
		epochStart := time.Now()

		err := nn.trainBatch(trainImages, trainLabels, gradCheckCfg) // Process entire dataset as one batch
		if err != nil {
			return fmt.Errorf("training a batch: %w", err)
		}

		// Calculate training loss for monitoring
		trainLoss, err := nn.Cost(trainImages, trainLabels)
		if err != nil {
			fmt.Printf("Error calculating training loss: %v\n", err)
			continue
		}

		epochDuration := time.Since(epochStart)
		fmt.Printf("Epoch %d - Train Loss: %.6f (took %v)\n", epoch+1, trainLoss, epochDuration)
	}

	return nil
}

// TrainMiniBatch trains the neural network using mini-batch gradient descent.
// It requires a Softmax output activation and probability-distribution targets.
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
//   - gradCheckCfg: Optional gradient checking configuration.
func (nn *NeuralNetwork) TrainMiniBatch(trainImages, trainLabels []*mat.VecDense, epochs, batchSize int, validation ValidationData, gradCheckCfg *GradCheckConfig) error {
	if err := nn.validateOutputActivation(); err != nil {
		return err
	}
	for epoch := 0; epoch < epochs; epoch++ {
		epochStart := time.Now()

		shuffle(trainImages, trainLabels)

		for i := 0; i < len(trainImages); i += batchSize {
			end := i + batchSize
			if end > len(trainImages) {
				end = len(trainImages)
			}

			miniBatchImages := trainImages[i:end]
			miniBatchLabels := trainLabels[i:end]

			err := nn.trainBatch(miniBatchImages, miniBatchLabels, gradCheckCfg)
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

		epochDuration := time.Since(epochStart)

		// Check if validation data is provided
		if validation.IsEmpty() {
			// No validation data - just show training loss
			fmt.Printf("Epoch %d - Train Loss: %.6f (took %v)\n", epoch+1, trainLoss, epochDuration)
		} else {
			// Calculate validation loss
			valLoss, err := nn.Cost(validation.Images, validation.Labels)
			if err != nil {
				fmt.Printf("Error calculating validation loss: %v\n", err)
				fmt.Printf("Epoch %d - Train Loss: %.6f (took %v)\n", epoch+1, trainLoss, epochDuration)
				continue
			}

			// Show both training and validation loss
			fmt.Printf("Epoch %d - Train Loss: %.6f, Val Loss: %.6f (took %v)\n", epoch+1, trainLoss, valLoss, epochDuration)
		}
	}

	return nil
}

// paramCount returns the total number of parameters (weights + biases) across all trainable layers.
func (nn *NeuralNetwork) paramCount() int {
	total := 0
	for _, layer := range nn.TrainableLayers {
		r, c := layer.Weights.Dims()
		total += r * c
		total += layer.Biases.Len()
	}
	return total
}

// getParameterPointers returns pointers to all parameters in the same order as unroll().
// This allows direct modification of parameters without copying.
func (nn *NeuralNetwork) getParameterPointers() []*float64 {
	var ptrs []*float64
	for _, layer := range nn.TrainableLayers {
		// Add pointers to weight matrix elements
		weightData := layer.Weights.RawMatrix().Data
		for i := range weightData {
			ptrs = append(ptrs, &weightData[i])
		}
		// Add pointers to bias vector elements
		biasData := layer.Biases.RawVector().Data
		for i := range biasData {
			ptrs = append(ptrs, &biasData[i])
		}
	}
	return ptrs
}

// unroll flattens all neural network parameters (weights and biases) into a single vector.
// Parameters are ordered from first hidden layer to output layer, with weights before biases
// for each layer.
//
// Returns a vector containing all parameters concatenated in the following order:
//   - Hidden layer 0: weights (row-major), then biases
//   - Hidden layer 1: weights (row-major), then biases
//   - ...
//   - Output layer: weights (row-major), then biases
func (nn *NeuralNetwork) unroll() *mat.VecDense {
	allParams := make([]float64, 0, nn.paramCount())
	for _, layer := range nn.TrainableLayers {
		allParams = append(allParams, layer.Weights.RawMatrix().Data...)
		allParams = append(allParams, layer.Biases.RawVector().Data...)
	}
	return mat.NewVecDense(len(allParams), allParams)
}

func (nn *NeuralNetwork) unrollGradients(weights []*mat.Dense, biases []*mat.VecDense) *mat.VecDense {
	allComponents := make([]float64, 0, nn.paramCount())
	for l := range len(nn.TrainableLayers) {
		allComponents = append(allComponents, weights[l].RawMatrix().Data...)
		allComponents = append(allComponents, biases[l].RawVector().Data...)
	}
	return mat.NewVecDense(len(allComponents), allComponents)
}
