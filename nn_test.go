package gonn

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestUnroll(t *testing.T) {
	tests := []struct {
		name         string
		inputSize    int
		hiddenLayers []LayerSpec
		outputLayer  LayerSpec
	}{
		{
			name:      "simple 2-2-1 network",
			inputSize: 2,
			hiddenLayers: []LayerSpec{
				{Size: 2, ActivationFunction: ReLU{}},
			},
			outputLayer: LayerSpec{Size: 1, ActivationFunction: Softmax{}},
		},
		{
			name:      "3-4-3-2 network",
			inputSize: 3,
			hiddenLayers: []LayerSpec{
				{Size: 4, ActivationFunction: ReLU{}},
				{Size: 3, ActivationFunction: ReLU{}},
			},
			outputLayer: LayerSpec{Size: 2, ActivationFunction: Softmax{}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			nn := NewNeuralNetwork(tt.inputSize, tt.hiddenLayers, tt.outputLayer, false)

			// Get unrolled parameters
			unrolled := nn.unroll()

			// Verify the length matches expected parameter count
			expectedCount := nn.paramCount()
			assert.Equal(t, expectedCount, unrolled.Len(), "unrolled length should match param count")

			// Verify the unrolled vector contains actual parameter values
			// Check that unrolled contains weights and biases from first layer
			layer0WeightSize := nn.TrainableLayers[0].Weights.RawMatrix().Rows * nn.TrainableLayers[0].Weights.RawMatrix().Cols
			layer0BiasSize := nn.TrainableLayers[0].Biases.Len()

			// First layer weights should be at the beginning
			for i := range layer0WeightSize {
				expected := nn.TrainableLayers[0].Weights.RawMatrix().Data[i]
				actual := unrolled.AtVec(i)
				assert.Equal(t, expected, actual, "first layer weight at index %d should match", i)
			}

			// First layer biases should follow weights
			for i := range layer0BiasSize {
				expected := nn.TrainableLayers[0].Biases.AtVec(i)
				actual := unrolled.AtVec(layer0WeightSize + i)
				assert.Equal(t, expected, actual, "first layer bias at index %d should match", i)
			}
		})
	}
}

func TestFromParams(t *testing.T) {
	tests := []struct {
		name         string
		inputSize    int
		hiddenLayers []LayerSpec
		outputLayer  LayerSpec
	}{
		{
			name:      "simple 2-2-1 network",
			inputSize: 2,
			hiddenLayers: []LayerSpec{
				{Size: 2, ActivationFunction: ReLU{}},
			},
			outputLayer: LayerSpec{Size: 1, ActivationFunction: Softmax{}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create original network
			original := NewNeuralNetwork(tt.inputSize, tt.hiddenLayers, tt.outputLayer, false)

			// Create known parameter values
			params := make([]float64, original.paramCount())
			for i := range params {
				params[i] = float64(i + 1) // Use predictable values: 1, 2, 3, ...
			}

			// Create network from params
			newNN := original.fromParams(params)

			// Verify structure matches
			assert.Equal(t, original.InputSize, newNN.InputSize, "input size should match")
			assert.Equal(t, len(original.TrainableLayers), len(newNN.TrainableLayers), "layer count should match")

			// Verify each layer structure
			for i, originalLayer := range original.TrainableLayers {
				newLayer := newNN.TrainableLayers[i]
				assert.Equal(t, originalLayer.Size, newLayer.Size, "layer %d size should match", i)

				// Verify dimensions
				origRows, origCols := originalLayer.Weights.Dims()
				newRows, newCols := newLayer.Weights.Dims()
				assert.Equal(t, origRows, newRows, "layer %d weight rows should match", i)
				assert.Equal(t, origCols, newCols, "layer %d weight cols should match", i)
				assert.Equal(t, originalLayer.Biases.Len(), newLayer.Biases.Len(), "layer %d bias length should match", i)
			}

			// Verify parameters were set correctly by unrolling the new network
			newUnrolled := newNN.unroll()
			require.Equal(t, len(params), newUnrolled.Len(), "parameter counts should match")

			for i, expected := range params {
				actual := newUnrolled.AtVec(i)
				assert.Equal(t, expected, actual, "parameter at index %d should match", i)
			}
		})
	}
}

func TestRoundTrip(t *testing.T) {
	tests := []struct {
		name         string
		inputSize    int
		hiddenLayers []LayerSpec
		outputLayer  LayerSpec
	}{
		{
			name:      "simple 2-2-1 network",
			inputSize: 2,
			hiddenLayers: []LayerSpec{
				{Size: 2, ActivationFunction: ReLU{}},
			},
			outputLayer: LayerSpec{Size: 1, ActivationFunction: Softmax{}},
		},
		{
			name:      "3-4-3-2 network",
			inputSize: 3,
			hiddenLayers: []LayerSpec{
				{Size: 4, ActivationFunction: ReLU{}},
				{Size: 3, ActivationFunction: ReLU{}},
			},
			outputLayer: LayerSpec{Size: 2, ActivationFunction: Softmax{}},
		},
		{
			name:         "single layer 5-3 network",
			inputSize:    5,
			hiddenLayers: []LayerSpec{},
			outputLayer:  LayerSpec{Size: 3, ActivationFunction: Softmax{}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create original network with random weights
			original := NewNeuralNetwork(tt.inputSize, tt.hiddenLayers, tt.outputLayer, true)

			// Round trip: unroll -> fromParams
			unrolled := original.unroll()
			reconstructed := original.fromParams(unrolled.RawVector().Data)

			// Verify structure matches exactly
			assert.Equal(t, original.InputSize, reconstructed.InputSize, "input size should match")
			assert.Equal(t, len(original.TrainableLayers), len(reconstructed.TrainableLayers), "layer count should match")

			// Verify each layer matches exactly
			for i, originalLayer := range original.TrainableLayers {
				reconstructedLayer := reconstructed.TrainableLayers[i]

				// Check dimensions
				assert.Equal(t, originalLayer.Size, reconstructedLayer.Size, "layer %d size should match", i)

				// Check weight matrices are identical
				origRows, origCols := originalLayer.Weights.Dims()
				reconRows, reconCols := reconstructedLayer.Weights.Dims()
				assert.Equal(t, origRows, reconRows, "layer %d weight rows should match", i)
				assert.Equal(t, origCols, reconCols, "layer %d weight cols should match", i)

				// Check every weight value
				for r := range origRows {
					for c := range origCols {
						expected := originalLayer.Weights.At(r, c)
						actual := reconstructedLayer.Weights.At(r, c)
						assert.Equal(t, expected, actual, "layer %d weight at (%d,%d) should match", i, r, c)
					}
				}

				// Check bias vectors are identical
				assert.Equal(t, originalLayer.Biases.Len(), reconstructedLayer.Biases.Len(), "layer %d bias length should match", i)
				for j := range originalLayer.Biases.Len() {
					expected := originalLayer.Biases.AtVec(j)
					actual := reconstructedLayer.Biases.AtVec(j)
					assert.Equal(t, expected, actual, "layer %d bias at index %d should match", i, j)
				}
			}

			// Additional verification: unroll the reconstructed network and compare
			reconstructedUnrolled := reconstructed.unroll()
			assert.Equal(t, unrolled.Len(), reconstructedUnrolled.Len(), "unrolled lengths should match")

			for i := range unrolled.Len() {
				expected := unrolled.AtVec(i)
				actual := reconstructedUnrolled.AtVec(i)
				assert.Equal(t, expected, actual, "unrolled parameter at index %d should match", i)
			}
		})
	}
}

func TestFromParamsWithOptimizer(t *testing.T) {
	// Create original network with an optimizer
	original := NewNeuralNetwork(2, []LayerSpec{{Size: 3, ActivationFunction: ReLU{}}}, LayerSpec{Size: 1, ActivationFunction: Softmax{}}, false)

	// Set a mock optimizer (this would need to be a real optimizer in practice)
	// For now we'll just verify the optimizer reference is copied
	// original.MutOptimizer = &SomeOptimizer{}

	unrolled := original.unroll()
	reconstructed := original.fromParams(unrolled.RawVector().Data)

	// Verify optimizer is copied (will be same reference)
	assert.Equal(t, original.MutOptimizer, reconstructed.MutOptimizer, "optimizer should be the same reference")
}

func TestParameterCount(t *testing.T) {
	tests := []struct {
		name          string
		inputSize     int
		hiddenLayers  []LayerSpec
		outputLayer   LayerSpec
		expectedCount int
	}{
		{
			name:      "2-2-1 network",
			inputSize: 2,
			hiddenLayers: []LayerSpec{
				{Size: 2, ActivationFunction: ReLU{}},
			},
			outputLayer:   LayerSpec{Size: 1, ActivationFunction: Softmax{}},
			expectedCount: (2*2 + 2) + (2*1 + 1), // (weights + biases) for each layer
		},
		{
			name:      "3-4-3-2 network",
			inputSize: 3,
			hiddenLayers: []LayerSpec{
				{Size: 4, ActivationFunction: ReLU{}},
				{Size: 3, ActivationFunction: ReLU{}},
			},
			outputLayer:   LayerSpec{Size: 2, ActivationFunction: Softmax{}},
			expectedCount: (3*4 + 4) + (4*3 + 3) + (3*2 + 2), // layer by layer
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			nn := NewNeuralNetwork(tt.inputSize, tt.hiddenLayers, tt.outputLayer, false)
			actualCount := nn.paramCount()
			assert.Equal(t, tt.expectedCount, actualCount, "parameter count should match expected")

			// Also verify unroll produces the right length
			unrolled := nn.unroll()
			assert.Equal(t, tt.expectedCount, unrolled.Len(), "unrolled length should match parameter count")
		})
	}
}
