package gonn

import (
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gonum.org/v1/gonum/mat"
)

// Embedding Softmax does not guarantee that a custom activator computes softmax.
type overriddenSoftmax struct{ Softmax }

func (overriddenSoftmax) Activate(z *mat.VecDense) *mat.VecDense {
	return ReLU{}.Activate(z)
}

type countingOptimizer struct{ calls int }

func (o *countingOptimizer) UpdateWeightsAndBiases(nn *NeuralNetwork, weights []*mat.Dense, biases []*mat.VecDense) {
	o.calls++
	NewMutStandardOptimizer(0.1).UpdateWeightsAndBiases(nn, weights, biases)
}

func newOutputTestNetwork(activation Activator) *NeuralNetwork {
	nn := NewNeuralNetwork(1, nil, LayerSpec{Size: 2, ActivationFunction: activation}, false)
	// Replace random initialization with fixed parameters. ReLU produces [0.4, 0.2].
	nn.TrainableLayers[0].Weights = mat.NewDense(2, 1, []float64{0.4, 0.2})
	return nn
}

func TestUnsupportedOutputActivation(t *testing.T) {
	activations := []struct {
		name       string
		activation Activator
	}{
		{"ReLU", ReLU{}},
		{"ReLU pointer", &ReLU{}},
		{"LeakyReLU", NewDefaultLeakyReLU()},
		{"Softplus", Softplus{}},
		{"custom", overriddenSoftmax{}},
		{"nil", nil},
		{"nil Softmax pointer", (*Softmax)(nil)},
	}
	operations := []struct {
		name string
		run  func(*NeuralNetwork, []*mat.VecDense, []*mat.VecDense) error
	}{
		{"Cost", func(nn *NeuralNetwork, x, y []*mat.VecDense) error { _, err := nn.Cost(x, y); return err }},
		{"trainBatch", func(nn *NeuralNetwork, x, y []*mat.VecDense) error { return nn.trainBatch(x, y, nil) }},
		{"gradient checking", func(nn *NeuralNetwork, x, y []*mat.VecDense) error { return nn.trainBatch(x, y, &GradCheckConfig{}) }},
		{"TrainFull", func(nn *NeuralNetwork, x, y []*mat.VecDense) error { return nn.TrainFull(x, y, 1, nil) }},
		{"TrainMiniBatch", func(nn *NeuralNetwork, x, y []*mat.VecDense) error {
			return nn.TrainMiniBatch(x, y, 1, 1, ValidationData{}, nil)
		}},
		{"zero epochs full", func(nn *NeuralNetwork, x, y []*mat.VecDense) error { return nn.TrainFull(x, y, 0, nil) }},
		{"zero epochs mini", func(nn *NeuralNetwork, x, y []*mat.VecDense) error {
			return nn.TrainMiniBatch(x, y, 0, 1, ValidationData{}, nil)
		}},
		{"empty batch", func(nn *NeuralNetwork, _, _ []*mat.VecDense) error { return nn.trainBatch(nil, nil, nil) }},
		{"empty full", func(nn *NeuralNetwork, _, _ []*mat.VecDense) error { return nn.TrainFull(nil, nil, 1, nil) }},
		{"empty mini", func(nn *NeuralNetwork, _, _ []*mat.VecDense) error {
			return nn.TrainMiniBatch(nil, nil, 1, 1, ValidationData{}, nil)
		}},
	}
	for _, activation := range activations {
		for _, operation := range operations {
			t.Run(activation.name+"/"+operation.name, func(t *testing.T) {
				// Check the current exported configuration, not just constructor inputs.
				nn := newOutputTestNetwork(Softmax{})
				nn.TrainableLayers[0].ActivationFunction = activation.activation
				optimizer := &countingOptimizer{}
				nn.MutOptimizer = optimizer
				before := nn.unroll()
				x := []*mat.VecDense{mat.NewVecDense(1, []float64{1}), mat.NewVecDense(1, []float64{2})}
				y := []*mat.VecDense{mat.NewVecDense(2, []float64{1, 0}), mat.NewVecDense(2, []float64{0, 1})}
				xBefore, yBefore := append([]*mat.VecDense(nil), x...), append([]*mat.VecDense(nil), y...)

				err := operation.run(nn, x, y)
				require.ErrorContains(t, err, "categorical cross-entropy")
				assert.ErrorContains(t, err, "Softmax")
				assert.ErrorContains(t, err, fmt.Sprintf("got %T", activation.activation))
				assert.Zero(t, optimizer.calls)
				assert.Equal(t, before.RawVector().Data, nn.unroll().RawVector().Data)
				for i := range x {
					assert.Same(t, xBefore[i], x[i], "inputs must not be shuffled")
					assert.Same(t, yBefore[i], y[i], "labels must not be shuffled")
				}
			})
		}
	}
}

func TestMissingOutputLayer(t *testing.T) {
	nn := &NeuralNetwork{}
	_, err := nn.Cost(nil, nil)
	require.ErrorContains(t, err, "no output layer")
	require.ErrorContains(t, nn.trainBatch(nil, nil, nil), "no output layer")
	require.ErrorContains(t, nn.TrainFull(nil, nil, 0, nil), "no output layer")
	require.ErrorContains(t, nn.TrainMiniBatch(nil, nil, 0, 1, ValidationData{}, nil), "no output layer")
}

func TestReLUOutputInference(t *testing.T) {
	nn := newOutputTestNetwork(ReLU{})
	input := mat.NewVecDense(1, []float64{1})
	assert.Equal(t, []float64{0.4, 0.2}, nn.FeedForward(input).RawVector().Data)
	result := nn.FeedForwardWithCapture(input)
	assert.Equal(t, []float64{0.4, 0.2}, result.As[len(result.As)-1].RawVector().Data)
}

func TestSoftmaxTrainingStep(t *testing.T) {
	for _, activation := range []Activator{Softmax{}, &Softmax{}} {
		for _, miniBatch := range []bool{false, true} {
			t.Run(fmt.Sprintf("%T/mini=%t", activation, miniBatch), func(t *testing.T) {
				nn := newOutputTestNetwork(activation)
				nn.MutOptimizer = NewMutStandardOptimizer(0.1)
				x := []*mat.VecDense{mat.NewVecDense(1, []float64{1})}
				y := []*mat.VecDense{mat.NewVecDense(2, []float64{1, 0})}
				p := 1 / (1 + math.Exp(-0.2))
				cost, err := nn.Cost(x, y)
				require.NoError(t, err)
				assert.InDelta(t, -math.Log(p), cost, 1e-12)
				if miniBatch {
					err = nn.TrainMiniBatch(x, y, 1, 1, ValidationData{}, nil)
				} else {
					err = nn.TrainFull(x, y, 1, nil)
				}
				require.NoError(t, err)
				// dL/dz = [p-1, 1-p]; x=1 gives the same weight and bias gradients.
				step := 0.1 * (1 - p)
				assert.InDeltaSlice(t, []float64{0.4 + step, 0.2 - step, step, -step}, nn.unroll().RawVector().Data, 1e-12)
				newCost, err := nn.Cost(x, y)
				require.NoError(t, err)
				assert.Less(t, newCost, cost)
			})
		}
	}
}

func TestSoftmaxBatchGradientsMatchCost(t *testing.T) {
	nn := NewNeuralNetwork(2, []LayerSpec{{Size: 2, ActivationFunction: ReLU{}}}, LayerSpec{Size: 2, ActivationFunction: Softmax{}}, false)
	// Hidden pre-activations stay positive, away from ReLU's kink at zero.
	nn = nn.fromParams([]float64{0.2, 0.3, 0.4, 0.1, 0.2, 0.1, 0.3, -0.2, -0.1, 0.4, 0.1, -0.1})
	x := []*mat.VecDense{mat.NewVecDense(2, []float64{1, 0.5}), mat.NewVecDense(2, []float64{0.5, 1})}
	y := []*mat.VecDense{mat.NewVecDense(2, []float64{1, 0}), mat.NewVecDense(2, []float64{0.25, 0.75})}
	before := nn.unroll().RawVector().Data
	const h, rate = 1e-6, 0.1
	numerical := make([]float64, len(before))
	for i := range before {
		// Use independent networks so this test does not depend on the built-in gradient checker.
		plus, minus := append([]float64(nil), before...), append([]float64(nil), before...)
		plus[i] += h
		minus[i] -= h
		costPlus, err := nn.fromParams(plus).Cost(x, y)
		require.NoError(t, err)
		costMinus, err := nn.fromParams(minus).Cost(x, y)
		require.NoError(t, err)
		numerical[i] = (costPlus - costMinus) / (2 * h)
	}
	nn.MutOptimizer = NewMutStandardOptimizer(rate)
	require.NoError(t, nn.trainBatch(x, y, nil))
	after := nn.unroll().RawVector().Data
	for i := range before {
		assert.InDelta(t, numerical[i], (before[i]-after[i])/rate, 1e-8, "parameter %d", i)
	}
}
