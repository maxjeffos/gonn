package gonn

// type Optimizer interface {
// 	UpdateWeights(nn *NeuralNetwork, grad [][][]float64)
// 	UpdateBiases(nn *NeuralNetwork, grad [][]float64)
// }

type MutOptimizer interface {
	UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad []*Matrix, biasesGrad [][]float64)
}

type MutStandardOptimizer struct {
	learningRate float64
}

func NewMutStandardOptimizer(learningRate float64) *MutStandardOptimizer {
	return &MutStandardOptimizer{
		learningRate: learningRate,
	}
}

func (opt *MutStandardOptimizer) UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad []*Matrix, biasesGrad [][]float64) {
	for l := range nn.Weights {
		for i := 0; i < nn.Weights[l].rows; i++ {
			for j := 0; j < nn.Weights[l].cols; j++ {
				nn.Weights[l].data.Set(i, j, nn.Weights[l].At(i, j)-opt.learningRate*weightsGrad[l].At(i, j))
			}
		}
	}

	for l := range nn.Biases {
		for i := range nn.Biases[l] {
			nn.Biases[l][i] -= opt.learningRate * biasesGrad[l][i]
		}
	}
}
