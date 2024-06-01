package gonn

// type Optimizer interface {
// 	UpdateWeights(nn *NeuralNetwork, grad [][][]float64)
// 	UpdateBiases(nn *NeuralNetwork, grad [][]float64)
// }

type MutOptimizer interface {
	UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad [][][]float64, biasesGrad [][]float64)
}

type MutStandardOptimizer struct {
	learningRate float64
}

func NewMutStandardOptimizer(learningRate float64) *MutStandardOptimizer {
	return &MutStandardOptimizer{
		learningRate: learningRate,
	}
}

func (opt *MutStandardOptimizer) UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad [][][]float64, biasesGrad [][]float64) {
	for l := range nn.Weights {
		for i := range nn.Weights[l].data {
			for j := range nn.Weights[l].data[i] {
				nn.Weights[l].data[i][j] -= opt.learningRate * weightsGrad[l][i][j]
			}
		}
	}

	for l := range nn.Biases {
		for i := range nn.Biases[l] {
			nn.Biases[l][i] -= opt.learningRate * biasesGrad[l][i]
		}
	}
}
