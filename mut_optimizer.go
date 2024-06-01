package gonn

// type Optimizer interface {
// 	UpdateWeights(nn *NeuralNetwork, grad [][][]float32)
// 	UpdateBiases(nn *NeuralNetwork, grad [][]float32)
// }

type MutOptimizer interface {
	UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad [][][]float32, biasesGrad [][]float32)
}

type MutStandardOptimizer struct {
	learningRate float32
}

func NewMutStandardOptimizer(learningRate float32) *MutStandardOptimizer {
	return &MutStandardOptimizer{
		learningRate: learningRate,
	}
}

func (opt *MutStandardOptimizer) UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad [][][]float32, biasesGrad [][]float32) {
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
