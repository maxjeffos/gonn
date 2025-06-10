package gonn

import (
	"gonum.org/v1/gonum/mat"
)

// type Optimizer interface {
// 	UpdateWeights(nn *NeuralNetwork, grad [][][]float32)
// 	UpdateBiases(nn *NeuralNetwork, grad [][]float32)
// }

type MutOptimizer interface {
	UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad []*mat.Dense, biasesGrad []*mat.VecDense)
}

type MutStandardOptimizer struct {
	learningRate float64
}

func NewMutStandardOptimizer(learningRate float64) *MutStandardOptimizer {
	return &MutStandardOptimizer{
		learningRate: learningRate,
	}
}

func (opt *MutStandardOptimizer) UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad []*mat.Dense, biasesGrad []*mat.VecDense) {
	for l := range nn.Weights {
		// Scale the gradients in place
		weightsGrad[l].Scale(opt.learningRate, weightsGrad[l])

		// Subtract the scaled gradient from the weights in place
		nn.Weights[l].Sub(nn.Weights[l], weightsGrad[l])
	}

	for l := range nn.Biases {
		// Scale the gradients in place
		biasesGrad[l].ScaleVec(opt.learningRate, biasesGrad[l])

		// Subtract the scaled gradient from the biases in place
		nn.Biases[l].SubVec(nn.Biases[l], biasesGrad[l])
	}
}
