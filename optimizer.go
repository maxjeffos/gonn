package gonn

type Optimizer interface {
	UpdateWeightsAndBiases(
		weights []Matrix,
		biases [][]float32,
		weightsGrad [][][]float32,
		biasesGrad [][]float32,
	) ([]Matrix, [][]float32)
}
