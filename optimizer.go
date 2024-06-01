package gonn

type Optimizer interface {
	UpdateWeightsAndBiases(
		weights []Matrix,
		biases [][]float64,
		weightsGrad [][][]float64,
		biasesGrad [][]float64,
	) ([]Matrix, [][]float64)
}
