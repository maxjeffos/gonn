package gonn

type Optimizer interface {
	UpdateWeightsAndBiases(
		weights []*Matrix,
		biases [][]float64,
		weightsGrad []*Matrix,
		biasesGrad [][]float64,
	) ([]*Matrix, [][]float64)
}
