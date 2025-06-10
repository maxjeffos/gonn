package gonn

import (
	"gonum.org/v1/gonum/mat"
)

type Optimizer interface {
	UpdateWeightsAndBiases(
		weights []*mat.Dense,
		biases []*mat.VecDense,
		weightsGrad []*mat.Dense,
		biasesGrad []*mat.VecDense,
	) ([]*mat.Dense, []*mat.VecDense)
}
