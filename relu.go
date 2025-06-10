package gonn

import (
	"gonum.org/v1/gonum/mat"
)

type ReLU struct{}

func (ReLU) Activate(z *mat.VecDense) *mat.VecDense {
	a := mat.NewVecDense(z.Len(), nil)
	for i := 0; i < z.Len(); i++ {
		val := z.AtVec(i)
		if val > 0 {
			a.SetVec(i, val)
		}
	}
	return a
}

// reluDerivative computes the derivative of the ReLU function for a slice of float64s
func (ReLU) Derivative(z *mat.VecDense) *mat.VecDense {
	derivatives := mat.NewVecDense(z.Len(), nil)
	for i := 0; i < z.Len(); i++ {
		val := z.AtVec(i)
		if val >= 0 {
			derivatives.SetVec(i, 1) // derivative is 1 for non-negative inputs
		}
		// derivative is 0 for negative inputs
	}
	return derivatives
}
