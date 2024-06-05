package gonn

import (
	"gonum.org/v1/gonum/mat"
)

type Activator interface {
	Activate(z *mat.VecDense) *mat.VecDense
}

type ActivationDifferentiator interface {
	Derivative(z *mat.VecDense) *mat.VecDense
}
