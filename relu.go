package gonn

import (
	"gonum.org/v1/gonum/mat"
)

// ReLU implements the Rectified Linear Unit activation function: f(z) = max(0, z) applied element-wise.
// Returns z for positive values and 0 otherwise.
type ReLU struct{}

// Activate applies the ReLU activation function element-wise to the input vector.
// Returns a new vector where each element is max(0, z_i).
func (ReLU) Activate(z *mat.VecDense) *mat.VecDense {
	a := mat.NewVecDense(z.Len(), nil)
	for i := range z.Len() {
		val := z.AtVec(i)
		if val > 0 {
			a.SetVec(i, val)
		}
	}
	return a
}

// Derivative computes the derivative of the ReLU function for a slice of float64s.
// Since the ReLU derivative is technically undefined at z=0, using 0 by convention.
func (ReLU) Derivative(z *mat.VecDense) *mat.VecDense {
	derivatives := mat.NewVecDense(z.Len(), nil)
	for i := range z.Len() {
		val := z.AtVec(i)
		if val > 0 {
			derivatives.SetVec(i, 1) // derivative is 1 for positive inputs
		}
		// derivative is 0 for negative inputs and defined as 0 for z=0
	}
	return derivatives
}

// LeakyReLU implements the Leaky Rectified Linear Unit activation function: f(z) = max(Alpha*z, z) applied element-wise.
// For positive inputs returns z, for negative inputs returns Alpha*z.
// This allows a small gradient for negative values, addressing the "dying ReLU" problem.
// Alpha is the slope for negative inputs (typically 0.01).
type LeakyReLU struct{ Alpha float64 }

// NewDefaultLeakyReLU creates a LeakyReLU with the default Alpha value of 0.01.
func NewDefaultLeakyReLU() LeakyReLU {
	return LeakyReLU{
		Alpha: 0.01,
	}
}

// Activate applies the Leaky ReLU activation function element-wise to the input vector.
// Returns z for positive values and Alpha*z for negative values.
// If Alpha is 0, it defaults to 0.01.
func (l LeakyReLU) Activate(z *mat.VecDense) *mat.VecDense {
	a := mat.NewVecDense(z.Len(), nil)
	alpha := l.Alpha
	if alpha == 0 {
		alpha = 0.01
	}
	for i := range z.Len() {
		v := z.AtVec(i)
		if v > 0 {
			a.SetVec(i, v)
		} else {
			a.SetVec(i, alpha*v)
		}
	}
	return a
}

// Derivative computes the derivative of the Leaky ReLU function element-wise.
// Returns 1 for positive inputs and Alpha for negative inputs (and z=0).
// If Alpha is 0, it defaults to 0.01.
func (l LeakyReLU) Derivative(z *mat.VecDense) *mat.VecDense {
	d := mat.NewVecDense(z.Len(), nil)
	alpha := l.Alpha
	if alpha == 0 {
		alpha = 0.01
	}
	for i := range z.Len() {
		if z.AtVec(i) > 0 {
			d.SetVec(i, 1)
		} else {
			d.SetVec(i, alpha)
		}
	}
	return d
}
