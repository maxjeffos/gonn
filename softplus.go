package gonn

import (
	"gonum.org/v1/gonum/mat"
	"math"
)

// Softplus is a smooth approximation to ReLU: f(z) = log(1 + exp(beta*z)) / beta applied element-wise.
// Unlike ReLU, it is differentiable everywhere with no kinks.
// Set Beta=1 for the standard version. If Beta<=0, it defaults to 1.
type Softplus struct{ Beta float64 }

// beta returns the Beta parameter, defaulting to 1 if not set or non-positive.
func (s Softplus) beta() float64 {
	if s.Beta <= 0 {
		return 1
	}
	return s.Beta
}

// Activate applies the Softplus activation function element-wise: y_i = log(1 + exp(beta*z_i)) / beta.
// Uses numerically stable branching: for large positive z, softplus ≈ z; for large negative z, softplus ≈ 0.
func (s Softplus) Activate(z *mat.VecDense) *mat.VecDense {
	b := s.beta()
	y := mat.NewVecDense(z.Len(), nil)

	// Thresholds keep exp/Log1p numerically stable on CPU.
	const hi, lo = 40.0, -40.0 // safe for float64

	for i := 0; i < z.Len(); i++ {
		v := b * z.AtVec(i)
		switch {
		case v > hi:
			// softplus(v)/b ~ v/b = z
			y.SetVec(i, z.AtVec(i))
		case v < lo:
			// exp(v) ~ 0 => softplus ~ 0
			y.SetVec(i, 0)
		default:
			y.SetVec(i, math.Log1p(math.Exp(v))/b)
		}
	}
	return y
}

// Derivative computes the derivative of the Softplus function element-wise: f'(z) = sigmoid(beta*z) = 1/(1 + exp(-beta*z)).
// Uses numerically stable branching to avoid overflow for extreme values.
func (s Softplus) Derivative(z *mat.VecDense) *mat.VecDense {
	b := s.beta()
	d := mat.NewVecDense(z.Len(), nil)

	const hi, lo = 40.0, -40.0

	for i := 0; i < z.Len(); i++ {
		v := b * z.AtVec(i)
		switch {
		case v > hi:
			d.SetVec(i, 1) // sigmoid(large+) ~ 1
		case v < lo:
			d.SetVec(i, 0) // sigmoid(large-) ~ 0
		default:
			d.SetVec(i, 1.0/(1.0+math.Exp(-v)))
		}
	}
	return d
}
