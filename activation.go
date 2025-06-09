package gonn

type Activator interface {
	Activate(z []float64) []float64
}

type ActivationDifferentiator interface {
	Derivative(z []float64) []float64
}
