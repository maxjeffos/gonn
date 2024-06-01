package gonn

type Activator interface {
	Activate(z []float32) []float32
}

type ActivationDifferentiator interface {
	Derivative(z []float32) []float32
}
