package gonn

type ReLU struct{}

func (ReLU) Activate(z []float64) []float64 {
	a := make([]float64, len(z))
	for i, val := range z {
		if val > 0 {
			a[i] = val
		}
	}
	return a
}

// reluDerivative computes the derivative of the ReLU function for a slice of float64s
func (ReLU) Derivative(z []float64) []float64 {
	// Create a new slice to hold the derivatives
	derivatives := make([]float64, len(z))

	// Compute the derivative for each element
	for i, v := range z {
		if v >= 0 {
			derivatives[i] = 1 // derivative is 1 for non-negative inputs
		} else {
			derivatives[i] = 0 // derivative is 0 for negative inputs
		}
	}

	return derivatives
}
