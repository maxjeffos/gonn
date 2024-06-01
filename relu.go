package gonn

type ReLU struct{}

func (ReLU) Activate(z []float32) []float32 {
	a := make([]float32, len(z))
	for i, val := range z {
		if val > 0 {
			a[i] = val
		}
	}
	return a
}

// reluDerivative computes the derivative of the ReLU function for a slice of float32s
func (ReLU) Derivative(z []float32) []float32 {
	// Create a new slice to hold the derivatives
	derivatives := make([]float32, len(z))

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
