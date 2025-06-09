package gonn

// Vector represents a one-dimensional array of float64s.
type Vector struct {
	data []float64
}

// NewVector creates and returns a new vector of the given size.
func NewVector(size int) *Vector {
	return &Vector{
		data: make([]float64, size),
	}
}
