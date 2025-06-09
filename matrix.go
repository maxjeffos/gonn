package gonn

import (
	"errors"
)

// Matrix represents a 2D array of float64s.
type Matrix struct {
	data [][]float64
	rows int
	cols int
}

// MulVector multiplies the matrix by a vector and returns the result as a Vector and an error.
func (m *Matrix) MulVector(v *Vector) (*Vector, error) {
	if len(v.data) != m.cols {
		return nil, errors.New("dimension mismatch: vector size does not match matrix columns")
	}
	result := NewVector(m.rows)
	for i := 0; i < m.rows; i++ {
		sum := float64(0)
		for j := 0; j < m.cols; j++ {
			sum += m.data[i][j] * v.data[j]
		}
		result.data[i] = sum
	}
	return result, nil
}

// MulVectorSlice multiplies the matrix by a vector slice and returns the result as a slice and an error.
func (m *Matrix) MulVectorSlice(v []float64) ([]float64, error) {
	if len(v) != m.cols {
		return nil, errors.New("dimension mismatch: vector size does not match matrix columns")
	}
	result := make([]float64, m.rows)
	for i := 0; i < m.rows; i++ {
		sum := float64(0)
		for j := 0; j < m.cols; j++ {
			sum += m.data[i][j] * v[j]
		}
		result[i] = sum
	}
	return result, nil
}
