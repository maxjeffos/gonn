package gonn

import (
	"fmt"
	"gonum.org/v1/gonum/mat"
)

// Matrix represents a 2D array of float64s.
type Matrix struct {
	data *mat.Dense
	rows int
	cols int
}

func NewMatrix(rows, cols int) *Matrix {
	return &Matrix{
		data: mat.NewDense(rows, cols, nil),
		rows: rows,
		cols: cols,
	}
}

func (m *Matrix) Set(i, j int, value float64) {
	m.data.Set(i, j, value)
}

func (m *Matrix) At(i, j int) float64 {
	return m.data.At(i, j)
}

func (m *Matrix) RawMatrix() mat.Matrix {
	return m.data
}

func (m *Matrix) MultiplyVector(v []float64) ([]float64, error) {
	// Validate input vector dimension
	if len(v) != m.cols {
		return nil, fmt.Errorf("vector dimension mismatch: expected %d, got %d", m.cols, len(v))
	}

	// Convert input slice to gonum VecDense
	vec := mat.NewVecDense(len(v), v)

	// Perform matrix-vector multiplication using VecDense.MulVec
	resultVec := mat.NewVecDense(m.rows, nil)
	resultVec.MulVec(m.data, vec)

	return resultVec.RawVector().Data, nil
}

func (m *Matrix) Transpose() *Matrix {
	transpose := mat.DenseCopyOf(m.data.T())
	return &Matrix{
		data: transpose,
		rows: m.cols,
		cols: m.rows,
	}
}

// // MulVector multiplies the matrix by a vector and returns the result as a Vector and an error.
// func (m *Matrix) MulVector(v *Vector) (*Vector, error) {
// 	if len(v.data) != m.cols {
// 		return nil, errors.New("dimension mismatch: vector size does not match matrix columns")
// 	}
// 	result := NewVector(m.rows)
// 	for i := 0; i < m.rows; i++ {
// 		sum := float64(0)
// 		for j := 0; j < m.cols; j++ {
// 			sum += m.data[i][j] * v.data[j]
// 		}
// 		result.data[i] = sum
// 	}
// 	return result, nil
// }

// // MulVectorSlice multiplies the matrix by a vector slice and returns the result as a slice and an error.
// func (m *Matrix) MulVectorSlice(v []float64) ([]float64, error) {
// 	if len(v) != m.cols {
// 		return nil, errors.New("dimension mismatch: vector size does not match matrix columns")
// 	}
// 	result := make([]float64, m.rows)
// 	for i := 0; i < m.rows; i++ {
// 		sum := float64(0)
// 		for j := 0; j < m.cols; j++ {
// 			sum += m.data[i][j] * v[j]
// 		}
// 		result[i] = sum
// 	}
// 	return result, nil
// }
