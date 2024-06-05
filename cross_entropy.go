package gonn

import (
	"fmt"
	"gonum.org/v1/gonum/mat"
	"math"
)

func CrossEntropyLoss(predicted, target *mat.VecDense) (float64, error) {
	if predicted.Len() != target.Len() {
		return 0, fmt.Errorf("predicted and target vectors must have the same length")
	}

	eps := 1e-15
	var loss float64
	for i := 0; i < predicted.Len(); i++ {
		p := predicted.AtVec(i)
		t := target.AtVec(i)
		if p < 0 || p > 1 {
			return 0, fmt.Errorf("predicted values must be between 0 and 1")
		}
		if t < 0 || t > 1 {
			return 0, fmt.Errorf("target values must be between 0 and 1")
		}

		// Clamp p to avoid log(0)
		p = clamp(p, eps, 1-eps)

		loss -= t*math.Log(p) + (1-t)*math.Log(1-p)
	}

	return loss / float64(predicted.Len()), nil
}

func clamp(value, min, max float64) float64 {
	if value < min {
		return min
	}
	if value > max {
		return max
	}
	return value
}

// func CrossEntropyLoss(predicted, target *mat.VecDense) (float64, error) {
// 	if predicted.Len() != target.Len() {
// 		return 0, fmt.Errorf("predicted and target vectors must have the same length")
// 	}

// 	var loss float64
// 	eps := 1e-15
// 	for i := 0; i < predicted.Len(); i++ {
// 		p := math.Max(predicted.AtVec(i), eps)
// 		p = math.Min(p, 1-eps)
// 		t := target.AtVec(i)
// 		loss -= t*math.Log(p) + (1-t)*math.Log(1-p)
// 	}

// 	return loss / float64(predicted.Len()), nil
// }
