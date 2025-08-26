package gonn

import (
	"fmt"
	"gonum.org/v1/gonum/mat"
	"math"
)

// CategoricalCrossEntropyProb computes the per-example categorical cross-entropy from softmax probabilities.
func CategoricalCrossEntropyProb(prob, target *mat.VecDense) (float64, error) {
	if prob.Len() != target.Len() {
		return 0, fmt.Errorf("length mismatch: prob=%d target=%d", prob.Len(), target.Len())
	}

	const eps = 1e-15
	var loss float64

	for i := 0; i < prob.Len(); i++ {
		t := target.AtVec(i)
		if t == 0 {
			// fast path for one-hot
			// for one-hot encoding, all entries except for one are 0
			// `t * math.Log(p)` reduces to `0 * math.Log(p)`, which is just zero
			continue
		}

		p := prob.AtVec(i)
		if p < eps {
			p = eps // avoid log(0)
		}

		if p < 0 || p > 1 {
			// not a probability
			return 0, fmt.Errorf("received input value %g outside of [0,1] at index %d", p, i)
		}

		loss -= t * math.Log(p)
	}
	return loss, nil
}

// BinaryCrossEntropyProb computes the per-example binary cross-entropy (BCE).
func BinaryCrossEntropyLossProb(predicted, target *mat.VecDense) (float64, error) {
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

	return loss, nil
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
