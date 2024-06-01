package gonn

import (
	"fmt"
	"math"
)

func CrossEntropyLoss(predicted, target []float32) (float32, error) {
	if len(predicted) != len(target) {
		return 0, fmt.Errorf("actual and desired arrays must have the same length")
	}

	eps := float32(1e-15)
	var loss float32
	for i := range predicted {
		if predicted[i] < 0 || predicted[i] > 1 {
			return 0, fmt.Errorf("actual values must be between 0 and 1")
		}
		if target[i] < 0 || target[i] > 1 {
			return 0, fmt.Errorf("desired values must be between 0 and 1")
		}

		if predicted[i] == 1 {
			// Do nothing, since target[i] * log(1) is 0
		} else {
			loss -= target[i] * float32(math.Log(float64(predicted[i]+eps)))
		}

		if predicted[i] == 0 {
			// Do nothing, since (1 - target[i]) * log(0) is 0
		} else {
			loss -= (1 - target[i]) * float32(math.Log(float64(1-predicted[i]+eps)))
		}
	}

	return loss / float32(len(predicted)), nil
}
