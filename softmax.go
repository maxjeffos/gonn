package gonn

import (
	"fmt"
	"math"
)

type Softmax struct{}

// func (Softmax) Activate(z []float32) []float32 {
// 	maxVal := float32(-math.MaxFloat32)
// 	for _, v := range z {
// 		if v > maxVal {
// 			maxVal = v
// 		}
// 	}

// 	exps := make([]float32, len(z))
// 	sumExp := float32(0.0)
// 	for i, v := range z {
// 		exps[i] = float32(math.Exp(float64(v - maxVal)))
// 		sumExp += exps[i]
// 	}

// 	for i := range exps {
// 		exps[i] /= sumExp
// 	}

// 	return exps
// }

func (Softmax) Activate(z []float32) []float32 {
	maxVal := float32(-math.MaxFloat32)
	for _, v := range z {
		if v > maxVal {
			maxVal = v
		}
	}

	exps := make([]float32, len(z))
	sumExp := float32(0.0)
	for i, v := range z {
		adjusted := v - maxVal
		expVal := float32(math.Exp(float64(adjusted)))
		exps[i] = expVal
		sumExp += expVal

		// fmt.Printf("z[%d]: %v, adjusted: %v, expVal: %v\n", i, v, adjusted, expVal)
		if math.IsNaN(float64(adjusted)) {
			fmt.Printf("z: %v\n", z)
			panic("NaN in softmax")
		}
	}

	if sumExp == 0 {
		fmt.Println("Warning: sumExp is zero")
		panic("div by zero")
	}

	for i := range exps {
		exps[i] /= sumExp
		// fmt.Printf("exps[%d]: %v\n", i, exps[i])
	}

	return exps
}
