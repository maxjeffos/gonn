package gonn

import (
	"fmt"
	"gonum.org/v1/gonum/mat"
	"math"
)

type Softmax struct{}

// func (Softmax) Activate(z []float64) []float64 {
// 	maxVal := float64(-math.Maxfloat64)
// 	for _, v := range z {
// 		if v > maxVal {
// 			maxVal = v
// 		}
// 	}

// 	exps := make([]float64, len(z))
// 	sumExp := float64(0.0)
// 	for i, v := range z {
// 		exps[i] = float64(math.Exp(float64(v - maxVal)))
// 		sumExp += exps[i]
// 	}

// 	for i := range exps {
// 		exps[i] /= sumExp
// 	}

// 	return exps
// }

func (Softmax) Activate(z *mat.VecDense) *mat.VecDense {
	maxVal := -math.MaxFloat64
	for i := 0; i < z.Len(); i++ {
		v := z.AtVec(i)
		if v > maxVal {
			maxVal = v
		}
	}

	exps := mat.NewVecDense(z.Len(), nil)
	sumExp := 0.0
	for i := 0; i < z.Len(); i++ {
		adjusted := z.AtVec(i) - maxVal
		expVal := math.Exp(adjusted)
		exps.SetVec(i, expVal)
		sumExp += expVal

		if math.IsNaN(adjusted) {
			fmt.Printf("z: %v\n", z.RawVector().Data)
			panic("NaN in softmax")
		}
	}

	if sumExp == 0 {
		fmt.Println("Warning: sumExp is zero")
		panic("div by zero")
	}

	for i := 0; i < exps.Len(); i++ {
		exps.SetVec(i, exps.AtVec(i)/sumExp)
	}

	return exps
}
