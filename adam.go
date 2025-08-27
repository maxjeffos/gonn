package gonn

import (
	"math"
	"sync"

	"gonum.org/v1/gonum/mat"
)

type AdamOptimizer struct {
	learningRate        float64
	beta1               float64
	beta2               float64
	epsilon             float64
	firstMomentWeights  []*mat.Dense // First moment estimate
	secondMomentWeights []*mat.Dense // Second moment estimate
	firstMomentBiases   []*mat.VecDense
	secondMomentBiases  []*mat.VecDense

	// Rolling powers to avoid math.Pow in the update step.
	// beta1T holds β1^t, beta2Pow holds β2^t.
	beta1T float64
	beta2T float64
}

func NewAdamOptimizer(weightShapes []*mat.Dense, biasShapes []*mat.VecDense, learningRate, beta1, beta2, epsilon float64) *AdamOptimizer {
	firstMomentWeights := make([]*mat.Dense, len(weightShapes))
	secondMomentWeights := make([]*mat.Dense, len(weightShapes))
	for i := range weightShapes {
		firstMomentWeights[i] = mat.NewDense(weightShapes[i].RawMatrix().Rows, weightShapes[i].RawMatrix().Cols, nil)
		secondMomentWeights[i] = mat.NewDense(weightShapes[i].RawMatrix().Rows, weightShapes[i].RawMatrix().Cols, nil)
	}

	firstMomentBiases := make([]*mat.VecDense, len(biasShapes))
	secondMomentBiases := make([]*mat.VecDense, len(biasShapes))
	for i := range biasShapes {
		firstMomentBiases[i] = mat.NewVecDense(biasShapes[i].Len(), nil)
		secondMomentBiases[i] = mat.NewVecDense(biasShapes[i].Len(), nil)
	}

	return &AdamOptimizer{
		learningRate:        learningRate,
		beta1:               beta1,
		beta2:               beta2,
		epsilon:             epsilon,
		firstMomentWeights:  firstMomentWeights,
		secondMomentWeights: secondMomentWeights,
		firstMomentBiases:   firstMomentBiases,
		secondMomentBiases:  secondMomentBiases,

		// Start at β^0 = 1 so the first step multiplies to β^1.
		beta1T: 1.0,
		beta2T: 1.0,
	}
}

func (opt *AdamOptimizer) UpdateWeightsAndBiases(
	weights []*mat.Dense,
	biases []*mat.VecDense,
	weightsGrad []*mat.Dense,
	biasesGrad []*mat.VecDense,
) ([]*mat.Dense, []*mat.VecDense) {
	// Advance rolling powers (β^t) once per step
	opt.beta1T *= opt.beta1 // β1^t
	opt.beta2T *= opt.beta2 // β2^t

	oneMinusBeta1 := 1 - opt.beta1 // (1-β1)
	oneMinusBeta2 := 1 - opt.beta2 // (1-β2)

	oneMinusBeta1T := (1 - opt.beta1T) // (1 - β1^t)
	oneMinusBeta2T := (1 - opt.beta2T) // (1 - β2^t)

	lr := opt.learningRate

	newWeights := make([]*mat.Dense, len(weights))
	newBiases := make([]*mat.VecDense, len(biases))

	var wg sync.WaitGroup

	// Parallelize weight updates
	for l := range weights {
		wg.Add(1)
		go func(l int) {
			defer wg.Done()
			newWeights[l] = mat.NewDense(weights[l].RawMatrix().Rows, weights[l].RawMatrix().Cols, nil)
			for i := 0; i < weights[l].RawMatrix().Rows; i++ {
				for j := 0; j < weights[l].RawMatrix().Cols; j++ {
					g := weightsGrad[l].At(i, j)
					m := opt.beta1*opt.firstMomentWeights[l].At(i, j) + oneMinusBeta1*g
					v := opt.beta2*opt.secondMomentWeights[l].At(i, j) + oneMinusBeta2*g*g

					opt.firstMomentWeights[l].Set(i, j, m)
					opt.secondMomentWeights[l].Set(i, j, v)

					mHat := m / oneMinusBeta1T
					vHat := v / oneMinusBeta2T

					update := lr * mHat / (math.Sqrt(vHat) + opt.epsilon)
					newWeights[l].Set(i, j, weights[l].At(i, j)-update)
				}
			}
		}(l)
	}

	// Parallelize bias updates
	for l := range biases {
		wg.Add(1)
		go func(l int) {
			defer wg.Done()
			newBiases[l] = mat.NewVecDense(biases[l].Len(), nil)
			for i := 0; i < biases[l].Len(); i++ {
				g := biasesGrad[l].AtVec(i)
				m := opt.beta1*opt.firstMomentBiases[l].AtVec(i) + oneMinusBeta1*g
				v := opt.beta2*opt.secondMomentBiases[l].AtVec(i) + oneMinusBeta2*g*g

				opt.firstMomentBiases[l].SetVec(i, m)
				opt.secondMomentBiases[l].SetVec(i, v)

				mHat := m / oneMinusBeta1T
				vHat := v / oneMinusBeta2T

				update := lr * mHat / (math.Sqrt(vHat) + opt.epsilon)
				newBiases[l].SetVec(i, biases[l].AtVec(i)-update)
			}
		}(l)
	}

	wg.Wait()
	return newWeights, newBiases
}
