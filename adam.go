package gonn

import (
	"gonum.org/v1/gonum/mat"
	"math"
	"sync"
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
	t                   int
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
		t:                   0,
	}
}

func (opt *AdamOptimizer) UpdateWeightsAndBiases(
	weights []*mat.Dense,
	biases []*mat.VecDense,
	weightsGrad []*mat.Dense,
	biasesGrad []*mat.VecDense,
) ([]*mat.Dense, []*mat.VecDense) {
	opt.t++
	beta1T := math.Pow(opt.beta1, float64(opt.t))
	beta2T := math.Pow(opt.beta2, float64(opt.t))
	lrT := opt.learningRate * math.Sqrt(1-beta2T) / (1 - beta1T)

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
					m := opt.beta1*opt.firstMomentWeights[l].At(i, j) + (1-opt.beta1)*g
					v := opt.beta2*opt.secondMomentWeights[l].At(i, j) + (1-opt.beta2)*g*g

					opt.firstMomentWeights[l].Set(i, j, m)
					opt.secondMomentWeights[l].Set(i, j, v)

					mHat := m / (1 - beta1T)
					vHat := v / (1 - beta2T)

					update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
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
				m := opt.beta1*opt.firstMomentBiases[l].AtVec(i) + (1-opt.beta1)*g
				v := opt.beta2*opt.secondMomentBiases[l].AtVec(i) + (1-opt.beta2)*g*g

				opt.firstMomentBiases[l].SetVec(i, m)
				opt.secondMomentBiases[l].SetVec(i, v)

				mHat := m / (1 - beta1T)
				vHat := v / (1 - beta2T)

				update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
				newBiases[l].SetVec(i, biases[l].AtVec(i)-update)
			}
		}(l)
	}

	wg.Wait()

	return newWeights, newBiases
}

// new version which works
// func (opt *AdamOptimizer) UpdateWeightsAndBiases(
// 	weights []*Matrix,
// 	biases [][]float64,
// 	weightsGrad []*Matrix,
// 	biasesGrad [][]float64,
// ) ([]*Matrix, [][]float64) {
// 	opt.t++
// 	beta1T := math.Pow(opt.beta1, float64(opt.t))
// 	beta2T := math.Pow(opt.beta2, float64(opt.t))
// 	lrT := opt.learningRate * math.Sqrt(1-beta2T) / (1 - beta1T)

// 	newWeights := make([]*Matrix, len(weights))
// 	newBiases := make([][]float64, len(biases))

// 	for l := range weights {
// 		newWeights[l] = NewMatrix(weights[l].rows, weights[l].cols)
// 		for i := 0; i < weights[l].rows; i++ {
// 			for j := 0; j < weights[l].cols; j++ {
// 				g := weightsGrad[l].At(i, j)
// 				m := opt.beta1*opt.firstMomentWeights[l].At(i, j) + (1-opt.beta1)*g
// 				v := opt.beta2*opt.secondMomentWeights[l].At(i, j) + (1-opt.beta2)*g*g

// 				opt.firstMomentWeights[l].Set(i, j, m)
// 				opt.secondMomentWeights[l].Set(i, j, v)

// 				mHat := m / (1 - beta1T)
// 				vHat := v / (1 - beta2T)

// 				update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
// 				newWeights[l].Set(i, j, weights[l].At(i, j)-update)
// 			}
// 		}
// 	}

// 	for l := range biases {
// 		newBiases[l] = make([]float64, len(biases[l]))
// 		for i := range biases[l] {
// 			g := biasesGrad[l][i]
// 			m := opt.beta1*opt.firstMomentBiases[l][i] + (1-opt.beta1)*g
// 			v := opt.beta2*opt.secondMomentBiases[l][i] + (1-opt.beta2)*g*g

// 			opt.firstMomentBiases[l][i] = m
// 			opt.secondMomentBiases[l][i] = v

// 			mHat := m / (1 - beta1T)
// 			vHat := v / (1 - beta2T)

// 			update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
// 			newBiases[l][i] = biases[l][i] - update
// 		}
// 	}

// 	return newWeights, newBiases
// }

// new version with concurrency
// func (opt *AdamOptimizer) UpdateWeightsAndBiases(
// 	weights []*Matrix,
// 	biases [][]float64,
// 	weightsGrad []*Matrix,
// 	biasesGrad [][]float64,
// ) ([]*Matrix, [][]float64) {
// 	opt.t++
// 	beta1T := math.Pow(opt.beta1, float64(opt.t))
// 	beta2T := math.Pow(opt.beta2, float64(opt.t))
// 	lrT := opt.learningRate * math.Sqrt(1-beta2T) / (1 - beta1T)

// 	newWeights := make([]*Matrix, len(weights))
// 	newBiases := make([][]float64, len(biases))

// 	var wg sync.WaitGroup

// 	// Parallelize weight updates
// 	for l := range weights {
// 		wg.Add(1)
// 		go func(l int) {
// 			defer wg.Done()
// 			newWeights[l] = NewMatrix(weights[l].rows, weights[l].cols)
// 			for i := 0; i < weights[l].rows; i++ {
// 				for j := 0; j < weights[l].cols; j++ {
// 					g := weightsGrad[l].At(i, j)
// 					m := opt.beta1*opt.firstMomentWeights[l].At(i, j) + (1-opt.beta1)*g
// 					v := opt.beta2*opt.secondMomentWeights[l].At(i, j) + (1-opt.beta2)*g*g

// 					opt.firstMomentWeights[l].Set(i, j, m)
// 					opt.secondMomentWeights[l].Set(i, j, v)

// 					mHat := m / (1 - beta1T)
// 					vHat := v / (1 - beta2T)

// 					update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
// 					newWeights[l].Set(i, j, weights[l].At(i, j)-update)
// 				}
// 			}
// 		}(l)
// 	}

// 	// Parallelize bias updates
// 	for l := range biases {
// 		wg.Add(1)
// 		go func(l int) {
// 			defer wg.Done()
// 			newBiases[l] = make([]float64, len(biases[l]))
// 			for i := range biases[l] {
// 				g := biasesGrad[l][i]
// 				m := opt.beta1*opt.firstMomentBiases[l][i] + (1-opt.beta1)*g
// 				v := opt.beta2*opt.secondMomentBiases[l][i] + (1-opt.beta2)*g*g

// 				opt.firstMomentBiases[l][i] = m
// 				opt.secondMomentBiases[l][i] = v

// 				mHat := m / (1 - beta1T)
// 				vHat := v / (1 - beta2T)

// 				update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
// 				newBiases[l][i] = biases[l][i] - update
// 			}
// 		}(l)
// 	}

// 	wg.Wait()

// 	return newWeights, newBiases
// }
