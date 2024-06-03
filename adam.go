package gonn

import (
	"math"
	"sync"
)

type AdamOptimizer struct {
	learningRate        float64
	beta1               float64
	beta2               float64
	epsilon             float64
	firstMomentWeights  []*Matrix // First moment estimate
	secondMomentWeights []*Matrix // Second moment estimate
	firstMomentBiases   [][]float64
	secondMomentBiases  [][]float64
	t                   int
}

func NewAdamOptimizer(weightShapes []*Matrix, biasShapes [][]float64, learningRate, beta1, beta2, epsilon float64) *AdamOptimizer {
	firstMomentWeights := make([]*Matrix, len(weightShapes))
	secondMomentWeights := make([]*Matrix, len(weightShapes))
	for i := range weightShapes {
		firstMomentWeights[i] = NewMatrix(weightShapes[i].rows, weightShapes[i].cols)
		secondMomentWeights[i] = NewMatrix(weightShapes[i].rows, weightShapes[i].cols)
	}

	firstMomentBiases := make([][]float64, len(biasShapes))
	secondMomentBiases := make([][]float64, len(biasShapes))
	for i := range biasShapes {
		firstMomentBiases[i] = make([]float64, len(biasShapes[i]))
		secondMomentBiases[i] = make([]float64, len(biasShapes[i]))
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
func (opt *AdamOptimizer) UpdateWeightsAndBiases(
	weights []*Matrix,
	biases [][]float64,
	weightsGrad []*Matrix,
	biasesGrad [][]float64,
) ([]*Matrix, [][]float64) {
	opt.t++
	beta1T := math.Pow(opt.beta1, float64(opt.t))
	beta2T := math.Pow(opt.beta2, float64(opt.t))
	lrT := opt.learningRate * math.Sqrt(1-beta2T) / (1 - beta1T)

	newWeights := make([]*Matrix, len(weights))
	newBiases := make([][]float64, len(biases))

	var wg sync.WaitGroup

	// Parallelize weight updates
	for l := range weights {
		wg.Add(1)
		go func(l int) {
			defer wg.Done()
			newWeights[l] = NewMatrix(weights[l].rows, weights[l].cols)
			for i := 0; i < weights[l].rows; i++ {
				for j := 0; j < weights[l].cols; j++ {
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
			newBiases[l] = make([]float64, len(biases[l]))
			for i := range biases[l] {
				g := biasesGrad[l][i]
				m := opt.beta1*opt.firstMomentBiases[l][i] + (1-opt.beta1)*g
				v := opt.beta2*opt.secondMomentBiases[l][i] + (1-opt.beta2)*g*g

				opt.firstMomentBiases[l][i] = m
				opt.secondMomentBiases[l][i] = v

				mHat := m / (1 - beta1T)
				vHat := v / (1 - beta2T)

				update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
				newBiases[l][i] = biases[l][i] - update
			}
		}(l)
	}

	wg.Wait()

	return newWeights, newBiases
}

// old stuff

// func (opt *AdamOptimizer) NonConcurrentUpdateWeightsAndBiases(
// 	weights []Matrix,
// 	biases [][]float64,
// 	weightsGrad [][][]float64,
// 	biasesGrad [][]float64,
// ) ([]Matrix, [][]float64) {
// 	opt.t++
// 	beta1T := math.Pow(opt.beta1, float64(opt.t))
// 	beta2T := math.Pow(opt.beta2, float64(opt.t))
// 	lrT := opt.learningRate * math.Sqrt(1-beta2T) / (1 - beta1T)

// 	newWeights := make([]Matrix, len(weights))
// 	newBiases := make([][]float64, len(biases))

// 	for l := range weights {
// 		newWeights[l] = Matrix{
// 			data: make([][]float64, len(weights[l].data)),
// 			rows: weights[l].rows,
// 			cols: weights[l].cols,
// 		}
// 		for i := range weights[l].data {
// 			newWeights[l].data[i] = make([]float64, len(weights[l].data[i]))
// 			for j := range weights[l].data[i] {
// 				g := weightsGrad[l][i][j]
// 				m := opt.beta1*opt.mWeights[l][i][j] + (1-opt.beta1)*g
// 				v := opt.beta2*opt.vWeights[l][i][j] + (1-opt.beta2)*g*g

// 				opt.mWeights[l][i][j] = m
// 				opt.vWeights[l][i][j] = v

// 				mHat := m / (1 - beta1T)
// 				vHat := v / (1 - beta2T)

// 				update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
// 				newWeights[l].data[i][j] = weights[l].data[i][j] - update
// 			}
// 		}
// 	}

// 	for l := range biases {
// 		newBiases[l] = make([]float64, len(biases[l]))
// 		for i := range biases[l] {
// 			g := biasesGrad[l][i]
// 			m := opt.beta1*opt.mBiases[l][i] + (1-opt.beta1)*g
// 			v := opt.beta2*opt.vBiases[l][i] + (1-opt.beta2)*g*g

// 			opt.mBiases[l][i] = m
// 			opt.vBiases[l][i] = v

// 			mHat := m / (1 - beta1T)
// 			vHat := v / (1 - beta2T)

// 			update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
// 			newBiases[l][i] = biases[l][i] - update
// 		}
// 	}

// 	return newWeights, newBiases
// }

// concurrent
// func (opt *AdamOptimizer) UpdateWeightsAndBiases(
// 	weights []Matrix,
// 	biases [][]float64,
// 	weightsGrad [][][]float64,
// 	biasesGrad [][]float64,
// ) ([]Matrix, [][]float64) {
// 	opt.t++
// 	beta1T := math.Pow(opt.beta1, float64(opt.t))
// 	beta2T := math.Pow(opt.beta2, float64(opt.t))
// 	lrT := opt.learningRate * math.Sqrt(1-beta2T) / (1 - beta1T)

// 	newWeights := make([]Matrix, len(weights))
// 	newBiases := make([][]float64, len(biases))

// 	var wg sync.WaitGroup

// 	// Parallelize weight updates
// 	for l := range weights {
// 		wg.Add(1)
// 		go func(l int) {
// 			defer wg.Done()
// 			newWeights[l] = Matrix{
// 				data: make([][]float64, len(weights[l].data)),
// 				rows: weights[l].rows,
// 				cols: weights[l].cols,
// 			}
// 			for i := range weights[l].data {
// 				newWeights[l].data[i] = make([]float64, len(weights[l].data[i]))
// 				for j := range weights[l].data[i] {
// 					g := weightsGrad[l][i][j]
// 					m := opt.beta1*opt.mWeights[l][i][j] + (1-opt.beta1)*g
// 					v := opt.beta2*opt.vWeights[l][i][j] + (1-opt.beta2)*g*g

// 					opt.mWeights[l][i][j] = m
// 					opt.vWeights[l][i][j] = v

// 					mHat := m / (1 - beta1T)
// 					vHat := v / (1 - beta2T)

// 					update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
// 					newWeights[l].data[i][j] = weights[l].data[i][j] - update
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
// 				m := opt.beta1*opt.mBiases[l][i] + (1-opt.beta1)*g
// 				v := opt.beta2*opt.vBiases[l][i] + (1-opt.beta2)*g*g

// 				opt.mBiases[l][i] = m
// 				opt.vBiases[l][i] = v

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
