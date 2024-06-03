package gonn

import (
	"math"
)

type MutAdamOptimizer struct {
	learningRate float64
	beta1        float64
	beta2        float64
	epsilon      float64
	mWeights     []*Matrix   // First moment estimate for weights
	vWeights     []*Matrix   // Second moment estimate for weights
	mBiases      [][]float64 // First moment estimate for biases
	vBiases      [][]float64 // Second moment estimate for biases
	t            int
}

func NewMutAdamOptimizer(weightShapes []*Matrix, biasShapes [][]float64, learningRate, beta1, beta2, epsilon float64) *MutAdamOptimizer {
	mWeights := make([]*Matrix, len(weightShapes))
	vWeights := make([]*Matrix, len(weightShapes))
	for i := range weightShapes {
		mWeights[i] = NewMatrix(weightShapes[i].rows, weightShapes[i].cols)
		vWeights[i] = NewMatrix(weightShapes[i].rows, weightShapes[i].cols)
	}

	mBiases := make([][]float64, len(biasShapes))
	vBiases := make([][]float64, len(biasShapes))
	for i := range biasShapes {
		mBiases[i] = make([]float64, len(biasShapes[i]))
		vBiases[i] = make([]float64, len(biasShapes[i]))
	}

	return &MutAdamOptimizer{
		learningRate: learningRate,
		beta1:        beta1,
		beta2:        beta2,
		epsilon:      epsilon,
		mWeights:     mWeights,
		vWeights:     vWeights,
		mBiases:      mBiases,
		vBiases:      vBiases,
		t:            0,
	}
}

// func (opt *AdamOptimizer) UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad [][][]float64, biasesGrad [][]float64) {
// 	opt.t++
// 	lrT := opt.learningRate * math.Sqrt(1-math.Pow(opt.beta2, float64(opt.t))) / (1 - math.Pow(opt.beta1, float64(opt.t)))

// 	for l := range nn.Weights {
// 		for i := range nn.Weights[l].data {
// 			for j := range nn.Weights[l].data[i] {
// 				opt.mWeights[l][i][j] = opt.beta1*opt.mWeights[l][i][j] + (1-opt.beta1)*weightsGrad[l][i][j]
// 				opt.vWeights[l][i][j] = opt.beta2*opt.vWeights[l][i][j] + (1-opt.beta2)*weightsGrad[l][i][j]*weightsGrad[l][i][j]

// 				mHat := opt.mWeights[l][i][j] / (1 - math.Pow(opt.beta1, float64(opt.t)))
// 				vHat := opt.vWeights[l][i][j] / (1 - math.Pow(opt.beta2, float64(opt.t)))

// 				update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
// 				nn.Weights[l].data[i][j] -= update

// 				// Debugging information
// 				if math.IsNaN(update) || math.IsInf(update, 0) {
// 					fmt.Printf("NaN or Inf detected in weights update at layer %d, row %d, col %d: mHat=%.5f, vHat=%.5f, update=%.5f\n",
// 						l, i, j, mHat, vHat, update)
// 				}
// 			}
// 		}
// 	}

// 	for l := range nn.Biases {
// 		for i := range nn.Biases[l] {
// 			opt.mBiases[l][i] = opt.beta1*opt.mBiases[l][i] + (1-opt.beta1)*biasesGrad[l][i]
// 			opt.vBiases[l][i] = opt.beta2*opt.vBiases[l][i] + (1-opt.beta2)*biasesGrad[l][i]*biasesGrad[l][i]

// 			mHat := opt.mBiases[l][i] / (1 - math.Pow(opt.beta1, float64(opt.t)))
// 			vHat := opt.vBiases[l][i] / (1 - math.Pow(opt.beta2, float64(opt.t)))

// 			update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
// 			nn.Biases[l][i] -= update

// 			// Debugging information
// 			if math.IsNaN(update) || math.IsInf(update, 0) {
// 				fmt.Printf("NaN or Inf detected in biases update at layer %d, index %d: mHat=%.5f, vHat=%.5f, update=%.5f\n",
// 					l, i, mHat, vHat, update)
// 			}
// 		}
// 	}
// }

func (opt *MutAdamOptimizer) UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad []*Matrix, biasesGrad [][]float64) {
	opt.t++
	beta1T := math.Pow(opt.beta1, float64(opt.t))
	beta2T := math.Pow(opt.beta2, float64(opt.t))
	lrT := opt.learningRate * math.Sqrt(1-beta2T) / (1 - beta1T)

	for l := range nn.Weights {
		for i := 0; i < nn.Weights[l].rows; i++ {
			for j := 0; j < nn.Weights[l].cols; j++ {
				g := weightsGrad[l].At(i, j)
				m := opt.beta1*opt.mWeights[l].At(i, j) + (1-opt.beta1)*g
				v := opt.beta2*opt.vWeights[l].At(i, j) + (1-opt.beta2)*g*g

				opt.mWeights[l].Set(i, j, m)
				opt.vWeights[l].Set(i, j, v)

				mHat := m / (1 - beta1T)
				vHat := v / (1 - beta2T)

				update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
				nn.Weights[l].Set(i, j, nn.Weights[l].At(i, j)-update)

				// Debugging information
				// if math.IsNaN(update) || math.IsInf(update, 0) {
				// 	fmt.Printf("NaN or Inf detected in weights update at layer %d, row %d, col %d: mHat=%.5f, vHat=%.5f, update=%.5f\n",
				// 		l, i, j, mHat, vHat, update)
				// }
			}
		}
	}

	for l := range nn.Biases {
		for i := range nn.Biases[l] {
			g := biasesGrad[l][i]
			m := opt.beta1*opt.mBiases[l][i] + (1-opt.beta1)*g
			v := opt.beta2*opt.vBiases[l][i] + (1-opt.beta2)*g*g

			opt.mBiases[l][i] = m
			opt.vBiases[l][i] = v

			mHat := m / (1 - beta1T)
			vHat := v / (1 - beta2T)

			update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
			nn.Biases[l][i] -= update

			// Debugging information
			// if math.IsNaN(update) || math.IsInf(update, 0) {
			// 	fmt.Printf("NaN or Inf detected in biases update at layer %d, index %d: mHat=%.5f, vHat=%.5f, update=%.5f\n",
			// 		l, i, mHat, vHat, update)
			// }
		}
	}
}
