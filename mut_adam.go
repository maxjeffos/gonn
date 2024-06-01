package gonn

import (
	// "fmt"
	"github.com/chewxy/math32"
)

type MutAdamOptimizer struct {
	learningRate float32
	beta1        float32
	beta2        float32
	epsilon      float32
	mWeights     [][][]float32
	vWeights     [][][]float32
	mBiases      [][]float32
	vBiases      [][]float32
	t            int
}

func NewMutAdamOptimizer(weightShapes []Matrix, biasShapes [][]float32, learningRate, beta1, beta2, epsilon float32) *MutAdamOptimizer {
	mWeights := make([][][]float32, len(weightShapes))
	vWeights := make([][][]float32, len(weightShapes))
	for i := range weightShapes {
		mWeights[i] = make([][]float32, weightShapes[i].rows)
		vWeights[i] = make([][]float32, weightShapes[i].rows)
		for j := range weightShapes[i].data {
			mWeights[i][j] = make([]float32, weightShapes[i].cols)
			vWeights[i][j] = make([]float32, weightShapes[i].cols)
		}
	}

	mBiases := make([][]float32, len(biasShapes))
	vBiases := make([][]float32, len(biasShapes))
	for i := range biasShapes {
		mBiases[i] = make([]float32, len(biasShapes[i]))
		vBiases[i] = make([]float32, len(biasShapes[i]))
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

// func (opt *AdamOptimizer) UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad [][][]float32, biasesGrad [][]float32) {
// 	opt.t++
// 	lrT := opt.learningRate * math32.Sqrt(1-math32.Pow(opt.beta2, float32(opt.t))) / (1 - math32.Pow(opt.beta1, float32(opt.t)))

// 	for l := range nn.Weights {
// 		for i := range nn.Weights[l].data {
// 			for j := range nn.Weights[l].data[i] {
// 				opt.mWeights[l][i][j] = opt.beta1*opt.mWeights[l][i][j] + (1-opt.beta1)*weightsGrad[l][i][j]
// 				opt.vWeights[l][i][j] = opt.beta2*opt.vWeights[l][i][j] + (1-opt.beta2)*weightsGrad[l][i][j]*weightsGrad[l][i][j]

// 				mHat := opt.mWeights[l][i][j] / (1 - math32.Pow(opt.beta1, float32(opt.t)))
// 				vHat := opt.vWeights[l][i][j] / (1 - math32.Pow(opt.beta2, float32(opt.t)))

// 				update := lrT * mHat / (math32.Sqrt(vHat) + opt.epsilon)
// 				nn.Weights[l].data[i][j] -= update

// 				// Debugging information
// 				if math32.IsNaN(update) || math32.IsInf(update, 0) {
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

// 			mHat := opt.mBiases[l][i] / (1 - math32.Pow(opt.beta1, float32(opt.t)))
// 			vHat := opt.vBiases[l][i] / (1 - math32.Pow(opt.beta2, float32(opt.t)))

// 			update := lrT * mHat / (math32.Sqrt(vHat) + opt.epsilon)
// 			nn.Biases[l][i] -= update

// 			// Debugging information
// 			if math32.IsNaN(update) || math32.IsInf(update, 0) {
// 				fmt.Printf("NaN or Inf detected in biases update at layer %d, index %d: mHat=%.5f, vHat=%.5f, update=%.5f\n",
// 					l, i, mHat, vHat, update)
// 			}
// 		}
// 	}
// }

func (opt *MutAdamOptimizer) UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad [][][]float32, biasesGrad [][]float32) {
	opt.t++
	beta1T := math32.Pow(opt.beta1, float32(opt.t))
	beta2T := math32.Pow(opt.beta2, float32(opt.t))
	lrT := opt.learningRate * math32.Sqrt(1-beta2T) / (1 - beta1T)

	for l := range nn.Weights {
		for i := range nn.Weights[l].data {
			for j := range nn.Weights[l].data[i] {
				g := weightsGrad[l][i][j]
				m := opt.beta1*opt.mWeights[l][i][j] + (1-opt.beta1)*g
				v := opt.beta2*opt.vWeights[l][i][j] + (1-opt.beta2)*g*g

				opt.mWeights[l][i][j] = m
				opt.vWeights[l][i][j] = v

				mHat := m / (1 - beta1T)
				vHat := v / (1 - beta2T)

				update := lrT * mHat / (math32.Sqrt(vHat) + opt.epsilon)
				nn.Weights[l].data[i][j] -= update

				// Debugging information
				// if math32.IsNaN(update) || math32.IsInf(update, 0) {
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

			update := lrT * mHat / (math32.Sqrt(vHat) + opt.epsilon)
			nn.Biases[l][i] -= update

			// Debugging information
			// if math32.IsNaN(update) || math32.IsInf(update, 0) {
			// 	fmt.Printf("NaN or Inf detected in biases update at layer %d, index %d: mHat=%.5f, vHat=%.5f, update=%.5f\n",
			// 		l, i, mHat, vHat, update)
			// }
		}
	}
}
