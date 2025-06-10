package gonn

import (
	"math"

	"gonum.org/v1/gonum/mat"
)

type MutAdamOptimizer struct {
	learningRate float64
	beta1        float64
	beta2        float64
	epsilon      float64
	mWeights     []*mat.Dense    // First moment estimate for weights
	vWeights     []*mat.Dense    // Second moment estimate for weights
	mBiases      []*mat.VecDense // First moment estimate for biases
	vBiases      []*mat.VecDense // Second moment estimate for biases
	t            int
}

func NewMutAdamOptimizer(weightShapes []*mat.Dense, biasShapes []*mat.VecDense, learningRate, beta1, beta2, epsilon float64) *MutAdamOptimizer {
	mWeights := make([]*mat.Dense, len(weightShapes))
	vWeights := make([]*mat.Dense, len(weightShapes))
	for i := range weightShapes {
		mWeights[i] = mat.NewDense(weightShapes[i].RawMatrix().Rows, weightShapes[i].RawMatrix().Cols, nil)
		vWeights[i] = mat.NewDense(weightShapes[i].RawMatrix().Rows, weightShapes[i].RawMatrix().Cols, nil)
	}

	mBiases := make([]*mat.VecDense, len(biasShapes))
	vBiases := make([]*mat.VecDense, len(biasShapes))
	for i := range biasShapes {
		mBiases[i] = mat.NewVecDense(biasShapes[i].Len(), nil)
		vBiases[i] = mat.NewVecDense(biasShapes[i].Len(), nil)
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

func (opt *MutAdamOptimizer) UpdateWeightsAndBiases(nn *NeuralNetwork, weightsGrad []*mat.Dense, biasesGrad []*mat.VecDense) {
	opt.t++
	beta1T := math.Pow(opt.beta1, float64(opt.t))
	beta2T := math.Pow(opt.beta2, float64(opt.t))
	lrT := opt.learningRate * math.Sqrt(1-beta2T) / (1 - beta1T)

	for l := range nn.Weights {
		for i := 0; i < nn.Weights[l].RawMatrix().Rows; i++ {
			for j := 0; j < nn.Weights[l].RawMatrix().Cols; j++ {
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
		for i := 0; i < nn.Biases[l].Len(); i++ {
			g := biasesGrad[l].AtVec(i)
			m := opt.beta1*opt.mBiases[l].AtVec(i) + (1-opt.beta1)*g
			v := opt.beta2*opt.vBiases[l].AtVec(i) + (1-opt.beta2)*g*g

			opt.mBiases[l].SetVec(i, m)
			opt.vBiases[l].SetVec(i, v)

			mHat := m / (1 - beta1T)
			vHat := v / (1 - beta2T)

			update := lrT * mHat / (math.Sqrt(vHat) + opt.epsilon)
			nn.Biases[l].SetVec(i, nn.Biases[l].AtVec(i)-update)

			// Debugging information
			// if math.IsNaN(update) || math.IsInf(update, 0) {
			// 	fmt.Printf("NaN or Inf detected in biases update at layer %d, index %d: mHat=%.5f, vHat=%.5f, update=%.5f\n",
			// 		l, i, mHat, vHat, update)
			// }
		}
	}
}
