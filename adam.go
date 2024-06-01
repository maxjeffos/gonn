package gonn

import (
	"sync"
	"github.com/chewxy/math32"
)

type AdamOptimizer struct {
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

func NewAdamOptimizer(weightShapes []Matrix, biasShapes [][]float32, learningRate, beta1, beta2, epsilon float32) *AdamOptimizer {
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

	return &AdamOptimizer{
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

func (opt *AdamOptimizer) NonConcurrentUpdateWeightsAndBiases(
	weights []Matrix,
	biases [][]float32,
	weightsGrad [][][]float32,
	biasesGrad [][]float32,
) ([]Matrix, [][]float32) {
	opt.t++
	beta1T := math32.Pow(opt.beta1, float32(opt.t))
	beta2T := math32.Pow(opt.beta2, float32(opt.t))
	lrT := opt.learningRate * math32.Sqrt(1-beta2T) / (1 - beta1T)

	newWeights := make([]Matrix, len(weights))
	newBiases := make([][]float32, len(biases))

	for l := range weights {
		newWeights[l] = Matrix{
			data: make([][]float32, len(weights[l].data)),
			rows: weights[l].rows,
			cols: weights[l].cols,
		}
		for i := range weights[l].data {
			newWeights[l].data[i] = make([]float32, len(weights[l].data[i]))
			for j := range weights[l].data[i] {
				g := weightsGrad[l][i][j]
				m := opt.beta1*opt.mWeights[l][i][j] + (1-opt.beta1)*g
				v := opt.beta2*opt.vWeights[l][i][j] + (1-opt.beta2)*g*g

				opt.mWeights[l][i][j] = m
				opt.vWeights[l][i][j] = v

				mHat := m / (1 - beta1T)
				vHat := v / (1 - beta2T)

				update := lrT * mHat / (math32.Sqrt(vHat) + opt.epsilon)
				newWeights[l].data[i][j] = weights[l].data[i][j] - update
			}
		}
	}

	for l := range biases {
		newBiases[l] = make([]float32, len(biases[l]))
		for i := range biases[l] {
			g := biasesGrad[l][i]
			m := opt.beta1*opt.mBiases[l][i] + (1-opt.beta1)*g
			v := opt.beta2*opt.vBiases[l][i] + (1-opt.beta2)*g*g

			opt.mBiases[l][i] = m
			opt.vBiases[l][i] = v

			mHat := m / (1 - beta1T)
			vHat := v / (1 - beta2T)

			update := lrT * mHat / (math32.Sqrt(vHat) + opt.epsilon)
			newBiases[l][i] = biases[l][i] - update
		}
	}

	return newWeights, newBiases
}

// concurrent
func (opt *AdamOptimizer) UpdateWeightsAndBiases(
    weights []Matrix, 
    biases [][]float32, 
    weightsGrad [][][]float32, 
    biasesGrad [][]float32,
) ([]Matrix, [][]float32) {
    opt.t++
    beta1T := math32.Pow(opt.beta1, float32(opt.t))
    beta2T := math32.Pow(opt.beta2, float32(opt.t))
    lrT := opt.learningRate * math32.Sqrt(1-beta2T) / (1 - beta1T)

    newWeights := make([]Matrix, len(weights))
    newBiases := make([][]float32, len(biases))

    var wg sync.WaitGroup

    // Parallelize weight updates
    for l := range weights {
        wg.Add(1)
        go func(l int) {
            defer wg.Done()
            newWeights[l] = Matrix{
                data: make([][]float32, len(weights[l].data)),
                rows: weights[l].rows,
                cols: weights[l].cols,
            }
            for i := range weights[l].data {
                newWeights[l].data[i] = make([]float32, len(weights[l].data[i]))
                for j := range weights[l].data[i] {
                    g := weightsGrad[l][i][j]
                    m := opt.beta1*opt.mWeights[l][i][j] + (1-opt.beta1)*g
                    v := opt.beta2*opt.vWeights[l][i][j] + (1-opt.beta2)*g*g

                    opt.mWeights[l][i][j] = m
                    opt.vWeights[l][i][j] = v

                    mHat := m / (1 - beta1T)
                    vHat := v / (1 - beta2T)

                    update := lrT * mHat / (math32.Sqrt(vHat) + opt.epsilon)
                    newWeights[l].data[i][j] = weights[l].data[i][j] - update
                }
            }
        }(l)
    }

    // Parallelize bias updates
    for l := range biases {
        wg.Add(1)
        go func(l int) {
            defer wg.Done()
            newBiases[l] = make([]float32, len(biases[l]))
            for i := range biases[l] {
                g := biasesGrad[l][i]
                m := opt.beta1*opt.mBiases[l][i] + (1-opt.beta1)*g
                v := opt.beta2*opt.vBiases[l][i] + (1-opt.beta2)*g*g

                opt.mBiases[l][i] = m
                opt.vBiases[l][i] = v

                mHat := m / (1 - beta1T)
                vHat := v / (1 - beta2T)

                update := lrT * mHat / (math32.Sqrt(vHat) + opt.epsilon)
                newBiases[l][i] = biases[l][i] - update
            }
        }(l)
    }

    wg.Wait()

    return newWeights, newBiases
}
