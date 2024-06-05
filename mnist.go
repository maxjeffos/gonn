package gonn

import (
	mnist "github.com/petar/GoMNIST"

	"gonum.org/v1/gonum/mat"
)

func LoadMNIST() (trainImages []*mat.VecDense, trainLabels []*mat.VecDense, testImages []*mat.VecDense, testLabels []*mat.VecDense, err error) {
	train, test, err := mnist.Load("../../data")
	if err != nil {
		return nil, nil, nil, nil, err
	}

	// Prepare training images and labels
	for i := 0; i < len(train.Images); i++ {
		image := train.Images[i]
		label := int(train.Labels[i])
		trainImages = append(trainImages, mat.NewVecDense(len(image), normalize(image)))
		trainLabels = append(trainLabels, mat.NewVecDense(10, oneHotEncode(label, 10)))
	}

	// Prepare test images and labels
	for i := 0; i < len(test.Images); i++ {
		image := test.Images[i]
		label := int(test.Labels[i])
		testImages = append(testImages, mat.NewVecDense(len(image), normalize(image)))
		testLabels = append(testLabels, mat.NewVecDense(10, oneHotEncode(label, 10)))
	}

	return trainImages, trainLabels, testImages, testLabels, nil
}

// Normalize the image data to the range [0, 1]
func normalize(image mnist.RawImage) []float64 {
	normalized := make([]float64, len(image))
	for i, v := range image {
		normalized[i] = float64(v) / 255.0
	}
	return normalized
}

// One-hot encode the labels using float64
func oneHotEncode(label int, numClasses int) []float64 {
	oneHot := make([]float64, numClasses)
	oneHot[label] = 1.0
	return oneHot
}

// func normalize(image []float64) []float64 {
// 	normalized := make([]float64, len(image))
// 	for i := range image {
// 		normalized[i] = image[i] / 255.0
// 	}
// 	return normalized
// }

// func oneHotEncode(label, numClasses int) []float64 {
// 	oneHot := make([]float64, numClasses)
// 	oneHot[label] = 1.0
// 	return oneHot
// }
