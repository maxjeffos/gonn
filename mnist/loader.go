package mnist

import (
	gomnist "github.com/petar/GoMNIST"
	"gonum.org/v1/gonum/mat"

	"github.com/maxjeffos/gonn"
)

func LoadMNIST() (trainImages []*mat.VecDense, trainLabels []*mat.VecDense, testImages []*mat.VecDense, testLabels []*mat.VecDense, err error) {
	return LoadMNISTFromPath("../../data")
}

func LoadMNISTFromPath(dataPath string) (trainImages []*mat.VecDense, trainLabels []*mat.VecDense, testImages []*mat.VecDense, testLabels []*mat.VecDense, err error) {
	train, test, err := gomnist.Load(dataPath)
	if err != nil {
		return nil, nil, nil, nil, err
	}

	// Prepare training images and labels
	for i := 0; i < len(train.Images); i++ {
		image := train.Images[i]
		label := int(train.Labels[i])

		// Convert image to VecDense
		normalizedImage := normalize(image)
		imageVec := mat.NewVecDense(len(normalizedImage), normalizedImage)
		trainImages = append(trainImages, imageVec)

		// Convert one-hot label to VecDense
		oneHotLabel := gonn.OneHotEncode(label, 10) // Assuming this returns []float64
		labelVec := mat.NewVecDense(len(oneHotLabel), oneHotLabel)
		trainLabels = append(trainLabels, labelVec)
	}

	// Prepare test images and labels
	for i := 0; i < len(test.Images); i++ {
		image := test.Images[i]
		label := int(test.Labels[i])

		// Convert image to VecDense
		normalizedImage := normalize(image)
		imageVec := mat.NewVecDense(len(normalizedImage), normalizedImage)
		testImages = append(testImages, imageVec)

		// Convert one-hot label to VecDense
		oneHotLabel := gonn.OneHotEncode(label, 10)
		labelVec := mat.NewVecDense(len(oneHotLabel), oneHotLabel)
		testLabels = append(testLabels, labelVec)
	}

	return trainImages, trainLabels, testImages, testLabels, nil
}

// func LoadMNIST() (trainImages [][]float64, trainLabels [][]float64, testImages [][]float64, testLabels [][]float64, err error) {
// 	return LoadMNISTFromPath("../../data")
// }

// func LoadMNISTFromPath(dataPath string) (trainImages [][]float64, trainLabels [][]float64, testImages [][]float64, testLabels [][]float64, err error) {
// 	train, test, err := gomnist.Load(dataPath)
// 	if err != nil {
// 		return nil, nil, nil, nil, err
// 	}

// 	// Prepare training images and labels
// 	for i := 0; i < len(train.Images); i++ {
// 		image := train.Images[i]
// 		label := int(train.Labels[i])
// 		trainImages = append(trainImages, normalize(image))
// 		trainLabels = append(trainLabels, gonn.OneHotEncode(label, 10))
// 	}

// 	// Prepare test images and labels
// 	for i := 0; i < len(test.Images); i++ {
// 		image := test.Images[i]
// 		label := int(test.Labels[i])
// 		testImages = append(testImages, normalize(image))
// 		testLabels = append(testLabels, gonn.OneHotEncode(label, 10))
// 	}

// 	return trainImages, trainLabels, testImages, testLabels, nil
// }

// normalize the image data to the range [0, 1]
func normalize(image gomnist.RawImage) []float64 {
	normalized := make([]float64, len(image))
	for i, v := range image {
		normalized[i] = float64(v) / 255.0
	}
	return normalized
}
