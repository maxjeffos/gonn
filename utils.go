package gonn

// OneHotEncode the labels using float64
func OneHotEncode(label int, numClasses int) []float64 {
	oneHot := make([]float64, numClasses)
	oneHot[label] = 1.0
	return oneHot
}
