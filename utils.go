package gonn

// OneHotEncode the labels using float32
func OneHotEncode(label int, numClasses int) []float32 {
	oneHot := make([]float32, numClasses)
	oneHot[label] = 1.0
	return oneHot
}
