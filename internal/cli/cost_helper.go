package cli

import (
	"fmt"
	"log"

	"gonum.org/v1/gonum/mat"

	"github.com/maxjeffos/gonn"
)

func mustGetCost(nn *gonn.NeuralNetwork, inputs, labels []*mat.VecDense) float64 {
	cost, err := nn.Cost(inputs, labels)
	if err != nil {
		log.Fatal("failed to compute cost: ", err)
	}
	return cost
}

func DoCost(nn *gonn.NeuralNetwork, setName string, inputs, labels []*mat.VecDense) float64 {
	cost := mustGetCost(nn, inputs, labels)
	fmt.Printf("Cost for %s set: %f\n", setName, cost)
	return cost
}
