// crosscheck-dump writes a JSON fixture that another implementation of the same
// network can replay: a fixed set of parameters, a fixed batch of MNIST examples,
// and the cost and batch-averaged gradient this Go implementation computes for them.
//
// The Rust workspace's `test8-harness` crate loads the file, builds the same network
// with the same parameters, and asserts its own gradient matches.
//
//	go run ./cmd/crosscheck-dump -hidden 16,16 -samples 8 -seed 42 -out fixture.json
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"

	"github.com/maxjeffos/gonn"
	"github.com/maxjeffos/gonn/mnist"
	"gonum.org/v1/gonum/mat"
)

type fixture struct {
	Source           string           `json:"source"`
	InputSize        int              `json:"input_size"`
	LayerSizes       []int            `json:"layer_sizes"`
	HiddenActivation string           `json:"hidden_activation"`
	OutputActivation string           `json:"output_activation"`
	Loss             string           `json:"loss"`
	InputScale       string           `json:"input_scale"`
	Seed             uint64           `json:"seed"`
	ParamSpans       []gonn.ParamSpan `json:"param_spans"`
	Params           []float64        `json:"params"`
	Inputs           [][]float64      `json:"inputs"`
	Targets          [][]float64      `json:"targets"`
	Cost             float64          `json:"cost"`
	Gradient         []float64        `json:"gradient"`
}

func main() {
	hidden := flag.String("hidden", "16,16", "comma-separated hidden layer sizes")
	samples := flag.Int("samples", 8, "number of MNIST training examples in the batch")
	seed := flag.Uint64("seed", 42, "seed for the parameter values")
	out := flag.String("out", "crosscheck_fixture.json", "output path")
	flag.Parse()

	if err := run(*hidden, *samples, *seed, *out); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func run(hiddenSpec string, samples int, seed uint64, out string) error {
	var hiddenLayers []gonn.LayerSpec
	for _, part := range strings.Split(hiddenSpec, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(part))
		if err != nil {
			return fmt.Errorf("bad hidden layer size %q: %w", part, err)
		}
		hiddenLayers = append(hiddenLayers, gonn.LayerSpec{Size: n, ActivationFunction: gonn.ReLU{}})
	}
	const inputSize = 784
	nn := gonn.NewNeuralNetwork(inputSize, hiddenLayers, gonn.LayerSpec{Size: 10, ActivationFunction: gonn.Softmax{}}, false)

	// Deterministic parameters: He-scaled uniform weights, small non-zero biases so the
	// bias gradients are exercised too. Laid out exactly as Params() expects.
	rng := rand.New(rand.NewPCG(seed, seed))
	params := make([]float64, 0, len(nn.Params()))
	fanIn := inputSize
	for _, size := range nn.LayerSizes() {
		scale := math.Sqrt(2.0 / float64(fanIn))
		for i := 0; i < size*fanIn; i++ {
			params = append(params, (rng.Float64()*2-1)*scale)
		}
		for i := 0; i < size; i++ {
			params = append(params, (rng.Float64()*2-1)*0.1)
		}
		fanIn = size
	}
	if err := nn.SetParams(params); err != nil {
		return err
	}

	trainImages, trainLabels, _, _, err := mnist.LoadMNIST()
	if err != nil {
		return fmt.Errorf("loading MNIST: %w", err)
	}
	if samples > len(trainImages) {
		return fmt.Errorf("asked for %d samples, only %d available", samples, len(trainImages))
	}
	images := trainImages[:samples]
	labels := trainLabels[:samples]

	cost, err := nn.Cost(images, labels)
	if err != nil {
		return fmt.Errorf("cost: %w", err)
	}
	grad, err := nn.BatchGradient(images, labels)
	if err != nil {
		return fmt.Errorf("gradient: %w", err)
	}

	f := fixture{
		Source:           "gonn",
		InputSize:        inputSize,
		LayerSizes:       nn.LayerSizes(),
		HiddenActivation: "relu",
		OutputActivation: "softmax",
		Loss:             "categorical_cross_entropy_mean_over_batch",
		InputScale:       "pixel/255",
		Seed:             seed,
		ParamSpans:       nn.ParamSpans(),
		Params:           params,
		Inputs:           vecsToSlices(images),
		Targets:          vecsToSlices(labels),
		Cost:             cost,
		Gradient:         grad,
	}

	file, err := os.Create(out)
	if err != nil {
		return err
	}
	defer file.Close()
	if err := json.NewEncoder(file).Encode(&f); err != nil {
		return err
	}
	fmt.Printf("wrote %s: %d params, %d examples, cost=%.12f, |grad|=%.6e\n",
		out, len(params), samples, cost, norm(grad))
	return nil
}

func vecsToSlices(vs []*mat.VecDense) [][]float64 {
	out := make([][]float64, len(vs))
	for i, v := range vs {
		out[i] = append([]float64(nil), v.RawVector().Data...)
	}
	return out
}

func norm(v []float64) float64 {
	var s float64
	for _, x := range v {
		s += x * x
	}
	return math.Sqrt(s)
}
