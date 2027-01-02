package gonn

import (
	"fmt"

	"gonum.org/v1/gonum/mat"
)

// ParamSpan names one contiguous slice of the flat parameter vector, e.g. layer 0's weights.
type ParamSpan struct {
	Name  string `json:"name"`
	Start int    `json:"start"`
	End   int    `json:"end"`
}

// Params returns every trainable parameter flattened in a fixed order:
// for each trainable layer in order, the weight matrix row-major, then the biases.
// This is the layout the Rust `test8-harness` crate reads, so it must not change.
func (nn *NeuralNetwork) Params() []float64 {
	return append([]float64(nil), nn.unroll().RawVector().Data...)
}

// SetParams overwrites every parameter in place, in Params() order.
func (nn *NeuralNetwork) SetParams(params []float64) error {
	if len(params) != nn.paramCount() {
		return fmt.Errorf("SetParams: got %d values, network has %d parameters", len(params), nn.paramCount())
	}
	for i, p := range nn.getParameterPointers() {
		*p = params[i]
	}
	return nil
}

// ParamSpans describes where each layer's weights and biases live inside Params().
func (nn *NeuralNetwork) ParamSpans() []ParamSpan {
	spans := nn.layerSpans()
	out := make([]ParamSpan, len(spans))
	for i, s := range spans {
		kind := "W"
		if i%2 == 1 {
			kind = "b"
		}
		out[i] = ParamSpan{Name: fmt.Sprintf("L%d.%s", i/2, kind), Start: s[0], End: s[1]}
	}
	return out
}

// LayerSizes returns the size of each trainable layer, first hidden layer to output layer.
func (nn *NeuralNetwork) LayerSizes() []int {
	sizes := make([]int, len(nn.TrainableLayers))
	for i, l := range nn.TrainableLayers {
		sizes[i] = l.Size
	}
	return sizes
}

// BatchGradient returns the gradient of the mean loss over the batch, flattened in Params() order.
// It is exactly the gradient one optimizer step would be applied with; no update is performed.
func (nn *NeuralNetwork) BatchGradient(images, labels []*mat.VecDense) ([]float64, error) {
	if len(images) == 0 {
		return nil, fmt.Errorf("BatchGradient: empty batch")
	}
	if len(images) != len(labels) {
		return nil, fmt.Errorf("BatchGradient: %d images but %d labels", len(images), len(labels))
	}
	w, b, err := nn.batchGradients(images, labels)
	if err != nil {
		return nil, err
	}
	return append([]float64(nil), nn.unrollGradients(w, b).RawVector().Data...), nil
}
