.PHONY: download-mnist test format

# Makefile for downloading MNIST dataset

DATA_DIR = data
TRAIN_IMAGES = $(DATA_DIR)/train-images-idx3-ubyte.gz
TRAIN_LABELS = $(DATA_DIR)/train-labels-idx1-ubyte.gz
TEST_IMAGES = $(DATA_DIR)/t10k-images-idx3-ubyte.gz
TEST_LABELS = $(DATA_DIR)/t10k-labels-idx1-ubyte.gz

download-mnist: $(TRAIN_IMAGES) $(TRAIN_LABELS) $(TEST_IMAGES) $(TEST_LABELS)

$(DATA_DIR):
	mkdir -p $(DATA_DIR)

$(TRAIN_IMAGES): | $(DATA_DIR)
	curl -o $(TRAIN_IMAGES) https://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz

$(TRAIN_LABELS): | $(DATA_DIR)
	curl -o $(TRAIN_LABELS) http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz

$(TEST_IMAGES): | $(DATA_DIR)
	curl -o $(TEST_IMAGES) http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz

$(TEST_LABELS): | $(DATA_DIR)
	curl -o $(TEST_LABELS) http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz

test:
	@echo "Running tests..."
	go test -v ./...

format:
	@echo "Formatting all Go files..."
	go fmt ./...
