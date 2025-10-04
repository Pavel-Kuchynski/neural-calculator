package com.techorda.neuro.demo.service;

import com.techorda.neuro.demo.service.neuron.Neuron;
import com.techorda.neuro.demo.service.neuron.NeuronType;
import lombok.extern.slf4j.Slf4j;

import java.util.ArrayList;
import java.util.List;

@Slf4j
public class NeuronNetwork {

    private List<NeuronLayer> layers = new ArrayList<>();

    public NeuronNetwork() {
        // Add layers: 2 input neurons, 2 hidden layers with 16 neurons each, 1 output neuron
        layers.add(new NeuronLayer(2, 16, NeuronType.TANH));     // hidden layer 1
        layers.add(new NeuronLayer(16, 16, NeuronType.TANH));    // `hidden layer` 2
        layers.add(new NeuronLayer(16, 1, NeuronType.SIGMOID));  // output layer

        // Weight initialization
        for (NeuronLayer layer : layers) {
            initializeWeights(layer);
        }
    }

    private NeuronNetwork(List<NeuronLayer> layers) {
        this.layers = layers;
        for (NeuronLayer layer : layers) {
            initializeWeights(layer);
        }
    }

    private void initializeWeights(NeuronLayer layer) {
        for (Neuron neuron : layer.getNeurons()) {
            double[] weights = neuron.getWeights();
            for (int i = 0; i < weights.length; i++) {
                weights[i] = (Math.random() - 0.5) * 0.2;
            }
            neuron.setWeights(weights);
            neuron.setBias((Math.random() - 0.5) * 0.2);
        }
    }

    public double[] predict(double[] inputs) {
        double[] output = inputs;
        for (NeuronLayer layer : layers) {
            output = layer.activate(output);
        }
        return output;
    }

    public void train(double[][] trainingInputs, double[][] trainingOutputs, int epochs, double learningRate) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalError = 0;

            for (int i = 0; i < trainingInputs.length; i++) {
                double[] inputs = trainingInputs[i];
                double expected = trainingOutputs[i][0];

                // Forward pass: save outputs of each layer
                List<double[]> outputs = new ArrayList<>();
                double[] current = inputs;
                outputs.add(current);
                for (NeuronLayer layer : layers) {
                    current = layer.activate(current);
                    outputs.add(current);
                }

                double prediction = current[0];
                double error = expected - prediction;
                totalError += error * error;

                // Backpropagation: calculate deltas for each layer
                double[][] deltas = new double[layers.size()][];
                // output layer
                NeuronLayer outputLayer = layers.get(layers.size() - 1);
                deltas[layers.size() - 1] = new double[outputLayer.size()];
                for (int j = 0; j < outputLayer.size(); j++) {
                    double out = outputs.get(outputs.size() - 1)[j];
                    deltas[layers.size() - 1][j] = error * outputLayer.getNeurons()[j].derivative(out);
                }

                // hidden layers
                for (int l = layers.size() - 2; l >= 0; l--) {
                    NeuronLayer layer = layers.get(l);
                    NeuronLayer nextLayer = layers.get(l + 1);
                    deltas[l] = new double[layer.size()];

                    for (int j = 0; j < layer.size(); j++) {
                        double sum = 0;
                        for (int k = 0; k < nextLayer.size(); k++) {
                            sum += nextLayer.getNeurons()[k].getWeights()[j] * deltas[l + 1][k];
                        }
                        double out = outputs.get(l + 1)[j];
                        deltas[l][j] = layer.getNeurons()[j].derivative(out) * sum;
                    }
                }

                // Update weights and biases
                for (int l = 0; l < layers.size(); l++) {
                    double[] inputForLayer = outputs.get(l);
                    NeuronLayer layer = layers.get(l);
                    for (int j = 0; j < layer.size(); j++) {
                        Neuron neuron = layer.getNeurons()[j];
                        double[] w = neuron.getWeights();
                        for (int k = 0; k < w.length; k++) {
                            w[k] += learningRate * deltas[l][j] * inputForLayer[k];
                        }
                        neuron.setWeights(w);
                        neuron.setBias(neuron.getBias() + learningRate * deltas[l][j]);
                    }
                }
            }

            if (epoch % 1000 == 0) {
                log.info("Epoch {} error={}", epoch, totalError);
            }
        }
    }

    /**
     * Builder class for constructing a NeuronNetwork with a fluent interface.
     * Example usage:
     * NeuronNetwork network = new NeuronNetwork.Builder()
     *     .sigmoidLayer(2, 16)
     *     .tanhLayer(16, 16)
     *     .sigmoidLayer(16, 1)
     *     .build();
     */
    public static class Builder {
        private final List<NeuronLayer> layers = new ArrayList<>();

        public Builder sigmoidLayer(int inputCount, int neuronCount) {
            layers.add(new NeuronLayer(inputCount, neuronCount, NeuronType.SIGMOID));
            return this;
        }

        public Builder tanhLayer(int inputCount, int neuronCount) {
            layers.add(new NeuronLayer(inputCount, neuronCount, NeuronType.TANH));
            return this;
        }

        public Builder reluLayer(int inputCount, int neuronCount) {
            layers.add(new NeuronLayer(inputCount, neuronCount, NeuronType.RELU));
            return this;
        }

        public Builder linearLayer(int inputCount, int neuronCount) {
            layers.add(new NeuronLayer(inputCount, neuronCount, NeuronType.LINEAR));
            return this;
        }

        public NeuronNetwork build() {
            return new NeuronNetwork(layers);
        }
    }
}
