package com.techorda.neuro.demo.service;

import com.techorda.neuro.demo.service.neuron.Neuron;
import lombok.extern.slf4j.Slf4j;

@Slf4j
public class NeuronNetwork {

    private final NeuronLayer hiddenLayer1;
    private final NeuronLayer hiddenLayer2;
    private final NeuronLayer outputLayer;

    public NeuronNetwork() {
        hiddenLayer1 = new NeuronLayer(2, 16, "tanh"); // первый скрытый слой
        hiddenLayer2 = new NeuronLayer(16, 16, "tanh"); // второй скрытый слой
        outputLayer = new NeuronLayer(16, 1, "sigmoid"); // выходной слой

        initializeWeights(hiddenLayer1);
        initializeWeights(hiddenLayer2);
        initializeWeights(outputLayer);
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
        double[] h1 = hiddenLayer1.activate(inputs);
        double[] h2 = hiddenLayer2.activate(h1);
        return outputLayer.activate(h2);
    }


    public void train(double[][] trainingInputs, double[][] trainingOutputs, int epochs, double learningRate) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalError = 0;

            for (int i = 0; i < trainingInputs.length; i++) {
                double[] inputs = trainingInputs[i];
                double expected = trainingOutputs[i][0];

                // Forward pass
                double[] h1 = hiddenLayer1.activate(inputs);
                double[] h2 = hiddenLayer2.activate(h1);
                double[] finalOut = outputLayer.activate(h2);
                double prediction = finalOut[0];

                double error = expected - prediction;
                totalError += error * error;

                // Backpropagation
                Neuron outputNeuron = outputLayer.getNeurons()[0];
                double deltaOutput = error * prediction * (1 - prediction); // sigmoid derivative

                double[] outWeights = outputNeuron.getWeights();
                for (int j = 0; j < outWeights.length; j++) {
                    outWeights[j] += learningRate * deltaOutput * h2[j];
                }
                outputNeuron.setWeights(outWeights);
                outputNeuron.setBias(outputNeuron.getBias() + learningRate * deltaOutput);

                // Второй скрытый слой
                Neuron[] hiddenNeurons2 = hiddenLayer2.getNeurons();
                double[] deltaHidden2 = new double[hiddenNeurons2.length];
                for (int h = 0; h < hiddenNeurons2.length; h++) {
                    double out = h2[h];
                    deltaHidden2[h] = (1 - out * out) * (outWeights[h] * deltaOutput);

                    double[] weights = hiddenNeurons2[h].getWeights();
                    for (int k = 0; k < weights.length; k++) {
                        weights[k] += learningRate * deltaHidden2[h] * h1[k];
                    }
                    hiddenNeurons2[h].setWeights(weights);
                    hiddenNeurons2[h].setBias(hiddenNeurons2[h].getBias() + learningRate * deltaHidden2[h]);
                }

                // Первый скрытый слой
                Neuron[] hiddenNeurons1 = hiddenLayer1.getNeurons();
                for (int h = 0; h < hiddenNeurons1.length; h++) {
                    double out = h1[h];
                    double sum = 0;
                    for (int j = 0; j < hiddenNeurons2.length; j++) {
                        sum += hiddenLayer2.getNeurons()[j].getWeights()[h] * deltaHidden2[j];
                    }
                    double delta = (1 - out * out) * sum;

                    double[] weights = hiddenNeurons1[h].getWeights();
                    for (int k = 0; k < weights.length; k++) {
                        weights[k] += learningRate * delta * inputs[k];
                    }
                    hiddenNeurons1[h].setWeights(weights);
                    hiddenNeurons1[h].setBias(hiddenNeurons1[h].getBias() + learningRate * delta);
                }
            }

            if (epoch % 1000 == 0) {
                log.info("Epoch " + epoch + " error=" + totalError);
            }
        }
    }
}
