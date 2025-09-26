package com.techorda.neuro.demo.service;

import com.techorda.neuro.demo.service.neuron.Neuron;
import com.techorda.neuro.demo.service.neuron.NeuronFactory;
import com.techorda.neuro.demo.service.neuron.NeuronType;
import lombok.Getter;

/**
 * Represents a layer of neurons in a neural network.
 */
@Getter
public class NeuronLayer {

    private final Neuron[] neurons;

    /**
     * Constructs a NeuronLayer with the specified number of neurons,
     * each having the specified number of inputs.
     *
     * @param inputCount  the number of inputs to each neuron
     * @param neuronCount the number of neurons in the layer
     */
    public NeuronLayer(int inputCount, int neuronCount, NeuronType type) {
        neurons = new Neuron[neuronCount];
        for (int i = 0; i < neuronCount; i++) {
            neurons[i] = NeuronFactory.createNeuron(type, inputCount);
        }
    }

    /**
     * Activates all neurons in the layer with the given inputs.
     *
     * @param inputs the input values to the layer
     * @return the output values from all neurons in the layer
     */
    public double[] activate(double[] inputs) {
        double[] outputs = new double[neurons.length];
        for (int i = 0; i < neurons.length; i++) {
            outputs[i] = neurons[i].activate(inputs);
        }
        return outputs;
    }

    public int size() {
        return neurons.length;
    }
}
