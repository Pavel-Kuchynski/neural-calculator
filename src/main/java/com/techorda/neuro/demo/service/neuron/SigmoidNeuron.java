package com.techorda.neuro.demo.service.neuron;

/**
 * Represents a neuron that uses the sigmoid activation function.
 */
public class SigmoidNeuron extends Neuron{

    /**
     * Constructs a Neuron with a specified number of inputs.
     * Initializes weights and bias with random values in the range [-0.5, 0.5).
     *
     * @param inputCount the number of input connections to this neuron
     */
    public SigmoidNeuron(int inputCount) {
        super(inputCount);
    }

    /**
     * Applies the sigmoid activation function to the input value.
     *
     * @param x the input value
     * @return the result of the sigmoid function
     */
    protected double activationFunction (double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }
}
