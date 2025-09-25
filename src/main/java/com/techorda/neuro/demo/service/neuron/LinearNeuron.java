package com.techorda.neuro.demo.service.neuron;

public class LinearNeuron extends Neuron{
    /**
     * Constructs a Neuron with a specified number of inputs.
     * Initializes weights and bias with random values in the range [-0.5, 0.5).
     *
     * @param inputCount the number of input connections to this neuron
     */
    public LinearNeuron(int inputCount) {
        super(inputCount);
    }

    /**
     * Applies the linear activation function to the input value.
     * @param x the input value
     * @return the result of the linear function (identity)
     */
    @Override
    protected double activationFunction(double x) {
        return x;
    }
}
