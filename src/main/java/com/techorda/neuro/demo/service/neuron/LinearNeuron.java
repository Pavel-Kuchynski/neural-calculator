package com.techorda.neuro.demo.service.neuron;

public class LinearNeuron extends Neuron{

    public LinearNeuron(int inputCount) {
        super(inputCount);
    }

    @Override
    protected double activationFunction(double x) {
        return x;
    }

    @Override
    public double derivative(double x) {
        return 1.0;
    }
}
