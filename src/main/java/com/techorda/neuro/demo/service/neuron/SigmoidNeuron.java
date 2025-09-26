package com.techorda.neuro.demo.service.neuron;

public class SigmoidNeuron extends Neuron{

    public SigmoidNeuron(int inputCount) {
        super(inputCount);
    }

    @Override
    protected double activationFunction (double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    @Override
    public double derivative(double x) {
        return x * (1 - x);
    }
}
