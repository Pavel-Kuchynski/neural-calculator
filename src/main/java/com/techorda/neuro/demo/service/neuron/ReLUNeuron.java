package com.techorda.neuro.demo.service.neuron;

public class ReLUNeuron extends Neuron {
    public ReLUNeuron(int inputCount) {
        super(inputCount);
    }

    @Override
    protected double activationFunction(double x) {
        return Math.max(0, x);
    }
}
