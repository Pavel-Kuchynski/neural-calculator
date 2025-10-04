package com.techorda.neuro.demo.service.neuron;

public class TanhNeuron extends Neuron {

    public TanhNeuron(int inputCount) {
        super(inputCount);
    }

    @Override
    protected double activationFunction(double x) {
        return Math.tanh(x);
    }

    @Override
    public double derivative(double x) {
        return 1 - x * x;
    }
}
