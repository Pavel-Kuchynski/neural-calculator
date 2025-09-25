package com.techorda.neuro.demo.service.neuron;

import lombok.experimental.UtilityClass;

@UtilityClass
public final class NeuronFactory {

    public static Neuron createNeuron(String type, int inputCount) {
        return switch (type.toLowerCase()) {
            case "sigmoid" -> new SigmoidNeuron(inputCount);
            case "tanh" -> new TanhNeuron(inputCount);
            case "relu" -> new ReLUNeuron(inputCount);
            case "linear" -> new LinearNeuron(inputCount);
            default -> throw new IllegalArgumentException("Unknown neuron type: " + type);
        };
    }
}
