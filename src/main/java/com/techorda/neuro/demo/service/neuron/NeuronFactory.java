package com.techorda.neuro.demo.service.neuron;

import lombok.experimental.UtilityClass;

import java.util.Map;
import java.util.Optional;


@UtilityClass
public final class NeuronFactory {
    private final Map<NeuronType, NeuronCreator> factoryMap = Map.of(
            NeuronType.SIGMOID, SigmoidNeuron::new,
            NeuronType.TANH, TanhNeuron::new,
            NeuronType.RELU, ReLUNeuron::new,
            NeuronType.LINEAR, LinearNeuron::new
    );

    /**
     * Creates a neuron of the specified type with the given number of inputs.
     *
     * @param type       the type of neuron to create (e.g., "sigmoid", "tanh", "relu", "linear")
     * @param inputCount the number of inputs to the neuron
     * @return a new Neuron instance of the specified type
     * @throws IllegalArgumentException if the specified type is not recognized
     */
    public static Neuron createNeuron(NeuronType type, int inputCount) {
        return Optional.ofNullable(factoryMap.get(type))
                .orElseThrow(() -> new IllegalArgumentException("Unknown neuron type: " + type))
                .create(inputCount);
    }

    /**
     * Functional interface for creating neurons.
     */
    private interface NeuronCreator {
        Neuron create(int inputCount);
    }
}
