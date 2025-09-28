package com.techorda.neuro.demo.util;

import lombok.experimental.UtilityClass;

@UtilityClass
public class ThreeDigitsGenerator {

    /**
     * Generates an array of input vectors, each containing three random double values.
     *
     * @param count the number of input vectors to generate
     * @return a 2D array where each row is an input vector with three random double values
     */
    public static double[][] generateInputs(int count) {
        double[][] inputs = new double[count][3];
        for (int i = 0; i < count; i++) {
            inputs[i][0] = Math.random() * 2 - 1;
            inputs[i][1] = Math.random() * 2 - 1;
            inputs[i][2] = Math.random() * 2 - 1;
        }
        return inputs;
    }

    /**
     * Generates output values based on the input vectors.
     * The output is the maximum value among the three inputs for each vector.
     *
     * @param inputs a 2D array where each row is an input vector with three double values
     * @return a 2D array where each row contains the maximum value of the corresponding input vector
     */
    public static double[][] generateOutputs(double[][] inputs) {
        double[][] outputs = new double[inputs.length][1];
        for (int i = 0; i < inputs.length; i++) {
            double x = inputs[i][0];
            double y = inputs[i][1];
            double z = inputs[i][2];
            outputs[i][0] = Math.max(x, Math.max(y, z));
        }
        return outputs;
    }
}
