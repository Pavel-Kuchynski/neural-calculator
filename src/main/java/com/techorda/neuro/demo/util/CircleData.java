package com.techorda.neuro.demo.util;

import lombok.experimental.UtilityClass;

/**
 * Utility class for generating circular dataset.
 * Points inside the circle are labeled as 1, outside as 0.
 */
@UtilityClass
public class CircleData {

    /**
     * Generates n random 2D points within a square bounding box of the circle.
     *
     * @param n      number of points to generate
     * @param radius radius of the circle
     * @return array of generated points
     */
    public static double[][] generateInputs(int n, double radius) {
        double[][] inputs = new double[n][2];
        for (int i = 0; i < n; i++) {
            inputs[i][0] = Math.random() * radius * 2 - radius; // x [-r, r]
            inputs[i][1] = Math.random() * radius * 2 - radius; // y [-r, r]
        }
        return inputs;
    }

    /**
     * Generates outputs for the given inputs based on their position relative to the circle.
     * Points inside or on the circle are labeled as 1, outside as 0.
     *
     * @param inputs array of input points
     * @param radius radius of the circle
     * @return array of output labels
     */
    public static double[][] generateOutputs(double[][] inputs, double radius) {
        double[][] outputs = new double[inputs.length][1];
        for (int i = 0; i < inputs.length; i++) {
            double x = inputs[i][0];
            double y = inputs[i][1];
            outputs[i][0] = (x * x + y * y <= radius * radius) ? 1.0 : 0.0;
        }
        return outputs;
    }
}

