package com.techorda.neuro.demo;

import com.techorda.neuro.demo.service.NeuronNetwork;
import com.techorda.neuro.demo.util.CircleData;
import lombok.extern.slf4j.Slf4j;

@Slf4j
public class Main {
    public static void main(String[] args) {
        int n = 800;
        double radius = 5.0;

        double[][] inputs = CircleData.generateInputs(n, radius);
        double[][] outputs = CircleData.generateOutputs(inputs, radius);

        NeuronNetwork net = new NeuronNetwork();
        net.train(inputs, outputs, 20000, 0.01);

        // Проверка точности
        double[][] testPoints = {{3, 2}, {4, 4}, {0, 0}, {5, 0}, {6, 0}};

        for (double[] point : testPoints) {
            double probability = net.predict(point)[0];
            int predictedLabel = (int) Math.round(probability);

            // Математически верный результат
            int actualLabel = (point[0] * point[0] + point[1] * point[1] <= Math.sqrt(radius)) ? 1 : 0;

            log.info("Point (" + point[0] + "," + point[1] + ")");
            log.info("  Neural Net: probability=" + probability + ", label=" + predictedLabel);
            log.info("  Actual: label=" + actualLabel);
        }
    }
}
