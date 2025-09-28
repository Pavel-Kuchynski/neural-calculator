package com.techorda.neuro.demo;

import com.techorda.neuro.demo.service.NeuronNetwork;
import com.techorda.neuro.demo.util.ThreeDigitsGenerator;
import lombok.extern.slf4j.Slf4j;

@Slf4j
public class Main {
    public static void main(String[] args) {
        int n = 800;

        double[][] inputs = ThreeDigitsGenerator.generateInputs(n);
        double[][] outputs = ThreeDigitsGenerator.generateOutputs(inputs);

        NeuronNetwork net = new NeuronNetwork();
        net.train(inputs, outputs, 20000, 0.01);

        // Проверка точности
        double[][] testPoints = {{-0.3, 0.2, 0.5}, {0.4, 0.4, -0.8}, {0, -1, 0.1}, {0.5, 0, 0.6}, {0.6, 0, 1.2}};

        for (double[] point : testPoints) {
            double probability = net.predict(point)[0];

            // Математически верный результат
            double actualLabel = Math.max(point[0], Math.max(point[1], point[2]));

            log.info("Digits (" + point[0] + "," + point[1] + "," + point[2] + "):)");
            log.info("  Neural Net: probability=" + probability);
            log.info("  Actual: label=" + actualLabel);
        }
    }
}
