"""
Most basic MLP
v1.0.0
Last updated 5/18/2026

Built to practice turning equations into code.
"""

import math
import random


class Layer:
    def __init__(self, input_count: int, neuron_count: int):
        self.input_count = input_count
        self.neuron_count = neuron_count

        self.weights = [[random.uniform(-1, 1) for _ in range(input_count)] for _ in range(neuron_count)]  # previous layer -> current
        self.bias = [random.uniform(-1, 1)] * neuron_count

        self.z = [0] * neuron_count
        self.out = [0] * neuron_count
        self.inputs = [0] * input_count

    @staticmethod
    def act(x):
        return math.tanh(x)

    @staticmethod
    def act_deriv(x):
        return 1 - math.tanh(x)**2

    def forwards(self, inputs: list):
        self.inputs = inputs

        # Raw state values
        # z = wx + b
        for i in range(self.neuron_count):
            wx = 0
            for j in range(self.input_count):
                wx += self.weights[i][j] * inputs[j]
            self.z[i] = wx + self.bias[i]

        # Activate
        # y = f(z)
        for i in range(self.neuron_count):
            self.out[i] = self.act(self.z[i])


class Network:
    def __init__(self):
        self.inputs = 1
        self.outputs = 1

        self.layers = [Layer(1, 10), Layer(10, 10), Layer(10, 1)]

        self.learn_rate = 0.01

    @staticmethod
    def function(x):
        return x**2

    @staticmethod
    def loss(pred, actu):
        return 0.5 * (pred - actu)**2

    @staticmethod
    def loss_deriv(actu, pred):
        return pred - actu

    def forwards(self, inputs: list):
        for l, layer in enumerate(self.layers):
            layer.forwards(inputs if l < 1 else self.layers[l-1].out)
        return self.layers[-1].out

    def backwards(self, inputs: list, out: list):
        loss = [self.loss_deriv(self.function(i), o) for i,o in zip(inputs, out)]

        next_deltas = None
        for l, layer in enumerate(reversed(self.layers)):
            current_deltas = [lo * layer.act_deriv(z) for lo, z in zip(loss, layer.z)] if l < 1 else [sum([next_deltas[k] * self.layers[-l].weights[k][j] for k in range(len(next_deltas))]) * layer.act_deriv(layer.z[j]) for j in range(layer.neuron_count)]

            for j in range(layer.neuron_count):
                layer.bias[j] -= self.learn_rate * current_deltas[j]
                for i in range(layer.input_count):
                    layer.weights[j][i] -= self.learn_rate * current_deltas[j] * layer.inputs[i]

            next_deltas = current_deltas

e = Network()

for i in range(1000):
    inp = random.uniform(-1, 1)
    forwards = e.forwards([inp])
    print(forwards)
    e.backwards([inp], forwards)
    