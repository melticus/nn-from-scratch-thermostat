#pragma once
#include <random>


class NNNode {
public:
    explicit NNNode(int numInputs) : _weights(numInputs) {
        for (double& w : _weights) {
            w = GenerateRandom();
        }
        _bias = GenerateRandom();
    }
    static void setSeed(unsigned int seed) { sharedRng().seed(seed); }

    // Weighted sum of the previous layer's outputs, plus the bias
    double CalculateOutput(const std::vector<double>& inputs) const {
        double sum = _bias;
        for (size_t i = 0; i < _weights.size(); ++i) {
            sum += inputs[i] * _weights[i];
        }
        return sum;
    }

    // accessors
    int GetNumWeights() const { return static_cast<int>(_weights.size()); }
    double GetWeight(int i) const { return _weights[i]; }
    double GetBias() const { return _bias; }
    void SetWeight(int i, double Weight) { _weights[i] = Weight; }
    void SetBias(double Bias) { _bias = Bias; }

private:
    std::vector<double> _weights;
    double _bias;

    // One generator, created once and shared by all Nodes.
    static std::mt19937& sharedRng() {
        static std::mt19937 rng(std::random_device{}());
        return rng;
    }
    static double GenerateRandom() {
        std::uniform_real_distribution<double> distribution(-1.0, 1.0);
        return distribution(sharedRng());
    }

};





