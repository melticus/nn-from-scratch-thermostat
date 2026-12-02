#pragma once
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "NNLayer.hpp"

class NNNetwork {
public:
    // hiddenSizes has one entry per hidden layer, e.g. {8} or {16, 8}
    // hiddenSizes has one entry per hidden layer, e.g. {8} or {16, 8}.
    // Every layer is densely connected to the one before it.
    NNNetwork(int numInputs, const std::vector<int>& hiddenSizes, int numOutputs)
        : _inputLayer(numInputs, 0),   // input layer has no incoming connections
          _outputLayer(numOutputs, hiddenSizes.empty() ? numInputs : hiddenSizes.back()) {
        int prevSize = numInputs;
        for (int size : hiddenSizes) {
            _hiddenLayers.emplace_back(size, prevSize);   // connect to the previous layer
            prevSize = size;
        }
    }

    // Forward pass: feeds the inputs through every layer and returns the output layer's values
    std::vector<double> Forward(const std::vector<double>& inputs) const {
        if (static_cast<int>(inputs.size()) != _inputLayer.GetNumNodes()) {
            throw std::invalid_argument("Forward: wrong number of inputs");
        }

        std::vector<double> values = inputs;        // input layer passes values straight through
        for (const NNLayer& layer : _hiddenLayers) {
            values = layer.Forward(values, true);   // hidden layers use ReLU
        }
        return _outputLayer.Forward(values, false); // output layer has no activation
    }

    // Cost function over a set of m examples:
    //   J = (1/2m) * sum from i = 1 to m of ( f(x_i) - y_i )^2
    // X[i] = the inputs of example i, y[i] = its target, f(x_i) = the network's output.
    // Needs a network with one output.
    double Cost(const std::vector<std::vector<double>>& X, const std::vector<double>& y) const;

    // One gradient descent step on a single example (backpropagation).
    // Returns the cost before the weights were updated.
    double TrainStep(const std::vector<double>& inputs, const std::vector<double>& targets,
                     double learningRate);

    /**********************/
    /*AI generated helper functions */
    void LoadWeights(const std::string& filename);
    void SaveWeights(const std::string& filename) const ;
    static std::vector<int> ReadTopology(const std::string& filename);
    static NNNetwork LoadFromFile(const std::string& filename);
    std::vector<int> GetTopology() const ;
    /**********************/

    NNLayer& GetInputLayer() { return _inputLayer; }
    NNLayer& GetHiddenLayer(int i) { return _hiddenLayers[i]; }
    NNLayer& GetOutputLayer() { return _outputLayer; }
    int GetNumHiddenLayers() const { return static_cast<int>(_hiddenLayers.size()); }

private:
    NNLayer _inputLayer;
    std::vector<NNLayer> _hiddenLayers;
    NNLayer _outputLayer;

    // Layers that have weights, numbered as in the CSV file:
    // 1 .. number of hidden layers, then the output layer last
    int GetNumWeightedLayers() const;
    NNLayer& WeightedLayer(int l);
    const NNLayer& WeightedLayer(int l) const;

    // CSV helpers
    static bool IsBlankOrComment(std::string& line) ;
    static std::vector<std::string> SplitCsv(const std::string& line) ;

};