
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "NNLayer.hpp"
#include "NNNetwork.hpp"

//************************************************************************
//AI generated.  Loading the weights from a file into the network and saving the 
// weights to a file.  The file format is CSV, with one row per node, and the first row is the topology of the network.  The first column is the layer number (1 = first hidden layer, ..., last layer = output layer), the second column is the node number (0 = first node in that layer), the third column is the bias, and the remaining columns are the weights from the previous layer's nodes to this node.  Lines starting with # are comments and are skipped.

// ---- Weights CSV file -------------------------------------------------
// First data row is the topology (layer sizes, input to output):
//   topology,3,4,3,2        -> 3 inputs, hidden layers of 4 and 3, 2 outputs
// Then one row per node:   layer,node,bias,w0,w1,w2,...
//   layer 1 = first hidden layer, ..., last layer = output layer
//   (the input layer has no weights, so it isn't in the file)
//   w0 is the weight from node 0 of the previous layer, w1 from node 1, ...
// Lines starting with # are comments and are skipped.

// Builds a network with the topology in the file, then loads its weights.
NNNetwork NNNetwork::LoadFromFile(const std::string& filename) {
    std::vector<int> topology = ReadTopology(filename);
    std::vector<int> hidden(topology.begin() + 1, topology.end() - 1);
    NNNetwork net(topology.front(), hidden, topology.back());
    net.LoadWeights(filename);
    return net;
}

// Layer sizes from input to output, e.g. {3, 4, 3, 2}
std::vector<int> NNNetwork::GetTopology() const {
    std::vector<int> topology;
    topology.push_back(_inputLayer.GetNumNodes());
    for (const NNLayer& layer : _hiddenLayers) {
        topology.push_back(layer.GetNumNodes());
    }
    topology.push_back(_outputLayer.GetNumNodes());
    return topology;
}

// Reads just the topology row from the file.
std::vector<int> NNNetwork::ReadTopology(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) {
        throw std::runtime_error("ReadTopology: cannot open " + filename);
    }

    std::string line;
    int lineNum = 0;
    while (std::getline(file, line)) {
        ++lineNum;
        if (IsBlankOrComment(line)) continue;

        // First data row must be the topology
        std::vector<std::string> fields = SplitCsv(line);
        if (fields[0] != "topology") {
            throw std::runtime_error("ReadTopology: line " + std::to_string(lineNum) +
                                        ": expected 'topology,...' as the first row");
        }
        if (fields.size() < 3) {
            throw std::runtime_error("ReadTopology: need at least input and output sizes");
        }

        std::vector<int> topology;
        for (size_t i = 1; i < fields.size(); ++i) {
            int size = 0;
            try {
                size = std::stoi(fields[i]);
            } catch (const std::exception&) {
                throw std::runtime_error("ReadTopology: not a number: '" + fields[i] + "'");
            }
            if (size < 1) {
                throw std::runtime_error("ReadTopology: layer sizes must be at least 1");
            }
            topology.push_back(size);
        }
        return topology;
    }
    throw std::runtime_error("ReadTopology: no topology row in " + filename);
}

//AI Generated code for loading and saving weights of the neural network

// ---- Weights CSV file -------------------------------------------------
// One row per node:   layer,node,bias,w0,w1,w2,...
//   layer 1 = first hidden layer, ..., last layer = output layer
//   (the input layer has no weights, so it isn't in the file)
//   w0 is the weight from node 0 of the previous layer, w1 from node 1, ...
// Lines starting with # are comments and are skipped.

// Replaces the current weights and biases with the ones in the file.
// Throws std::runtime_error if the file doesn't match the network's shape.
void NNNetwork::LoadWeights(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) {
        throw std::runtime_error("LoadWeights: cannot open " + filename);
    }

    int expectedRows = 0;
    for (int l = 1; l <= GetNumWeightedLayers(); ++l) {
        expectedRows += WeightedLayer(l).GetNumNodes();
    }

    std::string line;
    int lineNum = 0;
    int rowsLoaded = 0;
    while (std::getline(file, line)) {
        ++lineNum;
        if (IsBlankOrComment(line)) continue;

        std::string where = "LoadWeights: line " + std::to_string(lineNum) + ": ";
        std::vector<std::string> text = SplitCsv(line);

        // Topology row: check it matches this network
        if (text[0] == "topology") {
            if (ReadTopology(filename) != GetTopology()) {
                throw std::runtime_error(where + "topology in file doesn't match the network");
            }
            continue;
        }

        // Convert the row to numbers
        std::vector<double> fields;
        for (const std::string& t : text) {
            try {
                fields.push_back(std::stod(t));
            } catch (const std::exception&) {
                throw std::runtime_error(where + "not a number: '" + t + "'");
            }
        }
        if (fields.size() < 3) {
            throw std::runtime_error(where + "need at least layer,node,bias");
        }

        int l = static_cast<int>(fields[0]);
        int n = static_cast<int>(fields[1]);
        if (l < 1 || l > GetNumWeightedLayers()) {
            throw std::runtime_error(where + "layer " + std::to_string(l) + " doesn't exist");
        }
        NNLayer& layer = WeightedLayer(l);
        if (n < 0 || n >= layer.GetNumNodes()) {
            throw std::runtime_error(where + "node " + std::to_string(n) + " doesn't exist");
        }
        NNNode& node = layer.GetNode(n);

        int numWeights = static_cast<int>(fields.size()) - 3;
        if (numWeights != node.GetNumWeights()) {
            throw std::runtime_error(where + "expected " + std::to_string(node.GetNumWeights()) +
                                        " weights, found " + std::to_string(numWeights));
        }

        node.SetBias(fields[2]);
        for (int w = 0; w < numWeights; ++w) {
            node.SetWeight(w, fields[3 + w]);
        }
        ++rowsLoaded;
    }

    if (rowsLoaded != expectedRows) {
        throw std::runtime_error("LoadWeights: expected " + std::to_string(expectedRows) +
                                    " nodes, file has " + std::to_string(rowsLoaded));
    }
}

// Writes the current weights and biases in the same format LoadWeights reads.
void NNNetwork::SaveWeights(const std::string& filename) const {
    std::ofstream file(filename);
    if (!file) {
        throw std::runtime_error("SaveWeights: cannot open " + filename);
    }
    file.precision(17);   // enough digits to reload the exact same values

    file << "# topology = layer sizes from input to output\n";
    file << "topology";
    for (int size : GetTopology()) {
        file << ',' << size;
    }
    file << '\n';

    file << "# layer,node,bias,weights...\n";
    for (int l = 1; l <= GetNumWeightedLayers(); ++l) {
        const NNLayer& layer = WeightedLayer(l);
        for (int n = 0; n < layer.GetNumNodes(); ++n) {
            const NNNode& node = layer.GetNode(n);
            file << l << ',' << n << ',' << node.GetBias();
            for (int w = 0; w < node.GetNumWeights(); ++w) {
                file << ',' << node.GetWeight(w);
            }
            file << '\n';
        }
    }
}

// Layers that have weights, numbered as in the CSV file:
// 1 .. number of hidden layers, then the output layer last
int NNNetwork::GetNumWeightedLayers() const 
{ 
    return static_cast<int>(_hiddenLayers.size()) + 1; 
}
NNLayer& NNNetwork::WeightedLayer(int l) 
{
    return l <= GetNumHiddenLayers() ? _hiddenLayers[l - 1] : _outputLayer;
}
const NNLayer& NNNetwork::WeightedLayer(int l) const 
{
    return l <= GetNumHiddenLayers() ? _hiddenLayers[l - 1] : _outputLayer;
}

// CSV helpers
bool NNNetwork::IsBlankOrComment(std::string& line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();   // Windows line endings
    return line.empty() || line[0] == '#';
}
std::vector<std::string> NNNetwork::SplitCsv(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream ss(line);
    std::string field;
    while (std::getline(ss, field, ',')) {
        fields.push_back(field);
    }
    if (fields.empty()) fields.push_back("");
    return fields;
}

//************************************************************************
// Gradient descent with backpropagation
//
// For each weighted layer l (1 = first hidden, L = output):
//   z[l] = weighted sum + bias        (before activation)
//   a[l] = ReLU(z[l]) for hidden layers, a[L] = z[L] for the output
//
// delta[j] = how much the cost changes if z of node j changes (dCost/dz).
//   Output layer:  delta = output - target   (derivative of the cost 1/2 * (f(x) - y)^2)
//   Hidden layer:  delta = (sum of next layer's delta * connecting weight) * ReLU'(z)
//                  where ReLU'(z) = 1 if z > 0, else 0
//
// Then every weight moves against its gradient:
//   weight -= learningRate * delta[j] * (input coming into that weight)
//   bias   -= learningRate * delta[j]
double NNNetwork::TrainStep(const std::vector<double>& inputs, const std::vector<double>& targets,
                            double learningRate) {
    if (static_cast<int>(inputs.size()) != _inputLayer.GetNumNodes()) {
        throw std::invalid_argument("TrainStep: wrong number of inputs");
    }
    const int L = GetNumWeightedLayers();

    // ---- Forward pass, keeping every layer's values for the backward pass ----
    std::vector<std::vector<double>> z(L + 1);   // z[l] before activation
    std::vector<std::vector<double>> a(L + 1);   // a[l] after activation, a[0] = inputs
    a[0] = inputs;
    for (int l = 1; l <= L; ++l) {
        z[l] = WeightedLayer(l).Forward(a[l - 1], false);
        a[l] = z[l];
        if (l < L) {                              // ReLU on hidden layers only
            for (double& v : a[l]) {
                if (v < 0.0) v = 0.0;
            }
        }
    }

    const std::vector<double>& outputs = a[L];
    if (targets.size() != outputs.size()) {
        throw std::invalid_argument("TrainStep: wrong number of targets");
    }

    // ---- Cost for this one example, 1/2 * (f(x) - y)^2, and its derivative ----
    double cost = 0.0;
    std::vector<double> delta(outputs.size());
    for (size_t i = 0; i < outputs.size(); ++i) {
        double error = outputs[i] - targets[i];   // f(x) - y
        cost += 0.5 * error * error;
        delta[i] = error;                         // the 1/2 cancels the 2 from the square
    }

    // ---- Backward pass: from the output layer back to the first hidden layer ----
    for (int l = L; l >= 1; --l) {
        NNLayer& layer = WeightedLayer(l);

        // Work out the previous layer's delta first, using the weights before they change
        std::vector<double> prevDelta;
        if (l > 1) {
            prevDelta.assign(a[l - 1].size(), 0.0);
            for (int j = 0; j < layer.GetNumNodes(); ++j) {
                const NNNode& node = layer.GetNode(j);
                for (int i = 0; i < node.GetNumWeights(); ++i) {
                    prevDelta[i] += delta[j] * node.GetWeight(i);
                }
            }
            for (size_t i = 0; i < prevDelta.size(); ++i) {
                if (z[l - 1][i] <= 0.0) prevDelta[i] = 0.0;   // ReLU derivative
            }
        }

        // Gradient descent update for this layer
        for (int j = 0; j < layer.GetNumNodes(); ++j) {
            NNNode& node = layer.GetNode(j);
            for (int i = 0; i < node.GetNumWeights(); ++i) {
                node.SetWeight(i, node.GetWeight(i) - learningRate * delta[j] * a[l - 1][i]);
            }
            node.SetBias(node.GetBias() - learningRate * delta[j]);
        }

        delta = prevDelta;
    }

    return cost;
}

//************************************************************************
// Cost function over a set of m examples:
//   J = (1/2m) * sum from i = 1 to m of ( f(x_i) - y_i )^2
double NNNetwork::Cost(const std::vector<std::vector<double>>& X, const std::vector<double>& y) const {
    if (_outputLayer.GetNumNodes() != 1) {
        throw std::invalid_argument("Cost: the network must have one output");
    }
    if (X.size() != y.size() || X.empty()) {
        throw std::invalid_argument("Cost: X and y must have the same, non-zero, number of examples");
    }

    const size_t m = X.size();
    double sum = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double fx    = Forward(X[i])[0];   // the network's prediction for example i
        double error = fx - y[i];
        sum += error * error;
    }
    return sum / (2.0 * m);
}