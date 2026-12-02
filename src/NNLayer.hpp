#pragma once
#include <random>
#include "NNNode.hpp"

class NNLayer {
public:
    NNLayer(int numNodes, int numInputs) {
        _nodes.reserve(numNodes);
        for (int i = 0; i < numNodes; ++i) {
            _nodes.emplace_back(numInputs);   // each node gets its own random weights
        }
    }
    void setSeed(unsigned int seed) { NNNode::setSeed(seed); }
    int GetNumNodes() const { return static_cast<int>(_nodes.size()); }
    std::vector<NNNode>& getNodes() { return _nodes; }
    NNNode& GetNode(int i) { return _nodes[i]; }
    const NNNode& GetNode(int i) const { return _nodes[i]; }


    std::vector<double> Forward(const std::vector<double>& inputs, bool applyRelu) const {
    std::vector<double> outputs;
        outputs.reserve(_nodes.size());
        for (const NNNode& node : _nodes) {
            double value = node.CalculateOutput(inputs);   // bias + weighted sum
            if (applyRelu && value < 0.0) {
                value = 0.0;
            }
            outputs.push_back(value);
        }
        return outputs;
    }

private:
    std::vector<NNNode> _nodes;
};