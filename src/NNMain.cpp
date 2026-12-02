
#include <algorithm>
#include <cstdarg>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include "NNNetwork.hpp"
#include "RoomModel.hpp"
#include "RoomPlot.hpp"

using Clock = std::chrono::steady_clock;

// Prints every node in one layer, with its bias and incoming weights
void PrintLayer(const char* name, NNLayer& layer) {
    printf("%s (%d nodes)\n", name, layer.GetNumNodes());
    for (int n = 0; n < layer.GetNumNodes(); ++n) {
        NNNode& node = layer.GetNode(n);
        printf("  Node %d: Bias = %f, Weights =", n, node.GetBias());
        for (int w = 0; w < node.GetNumWeights(); ++w) {
            printf(" %f", node.GetWeight(w));
        }
        printf("\n");
    }
}

// Prints a list of values, e.g. [ 0.50, -1.00, 0.25 ]
void PrintValues(const std::vector<double>& values) {
    printf("[");
    for (size_t i = 0; i < values.size(); ++i) {
        printf(" %6.3f", values[i]);
    }
    printf(" ]");
}

// Prints a topology, e.g. 3-4-3-2
void PrintTopology(const std::vector<int>& topology) {
    for (size_t i = 0; i < topology.size(); ++i) {
        printf(i == 0 ? "%d" : "-%d", topology[i]);
    }
}

// If a file is given, the network's shape and weights come from it.
// Otherwise the default shape below is used with random weights.
NNNetwork CreateNetwork(int argc, char* argv[]) {
    if (argc > 1) {
        NNNetwork net = NNNetwork::LoadFromFile(argv[1]);
        printf("Loaded network from %s\n", argv[1]);
        return net;
    }

    NNNetwork net(3, {4, 3}, 2);                       // default: 3 inputs, hidden 4 and 3, 2 outputs
    net.SaveWeights("initial_weights.csv");
    printf("Using random weights (saved to initial_weights.csv)\n");
    return net;
}

// Prints one chunk: X readings and y
void PrintChunk(const char* label, const RoomChunk& c) {
    printf("%-12s X =", label);
    for (double x : c.X) printf(" %6.2f", x);
    printf("   y = %.0f\n", c.y);
}

// Works like printf (without the \n at the end): prints the message in the
// terminal and adds it to the log box at the bottom of the window.
void Report(RoomPlot& plot, const char* format, ...) {
    char buf[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buf, sizeof buf, format, args);
    va_end(args);
    std::printf("%s\n", buf);
    plot.Log(buf);
}

// Running score for one part of the data
struct Score {
    int count   = 0;
    int correct = 0;
    void Add(bool right) { ++count; correct += right; }
    double Percent() const { return count ? 100.0 * correct / count : 0.0; }
};

int main() {
    
    #if 1
    // ---- Settings ----
    const double sampleInterval = 5.0;      // seconds between samples
    const double days           = 2.0;      // days simulated up front (train + validation + test)
    const int    chunkSize      = 50;       // readings per chunk (= network inputs)
    const int    numEpochs      = 30;
    const double lr             = 0.0025;   // learning rate (use what worked for you)
    const double plotKeepDays   = 14.0;     // history the plot keeps (for scrolling back)
    const double modelKeepDays  = 1.0;      // history the room model keeps (needs at least one chunk)

    try {
        RoomModel room(sampleInterval, days);
        RoomPlot  plot("Room temperature and NN prediction", 1000, 490,40000);   // window + log box
        plot.SetSetpoint(room.GetParams().setpoint);   // knob starts at the model's set point,
                                                       // greyed out until the live data
        plot.SetHistoryLimit(plotKeepDays * 86400.0);   // drop older samples to keep memory bounded
        const int numTrain   = room.GetNumSamples(DataSet::Train);
        const int numVal     = room.GetNumSamples(DataSet::Validation);
        const int numInitial = room.GetNumInitialSamples();   // train + validation + test
        const int samplesPerDay = static_cast<int>(std::lround(86400.0 / sampleInterval));

        Report(plot, "Simulated %.1f days: %d samples (training %d, validation %d, test %d)",
               days, numInitial, numTrain, numVal, numInitial - numTrain - numVal);

        // ---- Input scaling: mean and sd of the TRAINING readings only ----
        double sum = 0.0, sumSq = 0.0;
        for (int s = 0; s < numTrain; ++s) {
            double v = room.GetSample(s).loggerTemp;
            sum += v;
            sumSq += v * v;
        }
        const double mean = sum / numTrain;
        const double sd   = std::sqrt(sumSq / numTrain - mean * mean);
        Report(plot, "Inputs scaled: mean %.3f C, sd %.3f C (from training data)", mean, sd);

        // The chunk ending at sample number 'index', scaled like the training data
        auto scaledChunk = [&](int index) {
            RoomChunk c = room.GetChunk(index, chunkSize);
            for (double& v : c.X) v = (v - mean) / sd;
            return c;
        };

        // ---- Training data and network ----
        std::vector<std::vector<double>> X;
        std::vector<double> y;
        X.reserve(numTrain);
        y.reserve(numTrain);
        for (int i = 0; i < numTrain; ++i) {
            RoomChunk c = scaledChunk(i);
            X.push_back(c.X);
            y.push_back(c.y);
        }

        NNNode::setSeed(42);                      // same random weights every run
        NNNetwork net(chunkSize, {8}, 1);

        std::vector<int> order(numTrain);         // training order, shuffled each epoch
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 shuffleRng(1);
        int  epoch   = 0;                         // epochs finished
        int  pos     = 0;                         // position in the current epoch
        bool trained = false;
        std::string trainStatus = "Training: epoch 1 of " + std::to_string(numEpochs);

        Report(plot, "Network %d-8-1, %d epochs, learning rate %g: training started", chunkSize,
               numEpochs, lr);

        // ---- Playback ----
        Clock::time_point last = Clock::now();
        double roomTime = 0.0;   // seconds of room time played so far
        int    next     = 0;     // next sample to add
        Score  valScore, testScore, liveScore, total, today;

        while (plot.Update(30)) {
            // ---- 1. Train for up to 15 ms, so the window keeps responding ----
            Clock::time_point stopAt = Clock::now() + std::chrono::milliseconds(15);
            while (!trained && Clock::now() < stopAt) {
                if (pos == 0) std::shuffle(order.begin(), order.end(), shuffleRng);
                int end = std::min(pos + 200, numTrain);
                for (; pos < end; ++pos) {
                    net.TrainStep(X[order[pos]], {y[order[pos]]}, lr);
                }
                if (pos == numTrain) {            // end of an epoch
                    pos = 0;
                    ++epoch;
                    double J = net.Cost(X, y);
                    Report(plot, "Epoch %2d   J = %.6f", epoch, J);
                    if (std::isnan(J)) {
                        Report(plot, "Training blew up (NaN) - lower the learning rate");
                        return 1;
                    }
                    char buf[96];
                    std::snprintf(buf, sizeof buf, "Training: epoch %d of %d done, J = %.4f",
                                  epoch, numEpochs, J);
                    trainStatus = buf;
                    trained = epoch == numEpochs;
                    if (trained) Report(plot, "Training finished");
                }
            }

            // ---- 2. Play the room data at the chosen speed ----
            Clock::time_point now = Clock::now();
            roomTime += std::chrono::duration<double>(now - last).count() * plot.GetSpeed();
            last = now;

            // A new set point from the knob: the room model uses it for every
            // sample it simulates from now on
            double newSetpoint;
            if (plot.TakeSetpointChange(newSetpoint)) {
                room.SetSetpoint(newSetpoint);
                Report(plot, "Set point changed to %.1f C", newSetpoint);
            }

            // Make sure the room model has simulated far enough, one sample at a time
            // so a set point change takes effect straight away. This is done before
            // the loop below, because it can move the samples in memory.
            while (room.GetSample(room.GetNumSamples() - 1).time < roomTime) {
                room.GenerateSamples(1);
            }

            while (next < room.GetNumSamples() && room.GetSample(next).time <= roomTime) {
                const RoomSample& s = room.GetSample(next);
                bool heatingOn = s.thermostatOn == 1;

                if (next < numTrain) {
                    plot.AddSample(s.time, s.loggerTemp, heatingOn, RoomPlot::Phase::Training);
                    ++next;
                    continue;
                }
                if (!trained) {                   // wait here until training has finished
                    roomTime = s.time;
                    break;
                }

                // Which part this sample is in, with a log line where each part starts
                RoomPlot::Phase phase;
                Score* score;
                if (next < numTrain + numVal) {
                    phase = RoomPlot::Phase::Validation;
                    score = &valScore;
                    if (next == numTrain) Report(plot, "Validation data: predictions start");
                } else if (next < numInitial) {
                    phase = RoomPlot::Phase::Test;
                    score = &testScore;
                    if (next == numTrain + numVal) {
                        Report(plot, "Validation: %d samples, %.1f%% right. Test data starts",
                               valScore.count, valScore.Percent());
                    }
                } else {
                    phase = RoomPlot::Phase::Live;
                    score = &liveScore;
                    if (next == numInitial) {
                        Report(plot, "Test: %d samples, %.1f%% right. Initial data used up: "
                                     "the room model keeps going (live data)",
                               testScore.count, testScore.Percent());
                        plot.EnableSetpoint(true);
                        Report(plot, "Set point knob unlocked (5 to 35 C)");
                    }
                }

                // Predict and score
                bool predicted = net.Forward(scaledChunk(next).X)[0] >= 0.5;
                bool right     = predicted == heatingOn;
                score->Add(right);
                total.Add(right);
                today.Add(right);
                plot.AddSample(s.time, s.loggerTemp, heatingOn, phase, predicted);
                ++next;

                // Once per simulated day: how that day went
                if (next % samplesPerDay == 0) {
                    Report(plot, "Day %d done: %.1f%% right that day, %.1f%% right overall (%d predictions)",
                           next / samplesPerDay, today.Percent(), total.Percent(), total.count);
                    today = Score();
                }
            }

            // Memory: the room model only needs recent samples (for the next chunks),
            // so forget the older ones. The training data is already in X and y.
            int keep = std::max(chunkSize, static_cast<int>(modelKeepDays * samplesPerDay));
            room.DropSamplesBefore(next - keep);

            // ---- 3. Status line: training progress, then the running score ----
            char buf[200];
            if (!trained) {
                std::snprintf(buf, sizeof buf, "%s%s", trainStatus.c_str(),
                              next >= numTrain ? "   (playback waiting for training)" : "");
            } else {
                int n = std::snprintf(buf, sizeof buf, "Right so far: %.1f%% of %d predictions   "
                                      "(validation %.1f%%", total.Percent(), total.count,
                                      valScore.Percent());
                if (testScore.count > 0) {
                    n += std::snprintf(buf + n, sizeof buf - n, ", test %.1f%%", testScore.Percent());
                }
                if (liveScore.count > 0) {
                    n += std::snprintf(buf + n, sizeof buf - n, ", live %.1f%%", liveScore.Percent());
                }
                std::snprintf(buf + n, sizeof buf - n, ")");
            }
            plot.SetStatus(buf);
        }

        // ---- Results ----
        printf("Validation: %d samples, %.1f%% right\n", valScore.count, valScore.Percent());
        printf("Test:       %d samples, %.1f%% right\n", testScore.count, testScore.Percent());
        printf("Live:       %d samples, %.1f%% right\n", liveScore.count, liveScore.Percent());
        printf("Overall:    %d samples, %.1f%% right\n", total.count, total.Percent());
    } catch (const std::exception& e) {
        printf("Error: %s\n", e.what());
        return 1;
    }
    #else
    
    const double sampleInterval = 5;   // seconds between samples
    const double days           = 2.0;   // how long to simulate
    const int    chunkSize      = 50;     // readings per chunk (= network inputs)

    
    try {
        RoomModel room(sampleInterval, days);
        room.SaveCsv("room_data.csv");

        printf("Simulated %.1f days, one sample every %.1f s: %d samples (saved to room_data.csv)\n\n",
               room.GetDays(), room.GetSampleInterval(), room.GetNumSamples());

        const char* names[] = {"Training", "Validation", "Test"};
        DataSet sets[] = {DataSet::Train, DataSet::Validation, DataSet::Test};
        for (int s = 0; s < 3; ++s) {
            printf("%-10s %6d chunks, thermostat on %.1f%% of the time\n",
                   names[s], room.GetNumSamples(sets[s]), 100.0 * room.GetFractionOn(sets[s]));
        }

        // ---- Connect the data to the network ----
        // One input per reading in a chunk, one output for "thermostat on"
        NNNode::setSeed(42);                       // same random weights every run
        NNNetwork net(chunkSize, {8}, 1);

        printf("\nNetwork topology: ");
        PrintTopology(net.GetTopology());
        printf("  (inputs = chunk size)\n\n");

        // Gather the whole training set into X and y
        int numTrain = room.GetNumSamples(DataSet::Train);
        std::vector<std::vector<double>> X;
        std::vector<double> y;
        X.reserve(numTrain);
        y.reserve(numTrain);
        for (int i = 0; i < numTrain; ++i) {
            RoomChunk c = room.GetChunk(DataSet::Train, i, chunkSize);
            X.push_back(c.X);
            y.push_back(c.y);
        }

        // ---- Scale the inputs: x -> (x - mean) / sd ----
        double sum = 0.0, sumSq = 0.0;
        long   count = 0;
        for (const auto& row : X)
            for (double v : row) { sum += v; sumSq += v * v; ++count; }
        double mean = sum / count;
        double sd   = std::sqrt(sumSq / count - mean * mean);
        for (auto& row : X)
            for (double& v : row) v = (v - mean) / sd;
        printf("Inputs scaled: mean %.3f C, sd %.3f C\n", mean, sd);

        // A few examples spread across the training set
        const int numShow = 8;
        printf("Sample   Last reading   y   f(x)      f(x) - y\n");
        for (int k = 0; k < numShow; ++k) {
            int i = k * (numTrain / numShow);
            double fx = net.Forward(X[i])[0];
            printf("%6d   %9.2f C   %.0f   %7.3f   %8.3f\n", i, X[i].back(), y[i], fx, fx - y[i]);
        }

        // Cost over the whole training set (the "before training" number)
        printf("\nCost J over all m = %d training examples: %.3f\n", numTrain, net.Cost(X, y));

        // ---- Train for several epochs, in a shuffled order each time ----
        double lr = 0.001;
        const int numEpochs = 60;

        std::vector<int> order(numTrain);
        std::iota(order.begin(), order.end(), 0);   // 0, 1, 2, ..., numTrain - 1
        std::mt19937 shuffleRng(1);                 // fixed seed: same shuffles every run

        printf("\nEpoch   J\n");
        printf("%5d   %.6f\n", 0, net.Cost(X, y));
        for (int e = 1; e <= numEpochs; ++e) {
            std::shuffle(order.begin(), order.end(), shuffleRng);
            for (int i : order) {
                net.TrainStep(X[i], {y[i]}, lr);
            }
            printf("%5d   %.6f\n", e, net.Cost(X, y));
            lr *= 0.9;   // 10% smaller step each epoch
        }

        /*Validation*/
        // ---- Validation: data the network never trained on ----
        int numVal = room.GetNumSamples(DataSet::Validation);
        std::vector<std::vector<double>> Xval;
        std::vector<double> yval;
        Xval.reserve(numVal);
        yval.reserve(numVal);
        for (int i = 0; i < numVal; ++i) {
            RoomChunk c = room.GetChunk(DataSet::Validation, i, chunkSize);
            Xval.push_back(c.X);
            yval.push_back(c.y);
        }

        // Scale with the TRAINING mean and sd, not new ones from this set
        for (auto& row : Xval)
            for (double& v : row) v = (v - mean) / sd;

        double pVal = room.GetFractionOn(DataSet::Validation);
        printf("\nValidation: %d examples\n", numVal);
        printf("  Training   J = %.6f\n", net.Cost(X, y));
        printf("  Validation J = %.6f\n", net.Cost(Xval, yval));
        printf("  Always-guess-the-average J (validation) = %.6f\n", 0.5 * pVal * (1.0 - pVal));


        //Check the accuracy in the validation step:
        int correct = 0;
        for (int i = 0; i < numVal; ++i) {
            double fx = net.Forward(Xval[i])[0];
            int predicted = fx >= 0.5 ? 1 : 0;
            if (predicted == static_cast<int>(yval[i])) ++correct;
        }
        printf("  Validation accuracy = %.1f%%  (always guessing 'off' would get %.1f%%)\n",
            100.0 * correct / numVal, 100.0 * (1.0 - pVal));


    } catch (const std::exception& e) {
        printf("Error: %s\n", e.what());
        return 1;
    }
#endif
    return 0;
}