# TemperatureMeasureNN

A neural network written from scratch in C++ (no machine-learning libraries, no GPU) that learns to tell when a room's thermostat is calling for heat, using only the room temperature.

It comes with a room simulator to test against and a live OpenCV window that shows the real heating state, the network's prediction, and where it was right or wrong.

![The live view at the start: training, validation, test and the first live data](images/TrainingToLive.png)

*The start of a run. The network trains while the training data plays (pale green "TRAINING" bar), then predicts the validation and test data and the first of the live data. The vertical lines mark where each part starts.*

## Why

Libraries like PyTorch and TensorFlow make neural networks easy to use, but they hide how they work. This project builds every part by hand: nodes, layers, the forward pass, backpropagation and gradient descent. The aim is to understand each line.

## What it does

- **Learns the thermostat:** from the last 50 temperature readings (about 4 minutes at one reading every 5 s), the network predicts whether the heating is on.
- **Simulated room:** heat loss to the outside with a daily temperature cycle, a slow heating system (actuator and heat lag), a thermostat with its own slightly inaccurate sensor, and a separate logging sensor with noise and 0.0625 °C resolution. It is the logging sensor's readings that the network sees.
- **Training, validation and test:** the first two simulated days are split 70 / 15 / 15 in time order. After that the simulation keeps running as "live" data for as long as the program runs.
- **Live view:** temperature graph, real heating state, network prediction, right/wrong strip, running accuracy, and a log, with controls for playback speed, zoom, scrolling and the thermostat set point.

## Results (simulated room)

| Data | Right |
|---|---|
| Validation | 90.9% |
| Test | 89.5% |
| Overall, after 89 weeks of simulated data | 92.9% |

![After 89 weeks of simulated data: 92.9% right overall](images/After89WeeksSim.png)

*After 89 simulated weeks the network is still right 92.9% of the time overall, with no retraining. The orange strip is the real heating state, the green strip the network's prediction, and the bottom strip shows where the prediction was right (green) or wrong (light red).*

Network: 50 inputs, one hidden layer of 8 ReLU nodes, 1 linear output, trained for 30 epochs with learning rate 0.0025.

Most mistakes are at the moments the heating switches on or off.

## How it works

Each node computes a weighted sum of its inputs plus a bias:

$$z = b + \sum_i w_i x_i$$

Hidden layers apply ReLU, $a = \max(0, z)$. The output layer is linear, and an output of 0.5 or more counts as "heating on".

Training minimises the squared error

$$J = \frac{1}{2m} \sum_{i=1}^{m} \left(f(x_i) - y_i\right)^2$$

by gradient descent, one example at a time, in a shuffled order each epoch. Backpropagation works out each node's share of the error, $\delta = \partial C / \partial z$, from the output backwards:

- output layer: $\delta = f(x) - y$
- hidden layers: $\delta^{(l-1)}_i = \left(\sum_j \delta^{(l)}_j w^{(l)}_{ji}\right) \cdot \mathrm{ReLU}'(z^{(l-1)}_i)$
- updates: $w \leftarrow w - \eta\,\delta\,a_{\text{in}}$ and $b \leftarrow b - \eta\,\delta$

Inputs are scaled to $(x - \mu)/\sigma$, using the mean and standard deviation of the training data only.

The full derivation is in the Doxygen comments in `NNNetwork.cpp`.

## Project layout

| File | What it is |
|---|---|
| `NNNode.hpp` | One node: weights, bias, weighted sum |
| `NNLayer.hpp` | A dense layer of nodes, with optional ReLU |
| `NNNetwork.hpp` / `.cpp` | The network: forward pass, cost, backpropagation, saving/loading weights as CSV |
| `RoomModel.hpp` / `.cpp` | Room and thermostat simulation, data chunks, train/validation/test split |
| `RoomPlot.hpp` / `.cpp` | The OpenCV live view (independent of the network and the simulator) |
| `NNMain.cpp` | Ties it together: trains while the data plays, then predicts live |
| `CMakeLists.txt` | Build |
| `Doxyfile` | Documentation settings |

## Building

Tested on Ubuntu under WSL with g++ and CMake. The network itself only needs the C++17 standard library; OpenCV is used for the live view.

```bash
sudo apt install build-essential cmake libopencv-dev
git clone https://github.com/<your-username>/TemperatureMeasureNN.git
cd TemperatureMeasureNN
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/NNMain
```

Use a Release build: training is several times slower without optimisation.

## Using the live view

| Control | Where | What it does |
|---|---|---|
| X scale | Left slider | 1 to 200 samples per pixel (up to ~11 days on screen) |
| Set point | Left knob | 5–35 °C, unlocked once the live data starts. Drag it or use the mouse wheel |
| Speed | Right slider | Real time up to 40,000× |
| Scrollbar | Under the graph | Scroll back through history. Drag to the right end to follow live data again |
| Log | Bottom | Arrow buttons or mouse wheel to scroll |
| Esc | | Quit |

The window keeps the last 14 days of samples and the room model keeps 1 day, so memory stays bounded however long it runs. Both limits are set at the top of `NNMain.cpp`.

## Documentation

The code documentation, with all the formulas, is online at
**https://&lt;your-username&gt;.github.io/TemperatureMeasureNN/**. It is rebuilt automatically from the source whenever the code changes.

To build it yourself:

```bash
sudo apt install doxygen
doxygen
```

Then open `docs/html/index.html`. Formulas are drawn with MathJax, so no LaTeX installation is needed.

## What I learned

- **Scale the inputs.** With raw temperatures around 20 °C, training stalled and did worse than always guessing the average.
- **Shuffle the training data.** In time order the network kept chasing whatever the room had just been doing.
- **Watch the learning rate.** Too large and the weights blow up to NaN. More inputs need a smaller rate.
- **Keep data back, and compare with simple baselines.** Validation and test data the network never trains on, and always compare with "always guess the most common answer".
- **A network only knows what it is shown.** Trained at a 20 °C set point, it learned "below about 19.5 °C means on". When the set point was changed to 23 °C, accuracy fell to around 25%. Giving it the temperature *relative to the set point* brought it back to about 95% in tests.

## Limitations and next steps

- So far all results come from the simulated room. Next is real data from my own temperature logger and an LDR on the thermostat's indicator LED.
- The real thermostat's set point is an analogue dial that cannot be read precisely. The plan is to estimate it from the temperatures at which the thermostat switches off, and use temperature relative to that estimate as the network's input.
- Further ideas: predicting whether the heating will be on in N minutes, a sigmoid output with cross-entropy loss, and using the model to run the heating more smoothly.

## Acknowledgements

Developed with help from Claude (Anthropic), especially for the OpenCV visualisation, the room simulation and the documentation.

## License

This project is released under the [MIT License](LICENSE). You are free to use, copy, modify and share the code, including in other projects, as long as the copyright notice and licence text are kept.
