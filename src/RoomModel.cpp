#include "RoomModel.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

RoomModel::RoomModel(double sampleInterval, double days, const RoomParams& params, unsigned int seed)
    : _sampleInterval(sampleInterval), _days(days), _params(params) {
    if (sampleInterval <= 0.0 || days <= 0.0) {
        throw std::invalid_argument("RoomModel: interval and days must be positive");
    }
    Simulate(seed);
    SetSplit(0.70, 0.15);   // default: 70% train, 15% validation, 15% test
}

// Sets up the simulation and runs the first 'days' days
void RoomModel::Simulate(unsigned int seed) {
    const RoomParams& p = _params;
    _rng.seed(seed);
    _sensorNoise = std::normal_distribution<double>(0.0, p.sensorNoise);
    _loggerNoise = std::normal_distribution<double>(0.0, p.loggerNoise);

    _T        = p.startTemp;
    _actuator = 0.0;
    _heat     = 0.0;
    _on       = false;

    long numSamples = static_cast<long>(_days * 24.0 * 3600.0 / _sampleInterval);
    _samples.clear();
    _numDropped = 0;
    GenerateSamples(static_cast<int>(numSamples));
    _numInitial = GetNumSamples();
}

// Adds count samples, carrying on from the current simulation state
void RoomModel::GenerateSamples(int count) {
    const RoomParams& p = _params;
    const double pi = 3.14159265358979323846;

    // Physics is worked out in small steps (at most 1 s) between samples
    int    stepsPerSample = static_cast<int>(std::ceil(_sampleInterval));
    double dt             = _sampleInterval / stepsPerSample;

    for (int n = 0; n < count; ++n) {
        double time = GetNumSamples() * _sampleInterval;

        // Thermostat reads its noisy sensor and decides
        double measured = _T + p.sensorOffset + _sensorNoise(_rng);
        if (!_on && measured < p.setpoint - p.differential) _on = true;
        else if (_on && measured >= p.setpoint)             _on = false;

        // Our own logging sensor reads the same room with its own errors
        double logged = _T + p.loggerOffset + _loggerNoise(_rng);
        if (p.loggerResolution > 0.0) {
            logged = std::round(logged / p.loggerResolution) * p.loggerResolution;
        }

        _samples.push_back({time, _T, measured, logged, _on ? 1 : 0});

        // Move the physics forward to the next sample
        for (int k = 0; k < stepsPerSample; ++k) {
            double hours = (time + k * dt) / 3600.0;
            double Tout  = p.outsideMean - p.outsideSwing * std::cos(2.0 * pi * (hours - 5.0) / 24.0);

            // Actuator moves steadily towards open or closed
            double target = _on ? 1.0 : 0.0;
            double move   = dt / p.actuatorTime;
            if (_actuator < target) _actuator = std::min(target, _actuator + move);
            else                    _actuator = std::max(target, _actuator - move);

            // Heat output follows the actuator slowly
            _heat += (_actuator - _heat) * dt / p.heatTimeConst;

            // Room temperature
            _T += ((Tout - _T) + _heat * p.heaterRise) * dt / p.roomTimeConst;
        }
    }
}

void RoomModel::DropSamplesBefore(int sampleIndex) {
    while (_numDropped < sampleIndex && !_samples.empty()) {
        _samples.pop_front();
        ++_numDropped;
    }
}

const RoomSample& RoomModel::GetSample(int i) const {
    if (i < _numDropped || i >= GetNumSamples()) {
        throw std::out_of_range("GetSample: sample " + std::to_string(i) +
                                (i < _numDropped ? " has been dropped" : " doesn't exist"));
    }
    return _samples[i - _numDropped];
}

void RoomModel::SetSplit(double trainFraction, double validationFraction) {
    if (trainFraction < 0.0 || validationFraction < 0.0 || trainFraction + validationFraction > 1.0) {
        throw std::invalid_argument("SetSplit: fractions must be positive and add up to at most 1");
    }
    int n = _numInitial;   // only the initial samples are split
    _trainEnd      = static_cast<int>(n * trainFraction);
    _validationEnd = static_cast<int>(n * (trainFraction + validationFraction));
}

int RoomModel::SetStart(DataSet set) const {
    switch (set) {
        case DataSet::Train:      return 0;
        case DataSet::Validation: return _trainEnd;
        case DataSet::Test:       return _validationEnd;
    }
    return 0;
}

int RoomModel::GetNumSamples(DataSet set) const {
    switch (set) {
        case DataSet::Train:      return _trainEnd;
        case DataSet::Validation: return _validationEnd - _trainEnd;
        case DataSet::Test:       return _numInitial - _validationEnd;
    }
    return 0;
}

RoomChunk RoomModel::GetChunk(DataSet set, int i, int chunkSize) const {
    if (i < 0 || i >= GetNumSamples(set)) {
        throw std::out_of_range("GetChunk: chunk " + std::to_string(i) + " is outside the set");
    }
    return GetChunk(SetStart(set) + i, chunkSize);
}

RoomChunk RoomModel::GetChunk(int sampleIndex, int chunkSize) const {
    if (sampleIndex < 0 || sampleIndex >= GetNumSamples()) {
        throw std::out_of_range("GetChunk: sample " + std::to_string(sampleIndex) + " doesn't exist");
    }
    if (chunkSize < 1) {
        throw std::invalid_argument("GetChunk: chunk size must be at least 1");
    }

    RoomChunk chunk;
    chunk.X.reserve(chunkSize);

    // Readings from sampleIndex - chunkSize + 1 up to sampleIndex, oldest first.
    // Anything before the start of the recording is padded with the first reading.
    for (int k = sampleIndex - chunkSize + 1; k <= sampleIndex; ++k) {
        chunk.X.push_back(GetSample(std::max(k, 0)).loggerTemp);
    }
    chunk.y = GetSample(sampleIndex).thermostatOn;
    return chunk;
}

double RoomModel::GetFractionOn(DataSet set) const {
    int start = SetStart(set);
    int count = GetNumSamples(set);
    if (count == 0) return 0.0;
    int on = 0;
    for (int i = start; i < start + count; ++i) {
        on += GetSample(i).thermostatOn;
    }
    return static_cast<double>(on) / count;
}

void RoomModel::SaveCsv(const std::string& filename) const {
    std::ofstream file(filename);
    if (!file) {
        throw std::runtime_error("SaveCsv: cannot open " + filename);
    }
    file << "time_s,room_temp,measured_temp,logger_temp,thermostat_on\n";
    for (const RoomSample& s : _samples) {
        file << s.time << ',' << s.roomTemp << ',' << s.measuredTemp << ',' << s.loggerTemp << ',' << s.thermostatOn << '\n';
    }
}