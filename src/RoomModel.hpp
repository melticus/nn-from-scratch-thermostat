#pragma once
#include <deque>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Bedroom heating simulation
//
// Room:       loses heat to the outside, gains heat from the heating.
//             dT/dt = ( (Tout - T) + heat * heaterRise ) / roomTimeConst
//             So with the heating fully on the room settles at Tout + heaterRise.
// Outside:    daily cycle, coldest at 5 am, warmest at 5 pm.
// Thermostat: reads the room through a noisy, slightly offset sensor.
//             Turns ON when the reading drops below setpoint - differential,
//             turns OFF when the reading reaches the setpoint.
// Lag:        the actuator takes a few minutes to open/close, and the heat from the
//             emitter builds up and dies away slowly, so the room keeps warming
//             after the thermostat turns off and keeps cooling after it turns on.
//
// The constructor simulates 'days' days. GenerateSamples() carries the same
// simulation on for as long as you like ("live" data after the test set).
// To keep memory bounded, DropSamplesBefore() forgets old samples. Sample numbers
// never change: sample 1000 is always sample 1000, even after earlier ones are gone.
// ---------------------------------------------------------------------------
struct RoomParams {
    double setpoint        = 20.0;           // degC, thermostat set temperature
    double differential    = 0.5;            // degC, turns on at setpoint - differential
    double outsideMean     = 6.0;            // degC, average outside temperature
    double outsideSwing    = 4.0;            // degC, +/- daily variation outside
    double startTemp       = 17.0;           // degC, room temperature at time 0
    double roomTimeConst   = 6.0 * 3600.0;   // s, how fast the room loses heat
    double heaterRise      = 22.0;           // degC above outside with heating fully on
    double actuatorTime    = 180.0;          // s, time for the actuator to fully open/close
    double heatTimeConst   = 1200.0;         // s, how slowly the heat output follows the actuator
    double sensorNoise     = 0.1;            // degC, standard deviation of sensor noise
    double sensorOffset    = 0.2;            // degC, fixed error in the sensor (reads high)

    // Our own logging sensor in the room (separate from the thermostat's sensor).
    // This is what the model gets to see.
    double loggerNoise      = 0.05;          // degC, standard deviation of its noise
    double loggerOffset     = -0.1;          // degC, fixed error (reads low)
    double loggerResolution = 0.0625;        // degC, readings rounded to this step (0 = no rounding)
};

// One recorded sample
struct RoomSample {
    double time;           // s since start
    double roomTemp;       // degC, actual room temperature
    double measuredTemp;   // degC, what the thermostat's sensor read (not available in real life)
    double loggerTemp;     // degC, what our own logging sensor read
    int    thermostatOn;   // 1 = calling for heat, 0 = off
};

// One chunk for the model:
//   X = our logging sensor's readings for the last chunkSize samples, oldest first
//   y = whether the thermostat was calling for heat at the last of those samples
struct RoomChunk {
    std::vector<double> X;
    double y;
};

// Which part of the data to read. The first 'days' of data are split in time order:
// first part = training, then validation, then test. Samples added later with
// GenerateSamples() belong to none of these sets; read them with
// GetChunk(sampleIndex, chunkSize).
enum class DataSet { Train, Validation, Test };

class RoomModel {
public:
    // Simulates the room straight away: one sample every sampleInterval seconds for 'days' days.
    RoomModel(double sampleInterval = 5.0, double days = 1.0,
              const RoomParams& params = RoomParams(), unsigned int seed = 1);

    // Simulates count more samples, carrying on exactly where the simulation stopped.
    void GenerateSamples(int count);

    // Forgets every sample before sample number 'sampleIndex' to save memory.
    // Reading a forgotten sample (or a chunk that needs one) throws std::out_of_range.
    void DropSamplesBefore(int sampleIndex);
    int  GetFirstKeptSample() const { return _numDropped; }

    // Changes the thermostat's set point for samples simulated from now on
    // (with GenerateSamples). Samples already simulated keep their old set point.
    void SetSetpoint(double celsius) { _params.setpoint = celsius; }

    // ---- Basic accessors ----
    double GetSampleInterval() const { return _sampleInterval; }
    double GetDays() const { return _days; }
    const RoomParams& GetParams() const { return _params; }
    // Number of samples simulated so far (including any that have been dropped),
    // so the newest sample is number GetNumSamples() - 1
    int GetNumSamples() const { return _numDropped + static_cast<int>(_samples.size()); }
    int GetNumInitialSamples() const { return _numInitial; }   // the first 'days' (train + val + test)
    const RoomSample& GetSample(int i) const;

    // ---- Train / validation / test split (of the initial samples) ----
    // Fractions of the initial samples used for training and validation; the rest is test.
    void SetSplit(double trainFraction, double validationFraction);
    int GetNumSamples(DataSet set) const;   // samples (and so chunks) in one set

    // ---- Chunk reader ----
    // Chunk number i of a set (0 .. GetNumSamples(set) - 1), chunkSize readings long.
    // If there aren't chunkSize readings before it yet (start of the recording),
    // the missing ones are padded with the first reading.
    RoomChunk GetChunk(DataSet set, int i, int chunkSize) const;

    // Same, but i counts from the start of the whole recording (works for new samples too)
    RoomChunk GetChunk(int sampleIndex, int chunkSize) const;

    // ---- Statistics ----
    // Fraction of the samples in a set where the thermostat is calling for heat
    double GetFractionOn(DataSet set) const;

    // Saves every sample as CSV: time_s,room_temp,measured_temp,logger_temp,thermostat_on
    void SaveCsv(const std::string& filename) const;

private:
    double _sampleInterval;
    double _days;
    RoomParams _params;
    std::deque<RoomSample> _samples;   // kept samples; _samples[0] is sample number _numDropped
    int _numDropped = 0;               // samples forgotten by DropSamplesBefore
    int _numInitial = 0;               // samples simulated by the constructor

    int _trainEnd;        // first sample after the training set
    int _validationEnd;   // first sample after the validation set

    // Simulation state, kept between calls so GenerateSamples() can carry on
    std::mt19937 _rng;
    std::normal_distribution<double> _sensorNoise;
    std::normal_distribution<double> _loggerNoise;
    double _T        = 0.0;     // room temperature
    double _actuator = 0.0;     // 0 = closed, 1 = fully open
    double _heat     = 0.0;     // 0..1, heat being delivered to the room
    bool   _on       = false;   // thermostat state

    void Simulate(unsigned int seed);
    int SetStart(DataSet set) const;
};
