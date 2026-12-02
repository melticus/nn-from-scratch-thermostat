#pragma once
#include <deque>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

// ---------------------------------------------------------------------------
// RoomPlot: a live, scrolling plot of room temperature and heating state,
// with an X-scale slider on the left, a speed slider on the right and a
// scrollbar along the bottom.
//
// It knows nothing about RoomModel or the network. You give it samples with
// AddSample(), so the same class works for simulated data now and for real
// readings from the room later.
//
//   +-------+--------------------------------------------+--------+
//   |X scale| 19.81 C  heating ON  Week 1  Day 1  0:42:15| Speed  |
//   |  x5   |  temperature line (newest on the right)    | 1 s =  |
//   |   |   |                                            |  12s   |
//   |   o   |                                            |   o    |
//   | Set   |                                            |        |
//   | point |                                            |        |
//   |  (o)  |                                            |        |
//   |   |   | heating strip (orange = on, with durations)|   |    |
//   |       | NN prediction strip (green = predicted on) |        |
//   |       | match strip (green = right, red = wrong)   |        |
//   |       | 0:00:00                          0:42:15   |        |
//   |       | [=========scrollbar===========[thumb]]     | Esc    |
//   +-------+--------------------------------------------+--------+
//   | log: 3 lines of messages, newest at the bottom              ^ |
//   |                                                             v |
//   +-------------------------------------------------------------+
//
// X scale: each pixel column shows this many samples (x1 = one sample per
// pixel). The last 14 days of samples are kept (SetHistoryLimit to change it),
// so you can scroll back through them; older ones are dropped. While the
// scrollbar is at the right-hand end the plot follows the newest data ("live");
// drag it left to look back, and back to the right-hand end to go live again.
// ---------------------------------------------------------------------------
class RoomPlot {
public:
    // maxSpeed = the fastest the speed slider goes, as a time factor:
    // 1000 means one real second plays 1000 seconds (16m 40s) of room time.
    RoomPlot(const std::string& windowName, int graphWidth = 1000, int height = 490,
             double maxSpeed = 1000.0);
    ~RoomPlot();

    // The window's mouse callback points at this object, so it must not be copied
    RoomPlot(const RoomPlot&) = delete;
    RoomPlot& operator=(const RoomPlot&) = delete;

    // Which part of the data a sample belongs to, for the NN prediction strip
    // Live = new data after the test set, which carries on for as long as the program runs.
    enum class Phase { None, Training, Validation, Test, Live };

    // Adds one sample. time = seconds since the start of the recording.
    // phase and predictedOn fill the NN prediction strip under the heating strip,
    // and the match strip under that (green where the prediction is right,
    // light red where it is wrong):
    //   Phase::None                nothing shown (no network)
    //   Phase::Training            pale green bar saying TRAINING
    //   Phase::Validation / Test / Live   the network's prediction: green = on, grey = off
    void AddSample(double time, double temperature, bool heatingOn,
                   Phase phase = Phase::None, bool predictedOn = false);

    // How much history to keep, in seconds of sample time (default 14 days).
    // Older samples are dropped as new ones arrive, so memory stays bounded.
    // About 32 bytes per sample: 14 days of 5 s samples is roughly 8 MB.
    void SetHistoryLimit(double seconds) { _historyLimit = seconds; }

    // One line of text shown under the header, e.g. training progress or accuracy
    void SetStatus(const std::string& status) { _status = status; }

    // Adds a line to the log box along the bottom of the window. The box shows
    // 3 lines; scroll it with the mouse wheel or the arrow buttons on its right.
    // While it is scrolled to the bottom it follows new lines. The newest
    // 1000 lines are kept.
    void Log(const std::string& line);

    // Speed set with the slider: 1 = real time, up to maxSpeed times real time
    double GetSpeed() const { return _speed; }

    // ---- Set point knob (left panel, under the X-scale slider) ----
    // The plot only shows the knob and reports changes; the main program decides
    // what to do with them (e.g. pass them to the room model).
    void   SetSetpoint(double celsius);              // value shown on the knob (5..35 C)
    double GetSetpoint() const { return _setpoint; }
    void   EnableSetpoint(bool enabled) { _setpointEnabled = enabled; }   // greyed out when false

    // Returns true once each time the user has finished changing the set point
    // (mouse released, or a turn of the mouse wheel), with the new value in 'celsius'.
    bool TakeSetpointChange(double& celsius);

    // Draws the window and handles mouse and keys for up to waitMs milliseconds.
    // Returns false when the user presses Esc or closes the window.
    bool Update(int waitMs = 30);

    // The current picture, e.g. to save with cv::imwrite
    cv::Mat Render() const;

private:
    struct Sample {
        double time;
        double temperature;
        bool   on;            // real heating state
        Phase  phase;
        bool   predictedOn;   // the network's prediction (Validation and Test only)
    };

    std::string         _windowName;
    int                 _graphWidth;   // pixels
    int                 _height;
    std::deque<Sample>  _samples;      // kept samples, oldest first
    double              _historyLimit = 14.0 * 86400.0;   // seconds of samples to keep
    bool                _droppedAny   = false;            // true once old samples have gone
    std::string         _status;       // line shown under the header

    // Window layout, left to right: X-scale panel | graph | speed panel
    static constexpr int LeftPanelWidth = 100;
    static constexpr int PanelWidth     = 140;   // speed panel
    int GraphLeft() const { return LeftPanelWidth; }
    int SpeedPanelLeft() const { return LeftPanelWidth + _graphWidth; }

    // ---- Speed slider (logarithmic: real time at the bottom, maxSpeed at the top) ----
    double _speed = 1.0;
    double _maxSpeed;                           // set by the constructor
    static constexpr double MinSpeed = 1.0;

    int  SliderTop() const { return 90; }
    int  SliderBottom() const { return _height - 60; }
    int  SliderX() const { return SpeedPanelLeft() + 45; }
    int  SpeedToY(double speed) const;
    void SetSpeedFromY(int y);

    // ---- X-scale slider (logarithmic: x1 at the bottom, MaxZoom at the top) ----
    int _zoom = 1;                              // samples per pixel column
    static constexpr int MaxZoom = 200;

    int  ZoomX() const { return 28; }
    int  ZoomTop() const { return 90; }
    int  ZoomBottom() const { return _height - 225; }   // leaves room for the knob below
    int  ZoomToY(int zoom) const;
    void SetZoomFromY(int y);
    double SampleInterval() const;              // average seconds between samples

    // ---- Set point knob: turns through 270 degrees, 5 C bottom left to 35 C bottom right ----
    double _setpoint        = 20.0;
    bool   _setpointEnabled = false;
    bool   _setpointChanged = false;   // a finished change waiting for TakeSetpointChange
    bool   _draggingKnob    = false;
    double _setpointAtGrab  = 20.0;    // value when the knob was grabbed
    static constexpr double MinSetpoint = 5.0;
    static constexpr double MaxSetpoint = 35.0;
    static constexpr int    KnobRadius  = 28;

    int  KnobAreaTop() const { return _height - 200; }   // everything below is the knob's
    int  KnobX() const { return LeftPanelWidth / 2; }
    int  KnobY() const { return _height - 115; }
    void SetSetpointFromMouse(int x, int y);
    void DrawSetpointKnob(cv::Mat& img) const;

    // ---- Which samples are on screen ----
    bool _follow    = true;   // true: always show the newest samples (live)
    int  _viewFirst = 0;      // first sample shown, when not following

    int NumSamples() const { return static_cast<int>(_samples.size()); }
    int NumVisible() const;    // samples on screen (at most _graphWidth * _zoom)
    int MaxFirst() const;      // first visible sample when showing the newest data
    int FirstVisible() const;  // index of the sample at the left edge

    // ---- Log box along the bottom of the window ----
    std::deque<std::string> _log;
    static constexpr int MaxLogLines = 1000;
    bool _logFollow = true;   // true: always show the newest lines
    int  _logFirst  = 0;      // first line shown, when not following
    static constexpr int LogLines      = 3;
    static constexpr int LogLineHeight = 18;
    static constexpr int LogHeight     = LogLines * LogLineHeight + 10;
    static constexpr int LogButtonSize = 24;    // up/down arrow buttons, right-hand end

    int  WindowWidth() const { return LeftPanelWidth + _graphWidth + PanelWidth; }
    int  LogTop() const { return _height; }     // the log sits under everything else
    int  LogFirstVisible() const;
    void ScrollLog(int lines);                  // negative = back towards older lines
    void DrawLog(cv::Mat& img) const;

    // ---- Scrollbar along the bottom of the graph ----
    bool _draggingThumb = false;
    int  _grabOffset    = 0;   // where on the thumb the mouse grabbed it

    int  ScrollTop() const { return _height - 18; }
    int  ScrollBottom() const { return _height - 6; }
    int  ThumbWidth() const;
    int  ThumbX() const;       // relative to the graph's left edge
    void SetFirstFromThumbX(int thumbX);

    static void OnMouse(int event, int x, int y, int flags, void* userdata);

    // DrawGraph, DrawStrip and DrawScrollbar draw into the graph area only
    // (x = 0 is its left edge)
    void DrawGraph(cv::Mat& graph) const;
    enum class Strip { Heating, Prediction, Match };   // the three bars under the graph
    void DrawStrip(cv::Mat& graph, int top, int bottom, Strip strip) const;
    static int StripKey(const Sample& s, Strip strip);
    void DrawScrollbar(cv::Mat& graph) const;
    void DrawZoomPanel(cv::Mat& img) const;
    void DrawSpeedPanel(cv::Mat& img) const;
};