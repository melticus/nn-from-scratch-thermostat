#include "RoomPlot.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace {
// Colours are BGR in OpenCV
const cv::Scalar Background(255, 255, 255);
const cv::Scalar PanelColour(245, 245, 245);
const cv::Scalar GridColour(225, 225, 225);
const cv::Scalar TextColour(60, 60, 60);
const cv::Scalar TempColour(190, 100, 30);    // blue
const cv::Scalar RangeColour(240, 215, 190);  // pale blue: min-max band when zoomed out
const cv::Scalar OnColour(20, 140, 245);      // orange: heating on
const cv::Scalar OffColour(230, 230, 230);    // light grey
const cv::Scalar PredOnColour(60, 160, 40);   // green: network predicts heating on
const cv::Scalar TrainColour(205, 240, 205);  // pale green: network still training
const cv::Scalar TrainTextColour(60, 130, 50);
const cv::Scalar MatchColour(90, 180, 70);      // green: prediction right
const cv::Scalar MismatchColour(150, 150, 245); // light red: prediction wrong
const cv::Scalar TrackColour(238, 238, 238);
const cv::Scalar ThumbColour(170, 170, 170);
const int Font = cv::FONT_HERSHEY_SIMPLEX;

// Seconds -> "h:mm:ss"
std::string FormatTime(double seconds) {
    int s = static_cast<int>(seconds);
    char buf[32];
    std::snprintf(buf, sizeof buf, "%d:%02d:%02d", s / 3600, (s / 60) % 60, s % 60);
    return buf;
}

// Seconds -> "1h 14m 05s", "12m 30s" or "45s" (leading zero units left out)
std::string FormatDuration(long seconds) {
    long h = seconds / 3600;
    long m = (seconds / 60) % 60;
    long s = seconds % 60;
    char buf[32];
    if (h > 0)      std::snprintf(buf, sizeof buf, "%ldh %02ldm %02lds", h, m, s);
    else if (m > 0) std::snprintf(buf, sizeof buf, "%ldm %02lds", m, s);
    else            std::snprintf(buf, sizeof buf, "%lds", s);
    return buf;
}

// Seconds -> "Week 1  Day 2  05:33:15": week number, day of that week (1-7)
// and time of day, counted from the start of the recording
std::string FormatWeekDayTime(double seconds) {
    long s    = static_cast<long>(seconds);
    long day  = s / 86400;   // whole days since the start
    long rest = s % 86400;   // seconds into the current day
    char buf[64];
    std::snprintf(buf, sizeof buf, "Week %ld  Day %ld  %02ld:%02ld:%02ld", day / 7 + 1, day % 7 + 1,
                  rest / 3600, (rest / 60) % 60, rest % 60);
    return buf;
}

// Time factor -> "2.5s" below 10 s, otherwise "16m 40s" style
std::string FormatFactor(double seconds) {
    if (seconds < 10.0) {
        char buf[16];
        std::snprintf(buf, sizeof buf, "%.1fs", seconds);
        return buf;
    }
    return FormatDuration(std::lround(seconds));
}

// Seconds -> short label with zero parts left out: "30s", "1m", "16m 40s", "1h", "2d 3h"
std::string FormatShort(long seconds) {
    long d = seconds / 86400, h = (seconds / 3600) % 24, m = (seconds / 60) % 60, s = seconds % 60;
    std::string text;
    auto add = [&](long v, const char* unit) {
        if (v > 0) text += (text.empty() ? "" : " ") + std::to_string(v) + unit;
    };
    add(d, "d");
    add(h, "h");
    if (d == 0) add(m, "m");             // keep long spans short
    if (d == 0 && h == 0) add(s, "s");
    if (text.empty()) text = "0s";
    return text;
}

int TextWidth(const std::string& text, double scale, int thickness) {
    int baseline = 0;
    return cv::getTextSize(text, Font, scale, thickness, &baseline).width;
}
}   // namespace

RoomPlot::RoomPlot(const std::string& windowName, int graphWidth, int height, double maxSpeed)
    : _windowName(windowName), _graphWidth(graphWidth), _height(height),
      _maxSpeed(std::max(maxSpeed, MinSpeed * 2.0)) {
    cv::namedWindow(_windowName, cv::WINDOW_AUTOSIZE);
    cv::setMouseCallback(_windowName, OnMouse, this);
}

RoomPlot::~RoomPlot() {
    try {
        cv::destroyWindow(_windowName);
    } catch (const cv::Exception&) {
        // window already closed by the user
    }
}

void RoomPlot::AddSample(double time, double temperature, bool heatingOn, Phase phase,
                         bool predictedOn) {
    _samples.push_back({time, temperature, heatingOn, phase, predictedOn});

    // Drop samples older than the history limit
    int dropped = 0;
    while (_samples.size() > 1 && _samples.back().time - _samples.front().time > _historyLimit) {
        _samples.pop_front();
        ++dropped;
    }
    if (dropped > 0) {
        _droppedAny = true;
        // Everything moved down by 'dropped' places: keep looking at the same samples
        if (!_follow) _viewFirst = std::max(0, _viewFirst - dropped);
    }
}

bool RoomPlot::Update(int waitMs) {
    cv::imshow(_windowName, Render());
    int key = cv::waitKey(waitMs);
    if (key == 27) return false;   // Esc
    try {
        if (cv::getWindowProperty(_windowName, cv::WND_PROP_VISIBLE) < 1) return false;
    } catch (const cv::Exception&) {
        return false;              // window was closed
    }
    return true;
}

cv::Mat RoomPlot::Render() const {
    cv::Mat img(_height + LogHeight, WindowWidth(), CV_8UC3, Background);

    // The graph is drawn into its own part of the picture (a region of interest).
    // It shares the pixels with img, so x = 0 inside it is the graph's left edge.
    cv::Mat graph = img(cv::Rect(GraphLeft(), 0, _graphWidth, _height));
    DrawGraph(graph);
    DrawScrollbar(graph);

    DrawZoomPanel(img);
    DrawSetpointKnob(img);
    DrawSpeedPanel(img);
    DrawLog(img);
    return img;
}

// ---- Log box ---------------------------------------------------------------
void RoomPlot::Log(const std::string& line) {
    _log.push_back(line);   // if following, the new line shows straight away
    if (static_cast<int>(_log.size()) > MaxLogLines) {
        _log.pop_front();
        if (!_logFollow) _logFirst = std::max(0, _logFirst - 1);   // keep showing the same lines
    }
}

int RoomPlot::LogFirstVisible() const {
    int maxFirst = std::max(0, static_cast<int>(_log.size()) - LogLines);
    return _logFollow ? maxFirst : std::min(_logFirst, maxFirst);
}

void RoomPlot::ScrollLog(int lines) {
    int maxFirst = std::max(0, static_cast<int>(_log.size()) - LogLines);
    int first = std::clamp(LogFirstVisible() + lines, 0, maxFirst);
    _logFollow = first >= maxFirst;   // back at the bottom: follow new lines again
    _logFirst  = first;
}

void RoomPlot::DrawLog(cv::Mat& img) const {
    const int top = LogTop();
    const int right = WindowWidth() - 1;
    cv::rectangle(img, {0, top}, {right, top + LogHeight - 1}, PanelColour, cv::FILLED);
    cv::line(img, {0, top}, {right, top}, GridColour, 1);

    // The 3 visible lines
    int first = LogFirstVisible();
    for (int k = 0; k < LogLines && first + k < static_cast<int>(_log.size()); ++k) {
        cv::putText(img, _log[first + k], {8, top + 18 + k * LogLineHeight}, Font, 0.45,
                    TextColour, 1, cv::LINE_AA);
    }

    // Up and down buttons with arrows, and "lines 4-6 of 40" next to them
    const int bx = right - LogButtonSize - 4;
    const int upTop = top + 5, downTop = top + LogHeight - 5 - LogButtonSize;
    for (int b = 0; b < 2; ++b) {
        int y0 = b == 0 ? upTop : downTop;
        cv::rectangle(img, {bx, y0}, {bx + LogButtonSize - 1, y0 + LogButtonSize - 1},
                      {225, 225, 225}, cv::FILLED);
        int cx = bx + LogButtonSize / 2, cy = y0 + LogButtonSize / 2;
        std::vector<cv::Point> arrow = b == 0
            ? std::vector<cv::Point>{{cx, cy - 5}, {cx - 6, cy + 4}, {cx + 6, cy + 4}}
            : std::vector<cv::Point>{{cx, cy + 5}, {cx - 6, cy - 4}, {cx + 6, cy - 4}};
        cv::fillConvexPoly(img, arrow, TextColour, cv::LINE_AA);
    }
    if (!_log.empty()) {
        int last = std::min(first + LogLines, static_cast<int>(_log.size()));
        std::string where = "lines " + std::to_string(first + 1) + "-" + std::to_string(last) +
                            " of " + std::to_string(_log.size());
        cv::putText(img, where, {bx - 8 - TextWidth(where, 0.4, 1), top + LogHeight / 2 + 4}, Font,
                    0.4, ThumbColour, 1, cv::LINE_AA);
    }
}

// ---- Which samples are on screen -------------------------------------------
int RoomPlot::NumVisible() const { return std::min(NumSamples(), _graphWidth * _zoom); }

int RoomPlot::MaxFirst() const { return std::max(0, NumSamples() - _graphWidth * _zoom); }

int RoomPlot::FirstVisible() const {
    return _follow ? MaxFirst() : std::min(_viewFirst, MaxFirst());
}

double RoomPlot::SampleInterval() const {
    int n = NumSamples();
    if (n < 2) return 5.0;   // a guess until there is data
    return (_samples.back().time - _samples.front().time) / (n - 1);
}

// ---- Graph -----------------------------------------------------------------
// Sample number (first + j) is drawn in pixel column j / _zoom, so each column
// holds _zoom samples.
void RoomPlot::DrawGraph(cv::Mat& graph) const {
    const int tempTop     = 50;              // temperature area
    const int tempBottom  = _height - 170;
    const int heatTop     = _height - 152;   // real heating strip
    const int heatBottom  = _height - 129;
    const int predTop     = _height - 112;   // NN prediction strip
    const int predBottom  = _height - 89;
    const int matchTop    = _height - 72;    // prediction right or wrong
    const int matchBottom = _height - 49;

    const int n     = NumSamples();
    const int first = FirstVisible();
    const int count = NumVisible();
    const int last  = first + count;        // one past the last visible sample
    auto columnOf = [&](int sampleIndex) { return (sampleIndex - first) / _zoom; };

    // Temperature range of the visible samples, at least 1 degree, plus 10% margin
    double lo = 18.0, hi = 22.0;
    if (count > 0) {
        lo = hi = _samples[first].temperature;
        for (int i = first; i < last; ++i) {
            lo = std::min(lo, _samples[i].temperature);
            hi = std::max(hi, _samples[i].temperature);
        }
    }
    if (hi - lo < 1.0) {
        double mid = (lo + hi) / 2.0;
        lo = mid - 0.5;
        hi = mid + 0.5;
    }
    double margin = (hi - lo) * 0.1;
    lo -= margin;
    hi += margin;

    auto tempToY = [&](double t) {
        return static_cast<int>(tempBottom - (t - lo) / (hi - lo) * (tempBottom - tempTop));
    };

    // Horizontal grid lines with labels
    double step = (hi - lo) <= 3.0 ? 0.5 : (hi - lo) <= 8.0 ? 1.0 : 2.0;
    for (double t = std::ceil(lo / step) * step; t <= hi; t += step) {
        int y = tempToY(t);
        cv::line(graph, {0, y}, {_graphWidth - 1, y}, GridColour, 1);
        char label[16];
        std::snprintf(label, sizeof label, "%.1f C", t);
        cv::putText(graph, label, {4, y - 3}, Font, 0.4, TextColour, 1, cv::LINE_AA);
    }

    // The three strips: real heating state, the network's prediction, and where
    // the prediction is right or wrong
    cv::putText(graph, "heating", {4, heatTop - 4}, Font, 0.4, TextColour, 1, cv::LINE_AA);
    DrawStrip(graph, heatTop, heatBottom, Strip::Heating);
    cv::putText(graph, "NN prediction", {4, predTop - 4}, Font, 0.4, TextColour, 1, cv::LINE_AA);
    DrawStrip(graph, predTop, predBottom, Strip::Prediction);
    cv::putText(graph, "prediction right / wrong", {4, matchTop - 4}, Font, 0.4, TextColour, 1,
                cv::LINE_AA);
    DrawStrip(graph, matchTop, matchBottom, Strip::Match);

    // Where the validation, test and live data start: a line down to the strips, with a label
    for (int i = std::max(first, 1); i < last; ++i) {
        Phase p = _samples[i].phase;
        if (p == _samples[i - 1].phase) continue;
        const char* label = p == Phase::Validation ? "Validation"
                          : p == Phase::Test       ? "Test"
                          : p == Phase::Live       ? "Live data"
                                                   : nullptr;
        if (!label) continue;
        int x = columnOf(i);
        cv::line(graph, {x, tempTop}, {x, matchBottom}, TextColour, 1);
        cv::putText(graph, label, {x + 4, tempTop + 12}, Font, 0.45, TextColour, 1, cv::LINE_AA);
    }

    // Temperature: one point per pixel column. When a column holds several
    // samples, draw their lowest-to-highest range as a pale band and the line
    // through their average.
    std::vector<cv::Point> points;
    for (int col = 0; first + col * _zoom < last; ++col) {
        int a = first + col * _zoom;
        int b = std::min(a + _zoom, last);
        double sum = 0.0, cmin = _samples[a].temperature, cmax = cmin;
        for (int i = a; i < b; ++i) {
            sum += _samples[i].temperature;
            cmin = std::min(cmin, _samples[i].temperature);
            cmax = std::max(cmax, _samples[i].temperature);
        }
        if (_zoom > 1) {
            cv::line(graph, {col, tempToY(cmin)}, {col, tempToY(cmax)}, RangeColour, 1);
        }
        points.emplace_back(col, tempToY(sum / (b - a)));
    }
    if (points.size() >= 2) {
        cv::polylines(graph, points, false, TempColour, 1, cv::LINE_AA);
    }

    if (n == 0) {
        cv::putText(graph, "waiting for data...", {8, 22}, Font, 0.6, TextColour, 1, cv::LINE_AA);
        return;
    }

    // Header: always the newest reading and state, even when looking back
    const Sample& newest = _samples.back();
    char header[64];
    std::snprintf(header, sizeof header, "%.2f C", newest.temperature);
    cv::putText(graph, header, {8, 22}, Font, 0.6, TempColour, 2, cv::LINE_AA);
    cv::putText(graph, newest.on ? "heating ON" : "heating off", {110, 22}, Font, 0.6,
                newest.on ? OnColour : TextColour, newest.on ? 2 : 1, cv::LINE_AA);
    if (!_follow) {
        cv::putText(graph, "looking back - drag the bar to the right end for live", {260, 22},
                    Font, 0.45, TextColour, 1, cv::LINE_AA);
    }
    if (!_status.empty()) {
        cv::putText(graph, _status, {8, 42}, Font, 0.45, TextColour, 1, cv::LINE_AA);
    }
    std::string now = FormatWeekDayTime(newest.time);
    cv::putText(graph, now, {_graphWidth - 10 - TextWidth(now, 0.55, 1), 22}, Font, 0.55,
                TextColour, 1, cv::LINE_AA);

    // Time labels under the strip: first visible sample on the left,
    // last visible sample under its column
    int textY = _height - 30;
    cv::putText(graph, FormatTime(_samples[first].time), {4, textY}, Font, 0.4, TextColour, 1,
                cv::LINE_AA);
    std::string lastTime = FormatTime(_samples[last - 1].time);
    int x = columnOf(last - 1) - TextWidth(lastTime, 0.4, 1);
    if (x > 80) {   // don't overlap the left label
        cv::putText(graph, lastTime, {x, textY}, Font, 0.4, TextColour, 1, cv::LINE_AA);
    }
}

// ---- Strips ----------------------------------------------------------------
// Each strip is drawn one stretch at a time: a stretch is a run of samples with
// the same key. Keys for the prediction and match strips include the phase, so
// a stretch never runs across the line where the test or live part starts.
namespace {
enum StripKeys {
    KeyNone, KeyTraining,    // no prediction (yet)
    KeyOff, KeyOn,           // heating strip
    KeyPred  = 10,           // prediction strip: KeyPred + 2 * part + (predicted on ? 1 : 0)
    KeyMatch = 20            // match strip:      KeyMatch + 2 * part + (wrong ? 1 : 0)
};
bool IsPredOn(int key)   { return key >= KeyPred && key < KeyMatch && (key - KeyPred) % 2 == 1; }
bool IsMatch(int key)    { return key >= KeyMatch && (key - KeyMatch) % 2 == 0; }
bool IsMismatch(int key) { return key >= KeyMatch && (key - KeyMatch) % 2 == 1; }
}

int RoomPlot::StripKey(const Sample& s, Strip strip) {
    if (strip == Strip::Heating) return s.on ? KeyOn : KeyOff;

    int part;   // which predicted part: 0 = validation, 1 = test, 2 = live
    switch (s.phase) {
        case Phase::Validation: part = 0; break;
        case Phase::Test:       part = 1; break;
        case Phase::Live:       part = 2; break;
        case Phase::Training:   return KeyTraining;
        default:                return KeyNone;
    }
    if (strip == Strip::Prediction) return KeyPred + 2 * part + (s.predictedOn ? 1 : 0);
    return KeyMatch + 2 * part + (s.predictedOn == s.on ? 0 : 1);   // Strip::Match
}

// Draws one strip. The visible part of a stretch runs from runStart up to i - 1.
// The kept samples go beyond the edges of the screen, so we look past them to
// find the stretch's full length for its label. A stretch that began before the
// oldest kept sample is labelled with ">" (it lasted at least that long).
void RoomPlot::DrawStrip(cv::Mat& graph, int top, int bottom, Strip strip) const {
    const int n     = NumSamples();
    const int first = FirstVisible();
    const int last  = first + NumVisible();
    auto columnOf = [&](int sampleIndex) { return (sampleIndex - first) / _zoom; };
    auto keyOf    = [&](int i) { return StripKey(_samples[i], strip); };

    cv::rectangle(graph, {0, top}, {_graphWidth - 1, bottom}, OffColour, cv::FILLED);
    if (last == first) return;

    const int textY = (top + bottom) / 2 + 4;
    int runStart = first;
    for (int i = first + 1; i <= last; ++i) {
        if (i < last && keyOf(i) == keyOf(runStart)) continue;   // same stretch

        int key = keyOf(runStart);
        int x0 = columnOf(runStart);
        int x1 = std::max(columnOf(i), x0 + 1);   // at least one pixel wide
        runStart = i;                              // the next stretch starts here

        if (key == KeyNone) {                      // no network: leave it blank
            cv::rectangle(graph, {x0, top}, {x1 - 1, bottom}, Background, cv::FILLED);
            continue;
        }
        if (key == KeyTraining) {
            if (strip == Strip::Prediction) {      // pale green with TRAINING repeated
                cv::rectangle(graph, {x0, top}, {x1 - 1, bottom}, TrainColour, cv::FILLED);
                int w = TextWidth("TRAINING", 0.4, 1);
                for (int x = x0 + 8; x + w <= x1 - 4; x += w + 60) {
                    cv::putText(graph, "TRAINING", {x, textY}, Font, 0.4, TrainTextColour, 1,
                                cv::LINE_AA);
                }
            }
            continue;                              // match strip: nothing to compare yet
        }

        // Colour of this stretch (off stretches keep the grey background)
        bool filled = true;
        cv::Scalar fill;
        if (key == KeyOn)           fill = OnColour;
        else if (IsPredOn(key))     fill = PredOnColour;
        else if (IsMatch(key))      fill = MatchColour;
        else if (IsMismatch(key))   fill = MismatchColour;
        else                        filled = false;   // off
        if (filled) cv::rectangle(graph, {x0, top}, {x1 - 1, bottom}, fill, cv::FILLED);

        // Full length of the stretch, looking past the screen edges
        int stretchStart = i - 1;
        while (stretchStart > 0 && keyOf(stretchStart - 1) == key) --stretchStart;
        int stretchEnd = i;   // first sample after the stretch
        while (stretchEnd < n && keyOf(stretchEnd) == key) ++stretchEnd;
        double endTime = stretchEnd < n ? _samples[stretchEnd].time : _samples[n - 1].time;
        std::string label = FormatDuration(std::lround(endTime - _samples[stretchStart].time));
        if (stretchStart == 0 && _droppedAny) label = ">" + label;   // its start was dropped

        // Centre the label in the visible part of the stretch, if it fits.
        // White text on the strong colours, dark text on grey and light red.
        int runPixels = x1 - x0;
        int width = TextWidth(label, 0.4, 1);
        if (runPixels >= width + 6) {
            bool whiteText = filled && !IsMismatch(key);
            cv::putText(graph, label, {x0 + (runPixels - width) / 2, textY}, Font, 0.4,
                        whiteText ? cv::Scalar(255, 255, 255) : TextColour, 1, cv::LINE_AA);
        }
    }
}

// ---- Scrollbar -------------------------------------------------------------
// The track is the full width of the graph and stands for all the samples.
// The thumb stands for the part on screen, so its width is the visible fraction.
int RoomPlot::ThumbWidth() const {
    int n = NumSamples();
    if (n <= NumVisible()) return _graphWidth;   // everything fits: nothing to scroll
    return std::max(30, static_cast<int>(static_cast<long>(_graphWidth) * NumVisible() / n));
}

int RoomPlot::ThumbX() const {
    int maxFirst = MaxFirst();
    if (maxFirst == 0) return 0;
    return static_cast<int>(static_cast<long>(_graphWidth - ThumbWidth()) * FirstVisible() / maxFirst);
}

// Moves the view so the thumb's left edge is at thumbX. At the right-hand end the
// plot goes back to following the newest data.
void RoomPlot::SetFirstFromThumbX(int thumbX) {
    int travel = _graphWidth - ThumbWidth();
    int maxFirst = MaxFirst();
    if (travel <= 0 || maxFirst == 0) {
        _follow = true;
        return;
    }
    thumbX = std::clamp(thumbX, 0, travel);
    int first = static_cast<int>(std::lround(static_cast<double>(thumbX) * maxFirst / travel));
    _follow    = first >= maxFirst;
    _viewFirst = first;
}

void RoomPlot::DrawScrollbar(cv::Mat& graph) const {
    cv::rectangle(graph, {0, ScrollTop()}, {_graphWidth - 1, ScrollBottom()}, TrackColour, cv::FILLED);
    int x = ThumbX();
    cv::rectangle(graph, {x, ScrollTop()}, {x + ThumbWidth() - 1, ScrollBottom()},
                  _draggingThumb ? TempColour : ThumbColour, cv::FILLED);
}

// ---- Mouse -----------------------------------------------------------------
// x and y are window coordinates; gx is x measured from the graph's left edge.
void RoomPlot::OnMouse(int event, int x, int y, int flags, void* userdata) {
    RoomPlot* self = static_cast<RoomPlot*>(userdata);
    bool leftDown = (flags & cv::EVENT_FLAG_LBUTTON) != 0;
    bool pressOrDrag = event == cv::EVENT_LBUTTONDOWN || (event == cv::EVENT_MOUSEMOVE && leftDown);
    int gx = x - self->GraphLeft();

    // Scrollbar: while the thumb is being dragged, every move scrolls the view
    if (self->_draggingThumb) {
        if (event == cv::EVENT_LBUTTONUP || (event == cv::EVENT_MOUSEMOVE && !leftDown)) {
            self->_draggingThumb = false;   // button released
        } else if (event == cv::EVENT_MOUSEMOVE) {
            self->SetFirstFromThumbX(gx - self->_grabOffset);
        }
        return;
    }

    // Set point knob: while it is being turned, every move changes the value
    if (self->_draggingKnob) {
        if (event == cv::EVENT_LBUTTONUP || (event == cv::EVENT_MOUSEMOVE && !leftDown)) {
            self->_draggingKnob = false;    // button released: the change is finished
            if (self->_setpoint != self->_setpointAtGrab) self->_setpointChanged = true;
        } else if (event == cv::EVENT_MOUSEMOVE) {
            self->SetSetpointFromMouse(x, y);
        }
        return;
    }

    // Log box along the bottom: mouse wheel, or the up/down buttons
    if (y >= self->LogTop()) {
        if (event == cv::EVENT_MOUSEWHEEL) {
            self->ScrollLog(cv::getMouseWheelDelta(flags) > 0 ? -1 : 1);   // wheel up = older
        } else if (event == cv::EVENT_LBUTTONDOWN) {
            int bx = self->WindowWidth() - 1 - LogButtonSize - 4;
            if (x >= bx) {
                self->ScrollLog(y < self->LogTop() + LogHeight / 2 ? -1 : 1);
            }
        }
        return;
    }

    // Left panel: the X-scale slider at the top, the set point knob below it
    if (x < self->GraphLeft()) {
        if (y < self->KnobAreaTop()) {
            if (pressOrDrag) self->SetZoomFromY(y);
        } else if (self->_setpointEnabled) {
            int dx = x - self->KnobX(), dy = y - self->KnobY();
            bool onKnob = dx * dx + dy * dy <= (KnobRadius + 12) * (KnobRadius + 12);
            if (event == cv::EVENT_LBUTTONDOWN && onKnob) {      // grab the knob
                self->_draggingKnob   = true;
                self->_setpointAtGrab = self->_setpoint;
                self->SetSetpointFromMouse(x, y);
            } else if (event == cv::EVENT_MOUSEWHEEL) {         // wheel: 0.5 C per click
                double step = cv::getMouseWheelDelta(flags) > 0 ? 0.5 : -0.5;
                self->SetSetpoint(self->_setpoint + step);
                self->_setpointChanged = true;
            }
        }
        return;
    }

    // Speed panel on the right
    if (x >= self->SpeedPanelLeft()) {
        if (pressOrDrag) self->SetSpeedFromY(y);
        return;
    }

    // Scrollbar: press on the thumb to grab it, or on the track to jump there
    bool onScrollbar = y >= self->ScrollTop() - 4 && y <= self->ScrollBottom() + 4;
    if (event == cv::EVENT_LBUTTONDOWN && onScrollbar) {
        int thumbX = self->ThumbX();
        int thumbW = self->ThumbWidth();
        if (gx >= thumbX && gx < thumbX + thumbW) {
            self->_grabOffset = gx - thumbX;         // grabbed the thumb
        } else {
            self->_grabOffset = thumbW / 2;          // jump: centre the thumb on the click
            self->SetFirstFromThumbX(gx - thumbW / 2);
        }
        self->_draggingThumb = true;
    }
}

// ---- X-scale panel (left) --------------------------------------------------
int RoomPlot::ZoomToY(int zoom) const {
    double pos = std::log(static_cast<double>(zoom)) / std::log(static_cast<double>(MaxZoom));
    return static_cast<int>(ZoomBottom() - pos * (ZoomBottom() - ZoomTop()));
}

// Sets the X scale. When looking back, the sample in the middle of the screen
// stays in the middle, so zooming doesn't lose your place.
void RoomPlot::SetZoomFromY(int y) {
    double pos = static_cast<double>(ZoomBottom() - y) / (ZoomBottom() - ZoomTop());
    pos = std::clamp(pos, 0.0, 1.0);
    int zoom = static_cast<int>(std::lround(std::pow(static_cast<double>(MaxZoom), pos)));
    zoom = std::clamp(zoom, 1, MaxZoom);
    if (zoom == _zoom) return;

    int centre = FirstVisible() + NumVisible() / 2;
    _zoom = zoom;
    if (!_follow) {
        _viewFirst = std::max(0, centre - NumVisible() / 2);
        if (_viewFirst >= MaxFirst()) _follow = true;   // reached the newest data
    }
}

void RoomPlot::DrawZoomPanel(cv::Mat& img) const {
    cv::rectangle(img, {0, 0}, {LeftPanelWidth - 1, _height - 1}, PanelColour, cv::FILLED);
    cv::line(img, {LeftPanelWidth - 1, 0}, {LeftPanelWidth - 1, _height - 1}, GridColour, 1);

    auto centred = [&](const std::string& text, int y, double scale, int thickness) {
        int x = (LeftPanelWidth - TextWidth(text, scale, thickness)) / 2;
        cv::putText(img, text, {x, y}, Font, scale, TextColour, thickness, cv::LINE_AA);
    };

    // Scale factor, and how much time that puts across the screen
    centred("X scale", 24, 0.5, 1);
    centred("x" + std::to_string(_zoom), 50, 0.65, 2);
    double span = SampleInterval() * _graphWidth * _zoom;
    centred("screen = " + FormatShort(std::lround(span)), 72, 0.35, 1);

    // Track with tick marks
    cv::line(img, {ZoomX(), ZoomTop()}, {ZoomX(), ZoomBottom()}, {190, 190, 190}, 4);
    for (int z : {1, 2, 5, 10, 20, 50, 100, 200}) {
        if (z > MaxZoom) break;
        int y = ZoomToY(z);
        cv::line(img, {ZoomX() + 6, y}, {ZoomX() + 12, y}, TextColour, 1);
        cv::putText(img, "x" + std::to_string(z), {ZoomX() + 18, y + 4}, Font, 0.4, TextColour,
                    1, cv::LINE_AA);
    }

    // Knob
    cv::circle(img, {ZoomX(), ZoomToY(_zoom)}, 9, TempColour, cv::FILLED, cv::LINE_AA);
}

// ---- Set point knob (left, under the X scale) -----------------------------
// The knob turns through 270 degrees: 5 C at the bottom left, 20 C at the top,
// 35 C at the bottom right. Angles are measured clockwise from straight up.
namespace {
const double Pi = 3.14159265358979323846;
}

void RoomPlot::SetSetpoint(double celsius) {
    celsius = std::round(celsius * 2.0) / 2.0;   // steps of 0.5 C
    _setpoint = std::clamp(celsius, MinSetpoint, MaxSetpoint);
}

bool RoomPlot::TakeSetpointChange(double& celsius) {
    if (!_setpointChanged) return false;
    _setpointChanged = false;
    celsius = _setpoint;
    return true;
}

// Turns the knob to point at the mouse
void RoomPlot::SetSetpointFromMouse(int x, int y) {
    int dx = x - KnobX(), dy = y - KnobY();
    if (dx == 0 && dy == 0) return;
    double angle = std::atan2(dx, -dy) * 180.0 / Pi;   // 0 = up, +90 = right, -90 = left
    angle = std::clamp(angle, -135.0, 135.0);         // the gap at the bottom: stop at the ends
    double fraction = (angle + 135.0) / 270.0;
    SetSetpoint(MinSetpoint + fraction * (MaxSetpoint - MinSetpoint));
}

void RoomPlot::DrawSetpointKnob(cv::Mat& img) const {
    const bool on = _setpointEnabled;
    const cv::Scalar text  = on ? TextColour : cv::Scalar(175, 175, 175);   // greyed out when off
    const cv::Scalar ticks = on ? TextColour : cv::Scalar(200, 200, 200);
    const int cx = KnobX(), cy = KnobY();

    cv::line(img, {6, KnobAreaTop()}, {LeftPanelWidth - 8, KnobAreaTop()}, GridColour, 1);
    auto centred = [&](const std::string& s, int y, double scale, int thickness, cv::Scalar colour) {
        cv::putText(img, s, {(LeftPanelWidth - TextWidth(s, scale, thickness)) / 2, y}, Font, scale,
                    colour, thickness, cv::LINE_AA);
    };
    centred("Set point", KnobAreaTop() + 20, 0.5, 1, text);

    // A point at 'radius' from the centre, for a set point value
    auto pointAt = [&](double celsius, double radius) {
        double fraction = (celsius - MinSetpoint) / (MaxSetpoint - MinSetpoint);
        double angle = (-135.0 + 270.0 * fraction) * Pi / 180.0;
        return cv::Point(static_cast<int>(std::lround(cx + radius * std::sin(angle))),
                         static_cast<int>(std::lround(cy - radius * std::cos(angle))));
    };

    // Tick marks every 5 C, labels at 5, 20 and 35
    for (int t = 5; t <= 35; t += 5) {
        cv::line(img, pointAt(t, KnobRadius + 3), pointAt(t, KnobRadius + 8), ticks, 1, cv::LINE_AA);
    }
    for (int t : {5, 20, 35}) {
        std::string s = std::to_string(t);
        cv::Point p = pointAt(t, KnobRadius + 17);
        cv::putText(img, s, {p.x - TextWidth(s, 0.35, 1) / 2, p.y + 4}, Font, 0.35, text, 1,
                    cv::LINE_AA);
    }

    // The knob and its pointer
    cv::circle(img, {cx, cy}, KnobRadius, on ? cv::Scalar(225, 225, 225) : cv::Scalar(238, 238, 238),
               cv::FILLED, cv::LINE_AA);
    cv::circle(img, {cx, cy}, KnobRadius, ticks, 1, cv::LINE_AA);
    cv::line(img, {cx, cy}, pointAt(_setpoint, KnobRadius - 4),
             on ? (_draggingKnob ? OnColour : TempColour) : cv::Scalar(190, 190, 190), 3, cv::LINE_AA);
    cv::circle(img, {cx, cy}, 4, ticks, cv::FILLED, cv::LINE_AA);

    // Value, and a hint when it is locked
    char value[16];
    std::snprintf(value, sizeof value, "%.1f C", _setpoint);
    centred(value, KnobY() + KnobRadius + 30, 0.6, on ? 2 : 1, text);
    if (!on) centred("locked until live", KnobY() + KnobRadius + 48, 0.33, 1, text);
}

// ---- Speed panel (right) ---------------------------------------------------
int RoomPlot::SpeedToY(double speed) const {
    double pos = std::log(speed / MinSpeed) / std::log(_maxSpeed / MinSpeed);   // 0..1
    return static_cast<int>(SliderBottom() - pos * (SliderBottom() - SliderTop()));
}

void RoomPlot::SetSpeedFromY(int y) {
    double pos = static_cast<double>(SliderBottom() - y) / (SliderBottom() - SliderTop());
    pos = std::clamp(pos, 0.0, 1.0);
    _speed = MinSpeed * std::pow(_maxSpeed / MinSpeed, pos);
}

void RoomPlot::DrawSpeedPanel(cv::Mat& img) const {
    const int left = SpeedPanelLeft();
    cv::rectangle(img, {left, 0}, {left + PanelWidth - 1, _height - 1}, PanelColour, cv::FILLED);
    cv::line(img, {left, 0}, {left, _height - 1}, GridColour, 1);

    auto centred = [&](const std::string& text, int y, double scale, int thickness) {
        int x = left + (PanelWidth - TextWidth(text, scale, thickness)) / 2;
        cv::putText(img, text, {x, y}, Font, scale, TextColour, thickness, cv::LINE_AA);
    };

    // Speed shown as a time factor: how much room time one real second plays
    centred("Speed", 24, 0.55, 1);
    centred("1 s plays", 46, 0.4, 1);
    centred(FormatFactor(_speed), 72, 0.65, 2);

    // Track with tick marks at round times, up to the maximum
    cv::line(img, {SliderX(), SliderTop()}, {SliderX(), SliderBottom()}, {190, 190, 190}, 4);
    std::vector<double> ticks;
    for (double s : {1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0,
                     7200.0, 21600.0, 86400.0}) {
        if (s < _maxSpeed * 0.5) ticks.push_back(s);   // leave room for the top tick
    }
    ticks.push_back(_maxSpeed);
    for (double s : ticks) {
        int y = SpeedToY(s);
        cv::line(img, {SliderX() + 6, y}, {SliderX() + 12, y}, TextColour, 1);
        cv::putText(img, FormatShort(std::lround(s)), {SliderX() + 18, y + 4}, Font, 0.4,
                    TextColour, 1, cv::LINE_AA);
    }

    // Knob
    cv::circle(img, {SliderX(), SpeedToY(_speed)}, 9, TempColour, cv::FILLED, cv::LINE_AA);

    centred("Esc = quit", _height - 20, 0.4, 1);
}