// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * RELION-5 Neon Dark Theme, SSH-X11 Fast Boxtypes, UI Scaling & Helpers
 * Strictly compatible with FLTK 1.3.5 - 1.3.8 and stock RELION 5 projects.
 *
 ***************************************************************************/
#ifndef SRC_GUI_NEON_THEME_H_
#define SRC_GUI_NEON_THEME_H_

#include <FL/Fl.H>
#include <FL/Fl_Box.H>
#include <FL/Fl_Widget.H>
#include <FL/Fl_Window.H>
#include <FL/Fl_Double_Window.H>
#include <FL/Fl_Tooltip.H>
#include <FL/fl_draw.H>
#include <FL/fl_ask.H>

#include <unistd.h>
#include <limits.h>
#include <fcntl.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// ======================== RELION-5 NEON PALETTE ========================
// High-contrast dark slate surfaces paired with crisp cyan / magenta accents.
// Designed for >= 7:1 text legibility and 1-3 X11 calls/widget over ssh -X.
#define NEON_BG_DARK         (fl_rgb_color(18, 22, 34))     // #121622 Primary window bg
#define NEON_BG_DEEP         (fl_rgb_color(11, 16, 28))     // #0B101C Inputs, browsers, logs
#define NEON_BG_PANEL        (fl_rgb_color(25, 32, 51))     // #192033 Raised panels / menus
#define NEON_BG_ALT          (fl_rgb_color(34, 43, 69))     // #222B45 Active tab / secondary surface
#define NEON_BORDER          (fl_rgb_color(48, 66, 108))    // #30426C Crisp widget border
#define NEON_BORDER_HI       (fl_rgb_color(0, 185, 222))    // #00B9DE Highlight border

#define NEON_FG_TEXT         (fl_rgb_color(232, 244, 255))  // #E8F4FF Crisp ice-white text
#define NEON_FG_MUTED        (fl_rgb_color(147, 174, 212))  // #93AED4 Muted section label

#define NEON_CYAN            (fl_rgb_color(0, 224, 255))    // #00E0FF Primary neon cyan
#define NEON_MAGENTA         (fl_rgb_color(255, 46, 151))   // #FF2E97 Primary neon magenta
#define NEON_PURPLE          (fl_rgb_color(160, 96, 255))   // #A060FF Neon violet
#define NEON_ERR_CORAL       (fl_rgb_color(255, 92, 138))   // #FF5C8A Stderr / failed jobs (@C1)
#define NEON_CCPEM_BG        (fl_rgb_color(36, 20, 34))     // #241422 Dark plum (--ccpem)

// Saturated dark button fills so NEON_FG_TEXT labels stay > 6.5:1 contrast
#define NEON_BTN_CYAN        (fl_rgb_color(14, 77, 102))    // #0E4D66 Standard buttons / controls
#define NEON_BTN_CYAN_DARK   (fl_rgb_color(10, 55, 76))     // #0A374C Darker accent button
#define NEON_BTN_RUN         (fl_rgb_color(184, 24, 122))   // #B8187A "Run!" / primary CTA
#define NEON_BTN_CONTINUE    (fl_rgb_color(13, 122, 95))    // #0D7A5F "Continue!" emerald
#define NEON_BTN_OVERWRITE   (fl_rgb_color(178, 86, 0))     // #B25600 "Overwrite!" warning amber

// ======================== FAST SSH-X11 BOXTYPES ========================
// Each drawer emits only 2-3 X11 calls (zero scanline loops, zero round-trips).
namespace relion_neon
{

inline void draw_up_box(int x, int y, int w, int h, Fl_Color c)
{
	fl_color(c);
	fl_rectf(x, y, w, h);
	if (w > 2 && h > 2)
	{
		fl_color(NEON_BORDER);
		fl_rect(x, y, w, h);
		fl_color(fl_color_average(NEON_CYAN, c, 0.35f));
		fl_xyline(x + 1, y + 1, x + w - 2);
	}
}

inline void draw_down_box(int x, int y, int w, int h, Fl_Color c)
{
	fl_color(c);
	fl_rectf(x, y, w, h);
	if (w > 2 && h > 2)
	{
		fl_color(NEON_BORDER);
		fl_rect(x, y, w, h);
	}
}

inline void draw_thin_up_box(int x, int y, int w, int h, Fl_Color c)
{
	fl_color(c);
	fl_rectf(x, y, w, h);
	if (w > 2 && h > 2)
	{
		fl_color(NEON_BORDER);
		fl_rect(x, y, w, h);
	}
}

inline void draw_thin_down_box(int x, int y, int w, int h, Fl_Color c)
{
	fl_color(c);
	fl_rectf(x, y, w, h);
	if (w > 2 && h > 2)
	{
		fl_color(NEON_BORDER);
		fl_rect(x, y, w, h);
	}
}

inline void draw_round_box(int x, int y, int w, int h, Fl_Color c)
{
	int d = (w < h) ? w : h;
	if (d < 4)
	{
		draw_down_box(x, y, w, h, c);
		return;
	}
	int ox = x + (w - d) / 2;
	int oy = y + (h - d) / 2;
	fl_color(c);
	fl_pie(ox, oy, d, d, 0.0, 360.0);
	fl_color(NEON_BORDER_HI);
	fl_arc(ox, oy, d, d, 0.0, 360.0);
}

inline double &uiScaleStorage()
{
	static double s = 1.0;
	return s;
}

inline double clampUiScale(double s)
{
	if (s < 1.10) return 1.0;
	if (s < 1.30) return 1.2;
	return 1.4;
}

inline double getUiScale()
{
	return uiScaleStorage();
}

inline int scaled(int v)
{
	return (int)std::lround((double)v * uiScaleStorage());
}

inline int scaledFont(int sz)
{
	int f = (int)std::lround((double)sz * uiScaleStorage());
	return (f < 9) ? 9 : f;
}

inline std::string getNeonRcPath()
{
	const char *home = getenv("HOME");
	if (home == NULL || home[0] == '\0')
		return "";
	return std::string(home) + "/.relion_neon_rc";
}

inline double loadPersistedUiScale()
{
	// 1. Explicit environment override takes precedence (also propagates to child GUIs)
	const char *env_scale = getenv("RELION_GUI_SCALE");
	if (env_scale != NULL && env_scale[0] != '\0')
	{
		char *endp = NULL;
		double v = std::strtod(env_scale, &endp);
		if (endp != env_scale && std::isfinite(v) && v >= 0.8 && v <= 2.5)
			return clampUiScale(v);
	}
	// 2. Otherwise check ~/.relion_neon_rc (ONLY stores ui_scale, never Blush precision!)
	std::string rc = getNeonRcPath();
	if (!rc.empty())
	{
		std::ifstream in(rc.c_str());
		std::string line;
		while (std::getline(in, line))
		{
			if (line.compare(0, 9, "ui_scale=") == 0)
			{
				char *endp = NULL;
				double v = std::strtod(line.c_str() + 9, &endp);
				if (endp != line.c_str() + 9 && std::isfinite(v) && v >= 0.8 && v <= 2.5)
					return clampUiScale(v);
			}
		}
	}
	return 1.0;
}

inline const char *scaleToLiteral(double s)
{
	s = clampUiScale(s);
	if (s < 1.10) return "1.0";
	if (s < 1.30) return "1.2";
	return "1.4";
}

inline bool envFlagIsTrue(const char *name)
{
	const char *v = getenv(name);
	if (v == NULL || v[0] == '\0')
		return false;
	std::string s(v);
	std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c){ return (char)std::tolower(c); });
	return (s == "1" || s == "true" || s == "yes" || s == "on");
}

inline bool isSafeRcPath(const std::string &p)
{
	if (p.size() < 2 || p.size() > 512 || p[0] != '/')
		return false;
	for (size_t i = 0; i < p.size(); i++)
	{
		unsigned char ch = static_cast<unsigned char>(p[i]);
		if (!((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
		      (ch >= '0' && ch <= '9') || ch == '/' || ch == '_' || ch == '-' || ch == '.'))
			return false;
	}
	// Reject bare "/" and any "." or ".." path traversal segments
	size_t pos = 0;
	bool has_nonempty_seg = false;
	while (pos < p.size())
	{
		size_t slash = p.find('/', pos);
		size_t end = (slash == std::string::npos) ? p.size() : slash;
		if (end > pos)
		{
			std::string seg = p.substr(pos, end - pos);
			if (seg == "." || seg == "..")
				return false;
			has_nonempty_seg = true;
		}
		if (slash == std::string::npos)
			break;
		pos = slash + 1;
	}
	return has_nonempty_seg;
}

inline bool isSafeRcGb(const std::string &s)
{
	if (s.empty() || s.size() > 16)
		return false;
	char *endp = NULL;
	double v = std::strtod(s.c_str(), &endp);
	return (endp != s.c_str() && *endp == '\0' && std::isfinite(v) && v >= 1.0 && v <= 100000.0);
}

inline bool isSafeRcScale(const std::string &s)
{
	if (s.empty() || s.size() > 16)
		return false;
	char *endp = NULL;
	double v = std::strtod(s.c_str(), &endp);
	return (endp != s.c_str() && *endp == '\0' && std::isfinite(v) && v >= 0.8 && v <= 2.5);
}

inline void readNeonRc(std::string &out_scale, std::string &out_cache_dir, std::string &out_cache_gb)
{
	out_scale.clear();
	out_cache_dir.clear();
	out_cache_gb.clear();
	std::string rc = getNeonRcPath();
	if (rc.empty())
		return;
	std::ifstream in(rc.c_str());
	std::string line;
	while (std::getline(in, line))
	{
		while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
			line.pop_back();
		if (line.compare(0, 9, "ui_scale=") == 0)
		{
			std::string v = line.substr(9);
			if (isSafeRcScale(v))
				out_scale = v;
		}
		else if (line.compare(0, 16, "local_cache_dir=") == 0)
		{
			std::string v = line.substr(16);
			if (isSafeRcPath(v))
				out_cache_dir = v;
		}
		else if (line.compare(0, 15, "local_cache_gb=") == 0)
		{
			std::string v = line.substr(15);
			if (isSafeRcGb(v))
				out_cache_gb = v;
		}
	}
}

inline void writeNeonRc(const std::string &scale_lit, const std::string &cache_dir, const std::string &cache_gb)
{
	std::string rc = getNeonRcPath();
	if (rc.empty())
		return;
	std::string tmp = rc + ".tmp." + std::to_string((long)getpid());
	{
		std::ofstream out(tmp.c_str(), std::ios::out | std::ios::trunc);
		if (!out.good())
			return;
		if (isSafeRcScale(scale_lit))
			out << "ui_scale=" << scale_lit << "\n";
		if (isSafeRcPath(cache_dir))
			out << "local_cache_dir=" << cache_dir << "\n";
		if (isSafeRcGb(cache_gb))
			out << "local_cache_gb=" << cache_gb << "\n";
		out.flush();
		if (!out.good())
		{
			std::remove(tmp.c_str());
			return;
		}
	}
	if (std::rename(tmp.c_str(), rc.c_str()) != 0)
		std::remove(tmp.c_str());
}

inline void loadPersistedLocalCacheSettings()
{
	std::string s_scale, s_dir, s_gb;
	readNeonRc(s_scale, s_dir, s_gb);
	// Respect explicit environment variables (including explicit empty export to disable)
	if (getenv("RELION_LOCAL_CACHE_DIR") == NULL && isSafeRcPath(s_dir))
		setenv("RELION_LOCAL_CACHE_DIR", s_dir.c_str(), 0);
	if (getenv("RELION_LOCAL_CACHE_GB") == NULL && isSafeRcGb(s_gb))
		setenv("RELION_LOCAL_CACHE_GB", s_gb.c_str(), 0);
}

inline void savePersistedLocalCacheDir(const std::string &cache_dir)
{
	std::string cur_scale, cur_dir, cur_gb;
	readNeonRc(cur_scale, cur_dir, cur_gb);
	if (cur_scale.empty())
		cur_scale = scaleToLiteral(loadPersistedUiScale());
	writeNeonRc(cur_scale, cache_dir, cur_gb);
}

inline void savePersistedLocalCacheGb(const std::string &cache_gb)
{
	std::string cur_scale, cur_dir, cur_gb;
	readNeonRc(cur_scale, cur_dir, cur_gb);
	if (cur_scale.empty())
		cur_scale = scaleToLiteral(loadPersistedUiScale());
	writeNeonRc(cur_scale, cur_dir, cache_gb);
}

inline void savePersistedUiScale(double s)
{
	const char *lit = scaleToLiteral(s);
	setenv("RELION_GUI_SCALE", lit, 1);

	std::string cur_scale, cur_dir, cur_gb;
	readNeonRc(cur_scale, cur_dir, cur_gb);
	writeNeonRc(lit, cur_dir, cur_gb);
}

inline void setGlobalFontScale(double s)
{
	s = clampUiScale(s);
	uiScaleStorage() = s;
	FL_NORMAL_SIZE = scaledFont(13);
	Fl_Tooltip::size(scaledFont(12));
	Fl::scrollbar_size(scaled(15));
	setenv("RELION_GUI_SCALE", scaleToLiteral(s), 1);
}

inline void prependExecutableDirToPath(const char *argv0)
{
	std::string bin_dir;
	char exe_buf[PATH_MAX];
	ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
	if (n > 0)
	{
		exe_buf[n] = '\0';
		std::string exe_path(exe_buf);
		size_t slash = exe_path.find_last_of('/');
		if (slash != std::string::npos && slash > 0)
			bin_dir = exe_path.substr(0, slash);
	}
	else if (argv0 != NULL && argv0[0] == '/')
	{
		std::string exe_path(argv0);
		size_t slash = exe_path.find_last_of('/');
		if (slash != std::string::npos && slash > 0)
			bin_dir = exe_path.substr(0, slash);
	}
	if (bin_dir.empty())
		return;

	const char *cur_path = getenv("PATH");
	if (cur_path == NULL || cur_path[0] == '\0')
	{
		setenv("PATH", bin_dir.c_str(), 1);
		return;
	}
	std::string path_str(cur_path);
	// Already first entry?
	if (path_str == bin_dir ||
	    (path_str.size() > bin_dir.size() &&
	     path_str.compare(0, bin_dir.size(), bin_dir) == 0 &&
	     path_str[bin_dir.size()] == ':'))
		return;
	std::string new_path = bin_dir + ":" + path_str;
	setenv("PATH", new_path.c_str(), 1);
}

// Display-free theme setup: safe to call before X11 display connection!
inline void applyRelionNeonTheme()
{
	// Enforce POSIX decimal-point formatting ('.') regardless of host desktop locale
	// (e.g. sv_SE / de_DE where ',' breaks sscanf/floatToString/STAR parsing).
	std::setlocale(LC_NUMERIC, "C");

	// "none" ("base") avoids plastic's XTranslateCoordinates sync round-trips and
	// gtk+/gleam's light-bevel washout on dark themes.
	Fl::scheme("none");

	// Strict FLTK order: background() -> background2() -> foreground()
	// (Fl::background2() overwrites foreground in FLTK 1.3!)
	Fl::background(18, 22, 34);
	Fl::background2(11, 16, 28);
	Fl::foreground(232, 244, 255);

	// Tune dark slate ramp (NEVER modify FL_BLACK..FL_WHITE 56..255!)
	Fl::set_color(FL_DARK3,   8, 11, 20);
	Fl::set_color(FL_DARK2,  14, 18, 30);
	Fl::set_color(FL_DARK1,  24, 31, 50);
	Fl::set_color(FL_LIGHT1, 36, 47, 76);
	Fl::set_color(FL_LIGHT2, 48, 64, 102);
	Fl::set_color(FL_LIGHT3, 66, 88, 136);

	// Glowing cyan selection highlight (fl_contrast picks crisp black text -> >11:1 contrast)
	Fl::set_color(FL_SELECTION_COLOR, 0, 210, 240);

	// Colormap index 1 (@C1 in finished_job_browser for failed/aborted jobs)
	Fl::set_color((Fl_Color)1, 255, 92, 138);

	// Replace boxtypes in-place with fast 2-3 X11-call Neon drawers
	Fl::set_boxtype(FL_UP_BOX,         draw_up_box,        1, 1, 2, 2);
	Fl::set_boxtype(FL_DOWN_BOX,       draw_down_box,      1, 1, 2, 2);
	Fl::set_boxtype(FL_THIN_UP_BOX,    draw_thin_up_box,   1, 1, 2, 2);
	Fl::set_boxtype(FL_THIN_DOWN_BOX,  draw_thin_down_box, 1, 1, 2, 2);
	Fl::set_boxtype(FL_ENGRAVED_BOX,   draw_thin_up_box,   1, 1, 2, 2);
	Fl::set_boxtype(FL_EMBOSSED_BOX,   draw_thin_up_box,   1, 1, 2, 2);
	Fl::set_boxtype(FL_BORDER_BOX,     draw_down_box,      1, 1, 2, 2);
	Fl::set_boxtype(FL_ROUND_UP_BOX,   draw_round_box,     2, 2, 4, 4);
	Fl::set_boxtype(FL_ROUND_DOWN_BOX, draw_round_box,     2, 2, 4, 4);

	Fl_Tooltip::color(NEON_BG_PANEL);
	Fl_Tooltip::textcolor(NEON_FG_TEXT);
	Fl_Tooltip::font(FL_HELVETICA);
}

// Deferred display-dependent init: call ONLY AFTER --help / --version / CLI parsing!
inline void applyRelionNeonDisplayInit(const char *argv0 = NULL)
{
	static bool initialized = false;
	std::setlocale(LC_NUMERIC, "C");
	applyRelionNeonTheme();
	if (initialized)
		return;
	initialized = true;

	prependExecutableDirToPath(argv0);

	// Non-fatal double-buffer visual request (XQuartz/Xvnc gracefully fall back to Pixmap)
	if (!Fl::visual(FL_DOUBLE | FL_RGB))
		Fl::visual(FL_RGB);

	const double s = loadPersistedUiScale();
	setGlobalFontScale(s);

	fl_message_title_default("RELION-5 Neon");
	fl_message_font(FL_HELVETICA, scaledFont(13));
	Fl_Widget *icon = fl_message_icon();
	if (icon != NULL)
	{
		icon->box(FL_BORDER_BOX);
		icon->color(NEON_BG_PANEL);
		icon->labelcolor(NEON_CYAN);
		icon->labelfont(FL_HELVETICA_BOLD);
	}
}

// SSH-X11 / XQuartz / multi-monitor safe work area query (no XQueryPointer sync round-trip!)
inline void getSafeWorkArea(int &wx, int &wy, int &ww, int &wh)
{
	wx = 0; wy = 0; ww = 1280; wh = 900;
	Fl::screen_work_area(wx, wy, ww, wh, 0);
	if (ww < 800 || ww > 16384) ww = 1280;
	if (wh < 600 || wh > 16384) wh = 900;
	// Guard unforwarded dual/triple virtual desktop widths (e.g. 5120x1440 in XQuartz/VNC)
	if (ww > 2 * wh && ww > 2560)
		ww = ww / 2;
	if (ww > 4096) ww = 4096;
	if (wh > 2400) wh = 2400;
}

inline void clampWindowToWorkArea(int &w, int &h, int margin_w = 40, int margin_h = 80)
{
	int wx, wy, ww, wh;
	getSafeWorkArea(wx, wy, ww, wh);
	int max_w = std::max(640, ww - margin_w);
	int max_h = std::max(480, wh - margin_h);
	if (w > max_w) w = max_w;
	if (h > max_h) h = max_h;
}

// ======================== PURE C++ LOG TAIL READER ========================
struct LogFileCacheEntry
{
	std::string path;
	bool valid = false;
	bool existed = false;
	ino_t ino = 0;
	off_t size = 0;
	time_t mtime_sec = 0;
	long mtime_nsec = 0;

	void invalidate()
	{
		valid = false;
		path.clear();
	}
};

// Strips ANSI CSI escape sequences (e.g. \x1b[32m, \x1b[2K) so progress/colored logs
// render cleanly in FLTK Fl_Text_Display.
inline std::string stripAnsiEscapes(const std::string &s)
{
	if (s.find('\x1b') == std::string::npos)
		return s;
	std::string out;
	out.reserve(s.size());
	for (size_t i = 0; i < s.size(); )
	{
		if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[')
		{
			size_t j = i + 2;
			while (j < s.size() && ((s[j] >= '0' && s[j] <= '?') || (s[j] >= ' ' && s[j] <= '/')))
				j++;
			if (j < s.size() && s[j] >= '@' && s[j] <= '~')
				j++;
			i = j;
		}
		else
		{
			out.push_back(s[i++]);
		}
	}
	return out;
}

// Strips ANSI CSI escapes and carriage returns within a single line (emulates awk -F"\r" '{print $NF}'),
// preserving the last non-empty segment on lines with progress-bar overwrites.
inline std::string stripCarriageReturnsLine(const std::string &raw_line)
{
	const std::string line = stripAnsiEscapes(raw_line);
	size_t cr = line.find('\r');
	if (cr == std::string::npos)
		return line;
	// Walk backwards over trailing '\r' to get the last meaningful overwrite
	size_t end = line.size();
	while (end > 0 && line[end - 1] == '\r')
		end--;
	if (end == 0)
		return "";
	size_t prev_cr = line.rfind('\r', end - 1);
	if (prev_cr == std::string::npos)
		return line.substr(0, end);
	return line.substr(prev_cr + 1, end - prev_cr - 1);
}

inline std::string stripCarriageReturnsText(const std::string &raw)
{
	std::string out;
	out.reserve(raw.size());
	size_t pos = 0;
	while (pos < raw.size())
	{
		size_t nl = raw.find('\n', pos);
		bool has_nl = (nl != std::string::npos);
		size_t len = has_nl ? (nl - pos) : (raw.size() - pos);
		out += stripCarriageReturnsLine(raw.substr(pos, len));
		if (has_nl)
		{
			out.push_back('\n');
			pos = nl + 1;
		}
		else
		{
			break;
		}
	}
	return out;
}

// Returns true if content changed (out_text populated); false if unchanged (zero redraw needed!).
inline bool readTailIfChanged(
	const std::string &path,
	int max_lines,
	bool strip_cr,
	LogFileCacheEntry &cache,
	std::string &out_text,
	bool &out_exists)
{
	struct stat st;
	bool exists_now = (!path.empty() && stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode));
	out_exists = exists_now;

	if (!exists_now)
	{
		if (cache.valid && cache.path == path && !cache.existed)
			return false;
		cache.valid = true;
		cache.path = path;
		cache.existed = false;
		cache.ino = 0;
		cache.size = 0;
		cache.mtime_sec = 0;
		cache.mtime_nsec = 0;
		out_text.clear();
		return true;
	}

	if (cache.valid && cache.existed && cache.path == path &&
	    cache.ino == st.st_ino && cache.size == st.st_size &&
	    cache.mtime_sec == st.st_mtim.tv_sec && cache.mtime_nsec == st.st_mtim.tv_nsec)
	{
		return false;
	}

	const off_t max_tail_bytes = 256 * 1024; // Handles huge single-line \r progress bars safely
	int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
	{
		cache.invalidate();
		out_exists = false;
		out_text.clear();
		return true;
	}

	cache.valid = true;
	cache.path = path;
	cache.existed = true;
	cache.ino = st.st_ino;
	cache.size = st.st_size;
	cache.mtime_sec = st.st_mtim.tv_sec;
	cache.mtime_nsec = st.st_mtim.tv_nsec;

	off_t start_off = (st.st_size > max_tail_bytes) ? (st.st_size - max_tail_bytes) : 0;
	if (start_off > 0)
		::lseek(fd, start_off, SEEK_SET);

	const size_t max_read_cap = (size_t)max_tail_bytes + 65536;
	std::string raw;
	raw.reserve(std::min<size_t>((size_t)(st.st_size - start_off) + 1, max_read_cap));
	char buf[16384];
	while (raw.size() < max_read_cap)
	{
		size_t want = std::min(sizeof(buf), max_read_cap - raw.size());
		ssize_t r = ::read(fd, buf, want);
		if (r < 0)
		{
			if (errno == EINTR)
				continue;
			break;
		}
		if (r == 0)
			break;
		raw.append(buf, (size_t)r);
	}
	::close(fd);

	// Split into lines and keep last max_lines
	std::vector<std::string> lines;
	size_t pos = 0;
	if (start_off > 0)
	{
		// Skip partial first line when we seeked mid-file (unless there is no newline at all)
		size_t first_nl = raw.find('\n');
		if (first_nl != std::string::npos)
			pos = first_nl + 1;
	}
	while (pos < raw.size())
	{
		size_t nl = raw.find('\n', pos);
		if (nl == std::string::npos)
		{
			lines.push_back(raw.substr(pos));
			break;
		}
		lines.push_back(raw.substr(pos, nl - pos));
		pos = nl + 1;
	}

	size_t start_line = (lines.size() > (size_t)max_lines) ? (lines.size() - (size_t)max_lines) : 0;
	out_text.clear();
	for (size_t i = start_line; i < lines.size(); i++)
	{
		if (i > start_line)
			out_text.push_back('\n');
		out_text += strip_cr ? stripCarriageReturnsLine(lines[i]) : lines[i];
	}
	return true;
}

// ======================== QUOTE-AWARE other_args HELPERS ========================
inline std::vector<std::string> splitShellArgsPreserveQuotes(const std::string &s)
{
	std::vector<std::string> toks;
	std::string cur;
	bool in_sq = false, in_dq = false, in_tok = false;
	for (size_t i = 0; i < s.size(); i++)
	{
		char c = s[i];
		if (in_sq)
		{
			cur.push_back(c);
			if (c == '\'') in_sq = false;
		}
		else if (in_dq)
		{
			cur.push_back(c);
			if (c == '\\' && i + 1 < s.size())
				cur.push_back(s[++i]);
			else if (c == '"')
				in_dq = false;
		}
		else
		{
			if (std::isspace((unsigned char)c))
			{
				if (in_tok)
				{
					toks.push_back(cur);
					cur.clear();
					in_tok = false;
				}
			}
			else
			{
				in_tok = true;
				cur.push_back(c);
				if (c == '\'') in_sq = true;
				else if (c == '"') in_dq = true;
				else if (c == '\\' && i + 1 < s.size()) cur.push_back(s[++i]);
			}
		}
	}
	if (in_tok)
		toks.push_back(cur);
	return toks;
}

inline std::string joinShellArgs(const std::vector<std::string> &toks)
{
	std::string out;
	for (size_t i = 0; i < toks.size(); i++)
	{
		if (i > 0) out.push_back(' ');
		out += toks[i];
	}
	return out;
}

inline bool hasFlagToken(const std::string &args, const std::string &flag)
{
	std::vector<std::string> toks = splitShellArgsPreserveQuotes(args);
	for (size_t i = 0; i < toks.size(); i++)
	{
		if (toks[i] == flag)
			return true;
	}
	return false;
}

inline std::string getFlagValueToken(const std::string &args, const std::string &flag)
{
	std::vector<std::string> toks = splitShellArgsPreserveQuotes(args);
	for (size_t i = 0; i < toks.size(); i++)
	{
		if (toks[i] == flag && i + 1 < toks.size() && !toks[i + 1].empty() && toks[i + 1][0] != '-')
			return toks[i + 1];
	}
	return "";
}

inline std::string toggleFlagToken(const std::string &args, const std::string &flag, bool &is_now_enabled)
{
	std::vector<std::string> toks = splitShellArgsPreserveQuotes(args);
	std::vector<std::string> out;
	bool found = false;
	for (size_t i = 0; i < toks.size(); i++)
	{
		if (toks[i] == flag)
		{
			found = true;
			continue;
		}
		out.push_back(toks[i]);
	}
	if (!found)
	{
		out.push_back(flag);
		is_now_enabled = true;
	}
	else
	{
		is_now_enabled = false;
	}
	return joinShellArgs(out);
}

inline std::string setFlagValueToken(const std::string &args, const std::string &flag, const std::string &val)
{
	std::vector<std::string> toks = splitShellArgsPreserveQuotes(args);
	std::vector<std::string> out;
	bool replaced = false;
	for (size_t i = 0; i < toks.size(); i++)
	{
		if (toks[i] == flag)
		{
			// Skip old value if next token isn't another flag
			if (i + 1 < toks.size() && (toks[i + 1].empty() || toks[i + 1][0] != '-'))
				i++;
			if (!val.empty() && !replaced)
			{
				out.push_back(flag);
				out.push_back(val);
				replaced = true;
			}
			continue;
		}
		out.push_back(toks[i]);
	}
	if (!val.empty() && !replaced)
	{
		out.push_back(flag);
		out.push_back(val);
	}
	return joinShellArgs(out);
}

// ======================== NEON VECTOR WELCOME PANEL ========================
// Replaces 794 KB white-background gui_background.xpm with ~25 crisp vector X11 calls.
class NeonWelcomeBox : public Fl_Widget
{
public:
	NeonWelcomeBox(int X, int Y, int W, int H) : Fl_Widget(X, Y, W, H, 0) {}

protected:
	void draw() override
	{
		const int X = x(), Y = y(), W = w(), H = h();
		fl_push_clip(X, Y, W, H);

		// Deep space dark panel + subtle border + neon corner brackets
		fl_color(NEON_BG_DEEP);
		fl_rectf(X, Y, W, H);
		fl_color(NEON_BORDER);
		fl_rect(X, Y, W, H);

		// Subtle horizontal neon top accent stripe (cyan -> magenta split)
		int mid_x = X + W / 2;
		fl_color(NEON_CYAN);
		fl_rectf(X + 1, Y + 1, W / 2, 3);
		fl_color(NEON_MAGENTA);
		fl_rectf(mid_x, Y + 1, W - W / 2 - 1, 3);

		// Crisp corner brackets
		const int br = std::max(14, std::min(24, W / 24));
		fl_color(NEON_CYAN);
		fl_rectf(X + 8, Y + 10, br, 2);
		fl_rectf(X + 8, Y + 10, 2, br);
		fl_rectf(X + 8, Y + H - 12, br, 2);
		fl_rectf(X + 8, Y + H - 10 - br, 2, br);
		fl_color(NEON_MAGENTA);
		fl_rectf(X + W - 8 - br, Y + 10, br, 2);
		fl_rectf(X + W - 10, Y + 10, 2, br);
		fl_rectf(X + W - 8 - br, Y + H - 12, br, 2);
		fl_rectf(X + W - 10, Y + H - 10 - br, 2, br);

		// Stylized Cryo-EM Fourier rings emblem on the right side
		const int r_max = std::min(W / 5, H / 3);
		const int cx = X + W - r_max - scaled(28);
		const int cy = Y + H / 2 - scaled(10);
		if (r_max >= 26)
		{
			fl_color(fl_rgb_color(18, 42, 68));
			fl_arc(cx - r_max, cy - r_max, 2 * r_max, 2 * r_max, 0, 360);
			int r2 = (r_max * 74) / 100;
			fl_color(fl_rgb_color(0, 120, 156));
			fl_arc(cx - r2, cy - r2, 2 * r2, 2 * r2, 0, 360);
			int r3 = (r_max * 48) / 100;
			fl_color(NEON_CYAN);
			fl_arc(cx - r3, cy - r3, 2 * r3, 2 * r3, 20, 300);
			int r4 = (r_max * 24) / 100;
			fl_color(NEON_MAGENTA);
			fl_arc(cx - r4, cy - r4, 2 * r4, 2 * r4, 0, 360);
			// Crosshair axes
			fl_color(fl_rgb_color(34, 58, 92));
			fl_line(cx - r_max - 8, cy, cx + r_max + 8, cy);
			fl_line(cx, cy - r_max - 8, cx, cy + r_max + 8);
		}

		// Left-aligned title block
		const int tx = X + scaled(28);
		int ty = Y + scaled(58);

		// Layered neon title
		const int title_sz = scaledFont(28);
		fl_font(FL_HELVETICA_BOLD, title_sz);
		fl_color(fl_rgb_color(0, 96, 130));
		fl_draw("RELION-5", tx + 1, ty + 1);
		fl_color(NEON_CYAN);
		fl_draw("RELION-5", tx, ty);
		int r5_w = (int)fl_width("RELION-5 ");
		fl_color(fl_rgb_color(130, 20, 78));
		fl_draw("NEON", tx + r5_w + 1, ty + 1);
		fl_color(NEON_MAGENTA);
		fl_draw("NEON", tx + r5_w, ty);

		ty += scaled(24);
		fl_font(FL_HELVETICA_BOLD, scaledFont(13));
		fl_color(NEON_FG_TEXT);
		fl_draw("GPU & NAS-Accelerated Cryo-EM Suite", tx, ty);

		ty += scaled(14);
		fl_color(NEON_CYAN);
		fl_rectf(tx, ty, std::min(scaled(240), W - scaled(60)), 2);

		ty += scaled(26);
		fl_font(FL_HELVETICA, scaledFont(12));
		fl_color(NEON_FG_MUTED);
		const char *bullets[] = {
			"1. Select a job type on the left to configure a new run",
			"2. Click any Finished / Running job below to inspect or continue",
			"3. Open the Neon menu for Blush, GPU, Scratch & UI Scale controls",
			"4. 100% compatible with standard RELION 5 project directories"
		};
		const int line_h = scaled(22);
		for (int i = 0; i < 4 && ty < Y + H - scaled(20); i++)
		{
			fl_draw(bullets[i], tx, ty);
			ty += line_h;
		}

		fl_pop_clip();
	}
};

// ======================== HORIZONTAL DRAGGABLE SPLITTER ========================
class NeonSplitter : public Fl_Widget
{
public:
	typedef void (*DragCallback)(int new_y, void *userdata);
	DragCallback drag_cb;
	void *drag_data;
	bool hovered;

	NeonSplitter(int X, int Y, int W, int H, DragCallback cb, void *ud)
		: Fl_Widget(X, Y, W, H, 0), drag_cb(cb), drag_data(ud), hovered(false) {}

protected:
	void draw() override
	{
		fl_color(hovered ? NEON_BG_ALT : NEON_BG_DARK);
		fl_rectf(x(), y(), w(), h());
		int cy = y() + h() / 2;
		fl_color(hovered ? NEON_CYAN : NEON_BORDER);
		fl_xyline(x() + 4, cy, x() + w() - 5);
		// Center grip dots
		int cx = x() + w() / 2;
		fl_color(hovered ? NEON_MAGENTA : NEON_CYAN);
		fl_rectf(cx - 16, cy - 1, 6, 3);
		fl_rectf(cx - 3,  cy - 1, 6, 3);
		fl_rectf(cx + 10, cy - 1, 6, 3);
	}

	int handle(int ev) override
	{
		switch (ev)
		{
		case FL_ENTER:
			hovered = true;
			if (window()) window()->cursor(FL_CURSOR_NS);
			redraw();
			return 1;
		case FL_LEAVE:
			hovered = false;
			if (window()) window()->cursor(FL_CURSOR_DEFAULT);
			redraw();
			return 1;
		case FL_PUSH:
			return 1;
		case FL_DRAG:
			if (drag_cb != NULL)
				drag_cb(Fl::event_y(), drag_data);
			return 1;
		case FL_RELEASE:
			return 1;
		default:
			return Fl_Widget::handle(ev);
		}
	}
};

} // namespace relion_neon

#endif // SRC_GUI_NEON_THEME_H_
