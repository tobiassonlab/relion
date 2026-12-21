/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/
#include "src/preprocessing.h"
#include "src/ml_model.h"        // Defines ScopedFftwPlanThreads (must precede fftw_plan_cache.h)
#include "src/fftw_plan_cache.h"
#include "src/mrcs_reader.h"
#include "src/mrcs_writer.h"
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/acc/cuda/cuda_preprocess.h"
#endif

#include <mpi.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <set>
#include <sstream>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

//#define PREP_TIMING
#ifdef PREP_TIMING
	Timer timer;
	int TIMING_TOP = timer.setNew("extractParticlesFromFieldOfView");
	int TIMING_READ_COORD = timer.setNew("readInCoordinateFile");
	int TIMING_BIAS_CORRECT = timer.setNew("biasCorrect");
	int TIMING_EXTCT_FROM_FRAME = timer.setNew("extractParticlesFromOneFrame");
	int TIMING_READ_IMG = timer.setNew("-readImg");
	int TIMING_WINDOW = timer.setNew("-window");
	int TIMING_BOUNDARY = timer.setNew("-checkBoundary");
	int TIMING_PRE_IMG_OPS = timer.setNew("-performPerImageOperations");
	int TIMING_NORMALIZE = timer.setNew("--normalize");
	int TIMING_INV_CONT = timer.setNew("--invert_contrast");
	int TIMING_COMP_STATS = timer.setNew("--computeStats");
	int TIMING_PER_IMG_OP_WRITE = timer.setNew("--write");
	int TIMING_REST = timer.setNew("-rest");
#define TIMING_TIC(id) timer.tic(id)
#define TIMING_TOC(id) timer.toc(id)
#else
#define TIMING_TIC(id)
#define TIMING_TOC(id)
#endif

// =========================================================================
// O(N + M) Exact Aho-Corasick Substring Indexer for --reextract_data_star
// =========================================================================
struct ReextractAhoCorasickIndex
{
	struct AcNode
	{
		std::vector<std::pair<unsigned char, int>> children;
		int fail = 0;
		int dict_link = -1;
		int out_pat = -1;
	};

	long int total_img_rows = 0;
	std::vector<std::string> unique_strs;
	std::vector<std::vector<long int>> unique_rows;
	std::vector<std::vector<int>> pat_matched_uids;
	std::unordered_map<std::string, int> pat_to_id;
	std::vector<int> mic_pat_id;      // per MDmics row: -1 if fn_post empty, else pattern id
	std::vector<long int> mic_counts; // per MDmics row: exact matched particle count

	static int findChild(const AcNode &nd, unsigned char c)
	{
		const size_t n = nd.children.size();
		if (n <= 8)
		{
			for (size_t i = 0; i < n; i++)
				if (nd.children[i].first == c)
					return nd.children[i].second;
			return -1;
		}
		auto it = std::lower_bound(
			nd.children.begin(), nd.children.end(), c,
			[](const std::pair<unsigned char, int> &p, unsigned char key) { return p.first < key; });
		if (it != nd.children.end() && it->first == c)
			return it->second;
		return -1;
	}

	void build(const MetaDataTable &MDmics, const MetaDataTable &MDimg)
	{
		total_img_rows = MDimg.numberOfObjects();
		unique_strs.clear();
		unique_rows.clear();
		pat_matched_uids.clear();
		pat_to_id.clear();

		const long int nr_mics = MDmics.numberOfObjects();
		mic_pat_id.assign(nr_mics, -1);
		mic_counts.assign(nr_mics, 0);

		if (nr_mics <= 0 || total_img_rows <= 0)
			return;

		// Step 1: O(N) grouping of MDimg rows by unique rlnMicrographName
		std::unordered_map<std::string, int> str_to_uid;
		str_to_uid.reserve(static_cast<size_t>(nr_mics) * 2 + 16);
		FileName fn_mic_in_part;
		for (long int r = 0; r < total_img_rows; r++)
		{
			MDimg.getValue(EMDL_MICROGRAPH_NAME, fn_mic_in_part, r);
			const std::string key = fn_mic_in_part;
			auto ins = str_to_uid.emplace(key, static_cast<int>(unique_strs.size()));
			if (ins.second)
			{
				unique_strs.push_back(key);
				unique_rows.emplace_back();
			}
			unique_rows[ins.first->second].push_back(r);
		}

		// Step 2: Deduplicate non-empty fn_post patterns across MDmics (preserving duplicate fn_post mappings)
		std::vector<std::string> patterns;
		std::vector<std::vector<int>> pat_mics;
		std::vector<int> empty_pattern_mics;
		pat_to_id.reserve(static_cast<size_t>(nr_mics) * 2 + 16);

		FileName fn_mic, fn_pre, fn_jobnr, fn_post;
		for (long int imic = 0; imic < nr_mics; imic++)
		{
			MDmics.getValue(EMDL_MICROGRAPH_NAME, fn_mic, imic);
			decomposePipelineFileName(fn_mic, fn_pre, fn_jobnr, fn_post);
			if (fn_post.empty())
			{
				mic_pat_id[imic] = -1;
				empty_pattern_mics.push_back(static_cast<int>(imic));
				continue;
			}
			const std::string pat = fn_post;
			auto ins = pat_to_id.emplace(pat, static_cast<int>(patterns.size()));
			if (ins.second)
			{
				patterns.push_back(pat);
				pat_mics.emplace_back();
			}
			const int pid = ins.first->second;
			mic_pat_id[imic] = pid;
			pat_mics[pid].push_back(static_cast<int>(imic));
		}

		for (int imic : empty_pattern_mics)
			mic_counts[imic] = total_img_rows;

		const int num_pats = static_cast<int>(patterns.size());
		if (num_pats == 0)
			return;

		// Step 3: Build Aho-Corasick trie
		std::vector<AcNode> nodes;
		nodes.reserve(static_cast<size_t>(num_pats) * 24 + 64);
		nodes.emplace_back();

		for (int pid = 0; pid < num_pats; pid++)
		{
			int u = 0;
			const std::string &pat = patterns[pid];
			for (size_t k = 0; k < pat.size(); k++)
			{
				const unsigned char c = static_cast<unsigned char>(pat[k]);
				int nxt = -1;
				for (size_t j = 0; j < nodes[u].children.size(); j++)
				{
					if (nodes[u].children[j].first == c)
					{
						nxt = nodes[u].children[j].second;
						break;
					}
				}
				if (nxt < 0)
				{
					nxt = static_cast<int>(nodes.size());
					nodes[u].children.emplace_back(c, nxt);
					nodes.emplace_back();
				}
				u = nxt;
			}
			nodes[u].out_pat = pid;
		}

		for (size_t u = 0; u < nodes.size(); u++)
		{
			if (nodes[u].children.size() > 1)
			{
				std::sort(nodes[u].children.begin(), nodes[u].children.end(),
					[](const std::pair<unsigned char, int> &a, const std::pair<unsigned char, int> &b) {
						return a.first < b.first;
					});
			}
		}

		int root_next[256];
		for (int c = 0; c < 256; c++) root_next[c] = 0;
		for (const auto &kv : nodes[0].children)
			root_next[kv.first] = kv.second;

		// Step 4: BFS failure links + dictionary suffix links
		std::queue<int> q;
		for (const auto &kv : nodes[0].children)
		{
			const int v = kv.second;
			nodes[v].fail = 0;
			nodes[v].dict_link = -1;
			q.push(v);
		}
		while (!q.empty())
		{
			const int u = q.front();
			q.pop();
			for (const auto &kv : nodes[u].children)
			{
				const unsigned char c = kv.first;
				const int v = kv.second;
				int f = nodes[u].fail;
				while (f != 0 && findChild(nodes[f], c) < 0)
					f = nodes[f].fail;
				const int nxt = (f == 0) ? root_next[c] : findChild(nodes[f], c);
				nodes[v].fail = (nxt >= 0) ? nxt : 0;
				const int fv = nodes[v].fail;
				nodes[v].dict_link = (nodes[fv].out_pat >= 0) ? fv : nodes[fv].dict_link;
				q.push(v);
			}
		}

		// Step 5: Scan every unique MDimg micrograph string once, deduplicating repeated matches
		pat_matched_uids.resize(num_pats);
		std::vector<int> seen_pat(num_pats, -1);
		const int num_u = static_cast<int>(unique_strs.size());
		for (int u = 0; u < num_u; u++)
		{
			const std::string &text = unique_strs[u];
			int state = 0;
			for (size_t k = 0; k < text.size(); k++)
			{
				const unsigned char c = static_cast<unsigned char>(text[k]);
				while (state != 0 && findChild(nodes[state], c) < 0)
					state = nodes[state].fail;
				const int nxt = (state == 0) ? root_next[c] : findChild(nodes[state], c);
				state = (nxt >= 0) ? nxt : 0;

				int hit = (nodes[state].out_pat >= 0) ? state : nodes[state].dict_link;
				while (hit >= 0)
				{
					const int pid = nodes[hit].out_pat;
					if (seen_pat[pid] != u)
					{
						seen_pat[pid] = u;
						pat_matched_uids[pid].push_back(u);
					}
					hit = nodes[hit].dict_link;
				}
			}
		}

		// Populate per-micrograph exact particle counts
		for (int pid = 0; pid < num_pats; pid++)
		{
			long int cnt = 0;
			for (int u : pat_matched_uids[pid])
				cnt += static_cast<long int>(unique_rows[u].size());
			for (int imic : pat_mics[pid])
				mic_counts[imic] = cnt;
		}
	}

	// K-way ascending row merge guaranteeing exact stock MDimg row order
	void collectRowsForPattern(int pid, bool is_empty_pat, std::vector<long int> &out_rows) const
	{
		out_rows.clear();
		if (total_img_rows <= 0)
			return;
		if (is_empty_pat)
		{
			out_rows.resize(total_img_rows);
			for (long int r = 0; r < total_img_rows; r++)
				out_rows[r] = r;
			return;
		}
		if (pid < 0 || pid >= static_cast<int>(pat_matched_uids.size()))
			return;

		const std::vector<int> &uids = pat_matched_uids[pid];
		if (uids.empty())
			return;
		if (uids.size() == 1)
		{
			out_rows = unique_rows[uids[0]];
			return;
		}

		size_t total = 0;
		for (int u : uids)
			total += unique_rows[u].size();
		out_rows.reserve(total);

		struct HeapItem
		{
			long int row;
			size_t list_idx;
			size_t pos;
			bool operator>(const HeapItem &o) const { return row > o.row; }
		};
		std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
		for (size_t k = 0; k < uids.size(); k++)
		{
			const auto &vec = unique_rows[uids[k]];
			if (!vec.empty())
				pq.push(HeapItem{vec[0], k, 0});
		}
		while (!pq.empty())
		{
			HeapItem top = pq.top();
			pq.pop();
			out_rows.push_back(top.row);
			const auto &vec = unique_rows[uids[top.list_idx]];
			if (top.pos + 1 < vec.size())
				pq.push(HeapItem{vec[top.pos + 1], top.list_idx, top.pos + 1});
		}
	}
};

namespace
{

inline bool isNoGpuPreprocessEnvSet()
{
	const char *env = std::getenv("RELION_NO_GPU_PREPROCESS");
	if (env == NULL || env[0] == '\0')
		return false;
	return !(env[0] == '0' && env[1] == '\0');
}

// Precomputed constant circular background mask geometry + plane-fit matrix for 2D boxes
struct BgCircleGeom
{
	int ny = 0;
	int nx = 0;
	int bg_radius = -1;
	long int yinit = 0;
	long int xinit = 0;
	std::vector<int> row_in_lo; // background cols: [0, row_in_lo[y]) and [row_in_hi[y], nx)
	std::vector<int> row_in_hi;
	double D = 0.0, E = 0.0, F = 0.0, G = 0.0, H = 0.0, I_cnt = 0.0, denom = 0.0;
	bool valid = false;

	void build(int _ny, int _nx, int _bg_radius)
	{
		ny = _ny;
		nx = _nx;
		bg_radius = _bg_radius;
		yinit = FIRST_XMIPP_INDEX(ny);
		xinit = FIRST_XMIPP_INDEX(nx);
		const long int bg_r2 = static_cast<long int>(bg_radius) * static_cast<long int>(bg_radius);
		row_in_lo.resize(ny);
		row_in_hi.resize(ny);
		D = E = F = G = H = I_cnt = 0.0;

		for (int y = 0; y < ny; y++)
		{
			const long int i = y + yinit;
			const long int i2 = i * i;
			if (i2 > bg_r2)
			{
				row_in_lo[y] = nx;
				row_in_hi[y] = nx;
			}
			else
			{
				const long int rem = bg_r2 - i2;
				long int jmax = static_cast<long int>(std::floor(std::sqrt(static_cast<double>(rem))));
				while ((jmax + 1) * (jmax + 1) <= rem) jmax++;
				while (jmax > 0 && jmax * jmax > rem) jmax--;
				long int lo = -jmax - xinit;
				long int hi = jmax - xinit + 1;
				if (lo < 0) lo = 0;
				if (lo > nx) lo = nx;
				if (hi < lo) hi = lo;
				if (hi > nx) hi = nx;
				row_in_lo[y] = static_cast<int>(lo);
				row_in_hi[y] = static_cast<int>(hi);
			}

			const double yd = static_cast<double>(i);
			for (int x = 0; x < row_in_lo[y]; x++)
			{
				const double xd = static_cast<double>(x + xinit);
				D += xd * xd;
				E += xd * yd;
				F += xd;
				G += yd * yd;
				H += yd;
				I_cnt += 1.0;
			}
			for (int x = row_in_hi[y]; x < nx; x++)
			{
				const double xd = static_cast<double>(x + xinit);
				D += xd * xd;
				E += xd * yd;
				F += xd;
				G += yd * yd;
				H += yd;
				I_cnt += 1.0;
			}
		}
		denom = F * F * G - 2.0 * E * F * H + D * H * H + E * E * I_cnt - D * G * I_cnt;
		valid = (I_cnt >= 0.9);
	}
};

inline void computeBgAvgStddevCircle2D(
	const double *img,
	const BgCircleGeom &geom,
	double &avg,
	double &stddev)
{
	double sum = 0.0, sum2 = 0.0;
	for (int y = 0; y < geom.ny; y++)
	{
		const double *row = img + static_cast<size_t>(y) * static_cast<size_t>(geom.nx);
		const int lo = geom.row_in_lo[y];
		const int hi = geom.row_in_hi[y];
		for (int x = 0; x < lo; x++)
		{
			const double v = row[x];
			sum += v;
			sum2 += v * v;
		}
		for (int x = hi; x < geom.nx; x++)
		{
			const double v = row[x];
			sum += v;
			sum2 += v * v;
		}
	}
	avg = sum / geom.I_cnt;
	const double var = (sum2 / geom.I_cnt) - (avg * avg);
	stddev = (var > 0.0) ? std::sqrt(var) : 0.0;
}

inline void computeBgAvgStddevHelical2D(
	const double *img,
	int ny,
	int nx,
	double a10,
	double a11,
	double helical_radius_pix,
	double &avg,
	double &stddev)
{
	const long int yinit = FIRST_XMIPP_INDEX(ny);
	const long int xinit = FIRST_XMIPP_INDEX(nx);
	double sum = 0.0, sum2 = 0.0, n = 0.0;
	for (int y = 0; y < ny; y++)
	{
		const double a11_i = a11 * static_cast<double>(y + yinit);
		const double *row = img + static_cast<size_t>(y) * static_cast<size_t>(nx);
		for (int x = 0; x < nx; x++)
		{
			const double yrot = a10 * static_cast<double>(x + xinit) + a11_i;
			if (std::fabs(yrot) > helical_radius_pix)
			{
				const double v = row[x];
				sum += v;
				sum2 += v * v;
				n += 1.0;
			}
		}
	}
	if (n < 0.9)
		REPORT_ERROR("image.cpp::calculateBackgroundAvgStddev(): No pixels in background are found. Radius of helical mask is too large.");
	avg = sum / n;
	const double var = (sum2 / n) - (avg * avg);
	stddev = (var > 0.0) ? std::sqrt(var) : 0.0;
}

inline void fusedPostOpsCircle2D(
	const double *img,
	int ny,
	int nx,
	const BgCircleGeom &geom,
	bool do_normalise,
	bool do_ramp,
	bool do_invert_contrast,
	bool write_float16,
	unsigned char *dst_slice,
	relion_io::MrcsBufferedStackWriter::SliceStats &st_out,
	bool &skip_norm_out)
{
	double pA = 0.0, pB = 0.0, pC = 0.0;
	double avg = 0.0, stddev = 1.0;
	bool skip_norm = false;

	if (do_normalise)
	{
		if (do_ramp)
		{
			double J = 0.0, K = 0.0, L = 0.0;
			for (int y = 0; y < ny; y++)
			{
				const double yd = static_cast<double>(y + geom.yinit);
				const double *row = img + static_cast<size_t>(y) * static_cast<size_t>(nx);
				const int lo = geom.row_in_lo[y];
				const int hi = geom.row_in_hi[y];
				for (int x = 0; x < lo; x++)
				{
					const double xd = static_cast<double>(x + geom.xinit);
					const double z = row[x];
					J += xd * z;
					K += yd * z;
					L += z;
				}
				for (int x = hi; x < nx; x++)
				{
					const double xd = static_cast<double>(x + geom.xinit);
					const double z = row[x];
					J += xd * z;
					K += yd * z;
					L += z;
				}
			}
			pA = (geom.H * geom.H * J - geom.G * geom.I_cnt * J + geom.E * geom.I_cnt * K
			    + geom.F * geom.G * L - geom.H * (geom.F * K + geom.E * L)) / geom.denom;
			pB = (geom.E * geom.I_cnt * J + geom.F * geom.F * K - geom.D * geom.I_cnt * K
			    + geom.D * geom.H * L - geom.F * (geom.H * J + geom.E * L)) / geom.denom;
			pC = (geom.F * geom.G * J - geom.E * geom.H * J - geom.E * geom.F * K
			    + geom.D * geom.H * K + geom.E * geom.E * L - geom.D * geom.G * L) / geom.denom;
		}

		double sum = 0.0, sum2 = 0.0;
		for (int y = 0; y < ny; y++)
		{
			const double pB_i = do_ramp ? (pB * static_cast<double>(y + geom.yinit)) : 0.0;
			const double *row = img + static_cast<size_t>(y) * static_cast<size_t>(nx);
			const int lo = geom.row_in_lo[y];
			const int hi = geom.row_in_hi[y];
			if (do_ramp)
			{
				for (int x = 0; x < lo; x++)
				{
					const double v = row[x] - (pA * static_cast<double>(x + geom.xinit) + pB_i + pC);
					sum += v;
					sum2 += v * v;
				}
				for (int x = hi; x < nx; x++)
				{
					const double v = row[x] - (pA * static_cast<double>(x + geom.xinit) + pB_i + pC);
					sum += v;
					sum2 += v * v;
				}
			}
			else
			{
				for (int x = 0; x < lo; x++)
				{
					const double v = row[x];
					sum += v;
					sum2 += v * v;
				}
				for (int x = hi; x < nx; x++)
				{
					const double v = row[x];
					sum += v;
					sum2 += v * v;
				}
			}
		}

		avg = sum / geom.I_cnt;
		const double var = (sum2 / geom.I_cnt) - (avg * avg);
		stddev = (var > 0.0) ? std::sqrt(var) : 0.0;
		if (stddev < 1e-10)
			skip_norm = true;
	}
	skip_norm_out = skip_norm;

	const size_t npix = static_cast<size_t>(ny) * static_cast<size_t>(nx);
	double mn = std::numeric_limits<double>::max();
	double mx = -std::numeric_limits<double>::max();
	double s1 = 0.0, s2 = 0.0;

	const long int yinit = FIRST_XMIPP_INDEX(ny);
	const long int xinit = FIRST_XMIPP_INDEX(nx);
	uint16_t *dst16 = write_float16 ? reinterpret_cast<uint16_t *>(dst_slice) : NULL;
	float *dst32 = write_float16 ? NULL : reinterpret_cast<float *>(dst_slice);

	for (int y = 0; y < ny; y++)
	{
		const double pB_i = (do_normalise && do_ramp) ? (pB * static_cast<double>(y + yinit)) : 0.0;
		const double *row = img + static_cast<size_t>(y) * static_cast<size_t>(nx);
		const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(nx);
		for (int x = 0; x < nx; x++)
		{
			double v = row[x];
			if (do_normalise)
			{
				if (do_ramp)
					v -= (pA * static_cast<double>(x + xinit) + pB_i + pC);
				if (!skip_norm)
					v = (v - avg) / stddev;
			}
			if (do_invert_contrast)
				v = -v;
			if (v < mn) mn = v;
			if (v > mx) mx = v;
			s1 += v;
			s2 += v * v;
			if (write_float16)
				dst16[row_off + x] = float2half(static_cast<float>(v));
			else
				dst32[row_off + x] = static_cast<float>(v);
		}
	}

	const double inv_n = 1.0 / static_cast<double>(npix);
	const double mean = s1 * inv_n;
	double var = s2 * inv_n - mean * mean;
	if (var < 0.0) var = 0.0;
	st_out.min_val = mn;
	st_out.max_val = mx;
	st_out.sum_val = s1;
	st_out.sum2_val = s2;
	st_out.slice_std = std::sqrt(var);
}

inline void fusedPostOpsHelical2D(
	const double *img,
	int ny,
	int nx,
	double a10,
	double a11,
	double helical_radius_pix,
	bool do_normalise,
	bool do_ramp,
	bool do_invert_contrast,
	bool write_float16,
	unsigned char *dst_slice,
	relion_io::MrcsBufferedStackWriter::SliceStats &st_out,
	bool &skip_norm_out)
{
	const long int yinit = FIRST_XMIPP_INDEX(ny);
	const long int xinit = FIRST_XMIPP_INDEX(nx);
	double pA = 0.0, pB = 0.0, pC = 0.0;
	double avg = 0.0, stddev = 1.0;
	bool skip_norm = false;

	if (do_normalise)
	{
		if (do_ramp)
		{
			double D = 0, E = 0, F = 0, G = 0, H = 0, I_cnt = 0;
			double J = 0, K = 0, L = 0;
			size_t npts = 0;
			for (int y = 0; y < ny; y++)
			{
				const double yd = static_cast<double>(y + yinit);
				const double a11_i = a11 * yd;
				const double *row = img + static_cast<size_t>(y) * static_cast<size_t>(nx);
				for (int x = 0; x < nx; x++)
				{
					const double xd = static_cast<double>(x + xinit);
					if (std::fabs(a10 * xd + a11_i) > helical_radius_pix)
					{
						const double z = row[x];
						D += xd * xd; E += xd * yd; F += xd;
						G += yd * yd; H += yd; I_cnt += 1.0;
						J += xd * z; K += yd * z; L += z;
						npts++;
					}
				}
			}
			if (npts < 5)
				REPORT_ERROR("image.cpp::subtractBackgroundRamp(): Less than 5 pixels in background are found. Radius of helical mask is too large.");
			const double denom = F * F * G - 2.0 * E * F * H + D * H * H + E * E * I_cnt - D * G * I_cnt;
			pA = (H * H * J - G * I_cnt * J + E * I_cnt * K + F * G * L - H * (F * K + E * L)) / denom;
			pB = (E * I_cnt * J + F * F * K - D * I_cnt * K + D * H * L - F * (H * J + E * L)) / denom;
			pC = (F * G * J - E * H * J - E * F * K + D * H * K + E * E * L - D * G * L) / denom;
		}

		double sum = 0.0, sum2 = 0.0, n = 0.0;
		for (int y = 0; y < ny; y++)
		{
			const double yd = static_cast<double>(y + yinit);
			const double a11_i = a11 * yd;
			const double pB_i = do_ramp ? (pB * yd) : 0.0;
			const double *row = img + static_cast<size_t>(y) * static_cast<size_t>(nx);
			for (int x = 0; x < nx; x++)
			{
				const double xd = static_cast<double>(x + xinit);
				if (std::fabs(a10 * xd + a11_i) > helical_radius_pix)
				{
					double v = row[x];
					if (do_ramp)
						v -= (pA * xd + pB_i + pC);
					sum += v;
					sum2 += v * v;
					n += 1.0;
				}
			}
		}
		if (n < 0.9)
			REPORT_ERROR("image.cpp::calculateBackgroundAvgStddev(): No pixels in background are found. Radius of helical mask is too large.");
		avg = sum / n;
		const double var = (sum2 / n) - (avg * avg);
		stddev = (var > 0.0) ? std::sqrt(var) : 0.0;
		if (stddev < 1e-10)
			skip_norm = true;
	}
	skip_norm_out = skip_norm;

	const size_t npix = static_cast<size_t>(ny) * static_cast<size_t>(nx);
	double mn = std::numeric_limits<double>::max();
	double mx = -std::numeric_limits<double>::max();
	double s1 = 0.0, s2 = 0.0;
	uint16_t *dst16 = write_float16 ? reinterpret_cast<uint16_t *>(dst_slice) : NULL;
	float *dst32 = write_float16 ? NULL : reinterpret_cast<float *>(dst_slice);

	for (int y = 0; y < ny; y++)
	{
		const double pB_i = (do_normalise && do_ramp) ? (pB * static_cast<double>(y + yinit)) : 0.0;
		const double *row = img + static_cast<size_t>(y) * static_cast<size_t>(nx);
		const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(nx);
		for (int x = 0; x < nx; x++)
		{
			double v = row[x];
			if (do_normalise)
			{
				if (do_ramp)
					v -= (pA * static_cast<double>(x + xinit) + pB_i + pC);
				if (!skip_norm)
					v = (v - avg) / stddev;
			}
			if (do_invert_contrast)
				v = -v;
			if (v < mn) mn = v;
			if (v > mx) mx = v;
			s1 += v;
			s2 += v * v;
			if (write_float16)
				dst16[row_off + x] = float2half(static_cast<float>(v));
			else
				dst32[row_off + x] = static_cast<float>(v);
		}
	}

	const double inv_n = 1.0 / static_cast<double>(npix);
	const double mean = s1 * inv_n;
	double var = s2 * inv_n - mean * mean;
	if (var < 0.0) var = 0.0;
	st_out.min_val = mn;
	st_out.max_val = mx;
	st_out.sum_val = s1;
	st_out.sum2_val = s2;
	st_out.slice_std = std::sqrt(var);
}

template <typename MicT>
inline double computeMicAvgOmp(const MicT *data, size_t npix, int nr_threads)
{
	if (npix == 0) return 0.0;
	double sum = 0.0;
	const bool use_omp = (nr_threads > 1 && npix >= 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	#pragma omp parallel for schedule(static) reduction(+:sum) num_threads(nr_threads) if(use_omp)
	for (size_t n = 0; n < npix; n++)
		sum += static_cast<double>(data[n]);
	return sum / static_cast<double>(npix);
}

// Fast 2D micrograph cropper: interior row-wise copy (~95%) + exact boundary fill/clamp (~5%)
template <typename MicT>
inline void cropPatchFromMic2D(
	const MicT *mic,
	int nx_mic,
	int ny_mic,
	long int xpos,
	long int ypos,
	int box_size,
	bool fill_with_avg,
	double mic_avg,
	double *out)
{
	const long int half = box_size / 2;
	const long int x0 = xpos - half;
	const long int xF = xpos + half - 1;
	const long int y0 = ypos - half;
	const long int yF = ypos + half - 1;

	// Interior fast path (~95% of particles)
	if (x0 >= 0 && xF < nx_mic && y0 >= 0 && yF < ny_mic)
	{
		for (int y = 0; y < box_size; y++)
		{
			const MicT *src = mic + static_cast<size_t>(y0 + y) * static_cast<size_t>(nx_mic) + static_cast<size_t>(x0);
			double *dst = out + static_cast<size_t>(y) * static_cast<size_t>(box_size);
			if (std::is_same<MicT, double>::value)
			{
				std::memcpy(dst, src, static_cast<size_t>(box_size) * sizeof(double));
			}
			else
			{
				for (int x = 0; x < box_size; x++)
					dst[x] = static_cast<double>(src[x]);
			}
		}
		return;
	}

	if (fill_with_avg)
	{
		// Pre-CTF windowing: out-of-bounds pixels filled with mic_avg (matches Imic.window(..., mic_avg))
		int lx = (x0 < 0) ? static_cast<int>(std::min<long int>(box_size, -x0)) : 0;
		int rx = (x0 + box_size > nx_mic) ? static_cast<int>(std::max<long int>(0, nx_mic - x0)) : box_size;
		if (rx < lx) rx = lx;

		for (int y = 0; y < box_size; y++)
		{
			const long int my = y0 + y;
			double *dst = out + static_cast<size_t>(y) * static_cast<size_t>(box_size);
			if (my < 0 || my >= ny_mic)
			{
				for (int x = 0; x < box_size; x++)
					dst[x] = mic_avg;
			}
			else
			{
				const MicT *srow = mic + static_cast<size_t>(my) * static_cast<size_t>(nx_mic);
				for (int x = 0; x < lx; x++)
					dst[x] = mic_avg;
				for (int x = lx; x < rx; x++)
					dst[x] = static_cast<double>(srow[x0 + x]);
				for (int x = rx; x < box_size; x++)
					dst[x] = mic_avg;
			}
		}
	}
	else
	{
		// Non-CTF direct extraction: exact X-then-Y edge-clamp
		const bool overlaps = (x0 < nx_mic && xF >= 0 && y0 < ny_mic && yF >= 0);
		if (!overlaps)
		{
			const size_t pix = static_cast<size_t>(box_size) * static_cast<size_t>(box_size);
			for (size_t k = 0; k < pix; k++)
				out[k] = mic_avg;
			return;
		}

		int lx = (x0 < 0) ? static_cast<int>(std::min<long int>(box_size, -x0)) : 0;
		int rx = (x0 + box_size > nx_mic) ? static_cast<int>(std::max<long int>(0, nx_mic - x0)) : box_size;
		if (rx < lx) rx = lx;

		for (int y = 0; y < box_size; y++)
		{
			long int my = y0 + y;
			if (my < 0) my = 0;
			else if (my >= ny_mic) my = ny_mic - 1;
			const MicT *srow = mic + static_cast<size_t>(my) * static_cast<size_t>(nx_mic);
			double *dst = out + static_cast<size_t>(y) * static_cast<size_t>(box_size);
			const double left_v = static_cast<double>(srow[0]);
			const double right_v = static_cast<double>(srow[nx_mic - 1]);
			for (int x = 0; x < lx; x++)
				dst[x] = left_v;
			for (int x = lx; x < rx; x++)
				dst[x] = static_cast<double>(srow[x0 + x]);
			for (int x = rx; x < box_size; x++)
				dst[x] = right_v;
		}
	}
}

// Post-CTF crop (ctf_size -> ext_size) + exact X-then-Y edge-clamp
inline void cropAfterCtfAndEdgeClamp2D(
	const double *ctf_buf,
	int ctf_size,
	double *ext_buf,
	int ext_size,
	long int xpos,
	long int ypos,
	int nx_mic,
	int ny_mic)
{
	const int ctf_half = ctf_size / 2;
	const int ext_half = ext_size / 2;
	const long int x0 = xpos - ctf_half;
	const long int xF = xpos + ctf_half - 1;
	const long int y0 = ypos - ctf_half;
	const long int yF = ypos + ctf_half - 1;
	const bool clamp_x = (x0 < 0 || xF >= nx_mic);
	const bool clamp_y = (y0 < 0 || yF >= ny_mic);

	if (!clamp_x && !clamp_y)
	{
		if (ctf_size == ext_size)
		{
			std::memcpy(ext_buf, ctf_buf, static_cast<size_t>(ext_size) * static_cast<size_t>(ext_size) * sizeof(double));
			return;
		}
		if (ctf_size > ext_size)
		{
			const int off = ctf_half - ext_half;
			for (int y = 0; y < ext_size; y++)
			{
				std::memcpy(
					ext_buf + static_cast<size_t>(y) * static_cast<size_t>(ext_size),
					ctf_buf + static_cast<size_t>(y + off) * static_cast<size_t>(ctf_size) + static_cast<size_t>(off),
					static_cast<size_t>(ext_size) * sizeof(double));
			}
			return;
		}
	}

	for (int y = 0; y < ext_size; y++)
	{
		long int i = static_cast<long int>(y - ext_half);
		if (clamp_y)
		{
			if (i + ypos < 0)
				i = -ypos;
			else if (i + ypos >= ny_mic)
				i = static_cast<long int>(ny_mic) - ypos - 1;
		}
		long int sy_ext = i + ext_half;
		if (sy_ext < 0) sy_ext = 0;
		else if (sy_ext >= ext_size) sy_ext = ext_size - 1;
		const long int sy_ctf = (sy_ext - ext_half) + ctf_half;

		double *dst = ext_buf + static_cast<size_t>(y) * static_cast<size_t>(ext_size);
		if (sy_ctf < 0 || sy_ctf >= ctf_size)
		{
			std::memset(dst, 0, static_cast<size_t>(ext_size) * sizeof(double));
			continue;
		}
		const double *srow = ctf_buf + static_cast<size_t>(sy_ctf) * static_cast<size_t>(ctf_size);
		for (int x = 0; x < ext_size; x++)
		{
			long int j = static_cast<long int>(x - ext_half);
			if (clamp_x)
			{
				if (j + xpos < 0)
					j = -xpos;
				else if (j + xpos >= nx_mic)
					j = static_cast<long int>(nx_mic) - xpos - 1;
			}
			long int sx_ext = j + ext_half;
			if (sx_ext < 0) sx_ext = 0;
			else if (sx_ext >= ext_size) sx_ext = ext_size - 1;
			const long int sx_ctf = (sx_ext - ext_half) + ctf_half;
			dst[x] = (sx_ctf >= 0 && sx_ctf < ctf_size) ? srow[sx_ctf] : 0.0;
		}
	}
}

// Pre-planned aligned 2D FFTW Fourier rescale matching resizeMap() / windowFourierTransform() bit-for-bit
inline void rescaleAligned2D(
	double *in_real,
	int in_dim,
	fftw_complex *ft_in,
	fftw_complex *ft_out,
	double *out_real,
	int out_dim,
	fftw_plan plan_r2c,
	fftw_plan plan_c2r)
{
	fftw_execute_dft_r2c(plan_r2c, in_real, ft_in);

	const int in_hx = in_dim / 2 + 1;
	const int out_hx = out_dim / 2 + 1;
	const double inv_n2 = 1.0 / (static_cast<double>(in_dim) * static_cast<double>(in_dim));

	if (out_dim == in_dim)
	{
		const size_t n = static_cast<size_t>(in_dim) * static_cast<size_t>(in_hx);
		for (size_t k = 0; k < n; k++)
		{
			ft_out[k][0] = ft_in[k][0] * inv_n2;
			ft_out[k][1] = ft_in[k][1] * inv_n2;
		}
	}
	else if (out_hx <= in_hx)
	{
		// Downscaling: positive Nyquist at i = out_dim / 2 (i < out_hx)
		for (int i = 0; i < out_dim; i++)
		{
			const int ip = (i < out_hx) ? i : (i - out_dim);
			const int ii = (ip < 0) ? (ip + in_dim) : ip;
			const fftw_complex *src = ft_in + static_cast<size_t>(ii) * static_cast<size_t>(in_hx);
			fftw_complex *dst = ft_out + static_cast<size_t>(i) * static_cast<size_t>(out_hx);
			for (int j = 0; j < out_hx; j++)
			{
				dst[j][0] = src[j][0] * inv_n2;
				dst[j][1] = src[j][1] * inv_n2;
			}
		}
	}
	else
	{
		// Upscaling: zero-pad + circular mask ip^2 + j^2 <= (in_hx - 1)^2
		std::memset(ft_out, 0, static_cast<size_t>(out_dim) * static_cast<size_t>(out_hx) * sizeof(fftw_complex));
		const long long max_r2 = static_cast<long long>(in_hx - 1) * static_cast<long long>(in_hx - 1);
		for (int i = 0; i < in_dim; i++)
		{
			const int ip = (i < in_hx) ? i : (i - in_dim);
			const long long rem = max_r2 - static_cast<long long>(ip) * static_cast<long long>(ip);
			if (rem < 0) continue;
			const int oi = (ip < 0) ? (ip + out_dim) : ip;
			const fftw_complex *src = ft_in + static_cast<size_t>(i) * static_cast<size_t>(in_hx);
			fftw_complex *dst = ft_out + static_cast<size_t>(oi) * static_cast<size_t>(out_hx);
			for (int j = 0; j < in_hx && static_cast<long long>(j) * static_cast<long long>(j) <= rem; j++)
			{
				dst[j][0] = src[j][0] * inv_n2;
				dst[j][1] = src[j][1] * inv_n2;
			}
		}
	}

	fftw_execute_dft_c2r(plan_c2r, ft_out, out_real);
}

// Real-space 2D rewindow matching stock rewindow() (preserving exact src_xinit/src_yinit even after rescale!)
inline void rewindow2D(
	const double *src,
	int src_ny,
	int src_nx,
	long int src_yinit,
	long int src_xinit,
	double *dst,
	int win_size)
{
	const long int win_init = FIRST_XMIPP_INDEX(win_size);
	for (int oy = 0; oy < win_size; oy++)
	{
		const long int sy = (oy + win_init) - src_yinit;
		double *drow = dst + static_cast<size_t>(oy) * static_cast<size_t>(win_size);
		if (sy < 0 || sy >= src_ny)
		{
			std::memset(drow, 0, static_cast<size_t>(win_size) * sizeof(double));
			continue;
		}
		const double *srow = src + static_cast<size_t>(sy) * static_cast<size_t>(src_nx);
		for (int ox = 0; ox < win_size; ox++)
		{
			const long int sx = (ox + win_init) - src_xinit;
			drow[ox] = (sx >= 0 && sx < src_nx) ? srow[sx] : 0.0;
		}
	}
}

inline void writeStarAtomically(const FileName &fn_star, MetaDataTable &MD)
{
	MD.setName("images");
	std::ostringstream oss;
	MD.write(oss);
	if (oss.fail())
		REPORT_ERROR("Preprocessing: failed to serialize STAR metadata for " + fn_star);
	const std::string data = oss.str();
	relion_io::writeBytesAtomically(fn_star, data.data(), data.size());
}

inline void saveJoinedStarBufferedAtomic(
	const FileName &fn_out,
	MetaDataTable &MDpart,
	MetaDataTable &MDopt,
	MetaDataTable &MDgen,
	const std::string &tablename)
{
	static std::atomic<uint64_t> tmp_seq(0);
	std::ostringstream tmp_oss;
	tmp_oss << fn_out << ".tmp." << (long)getpid() << "." << tmp_seq.fetch_add(1, std::memory_order_relaxed);
	const std::string tmp_path = tmp_oss.str();

	std::vector<char> io_buf(4ULL << 20);
	std::ofstream of;
	of.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
	of.open(tmp_path.c_str(), std::ios::out | std::ios::trunc);
	if (!of)
		REPORT_ERROR("Preprocessing::joinAllStarFiles: failed to open " + tmp_path);

	if (MDgen.numberOfObjects() > 0)
	{
		MDgen.setName("general");
		MDgen.write(of);
	}
	MDopt.setName("optics");
	MDopt.write(of);
	MDpart.setName(tablename);
	MDpart.write(of);

	of.flush();
	const bool ok = !of.fail();
	of.close();
	if (!ok || of.fail())
	{
		::unlink(tmp_path.c_str());
		REPORT_ERROR("Preprocessing::joinAllStarFiles: write/close failed on " + tmp_path);
	}
	if (::rename(tmp_path.c_str(), fn_out.c_str()) != 0)
	{
		const int err = errno;
		::unlink(tmp_path.c_str());
		REPORT_ERROR("Preprocessing::joinAllStarFiles: rename failed -> " + fn_out + ": " + std::strerror(err));
	}
}

struct MicStaticMeta
{
	long int imic = 0;
	FileName fn_mic;
	FileName fn_output_img_root;
	FileName fn_star;
	FileName fn_mrcs;
	FileName fn_oristack;
	int optics_group_0based = 0;
	int optics_group_1based = 1;
	RFLOAT angpix = 1.0;
	RFLOAT output_angpix = 1.0;

	bool has_mic_ctf = false;
	CTF mic_ctf;
	RFLOAT mic_ctf_angpix = 1.0;
	bool has_maxres = false;
	RFLOAT maxres = 0.0;
	bool has_fom = false;
	RFLOAT fom = 0.0;
	bool has_beamtilt_x = false;
	RFLOAT beamtilt_x = 0.0;
	bool has_beamtilt_y = false;
	RFLOAT beamtilt_y = 0.0;
	bool has_tilt_class = false;
	int tilt_class = 0;
	bool has_mic_tilt_angle = false;
	RFLOAT mic_tilt_angle = 0.0;
	bool has_mic_tilt_axis = false;
	RFLOAT mic_tilt_axis = 0.0;
	bool has_mic_ice_thickness = false;
	RFLOAT mic_ice_thickness = 0.0;
};

struct ParticleExtractPOD
{
	long int xpos = 0;
	long int ypos = 0;
	RFLOAT tilt_deg = 0.0;
	RFLOAT psi_deg = 0.0;
	double hel_a10 = 0.0;
	double hel_a11 = 1.0;
	bool has_own_ctf = false;
	CTF ctf;
	RFLOAT ctf_angpix = 1.0;
	int ctf_og = 0;
};

inline bool ctfParamsIdentical(const CTF &a, RFLOAT apix_a, int og_a, const CTF &b, RFLOAT apix_b, int og_b)
{
	return og_a == og_b && apix_a == apix_b &&
	       a.DeltafU == b.DeltafU && a.DeltafV == b.DeltafV &&
	       a.azimuthal_angle == b.azimuthal_angle &&
	       a.kV == b.kV && a.Cs == b.Cs && a.Q0 == b.Q0 &&
	       a.Bfac == b.Bfac && a.scale == b.scale &&
	       a.phase_shift == b.phase_shift && a.dose == b.dose;
}

static void warnPremultiplyCtfScaleOnce(int verb)
{
	if (verb <= 0)
		return;
	static std::atomic<bool> warned(false);
	if (!warned.exchange(true))
	{
		std::cerr << "WARNING: --premultiply_ctf detected non-unit _rlnCtfScalefactor values in input particles.\n"
		          << "         Because --premultiply_ctf with normalisation cancels scalar _rlnCtfScalefactor in\n"
		          << "         extracted particles while setting rlnCtfDataAreCtfPremultiplied = 1, _rlnCtfScalefactor\n"
		          << "         is reset to 1.0 in the output STAR file (and forced to 1.0 during CTF premultiplication)\n"
		          << "         to prevent downstream alpha vs alpha^2 corruption. Re-estimate per-particle scales after\n"
		          << "         re-extraction if desired."
		          << std::endl;
	}
}

inline bool isMicrographFloatSafe(int dtype)
{
	return dtype != Int && dtype != UInt && dtype != Long && dtype != Double;
}

// Compute stack header stats from per-slice FP64 SliceStats using RMS_OF_SLICE_STDDEV
inline void reduceStackHeaderStatsRms(
	const std::vector<relion_io::MrcsBufferedStackWriter::SliceStats> &stats,
	int nx,
	int ny,
	double &amin,
	double &amax,
	double &amean,
	double &arms)
{
	amin = 0.0; amax = 0.0; amean = 0.0; arms = 0.0;
	if (stats.empty() || nx <= 0 || ny <= 0)
		return;
	amin = stats[0].min_val;
	amax = stats[0].max_val;
	double g_sum = 0.0;
	double g_sum_std2 = 0.0;
	for (size_t p = 0; p < stats.size(); p++)
	{
		if (stats[p].min_val < amin) amin = stats[p].min_val;
		if (stats[p].max_val > amax) amax = stats[p].max_val;
		g_sum += stats[p].sum_val;
		g_sum_std2 += stats[p].slice_std * stats[p].slice_std;
	}
	const double total_pix = static_cast<double>(stats.size()) * static_cast<double>(nx) * static_cast<double>(ny);
	amean = g_sum / total_pix;
	arms = std::sqrt(g_sum_std2 / static_cast<double>(stats.size()));
}

} // anonymous namespace

Preprocessing::Preprocessing()
	: verb(1),
	  nr_threads(1),
	  do_gpu(false),
	  gpu_ids(""),
	  gpu_dev_id(0),
	  min_free_gpu_bytes(0),
	  is_mpi(false),
	  mpi_rank(0),
	  mpi_size(1),
	  mpi_active_ranks(1),
	  is_idle_mpi_rank(false),
	  mic_xdim_est(0),
	  mic_ydim_est(0),
	  write_float16(false),
	  mic_star_has_ctf(false),
	  data_star_has_ctf(false),
	  keep_ctf_from_micrographs(false),
	  do_phase_flip(false),
	  do_premultiply_ctf(false),
	  do_ctf_intact_first_peak(false),
	  angpix(1.0),
	  output_angpix(1.0),
	  ref_angpix(-1.0),
	  do_extract(false),
	  only_extract_unfinished(false),
	  do_skip_ctf_logfiles(false),
	  join_nr_mics(1),
	  selection_type(0),
	  do_reset_offsets(false),
	  do_recenter(false),
	  recenter_x(0.0),
	  recenter_y(0.0),
	  recenter_z(0.0),
	  dimensionality(2),
	  do_project_3d(false),
	  extract_size(-1),
	  extract_minimum_fom(-999.0),
	  premultiply_ctf_extract_size(-1),
	  extract_bias_x(0.0),
	  extract_bias_y(0.0),
	  do_rescale(false),
	  scale(-1),
	  do_rewindow(false),
	  window(-1),
	  do_normalise(false),
	  do_ramp(true),
	  do_invert_contrast(false),
	  white_dust_stddev(-1.0),
	  black_dust_stddev(-1.0),
	  bg_radius(-1),
	  do_extract_helix(false),
	  do_lines(false),
	  helical_tube_outer_diameter(-1.0),
	  do_startend(false),
	  helical_nr_asu(1),
	  helical_rise(0.0),
	  helical_bimodal_angular_priors(false),
	  helical_cut_into_segments(false)
{}

Preprocessing::~Preprocessing()
{}

void Preprocessing::abortJob(int exit_code)
{
	int mpi_inited = 0;
	MPI_Initialized(&mpi_inited);
	if (mpi_inited)
		MPI_Abort(MPI_COMM_WORLD, exit_code);
	else
		exit(exit_code);
}

void Preprocessing::read(int argc, char **argv, int rank)
{
	mpi_rank = rank;
	parser.setCommandLine(argc, argv);
	int gen_section = parser.addSection("General options");
	fn_star_in = parser.getOption("--i", "The STAR file with all (selected) micrographs to extract particles from", "");
	fn_coord_suffix = parser.getOption("--coord_suffix", "The suffix for the coordinate files, e.g. \"_picked.star\" or \".box\"","");
	fn_coord_dir = parser.getOption("--coord_dir", "The directory where the coordinate files are (default is same as micrographs)", "ASINPUT");
	fn_coord_list = parser.getOption("--coord_list", "Alternative to coord_suffix&dir: provide a 2-column STAR file with micrographs and coordinate files","");
	fn_part_dir = parser.getOption("--part_dir", "Output directory for particle stacks", "Particles/");
	fn_part_star = parser.getOption("--part_star", "Output STAR file with all particles metadata", "");
	fn_pick_star = parser.getOption("--pick_star", "Output STAR file with 2 columns for micrographs and coordinate files", "");
	fn_data = parser.getOption("--reextract_data_star", "A _data.star file from a refinement to re-extract, e.g. with different binning or re-centered (instead of --coord_suffix)", "");
	write_float16  = parser.checkOption("--float16", "Write in half-precision 16 bit floating point numbers (MRC mode 12), instead of 32 bit (MRC mode 0).");
	keep_ctf_from_micrographs  = parser.checkOption("--keep_ctfs_micrographs", "By default, CTFs from fn_data will be kept. Use this flag to keep CTFs from input micrographs STAR file");
	do_reset_offsets = parser.checkOption("--reset_offsets", "reset the origin offsets from the input _data.star file to zero?");
	do_recenter = parser.checkOption("--recenter", "Re-center particle according to rlnOriginX/Y in --reextract_data_star STAR file");
	recenter_x = textToFloat(parser.getOption("--recenter_x", "X-coordinate (in pixel inside the reference) to recenter re-extracted data on", "0."));
	recenter_y = textToFloat(parser.getOption("--recenter_y", "Y-coordinate (in pixel inside the reference) to recenter re-extracted data on", "0."));
	recenter_z = textToFloat(parser.getOption("--recenter_z", "Z-coordinate (in pixel inside the reference) to recenter re-extracted data on", "0."));
	ref_angpix = textToFloat(parser.getOption("--ref_angpix", "Pixel size of the reference used for recentering. -1 uses the pixel size of particles.", "-1"));

	int extract_section = parser.addSection("Particle extraction");
	do_extract = parser.checkOption("--extract", "Extract all particles from the micrographs");
	selection_type = textToInteger(parser.getOption("--selection_type", "Only extract particles with this selection type in the coordinate files (default = extract all)", "0"));
	extract_size = textToInteger(parser.getOption("--extract_size", "Size of the box to extract the particles in (in pixels)", "-1"));
	do_premultiply_ctf = parser.checkOption("--premultiply_ctf", "Premultiply the micrograph/frame with its CTF prior to particle extraction");
	premultiply_ctf_extract_size = textToInteger(parser.getOption("--premultiply_extract_size", "Size of the box to extract the particles in (in pixels) before CTF premultiplication", "-1"));
	if (premultiply_ctf_extract_size < 0)
		premultiply_ctf_extract_size = extract_size;
	do_ctf_intact_first_peak = parser.checkOption("--ctf_intact_first_peak", "When premultiplying with the CTF, leave frequencies intact until the first peak");
	do_phase_flip = parser.checkOption("--phase_flip", "Flip CTF-phases in the micrograph/frame prior to particle extraction");
	extract_bias_x  = textToInteger(parser.getOption("--extract_bias_x", "Bias in X-direction of picked particles (this value in pixels will be added to the coords)", "0"));
	extract_bias_y  = textToInteger(parser.getOption("--extract_bias_y", "Bias in Y-direction of picked particles (this value in pixels will be added to the coords)", "0"));
	only_extract_unfinished = parser.checkOption("--only_do_unfinished", "Extract only particles if the STAR file for that micrograph does not yet exist.");
	extract_minimum_fom = textToFloat(parser.getOption("--minimum_pick_fom", "Minimum value for rlnAutopickFigureOfMerit for particle extraction","-999."));

	int perpart_section = parser.addSection("Particle operations");
	do_project_3d = parser.checkOption("--project3d", "Project sub-tomograms along Z to generate 2D particles");
	scale  = textToInteger(parser.getOption("--scale", "Re-scale the particles to this size (in pixels)", "-1"));
	window  = textToInteger(parser.getOption("--window", "Re-window the particles to this size (in pixels)", "-1"));
	do_normalise = parser.checkOption("--norm", "Normalise the background to average zero and stddev one");
	do_ramp = !parser.checkOption("--no_ramp", "Just subtract the background mean in the normalisation, instead of subtracting a fitted ramping background. ");
	bg_radius = textToInteger(parser.getOption("--bg_radius", "Radius of the circular mask that will be used to define the background area (in pixels)", "-1"));
	white_dust_stddev = textToFloat(parser.getOption("--white_dust", "Sigma-values above which white dust will be removed (negative value means no dust removal)","-1"));
	black_dust_stddev = textToFloat(parser.getOption("--black_dust", "Sigma-values above which black dust will be removed (negative value means no dust removal)","-1"));
	do_invert_contrast = parser.checkOption("--invert_contrast", "Invert the contrast in the input images");
	fn_operate_in = parser.getOption("--operate_on", "Use this option to operate on an input image stack ", "");
	fn_operate_out = parser.getOption("--operate_out", "Output name when operating on an input image stack", "preprocessed.mrcs");

	int helix_section = parser.addSection("Helix extraction");
	do_extract_helix = parser.checkOption("--helix", "Extract helical segments");
	helical_tube_outer_diameter = textToFloat(parser.getOption("--helical_outer_diameter", "Outer diameter of helical tubes in Angstroms (for masks of helical segments)", "-1."));
	do_startend = parser.checkOption("--from_startend", "Extract helical segments from tube start-end coordinates");
	do_lines = parser.checkOption("--from_lines", "Extract helical segments from picked lines");
	helical_nr_asu = textToInteger(parser.getOption("--helical_nr_asu", "Number of helical asymmetrical units", "1"));
	helical_rise = textToFloat(parser.getOption("--helical_rise", "Helical rise (in Angstroms)", "0."));
	helical_bimodal_angular_priors = parser.checkOption("--helical_bimodal_angular_priors", "Add bimodal angular priors for helical segments");
	helical_cut_into_segments = parser.checkOption("--helical_cut_into_segments", "Cut helical tubes into segments");

	int perf_section = parser.addSection("Threading & GPU options");
	nr_threads = textToInteger(parser.getOption("--j", "Number of CPU OpenMP threads per process for particle extraction and operations", "1"));
	if (nr_threads < 1)
		nr_threads = 1;
	do_gpu = parser.checkOption("--gpu", "Opt-in exact-FP64 GPU acceleration for 2D FFT-heavy extraction/rescaling (optional device ids: \"\", \"0\", \"0:1\")");
	gpu_ids = parser.getOption("--gpu", "Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "");
	double raw_free_gpu_mb = textToDouble(parser.getOption("--free_gpu_memory", "GPU device memory (in Mb) to leave free after allocation.", "0"));
	if (!std::isfinite(raw_free_gpu_mb) || raw_free_gpu_mb < 0.0 || raw_free_gpu_mb > 1e12)
		REPORT_ERROR("Preprocessing::read ERROR: Invalid --free_gpu_memory value.");
	min_free_gpu_bytes = static_cast<size_t>(raw_free_gpu_mb * 1024.0 * 1024.0);

	// Initialise verb for non-parallel execution
	verb = 1;
}

void Preprocessing::usage()
{
	parser.writeUsage(std::cout);
}

void Preprocessing::buildReextractIndex()
{
	if (fn_data == "" || MDmics.numberOfObjects() <= 0)
		return;
	auto idx = std::make_shared<ReextractAhoCorasickIndex>();
	idx->build(MDmics, MDimg);
	reextract_index = idx;
}

long int Preprocessing::getReextractParticleCount(long int imic) const
{
	if (!reextract_index || imic < 0 || imic >= static_cast<long int>(reextract_index->mic_counts.size()))
		return 0;
	return reextract_index->mic_counts[imic];
}

void Preprocessing::initialise()
{
	// Check for errors in the command-line option
	if (parser.checkForErrors())
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");

	if (!do_extract && fn_operate_in == "")
		REPORT_ERROR("Provide either --extract or --operate_on");

	// Initialize OpenMP + FFTW thread configuration cleanly
	relionInitCpuThreading(nr_threads);

	// Make sure the output directory name ends with a '/'
	if (!fn_part_dir.empty() && fn_part_dir[fn_part_dir.length() - 1] != '/')
		fn_part_dir += "/";

	// Idle MPI ranks (rank >= max_mpi_nodes) skip MDmics/fn_data parsing, CTF validation, and GPU probing,
	// while still participating cleanly in MPI_Comm_split and MPI_Barrier in PreprocessingMpi::runExtractParticles().
	if (do_extract && is_idle_mpi_rank)
	{
		do_gpu = false;
		return;
	}

	// Set up which coordinate files to extract particles from (or to join STAR file for)
	if (do_extract)
	{
		if (verb > 0)
		{
			if (fn_star_in == "")
				REPORT_ERROR("Preprocessing::initialise ERROR: please provide --i with list of micrographs to extract particles from");

			int c = 0;
			if (fn_data != "") c++;
			if (fn_coord_suffix != "") c++;
			if (fn_coord_list != "") c++;
			if (c != 1)
				REPORT_ERROR("Preprocessing::initialise ERROR: please provide (only) one of these three options: --reextract_data_star, --coord_suffix & --coord_list ");

			if (extract_size < 0)
				REPORT_ERROR("Preprocessing::initialise ERROR: please provide the size of the box to extract particle using --extract_size ");

			if (extract_size % 2 != 0)
				REPORT_ERROR("Preprocessing::initialise ERROR: only extracting to even-sized images is allowed in RELION...");
		}

		// Read in the micrographs STAR file
		ObservationModel::loadSafely(fn_star_in, obsModelMic, MDmics, "micrographs", verb);

		if (!MDmics.containsLabel(EMDL_MICROGRAPH_NAME))
			REPORT_ERROR("Preprocessing::initialise ERROR: Input micrograph STAR file has no rlnMicrographName column!");

		if (!obsModelMic.opticsMdt.containsLabel(EMDL_MICROGRAPH_PIXEL_SIZE))
			REPORT_ERROR("Preprocessing::initialise ERROR: Input micrograph STAR file has no rlnMicrographPixelSize column!");

		// Get the dimensionality (and estimated dimensions) of the micrographs
		dimensionality = 2;
		mic_xdim_est = 0;
		mic_ydim_est = 0;
		if (MDmics.numberOfObjects() > 0)
		{
			Image<RFLOAT> Imic;
			FileName fn_mic;
			int xdim, ydim, zdim;
			long int ndim;
			MDmics.goToObject(0);
			MDmics.getValue(EMDL_MICROGRAPH_NAME, fn_mic);
			Imic.read(fn_mic, false, -1, false);
			Imic.getDimensions(xdim, ydim, zdim, ndim);
			dimensionality = (zdim > 1) ? 3 : 2;
			mic_xdim_est = xdim;
			mic_ydim_est = ydim;
		}

		if ((do_phase_flip || do_premultiply_ctf) && !MDmics.containsLabel(EMDL_CTF_DEFOCUSU))
			REPORT_ERROR("Preprocessing::initialise ERROR: No CTF information found in the input micrograph STAR-file");

		mic_star_has_ctf = MDmics.containsLabel(EMDL_CTF_DEFOCUSU);

		micname2coordname.clear();
		if (fn_data != "")
		{
			if (verb > 0)
			{
				std::cout << " + Re-extracting particles based on coordinates from input _data.star file " << std::endl;
				std::cout << " + " << fn_data << std::endl;
			}
			ObservationModel::loadSafely(fn_data, obsModelPart, MDimg, "particles", verb);
			data_star_has_ctf = MDimg.containsLabel(EMDL_CTF_DEFOCUSU);

			if (do_recenter && ref_angpix <= 0)
			{
				if (!obsModelPart.allPixelSizesIdentical())
					REPORT_ERROR("The pixel sizes in the particle STAR file are not identical. Please specify the pixel size of the reference for re-centering as --ref_angpix.");
			}

			if (do_recenter && verb > 0)
			{
				std::cout << " + And re-centering particles based on refined coordinates in the _data.star file." << std::endl;
				if (fabs(recenter_x) > 0. || fabs(recenter_y) > 0. || fabs(recenter_z) > 0.)
				{
					if (ref_angpix > 0)
						std::cout << "   This uses " << ref_angpix << " A/px to convert the recentering coordinate from pixels to Angstrom." << std::endl;
					else
						std::cout << "   This assumes the particle pixel size is the same as the reference pixel size.\n   If this is not the case, please specify --ref_angpix." << std::endl;
				}
			}

			// Build O(N + M) Aho-Corasick index once for re-extraction + LPT MPI load balancing
			buildReextractIndex();
		}
		else
		{
			data_star_has_ctf = false;

			// Either get coordinate filenames from coord_list, or from the fn_coord_suffix
			if (fn_coord_list != "")
			{
				MetaDataTable MDhead;
				if (MDhead.read(fn_coord_list, "general"))
				{
					MDhead.getValue(EMDL_MICROGRAPH_PICKTYPE, picktype);
					if (picktype == "particles")
					{
						if (do_startend || do_lines)
							std::cerr << "WARNING: coordinate file states these are particles, ignoring --from_startend or --from_lines " << std::endl;
						do_startend = do_lines = false;
					}
					else if (picktype == "startend")
					{
						if (do_lines)
							std::cerr << "WARNING: coordinate file states these are startend, ignoring --from_lines " << std::endl;
						do_startend = true;
						do_lines = false;
					}
					else if (picktype == "lines")
					{
						if (do_startend)
							std::cerr << "WARNING: coordinate file states these are lines, ignoring --from_startend " << std::endl;
						do_startend = false;
						do_lines = true;
					}
					else
					{
						REPORT_ERROR("ERROR: unrecognised micrograph picktype from the general table of the coordinate file");
					}
				}
				MetaDataTable MDcoords;
				MDcoords.read(fn_coord_list, "coordinate_files");
				FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDcoords)
				{
					FileName fn_mic, fn_coord;
					MDcoords.getValue(EMDL_MICROGRAPH_NAME, fn_mic);
					MDcoords.getValue(EMDL_MICROGRAPH_COORDINATES, fn_coord);
					micname2coordname[fn_mic] = fn_coord;
				}
			}
			else
			{
				// Make sure the coordinate file directory names end with a '/'
				if (fn_coord_dir != "ASINPUT" && !fn_coord_dir.empty() && fn_coord_dir[fn_coord_dir.length() - 1] != '/')
					fn_coord_dir += "/";

				FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDmics)
				{
					FileName fn_mic, fn_pre, fn_jobnr, fn_post;
					MDmics.getValue(EMDL_MICROGRAPH_NAME, fn_mic);
					decomposePipelineFileName(fn_mic, fn_pre, fn_jobnr, fn_post);
					FileName fn_coord = fn_coord_dir + fn_post.withoutExtension() + fn_coord_suffix;
					micname2coordname[fn_mic] = fn_coord;
				}
			}

			// Loop over all micrographs in the input STAR file and warn if coordinate file or micrograph file do not exist
			if (verb > 0 && fn_data == "")
			{
				FileName fn_mic;
				FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDmics)
				{
					MDmics.getValue(EMDL_MICROGRAPH_NAME, fn_mic);
					FileName fn_coord = micname2coordname[fn_mic];
					if (fn_coord != "" && !exists(fn_coord) && verb > 0)
						std::cerr << "Warning: coordinate file " << fn_coord << " does not exist..." << std::endl;
					if (!exists(fn_mic) && verb > 0)
						std::cerr << "Warning: micrograph file " << fn_mic << " does not exist..." << std::endl;
				}
			}
		}

		if (do_phase_flip || do_premultiply_ctf)
		{
			if (!(mic_star_has_ctf || data_star_has_ctf))
			{
				REPORT_ERROR("Preprocessing:: ERROR: cannot phase flip or premultiply CTF without input CTF parameters in the micrograph or data STAR file");
			}
		}
	}

	if (do_extract || fn_operate_in != "")
	{
		// Check whether to do re-scaling
		do_rescale = (scale > 0);
		if (do_rescale && scale % 2 != 0)
		{
			scale++;
			std::cerr << " Warning: only re-scaling to even-sized images is allowed in RELION, setting scale to: " << scale << std::endl;
		}

		// Check whether to do re-windowing
		do_rewindow = (window > 0);
		if (do_rewindow && window % 2 != 0)
		{
			window++;
			std::cerr << " Warning: only re-windowing to even-sized images is allowed in RELION, setting window to: " << window << std::endl;
		}

		// Check for bg_radius in case of normalisation
		if (do_normalise && bg_radius < 0)
			REPORT_ERROR("ERROR: please provide a radius for a circle that defines the background area when normalising...");

		// Extract helical segments
		if (do_extract_helix)
		{
			if ((!do_extract) || (fn_operate_in != ""))
				REPORT_ERROR("ERROR: cannot perform operations on helical segments other than extraction");
			if ((do_normalise) && (helical_tube_outer_diameter < 0))
				REPORT_ERROR("ERROR: please provide a tube radius that defines the background area when normalising helical segments...");
		}
	}

	// Resolve opt-in GPU device ONLY when --gpu was explicitly passed AND eligible!
	// Check RELION_NO_GPU_PREPROCESS BEFORE any CUDA runtime/driver call!
	gpu_dev_id = 0;
	if (do_gpu)
	{
		if (isNoGpuPreprocessEnvSet())
		{
			do_gpu = false;
		}
		else
		{
			const bool eligible_extract = do_extract && (dimensionality == 2) && !do_extract_helix
			                            && (do_rescale || do_phase_flip || do_premultiply_ctf);
			const bool eligible_operate = (!do_extract && fn_operate_in != "") && do_rescale;
			if (!eligible_extract && !eligible_operate)
			{
				// Non-FFT I/O-bound full-res extraction, helical, or 3D subtomograms stay on CPU --j (zero CUDA calls!)
				do_gpu = false;
			}
			else
			{
#ifdef _CUDA_ENABLED
				std::vector<int> devs;
				const std::string resolved_spec = gpu_ids.empty() ? std::string("default") : gpu_ids;
				if (!cudaResolveGpuDevices(resolved_spec, devs) || devs.empty())
				{
					if (verb > 0)
						std::cerr << " + WARNING: No usable CUDA devices found for --gpu; falling back to CPU (--j " << nr_threads << ")." << std::endl;
					do_gpu = false;
				}
				else
				{
					gpu_dev_id = devs[static_cast<size_t>(std::max(0, mpi_rank)) % devs.size()];
				}
#else
				if (verb > 0)
					std::cerr << " + WARNING: RELION was compiled without CUDA - ignoring --gpu and running on CPU." << std::endl;
				do_gpu = false;
#endif
			}
		}
	}
}

void Preprocessing::run()
{
	if (do_extract)
	{
		runExtractParticles();
	}
	else if (fn_operate_in != "")
	{
		runOperateOnInputFile();
	}

	if (verb > 0)
		std::cout << " Done preprocessing!" << std::endl;

#ifdef PREP_TIMING
	timer.printTimes(false);
#endif
}

void Preprocessing::joinAllStarFiles()
{
	const long int nr_mics = MDmics.numberOfObjects();
	std::cout << std::endl << " Joining metadata of all particles from " << nr_mics << " micrographs in one STAR file..." << std::endl;

	std::vector<FileName> fn_mics_list(nr_mics);
	std::vector<FileName> fn_stars(nr_mics);
	for (long int imic = 0; imic < nr_mics; imic++)
	{
		MDmics.getValue(EMDL_MICROGRAPH_NAME, fn_mics_list[imic], imic);
		fn_stars[imic] = getOutputFileNameRoot(fn_mics_list[imic]) + "_extract.star";
	}

	std::vector<uint8_t> star_present(nr_mics, 0);
	std::vector<MetaDataTable> per_mic_mdts(nr_mics);

	const bool can_use_ram_cache = (!is_mpi && static_cast<long int>(has_cached_mic_mdt.size()) == nr_mics
	                                && static_cast<long int>(cached_mic_mdts.size()) == nr_mics);

	// Read any non-cached _extract.star files (all of them in MPI, or only --only_do_unfinished skipped ones in non-MPI)
	// in parallel using bounded I/O threads (min(4, nr_threads)) into indexed vector<MetaDataTable>(nr_mics).
	const int io_threads = std::min(4, std::max(1, nr_threads));
	const bool parallel_io = (io_threads > 1 && nr_mics >= 4 && (!can_use_ram_cache || only_extract_unfinished));
	std::exception_ptr io_err = nullptr;
	std::mutex err_mtx;

	#pragma omp parallel for num_threads(io_threads) schedule(dynamic, 4) if(parallel_io)
	for (long int imic = 0; imic < nr_mics; imic++)
	{
		if (io_err != nullptr) continue;
		try
		{
			if (can_use_ram_cache && has_cached_mic_mdt[imic])
			{
				star_present[imic] = 1;
			}
			else if (exists(fn_stars[imic]))
			{
				star_present[imic] = 1;
				if (fn_part_star != "")
					per_mic_mdts[imic].read(fn_stars[imic]);
			}
		}
		catch (...)
		{
			std::lock_guard<std::mutex> lk(err_mtx);
			if (!io_err) io_err = std::current_exception();
		}
	}
	if (io_err)
		std::rethrow_exception(io_err);

	// Merge in exact imic order (0 .. nr_mics - 1) with single upfront MDout.reserve(total_particles)
	MetaDataTable MDout, MDpick;
	size_t total_particles = 0;
	if (fn_part_star != "")
	{
		for (long int imic = 0; imic < nr_mics; imic++)
		{
			if (!star_present[imic]) continue;
			if (can_use_ram_cache && has_cached_mic_mdt[imic])
				total_particles += static_cast<size_t>(cached_mic_mdts[imic].numberOfObjects());
			else
				total_particles += static_cast<size_t>(per_mic_mdts[imic].numberOfObjects());
		}
		if (total_particles > 0)
			MDout.reserve(total_particles);
	}

	for (long int imic = 0; imic < nr_mics; imic++)
	{
		if (!star_present[imic])
			continue;

		if (fn_pick_star != "")
		{
			MDpick.addObject();
			MDpick.setValue(EMDL_MICROGRAPH_NAME, fn_mics_list[imic]);
			MDpick.setValue(EMDL_MICROGRAPH_COORDINATES, fn_stars[imic]);
		}

		if (fn_part_star != "")
		{
			MetaDataTable &MDonestack = (can_use_ram_cache && has_cached_mic_mdt[imic])
				? cached_mic_mdts[imic]
				: per_mic_mdts[imic];

			if (MDout.numberOfObjects() > 0 && !MetaDataTable::compareLabels(MDout, MDonestack))
			{
				std::cout << "The STAR file " << fn_stars[imic] << " contains a column not present in others. Missing values will be filled by default values (0 or empty string)" << std::endl;
				MDout.addMissingLabels(&MDonestack);
				MDonestack.addMissingLabels(&MDout);
			}
			MDout.append(MDonestack);
			MDonestack.clear();
		}
	}
	cached_mic_mdts.clear();
	has_cached_mic_mdt.clear();

	// Write out the pick.star file
	if (fn_pick_star != "")
	{
		MDpick.setName("coordinate_files");
		std::ostringstream oss;
		MDpick.write(oss);
		if (oss.fail())
			REPORT_ERROR("Preprocessing::joinAllStarFiles: failed to serialize " + fn_pick_star);
		const std::string s = oss.str();
		relion_io::writeBytesAtomically(fn_pick_star, s.data(), s.size());
	}

	// Write out the joined star files
	if (fn_part_star != "")
	{
		int og;
		// Get pixel size in original micrograph from obsModelMic, as this may no longer be present in obsModelPart
		std::map<std::string, RFLOAT> optics_group_mic_angpix;
		if (fn_data != "")
		{
			std::string optgroup_name;
			RFLOAT mic_angpix;
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(obsModelMic.opticsMdt)
			{
				obsModelMic.opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, mic_angpix);
				obsModelMic.opticsMdt.getValue(EMDL_IMAGE_OPTICS_GROUP_NAME, optgroup_name);
				optics_group_mic_angpix.insert(std::make_pair(optgroup_name, mic_angpix));
			}
		}

		ObservationModel *myOutObsModel = (fn_data == "" || keep_ctf_from_micrographs) ? &obsModelMic : &obsModelPart;
		RFLOAT my_angpix;
		std::string optgroup_name;

		std::set<std::string> isOgPresent;
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDout)
		{
			og = myOutObsModel->getOpticsGroup(MDout);
			myOutObsModel->opticsMdt.getValue(EMDL_IMAGE_OPTICS_GROUP_NAME, optgroup_name, og);
			isOgPresent.insert(optgroup_name);
		}

		// Set the (possibly rescaled) output_angpix and the output image size in the opticsMdt
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(myOutObsModel->opticsMdt)
		{
			if (fn_data == "")
			{
				obsModelMic.opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, my_angpix);
			}
			else
			{
				myOutObsModel->opticsMdt.getValue(EMDL_IMAGE_OPTICS_GROUP_NAME, optgroup_name);
				if (optics_group_mic_angpix.count(optgroup_name) == 0)
				{
					if (isOgPresent.count(optgroup_name) != 0)
					{
						REPORT_ERROR("ERROR: optics group \"" + optgroup_name + "\" does not exist in micrograph STAR file...");
					}
					else
					{
						my_angpix = -1; // mark for deletion
					}
				}
				else
				{
					my_angpix = optics_group_mic_angpix[optgroup_name];
				}
			}

			if (do_rescale)
				my_angpix *= (RFLOAT)extract_size / (RFLOAT)scale;
			myOutObsModel->opticsMdt.setValue(EMDL_IMAGE_PIXEL_SIZE, my_angpix);

			if (do_rewindow) myOutObsModel->opticsMdt.setValue(EMDL_IMAGE_SIZE, window);
			else if (do_rescale) myOutObsModel->opticsMdt.setValue(EMDL_IMAGE_SIZE, scale);
			else myOutObsModel->opticsMdt.setValue(EMDL_IMAGE_SIZE, extract_size);

			myOutObsModel->opticsMdt.setValue(EMDL_IMAGE_DIMENSIONALITY, dimensionality);

			if (do_premultiply_ctf)
			{
				myOutObsModel->opticsMdt.setValue(EMDL_OPTIMISER_DATA_ARE_CTF_PREMULTIPLIED, true);
				if (myOutObsModel->opticsMdt.containsLabel(EMDL_CTF_SCALEFACTOR))
				{
					RFLOAT og_sc = 1.0;
					if (myOutObsModel->opticsMdt.getValue(EMDL_CTF_SCALEFACTOR, og_sc))
					{
						if (std::fabs(static_cast<double>(og_sc) - 1.0) > 1e-4)
							warnPremultiplyCtfScaleOnce(verb);
						if (og_sc != 1.0)
							myOutObsModel->opticsMdt.setValue(EMDL_CTF_SCALEFACTOR, static_cast<RFLOAT>(1.0));
					}
				}
			}
			else
				myOutObsModel->opticsMdt.setValue(EMDL_OPTIMISER_DATA_ARE_CTF_PREMULTIPLIED, false);

			int igroup;
			myOutObsModel->opticsMdt.getValue(EMDL_IMAGE_OPTICS_GROUP, igroup);
			if (my_angpix < 0)
				std::cerr << "optics group \"" + optgroup_name + "\" will be removed because no extracted particle belong to it." << std::endl;
			else
				std::cout << " The pixel size of the extracted particles in optics group " << igroup << " is " << my_angpix << " Angstrom/pixel." << std::endl;
		}

		if (fn_data == "")
		{
			myOutObsModel->opticsMdt.deactivateLabel(EMDL_MICROGRAPH_PIXEL_SIZE);
		}

		// Remove absent optics groups; After this, NOTHING should be done except for saving.
		og = 0;
		while (og < myOutObsModel->opticsMdt.numberOfObjects())
		{
			RFLOAT og_angpix;
			myOutObsModel->opticsMdt.getValue(EMDL_IMAGE_PIXEL_SIZE, og_angpix, og);
			if (og_angpix < 0)
				myOutObsModel->opticsMdt.removeObject(og);
			else
				og++;
		}

		// Don't drag the new rlnParticleSelectionType along the entire processing workflow...
		MDout.deactivateLabel(EMDL_PARTICLE_SELECTION_TYPE);

		saveJoinedStarBufferedAtomic(fn_part_star, MDout, myOutObsModel->opticsMdt, myOutObsModel->generalMdt, "particles");
		std::cout << " Written out STAR file with " << MDout.numberOfObjects() << " particles in " << fn_part_star << std::endl;
	}
}

void Preprocessing::runExtractParticles()
{
	const long int nr_mics = MDmics.numberOfObjects();

	// Create unique output directories upfront cleanly
	{
		std::unordered_set<std::string> created_dirs;
		FileName fn_mic;
		for (long int imic = 0; imic < nr_mics; imic++)
		{
			MDmics.getValue(EMDL_MICROGRAPH_NAME, fn_mic, imic);
			FileName fn_dir = getOutputFileNameRoot(fn_mic).beforeLastOf("/");
			if (!fn_dir.empty() && created_dirs.insert(fn_dir).second && !exists(fn_dir))
				mktree(fn_dir);
		}
	}

	std::vector<long int> todo_mics;
	todo_mics.reserve(nr_mics);
	std::vector<uint8_t> mic_used(nr_mics, 0);

	if (only_extract_unfinished)
	{
		FileName fn_mic;
		for (long int imic = 0; imic < nr_mics; imic++)
		{
			MDmics.getValue(EMDL_MICROGRAPH_NAME, fn_mic, imic);
			const FileName fn_star = getOutputFileNameRoot(fn_mic) + "_extract.star";
			if (exists(fn_star))
				mic_used[imic] = 1;
			else
				todo_mics.push_back(imic);
		}
	}
	else
	{
		for (long int imic = 0; imic < nr_mics; imic++)
			todo_mics.push_back(imic);
	}

	if (verb > 0)
	{
		std::cout << " Extracting particles from " << nr_mics << " micrographs ..." << std::endl;
		init_progress_bar(nr_mics);
	}

	cached_mic_mdts.clear();
	cached_mic_mdts.resize(nr_mics);
	has_cached_mic_mdt.assign(nr_mics, 0);

	extractAssignedMicrographs(todo_mics, /*retain_mdts_in_ram=*/true, &mic_used, /*show_progress=*/(verb > 0));

	// Compact MDmics and cached_mic_mdts to keep only used micrographs (exact stock behavior)
	MetaDataTable MDoutMics;
	std::vector<MetaDataTable> compacted_mdts;
	std::vector<uint8_t> compacted_has;
	compacted_mdts.reserve(nr_mics);
	compacted_has.reserve(nr_mics);
	for (long int imic = 0; imic < nr_mics; imic++)
	{
		if (mic_used[imic])
		{
			MDoutMics.addObject(MDmics.getObject(imic));
			compacted_mdts.push_back(std::move(cached_mic_mdts[imic]));
			compacted_has.push_back(has_cached_mic_mdt[imic]);
		}
	}
	MDmics = MDoutMics;
	cached_mic_mdts = std::move(compacted_mdts);
	has_cached_mic_mdt = std::move(compacted_has);

	// Fixed stock bug (was progress_bar(fn_coords.size()) which was 0!)
	if (verb > 0)
		progress_bar(nr_mics);

	// Now combine all metadata in a single STAR file
	joinAllStarFiles();
}

void Preprocessing::extractAssignedMicrographs(
	const std::vector<long int> &mic_indices,
	bool retain_mdts_in_ram,
	std::vector<uint8_t> *out_mic_used,
	bool show_progress)
{
	const size_t nr_todo = mic_indices.size();
	if (nr_todo == 0)
		return;

	const int my_extract_size = (do_phase_flip || do_premultiply_ctf) ? premultiply_ctf_extract_size : extract_size;
	const int post_rescale_size = do_rescale ? scale : extract_size;
	const int out_size = do_rewindow ? window : post_rescale_size;
	const bool do_ctf = (do_phase_flip || do_premultiply_ctf);
	const bool has_dust = do_normalise && (white_dust_stddev > 0.0 || black_dust_stddev > 0.0);

	// Pre-extract per-micrograph metadata from MDmics on main thread so background threads never touch MDmics
	std::vector<MicStaticMeta> jobs(nr_todo);
	const bool mics_has_maxres = MDmics.containsLabel(EMDL_CTF_MAXRES);
	const bool mics_has_fom = MDmics.containsLabel(EMDL_CTF_FOM);
	const bool mics_has_btx = MDmics.containsLabel(EMDL_IMAGE_BEAMTILT_X);
	const bool mics_has_bty = MDmics.containsLabel(EMDL_IMAGE_BEAMTILT_Y);
	const bool mics_has_tiltclass = MDmics.containsLabel(EMDL_PARTICLE_BEAM_TILT_CLASS);
	const bool mics_has_tilt_angle = MDmics.containsLabel(EMDL_MICROGRAPH_TILT_ANGLE);
	const bool mics_has_tilt_axis = MDmics.containsLabel(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION);
	const bool mics_has_ice_thickness = MDmics.containsLabel(EMDL_MICROGRAPH_ICE_THICKNESS);

	// Single-threaded pre-warming of ObservationModel boxSize and gammaOffset caches before OpenMP/threads/GPU
	if (do_ctf)
	{
		for (int og = 0; og < obsModelMic.numberOfOpticsGroups(); og++)
		{
			obsModelMic.setBoxSize(og, my_extract_size);
			if (obsModelMic.hasEvenZernike)
				(void)obsModelMic.getGammaOffset(og, my_extract_size);
		}
		if (fn_data != "")
		{
			for (int og = 0; og < obsModelPart.numberOfOpticsGroups(); og++)
			{
				obsModelPart.setBoxSize(og, my_extract_size);
				if (obsModelPart.hasEvenZernike)
					(void)obsModelPart.getGammaOffset(og, my_extract_size);
			}
		}
	}

	for (size_t idx = 0; idx < nr_todo; idx++)
	{
		const long int imic = mic_indices[idx];
		MicStaticMeta &m = jobs[idx];
		m.imic = imic;
		MDmics.getValue(EMDL_MICROGRAPH_NAME, m.fn_mic, imic);
		FileName fn_pre, fn_jobnr, fn_post;
		decomposePipelineFileName(m.fn_mic, fn_pre, fn_jobnr, fn_post);
		m.fn_output_img_root = fn_part_dir + fn_post.withoutExtension();
		m.fn_star = m.fn_output_img_root + "_extract.star";
		m.fn_mrcs = m.fn_output_img_root + ".mrcs";
		m.fn_oristack = fn_post.withoutExtension() + "_extract.mrcs";

		m.optics_group_0based = obsModelMic.getOpticsGroup(MDmics, imic);
		m.optics_group_1based = m.optics_group_0based + 1;
		MDmics.getValue(EMDL_IMAGE_OPTICS_GROUP, m.optics_group_1based, imic);
		m.angpix = obsModelMic.getPixelSize(m.optics_group_0based);
		m.output_angpix = m.angpix;
		if (do_rescale)
			m.output_angpix *= static_cast<RFLOAT>(extract_size) / static_cast<RFLOAT>(scale);

		if (mic_star_has_ctf || keep_ctf_from_micrographs)
		{
			m.has_mic_ctf = true;
			m.mic_ctf.readByGroup(MDmics, &obsModelMic, imic);
			m.mic_ctf_angpix = m.angpix;
			obsModelMic.opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, m.mic_ctf_angpix, m.optics_group_0based);
		}
		if (mic_star_has_ctf)
		{
			if (mics_has_maxres)
			{
				m.has_maxres = true;
				MDmics.getValue(EMDL_CTF_MAXRES, m.maxres, imic);
			}
			if (mics_has_fom)
			{
				m.has_fom = true;
				MDmics.getValue(EMDL_CTF_FOM, m.fom, imic);
			}
			if (mics_has_btx)
			{
				m.has_beamtilt_x = true;
				MDmics.getValue(EMDL_IMAGE_BEAMTILT_X, m.beamtilt_x, imic);
			}
			if (mics_has_bty)
			{
				m.has_beamtilt_y = true;
				MDmics.getValue(EMDL_IMAGE_BEAMTILT_Y, m.beamtilt_y, imic);
			}
			if (mics_has_tiltclass)
			{
				m.has_tilt_class = true;
				MDmics.getValue(EMDL_PARTICLE_BEAM_TILT_CLASS, m.tilt_class, imic);
			}
		}
		if (mics_has_tilt_angle && MDmics.getValue(EMDL_MICROGRAPH_TILT_ANGLE, m.mic_tilt_angle, imic))
		{
			m.has_mic_tilt_angle = true;
		}
		if (mics_has_tilt_axis && MDmics.getValue(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION, m.mic_tilt_axis, imic))
		{
			m.has_mic_tilt_axis = true;
		}
		if (mics_has_ice_thickness && MDmics.getValue(EMDL_MICROGRAPH_ICE_THICKNESS, m.mic_ice_thickness, imic))
		{
			m.has_mic_ice_thickness = true;
		}
	}

	// 3D subtomogram path: run cleanly synchronously with ScopedFftwPlanThreads(1)
	if (dimensionality == 3)
	{
		ScopedFftwPlanThreads fftw_guard(1);
		const long int barstep = XMIPP_MAX(1L, static_cast<long int>(nr_todo) / 60);
		for (size_t idx = 0; idx < nr_todo; idx++)
		{
			if (pipeline_control_check_abort_job())
				abortJob(RELION_EXIT_ABORTED);

			const MicStaticMeta &m = jobs[idx];
			angpix = m.angpix;
			output_angpix = m.output_angpix;
			if (show_progress && (static_cast<long int>(idx) % barstep == 0))
				progress_bar(static_cast<long int>(idx));

			const bool used = extractParticlesFromFieldOfView(m.fn_mic, m.imic);
			if (out_mic_used && m.imic >= 0 && m.imic < static_cast<long int>(out_mic_used->size()))
				(*out_mic_used)[m.imic] = used ? 1 : 0;
			if (retain_mdts_in_ram && used && exists(m.fn_star) &&
				m.imic >= 0 && m.imic < static_cast<long int>(cached_mic_mdts.size()))
			{
				cached_mic_mdts[m.imic].read(m.fn_star);
				has_cached_mic_mdt[m.imic] = 1;
			}
		}
		return;
	}

	// =========================================================================
	// 2D Optimized Extraction Path (Pre-planned Aligned FFTW + OpenMP / Opt-In GPU + RAII 3-Stage Pipeline)
	// =========================================================================
	if (do_normalise && 2 * bg_radius > out_size)
		REPORT_ERROR("normalise ERROR: 2*bg_radius is larger than image size!");

	BgCircleGeom bg_geom;
	if (do_normalise && !do_extract_helix)
	{
		bg_geom.build(out_size, out_size, bg_radius);
		if (!bg_geom.valid)
			REPORT_ERROR("image.cpp::calculateBackgroundAvgStddev(): No pixels in background are found. Radius of circular mask is too large.");
	}

	// Pre-create reusable 1-thread aligned 2D FFTW plans ONCE for the entire job
	ScopedFftwPlanThreads fftw_guard(1);
	fftw_plan plan_ctf_r2c = NULL, plan_ctf_c2r = NULL;
	fftw_plan plan_res_r2c = NULL, plan_res_c2r = NULL;
	if (do_ctf)
	{
		plan_ctf_r2c = relion_fftw::AlignedPlanCache2D::getR2C(my_extract_size, my_extract_size);
		plan_ctf_c2r = relion_fftw::AlignedPlanCache2D::getC2R(my_extract_size, my_extract_size);
	}
	if (do_rescale)
	{
		plan_res_r2c = relion_fftw::AlignedPlanCache2D::getR2C(extract_size, extract_size);
		plan_res_c2r = relion_fftw::AlignedPlanCache2D::getC2R(scale, scale);
	}

	// Optional opt-in exact-FP64 CUDA context (RAII destroyed on scope exit before MPI_Barrier)
#ifdef _CUDA_ENABLED
	struct GpuCtxGuard
	{
		CudaPreprocess2DContext *ctx = NULL;
		~GpuCtxGuard()
		{
			if (ctx)
			{
				cudaPreprocess2DDestroy(ctx);
				ctx = NULL;
			}
		}
	} gpu_guard;

	if (do_gpu && !do_extract_helix && (do_rescale || do_ctf))
	{
		CudaPreprocess2DConfig gcfg{};
		gcfg.gpu_dev_id = gpu_dev_id;
		gcfg.min_free_bytes = min_free_gpu_bytes;
		gcfg.extract_size = extract_size;
		gcfg.ctf_extract_size = my_extract_size;
		gcfg.scale = do_rescale ? scale : extract_size;
		gcfg.window = do_rewindow ? window : gcfg.scale;
		gcfg.out_size = out_size;
		gcfg.do_ctf = do_ctf ? 1 : 0;
		gcfg.do_phase_flip = do_phase_flip ? 1 : 0;
		gcfg.do_ctf_intact_first_peak = do_ctf_intact_first_peak ? 1 : 0;
		gcfg.do_rescale = do_rescale ? 1 : 0;
		gcfg.do_rewindow = do_rewindow ? 1 : 0;
		gcfg.do_normalise = do_normalise ? 1 : 0;
		gcfg.do_ramp = do_ramp ? 1 : 0;
		gcfg.do_invert_contrast = do_invert_contrast ? 1 : 0;
		gcfg.bg_radius = bg_radius;
		gcfg.white_dust_stddev = white_dust_stddev;
		gcfg.black_dust_stddev = black_dust_stddev;
		gcfg.write_float16 = write_float16 ? 1 : 0;
		gcfg.init_mic_pixels = (mic_xdim_est > 0 && mic_ydim_est > 0)
			? (static_cast<size_t>(mic_xdim_est) * static_cast<size_t>(mic_ydim_est))
			: 0ULL;
		gcfg.is_operate_mode = 0;

		std::vector<CudaPreprocess2DOpticsHost> optics_host;
		if (do_ctf)
		{
			ObservationModel *ctf_obs = (fn_data != "" && data_star_has_ctf && !keep_ctf_from_micrographs)
				? &obsModelPart : &obsModelMic;
			const int n_og = ctf_obs->numberOfOpticsGroups();
			optics_host.resize(n_og);
			for (int og = 0; og < n_og; og++)
			{
				optics_host[og].has_mag = ctf_obs->hasMagMatrices ? 1 : 0;
				if (ctf_obs->hasMagMatrices)
				{
					const Matrix2D<RFLOAT> &M = ctf_obs->getMagMatrix(og);
					optics_host[og].m00 = M(0, 0);
					optics_host[og].m01 = M(0, 1);
					optics_host[og].m10 = M(1, 0);
					optics_host[og].m11 = M(1, 1);
				}
				else
				{
					optics_host[og].m00 = 1.0; optics_host[og].m01 = 0.0;
					optics_host[og].m10 = 0.0; optics_host[og].m11 = 1.0;
				}
				if (ctf_obs->hasEvenZernike)
				{
					const BufferedImage<RFLOAT> &goff = ctf_obs->getGammaOffset(og, my_extract_size);
					optics_host[og].gamma_offset = &goff[0];
				}
				else
				{
					optics_host[og].gamma_offset = NULL;
				}
			}
		}

		std::string fail_reason;
		gpu_guard.ctx = cudaPreprocess2DCreate(
			gcfg,
			optics_host.empty() ? NULL : optics_host.data(),
			static_cast<int>(optics_host.size()),
			fail_reason);
		if (!gpu_guard.ctx && verb > 0)
		{
			std::cerr << " + WARNING: GPU extraction unavailable (" << fail_reason
			          << "); falling back to CPU (--j " << nr_threads << ")." << std::endl;
		}
	}
#endif

	// Dynamically bound prefetch depth by available RAM and active rank count (62 GiB zero-swap safe)
	const size_t est_mic_bytes = (mic_xdim_est > 0 && mic_ydim_est > 0)
		? (static_cast<size_t>(mic_xdim_est) * static_cast<size_t>(mic_ydim_est) * sizeof(float))
		: (64ULL << 20);
	const uint64_t avail_ram = relion_io::getAvailableRamBytes();
	const uint64_t per_rank_budget = std::min<uint64_t>(
		avail_ram / static_cast<uint64_t>(std::max(1, mpi_active_ranks) * 4),
		1024ULL << 20);
	const int read_q_cap = (nr_todo > 1 && est_mic_bytes > 0 && est_mic_bytes <= per_rank_budget)
		? ((est_mic_bytes * 3 <= per_rank_budget && mpi_active_ranks < 4) ? 2 : 1)
		: 0;
	int write_q_cap = (nr_todo > 1) ? 1 : 0;

	struct LoadedMicSlot
	{
		size_t job_idx = 0;
		bool valid = false;
		bool use_double_mic = false;
		std::string warn_msg;
		MetaDataTable MDin;
		Image<float> Imic_f;
		Image<RFLOAT> Imic_d;
		std::exception_ptr err = nullptr;
	};

	struct FinishedMicSlot
	{
		long int imic = 0;
		FileName fn_mrcs;
		FileName fn_star;
		int out_nx = 0;
		int out_ny = 0;
		int npos = 0;
		double out_angpix = 1.0;
		bool write_f16 = false;
		double amin = 0.0, amax = 0.0, amean = 0.0, arms = 0.0;
		std::vector<unsigned char> payload;
		MetaDataTable MDout;
		bool retain_mdt = false;
	};

	// Helper to load one micrograph + coordinates in a single NAS open (fusing --recenter / helix dims!)
	auto loadOneMic = [&](size_t jidx) -> LoadedMicSlot
	{
		LoadedMicSlot slot;
		slot.job_idx = jidx;
		const MicStaticMeta &m = jobs[jidx];
		try
		{
			auto readMicImage = [&]() -> bool
			{
				if (!exists(m.fn_mic))
					return false;
				slot.Imic_f.read(m.fn_mic);
				const int dt = slot.Imic_f.dataType();
				if (!isMicrographFloatSafe(dt))
				{
					slot.Imic_f.clear();
					slot.Imic_d.read(m.fn_mic);
					slot.use_double_mic = true;
				}
				return true;
			};

			bool mic_loaded = false;
			int mic_x = 0, mic_y = 0, mic_z = 1;
			long int mic_n = 1;

			if (fn_data != "")
			{
				// Build re-extract table via O(1) Aho-Corasick lookup WITHOUT opening micrograph yet!
				slot.MDin = buildReextractTableForMic(m.imic, m.fn_mic, m.angpix, /*apply_recenter_bounds=*/false);
				if (slot.MDin.numberOfObjects() > 0 && do_recenter)
				{
					// Single open: read micrograph once, then apply --recenter bounds using loaded dims!
					if (!readMicImage())
					{
						// Match stock openFile error when do_recenter tries to read missing micrograph
						Image<RFLOAT> dummy;
						dummy.read(m.fn_mic, false);
					}
					mic_loaded = true;
					if (slot.use_double_mic)
						slot.Imic_d.getDimensions(mic_x, mic_y, mic_z, mic_n);
					else
						slot.Imic_f.getDimensions(mic_x, mic_y, mic_z, mic_n);
					filterReextractBounds(slot.MDin, mic_x, mic_y, mic_z);
				}
			}
			else
			{
				auto it = micname2coordname.find(m.fn_mic);
				const FileName fn_coord = (it != micname2coordname.end()) ? it->second : FileName("");
				if (fn_coord == "" || !exists(fn_coord))
				{
					slot.valid = false;
					return slot;
				}
				if (do_extract_helix)
				{
					if (!exists(m.fn_mic))
					{
						slot.warn_msg = "WARNING: cannot find micrograph file " + m.fn_mic + "\n";
						slot.valid = false;
						return slot;
					}
					// Single open: read micrograph once and pass its dims into helical coordinate parser
					readMicImage();
					mic_loaded = true;
					if (slot.use_double_mic)
						slot.Imic_d.getDimensions(mic_x, mic_y, mic_z, mic_n);
					else
						slot.Imic_f.getDimensions(mic_x, mic_y, mic_z, mic_n);
					readHelicalCoordinatesWithDims(m.fn_mic, fn_coord, slot.MDin, mic_x, mic_y, mic_z, mic_n, m.angpix);
				}
				else
				{
					readCoordinates(fn_coord, slot.MDin);
				}
			}

			// Exact stock filtering order: selection_type -> extract_minimum_fom -> extract_bias
			if (selection_type > 0)
			{
				if (!slot.MDin.containsLabel(EMDL_PARTICLE_SELECTION_TYPE))
					REPORT_ERROR("ERROR: cannot find rlnParticleSelectionType in coordinate file, but --selection_type argument was specified.");
				slot.MDin = subsetMetaDataTable(slot.MDin, EMDL_PARTICLE_SELECTION_TYPE, selection_type, selection_type);
			}

			if (fabs(extract_minimum_fom + 999.) > 1e-6)
			{
				if (!slot.MDin.containsLabel(EMDL_PARTICLE_AUTOPICK_FOM) && slot.MDin.numberOfObjects() > 0)
					REPORT_ERROR("ERROR: cannot apply minimum threshold for FOM, as input coordinate file does not contain rlnAutopickFigureOfMerit label.");
				MetaDataTable MDcopy;
				FOR_ALL_OBJECTS_IN_METADATA_TABLE(slot.MDin)
				{
					RFLOAT fom;
					slot.MDin.getValue(EMDL_PARTICLE_AUTOPICK_FOM, fom);
					if (fom > extract_minimum_fom)
						MDcopy.addObject(slot.MDin.getObject(current_object));
				}
				slot.MDin = MDcopy;
			}

			const int npos = static_cast<int>(slot.MDin.numberOfObjects());
			if (npos <= 0)
			{
				slot.Imic_f.clear();
				slot.Imic_d.clear();
				slot.warn_msg = " WARNING: no particles on micrograph: " + m.fn_mic + "\n";
				slot.valid = false;
				return slot;
			}

			if (ABS(extract_bias_x) > 0 || ABS(extract_bias_y) > 0)
			{
				FOR_ALL_OBJECTS_IN_METADATA_TABLE(slot.MDin)
				{
					RFLOAT xcoor, ycoor;
					slot.MDin.getValue(EMDL_IMAGE_COORD_X, xcoor);
					slot.MDin.getValue(EMDL_IMAGE_COORD_Y, ycoor);
					slot.MDin.setValue(EMDL_IMAGE_COORD_X, xcoor + extract_bias_x);
					slot.MDin.setValue(EMDL_IMAGE_COORD_Y, ycoor + extract_bias_y);
				}
			}

			if (npos < 10)
			{
				std::ostringstream ws;
				ws << "Warning: There are only " << npos << " particles in micrograph " << m.fn_mic
				   << ". Consider joining multiple micrographs into one group. \n";
				slot.warn_msg += ws.str();
			}

			if (!mic_loaded)
			{
				if (!readMicImage())
				{
					std::ostringstream ws;
					ws << "WARNING: Skipping " << m.fn_mic << ", which has " << npos
					   << " particles, because cannot find the file...\n";
					slot.warn_msg += ws.str();
					slot.valid = false;
					return slot;
				}
			}
			slot.valid = true;
		}
		catch (...)
		{
			slot.err = std::current_exception();
			slot.valid = false;
		}
		return slot;
	};

	// Strict RAII 3-stage pipeline guard: destructor ALWAYS cancels, wakes all CVs, and joins threads
	struct AsyncPipeline3Stage
	{
		std::atomic<bool> cancel{false};

		// Reader queue
		std::mutex rq_mtx;
		std::condition_variable rq_cv;
		std::deque<LoadedMicSlot> rq;
		bool rq_done = false;
		std::thread reader_thr;

		// Writer queue
		std::mutex wq_mtx;
		std::condition_variable wq_cv;
		std::deque<FinishedMicSlot> wq;
		bool wq_closed = false;
		int wq_busy = 0;
		std::vector<std::thread> writer_thrs;
		std::mutex werr_mtx;
		std::exception_ptr writer_err = nullptr;

		void shutdownAndJoin()
		{
			cancel.store(true, std::memory_order_release);
			{
				std::lock_guard<std::mutex> lk(rq_mtx);
				rq_done = true;
			}
			rq_cv.notify_all();
			{
				std::lock_guard<std::mutex> lk(wq_mtx);
				wq_closed = true;
			}
			wq_cv.notify_all();
			if (reader_thr.joinable()) reader_thr.join();
			for (auto &wt : writer_thrs)
				if (wt.joinable()) wt.join();
		}

		void drainWriter()
		{
			if (writer_thrs.empty()) return;
			std::unique_lock<std::mutex> lk(wq_mtx);
			wq_cv.wait(lk, [&]() { return (wq.empty() && wq_busy == 0) || cancel.load(std::memory_order_acquire); });
		}

		void finishWriterAndJoin()
		{
			if (!writer_thrs.empty())
			{
				{
					std::lock_guard<std::mutex> lk(wq_mtx);
					wq_closed = true;
				}
				wq_cv.notify_all();
				for (auto &wt : writer_thrs)
					if (wt.joinable()) wt.join();
			}
			if (reader_thr.joinable())
			{
				cancel.store(true, std::memory_order_release);
				rq_cv.notify_all();
				reader_thr.join();
			}
		}

		void checkWriterError()
		{
			std::lock_guard<std::mutex> lk(werr_mtx);
			if (writer_err)
			{
				std::exception_ptr e = writer_err;
				writer_err = nullptr;
				std::rethrow_exception(e);
			}
		}

		~AsyncPipeline3Stage()
		{
			shutdownAndJoin();
		}
	} pipe;

	// Launch Stage 1 (1-ahead async micrograph reader)
	if (read_q_cap > 0)
	{
		pipe.reader_thr = std::thread([&]() {
			for (size_t j = 0; j < nr_todo; j++)
			{
				if (pipe.cancel.load(std::memory_order_acquire))
					break;
				LoadedMicSlot slot = loadOneMic(j);
				std::unique_lock<std::mutex> lk(pipe.rq_mtx);
				pipe.rq_cv.wait(lk, [&]() {
					return static_cast<int>(pipe.rq.size()) < read_q_cap || pipe.cancel.load(std::memory_order_acquire);
				});
				if (pipe.cancel.load(std::memory_order_acquire))
					break;
				pipe.rq.push_back(std::move(slot));
				lk.unlock();
				pipe.rq_cv.notify_all();
			}
			{
				std::lock_guard<std::mutex> lk(pipe.rq_mtx);
				pipe.rq_done = true;
			}
			pipe.rq_cv.notify_all();
		});
	}

	// Launch Stage 3 (1-behind async stack + atomic STAR writer)
	auto writeFinishedSlot = [&](FinishedMicSlot &ws)
	{
		// 1. Write complete contiguous .mrcs stack and strictly verify ::close(fd) == 0 FIRST!
		relion_io::MrcsBufferedStackWriter::writeFullStack(
			ws.fn_mrcs,
			ws.out_nx, ws.out_ny, ws.npos,
			ws.out_angpix, ws.write_f16,
			ws.payload.data(), ws.payload.size(),
			ws.amin, ws.amax, ws.amean, ws.arms);
		ws.payload.clear();
		ws.payload.shrink_to_fit();

		// 2. ONLY AFTER .mrcs close(fd) == 0 succeeded, atomically write & rename _extract.star!
		writeStarAtomically(ws.fn_star, ws.MDout);

		if (ws.retain_mdt && ws.imic >= 0 && ws.imic < static_cast<long int>(cached_mic_mdts.size()))
		{
			cached_mic_mdts[ws.imic] = std::move(ws.MDout);
			has_cached_mic_mdt[ws.imic] = 1;
		}
	};

	if (write_q_cap > 0)
	{
		const bool nfs_out = (relion_io::getLocalStageOutMode() >= 1) && relion_cache::isRemotePath(fn_part_dir.empty() ? "." : std::string(fn_part_dir));
		const int n_writers = nfs_out ? 3 : 1;
		if (nfs_out && write_q_cap < 2)
			write_q_cap = 2;
		pipe.writer_thrs.reserve(static_cast<size_t>(n_writers));
		for (int wi = 0; wi < n_writers; wi++)
		{
			pipe.writer_thrs.emplace_back([&]() {
#ifdef _OPENMP
				omp_set_num_threads(1);
#endif
				try
				{
					while (true)
					{
						FinishedMicSlot ws;
						{
							std::unique_lock<std::mutex> lk(pipe.wq_mtx);
							pipe.wq_cv.wait(lk, [&]() {
								return !pipe.wq.empty() || pipe.wq_closed || pipe.cancel.load(std::memory_order_acquire);
							});
							if (pipe.cancel.load(std::memory_order_acquire))
								break;
							if (pipe.wq.empty())
							{
								if (pipe.wq_closed) break;
								continue;
							}
							ws = std::move(pipe.wq.front());
							pipe.wq.pop_front();
							pipe.wq_busy++;
						}
						pipe.wq_cv.notify_all();
						writeFinishedSlot(ws);
						{
							std::lock_guard<std::mutex> lk(pipe.wq_mtx);
							pipe.wq_busy--;
						}
						pipe.wq_cv.notify_all();
					}
				}
				catch (...)
				{
					{
						std::lock_guard<std::mutex> lk(pipe.wq_mtx);
						if (pipe.wq_busy > 0) pipe.wq_busy--;
					}
					{
						std::lock_guard<std::mutex> lk(pipe.werr_mtx);
						if (!pipe.writer_err) pipe.writer_err = std::current_exception();
					}
					pipe.cancel.store(true, std::memory_order_release);
					pipe.rq_cv.notify_all();
					pipe.wq_cv.notify_all();
				}
			});
		}
	}

	// Persistent per-thread aligned FFTW scratch buffers reused across ALL micrographs
	struct ThreadFftWork
	{
		relion_fftw::AlignedBuffer<double> real_a;
		relion_fftw::AlignedBuffer<double> real_b;
		relion_fftw::AlignedBuffer<fftw_complex> ft_a;
		relion_fftw::AlignedBuffer<fftw_complex> ft_b;
		MultidimArray<RFLOAT> local_Fctf;
	};
	const int max_omp = std::max(1, nr_threads);
	std::vector<ThreadFftWork> twork(max_omp);
	const size_t max_real_elems = static_cast<size_t>(std::max(std::max(extract_size, my_extract_size), std::max(post_rescale_size, out_size)))
	                            * static_cast<size_t>(std::max(std::max(extract_size, my_extract_size), std::max(post_rescale_size, out_size)));
	const size_t ctf_ft_elems = do_ctf ? (static_cast<size_t>(my_extract_size) * static_cast<size_t>(my_extract_size / 2 + 1)) : 0ULL;
	const size_t ext_ft_elems = do_rescale ? (static_cast<size_t>(extract_size) * static_cast<size_t>(extract_size / 2 + 1)) : 0ULL;
	const size_t sc_ft_elems  = do_rescale ? (static_cast<size_t>(scale) * static_cast<size_t>(scale / 2 + 1)) : 0ULL;

	const size_t out_pix = static_cast<size_t>(out_size) * static_cast<size_t>(out_size);
	const size_t slice_bytes = out_pix * (write_float16 ? 2ULL : 4ULL);
	const size_t max_inram_stack_bytes = 256ULL << 20;

	const long int barstep = XMIPP_MAX(1L, static_cast<long int>(nr_todo) / 60);

	// Stage 2: Main compute loop (processes micrographs in exact order 0 .. nr_todo - 1)
	for (size_t j = 0; j < nr_todo; j++)
	{
		// Check pipeline abort cleanly (join background threads BEFORE abortJob!)
		if (pipeline_control_check_abort_job())
		{
			pipe.shutdownAndJoin();
			abortJob(RELION_EXIT_ABORTED);
		}
		pipe.checkWriterError();

		if (show_progress && (static_cast<long int>(j) % barstep == 0))
			progress_bar(static_cast<long int>(j));

		LoadedMicSlot slot;
		if (read_q_cap > 0)
		{
			std::unique_lock<std::mutex> lk(pipe.rq_mtx);
			pipe.rq_cv.wait(lk, [&]() {
				return !pipe.rq.empty() || pipe.rq_done || pipe.cancel.load(std::memory_order_acquire);
			});
			pipe.checkWriterError();
			if (pipe.rq.empty())
				break;
			slot = std::move(pipe.rq.front());
			pipe.rq.pop_front();
			lk.unlock();
			pipe.rq_cv.notify_all();
		}
		else
		{
			slot = loadOneMic(j);
		}

		if (slot.err)
		{
			pipe.shutdownAndJoin();
			std::rethrow_exception(slot.err);
		}
		if (!slot.warn_msg.empty())
			std::cerr << slot.warn_msg;

		const MicStaticMeta &m = jobs[slot.job_idx];
		if (!slot.valid)
		{
			if (out_mic_used && m.imic >= 0 && m.imic < static_cast<long int>(out_mic_used->size()))
				(*out_mic_used)[m.imic] = 0;
			continue;
		}

		MetaDataTable &MD = slot.MDin;
		const int npos = static_cast<int>(MD.numberOfObjects());
		const int nx_mic = slot.use_double_mic ? static_cast<int>(XSIZE(slot.Imic_d())) : static_cast<int>(XSIZE(slot.Imic_f()));
		const int ny_mic = slot.use_double_mic ? static_cast<int>(YSIZE(slot.Imic_d())) : static_cast<int>(YSIZE(slot.Imic_f()));
		const int nz_mic = slot.use_double_mic ? static_cast<int>(ZSIZE(slot.Imic_d())) : static_cast<int>(ZSIZE(slot.Imic_f()));
		const long int nn_mic = slot.use_double_mic ? NSIZE(slot.Imic_d()) : NSIZE(slot.Imic_f());

		const bool MDin_has_optics_group = MD.containsLabel(EMDL_IMAGE_OPTICS_GROUP);
		const bool MDin_has_beamtilt = (MD.containsLabel(EMDL_IMAGE_BEAMTILT_X) || MD.containsLabel(EMDL_IMAGE_BEAMTILT_Y));
		const bool MDin_has_ctf = MD.containsLabel(EMDL_CTF_DEFOCUSU);
		const bool MDin_has_tiltgroup = MD.containsLabel(EMDL_PARTICLE_BEAM_TILT_CLASS);
		const bool MDin_has_mic_tilt_angle = MD.containsLabel(EMDL_MICROGRAPH_TILT_ANGLE);
		const bool MDin_has_mic_tilt_axis = MD.containsLabel(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION);
		const bool MDin_has_mic_ice_thickness = MD.containsLabel(EMDL_MICROGRAPH_ICE_THICKNESS);

		// Helical background radius (preserving exact stock integer division scale / extract_size for parity!)
		RFLOAT bg_helical_radius = (helical_tube_outer_diameter * 0.5) / m.angpix;
		if (do_rescale)
			bg_helical_radius *= scale / extract_size;
		if (do_normalise && do_extract_helix && (2.0 * (bg_helical_radius + 1.0)) > out_size)
			REPORT_ERROR("normalise ERROR: Diameter of helical tube is larger than image size!");

		// Pre-extract per-particle POD parameters on main thread + exact upfront out-of-bounds validation
		std::vector<ParticleExtractPOD> pods(npos);
		bool any_oob_recenter = false;
		bool ctf_all_same = true;
		const bool use_part_ctf = (MDin_has_ctf && !keep_ctf_from_micrographs);
		CTF mic_ctf_eff = m.mic_ctf;
		if (do_premultiply_ctf && !use_part_ctf && m.has_mic_ctf)
		{
			if (std::fabs(static_cast<double>(mic_ctf_eff.scale) - 1.0) > 1e-4)
				warnPremultiplyCtfScaleOnce(verb);
			mic_ctf_eff.scale = 1.0;
		}

		for (int ipos = 0; ipos < npos; ipos++)
		{
			ParticleExtractPOD &pd = pods[ipos];
			RFLOAT dxpos = 0.0, dypos = 0.0;
			MD.getValue(EMDL_IMAGE_COORD_X, dxpos, ipos);
			MD.getValue(EMDL_IMAGE_COORD_Y, dypos, ipos);
			pd.xpos = static_cast<long int>(dxpos);
			pd.ypos = static_cast<long int>(dypos);

			const long int x0 = pd.xpos + FIRST_XMIPP_INDEX(my_extract_size);
			const long int xF = pd.xpos + LAST_XMIPP_INDEX(my_extract_size);
			const long int y0 = pd.ypos + FIRST_XMIPP_INDEX(my_extract_size);
			const long int yF = pd.ypos + LAST_XMIPP_INDEX(my_extract_size);

			if (!do_recenter)
			{
				if (yF < 0 || y0 >= ny_mic || xF < 0 || x0 >= nx_mic)
				{
					pipe.shutdownAndJoin();
					std::cerr << " micrograph x,y,z,n-size= " << nx_mic << " , " << ny_mic << " , " << nz_mic << " , " << nn_mic << std::endl;
					std::cerr << " particle position= " << pd.xpos << " , " << pd.ypos << std::endl;
					REPORT_ERROR("Preprocessing::extractParticlesFromOneFrame ERROR: particle" + integerToString(ipos + 1) + " lies completely outside micrograph " + m.fn_mic);
				}
			}
			else if (yF < 0 || y0 >= ny_mic || xF < 0 || x0 >= nx_mic)
			{
				any_oob_recenter = true;
			}

			if (do_extract_helix)
			{
				MD.getValue(EMDL_ORIENT_TILT_PRIOR, pd.tilt_deg, ipos);
				MD.getValue(EMDL_ORIENT_PSI_PRIOR, pd.psi_deg, ipos);
				Matrix2D<RFLOAT> A(3, 3);
				Euler_angles2matrix(0., 0., pd.psi_deg, A, false);
				A = A.transpose();
				pd.hel_a10 = static_cast<double>(A(1, 0));
				pd.hel_a11 = static_cast<double>(A(1, 1));
			}

			if (do_ctf)
			{
				if (use_part_ctf)
				{
					pd.has_own_ctf = true;
					pd.ctf.readByGroup(MD, &obsModelPart, ipos);
					if (do_premultiply_ctf)
					{
						if (std::fabs(static_cast<double>(pd.ctf.scale) - 1.0) > 1e-4)
							warnPremultiplyCtfScaleOnce(verb);
						pd.ctf.scale = 1.0;
					}
					pd.ctf_og = obsModelPart.getOpticsGroup(MD, ipos);
					pd.ctf_angpix = m.has_mic_ctf ? m.mic_ctf_angpix : m.angpix;
					obsModelPart.opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, pd.ctf_angpix, pd.ctf_og);
					if (ipos > 0 && ctf_all_same &&
						!ctfParamsIdentical(pd.ctf, pd.ctf_angpix, pd.ctf_og, pods[0].ctf, pods[0].ctf_angpix, pods[0].ctf_og))
					{
						ctf_all_same = false;
					}
				}
				else
				{
					pd.has_own_ctf = false;
					pd.ctf_og = m.optics_group_0based;
					pd.ctf_angpix = m.mic_ctf_angpix;
				}
			}
		}

		// Compute micrograph average ONLY when actually needed (skip wasted scan on non-CTF full-size mics!)
		double mic_avg = 0.0;
		const bool need_mic_avg = do_ctf || any_oob_recenter || (nx_mic < extract_size) || (ny_mic < extract_size);
		if (need_mic_avg)
		{
			const size_t mic_npix = static_cast<size_t>(nx_mic) * static_cast<size_t>(ny_mic);
			if (slot.use_double_mic)
				mic_avg = computeMicAvgOmp(MULTIDIM_ARRAY(slot.Imic_d()), mic_npix, nr_threads);
			else
				mic_avg = computeMicAvgOmp(MULTIDIM_ARRAY(slot.Imic_f()), mic_npix, nr_threads);
		}

		// Precompute micrograph-constant Fctf ONCE when shared across all particles
		MultidimArray<RFLOAT> shared_Fctf;
		std::vector<double> shared_Fctf_fp64;
		if (do_ctf && ctf_all_same)
		{
			const int ctf_hx = my_extract_size / 2 + 1;
			shared_Fctf.resize(my_extract_size, ctf_hx);
			const CTF &c_ref = use_part_ctf ? pods[0].ctf : mic_ctf_eff;
			const RFLOAT c_apix = use_part_ctf ? pods[0].ctf_angpix : m.mic_ctf_angpix;
			c_ref.getFftwImage(shared_Fctf, my_extract_size, my_extract_size, c_apix,
			                   false, do_phase_flip, do_ctf_intact_first_peak, true, false);
			const size_t n_ft = static_cast<size_t>(my_extract_size) * static_cast<size_t>(ctf_hx);
			shared_Fctf_fp64.resize(n_ft);
			const RFLOAT *fp = MULTIDIM_ARRAY(shared_Fctf);
			for (size_t k = 0; k < n_ft; k++)
				shared_Fctf_fp64[k] = static_cast<double>(fp[k]);
		}

		// Helper that extracts a particle range [p_begin, p_begin + n_chunk) into out_payload / out_stats / out_skip_norm
		bool gpu_uploaded_this_mic = false;
		auto processChunkCpu = [&](int p_begin, int n_chunk,
		                           unsigned char *out_buf,
		                           relion_io::MrcsBufferedStackWriter::SliceStats *out_stats,
		                           int *out_skip_norm)
		{
			// Ensure per-thread aligned scratch buffers
			const int nt = std::min(max_omp, std::max(1, n_chunk));
			for (int t = 0; t < nt; t++)
			{
				twork[t].real_a.ensure(max_real_elems);
				twork[t].real_b.ensure(max_real_elems);
				if (std::max(ctf_ft_elems, ext_ft_elems) > 0)
					twork[t].ft_a.ensure(std::max(ctf_ft_elems, ext_ft_elems));
				if (sc_ft_elems > 0)
					twork[t].ft_b.ensure(sc_ft_elems);
			}

			// Stage 1 helper: crop + optional CTF + clamp + optional rescale + optional rewindow -> dst_fp64
			auto producePreNorm2D = [&](int p_global, ThreadFftWork &tw, double *dst_fp64)
			{
				const ParticleExtractPOD &pd = pods[p_global];
				double *buf_a = tw.real_a.data();
				double *buf_b = tw.real_b.data();
				double *cur = buf_a;
				double *alt = buf_b;

				// 1. Crop from micrograph
				if (slot.use_double_mic)
					cropPatchFromMic2D(MULTIDIM_ARRAY(slot.Imic_d()), nx_mic, ny_mic,
					                   pd.xpos, pd.ypos, my_extract_size, do_ctf, mic_avg, cur);
				else
					cropPatchFromMic2D(MULTIDIM_ARRAY(slot.Imic_f()), nx_mic, ny_mic,
					                   pd.xpos, pd.ypos, my_extract_size, do_ctf, mic_avg, cur);

				// 2. Stage A: CTF premultiply / phase-flip -> crop to extract_size + exact X-then-Y edge-clamp
				if (do_ctf)
				{
					fftw_complex *ft = tw.ft_a.data();
					fftw_execute_dft_r2c(plan_ctf_r2c, cur, ft);
					const int ctf_hx = my_extract_size / 2 + 1;
					const size_t n_ft = static_cast<size_t>(my_extract_size) * static_cast<size_t>(ctf_hx);
					const double inv_n2 = 1.0 / (static_cast<double>(my_extract_size) * static_cast<double>(my_extract_size));
					if (ctf_all_same)
					{
						const double *fc = shared_Fctf_fp64.data();
						for (size_t k = 0; k < n_ft; k++)
						{
							const double f = fc[k] * inv_n2;
							ft[k][0] *= f;
							ft[k][1] *= f;
						}
					}
					else
					{
						if (tw.local_Fctf.ydim != my_extract_size || tw.local_Fctf.xdim != ctf_hx)
							tw.local_Fctf.resizeNoCp(1, 1, my_extract_size, ctf_hx);
						pd.ctf.getFftwImage(tw.local_Fctf, my_extract_size, my_extract_size, pd.ctf_angpix,
						                    false, do_phase_flip, do_ctf_intact_first_peak, true, false);
						const RFLOAT *fc = MULTIDIM_ARRAY(tw.local_Fctf);
						for (size_t k = 0; k < n_ft; k++)
						{
							const double f = static_cast<double>(fc[k]) * inv_n2;
							ft[k][0] *= f;
							ft[k][1] *= f;
						}
					}
					fftw_execute_dft_c2r(plan_ctf_c2r, ft, cur);
					cropAfterCtfAndEdgeClamp2D(cur, my_extract_size, alt, extract_size, pd.xpos, pd.ypos, nx_mic, ny_mic);
					std::swap(cur, alt);
				}

				// 3. Stage B: Fourier rescale
				if (do_rescale)
				{
					rescaleAligned2D(cur, extract_size, tw.ft_a.data(), tw.ft_b.data(), alt, scale, plan_res_r2c, plan_res_c2r);
					std::swap(cur, alt);
				}

				// 4. Optional real-space rewindow (preserving exact stock xinit = FIRST_XMIPP_INDEX(extract_size))
				if (do_rewindow)
				{
					const long int src_init = FIRST_XMIPP_INDEX(extract_size);
					rewindow2D(cur, post_rescale_size, post_rescale_size, src_init, src_init, dst_fp64, window);
				}
				else if (dst_fp64 != cur)
				{
					std::memcpy(dst_fp64, cur, out_pix * sizeof(double));
				}
			};

			if (!has_dust)
			{
				// Fast single-pass per particle (zero FP64 batch storage!)
				std::exception_ptr omp_err = nullptr;
				std::mutex omp_err_mtx;
				#pragma omp parallel num_threads(nt) if(nt > 1)
				{
					int tid = 0;
#ifdef _OPENMP
					tid = omp_get_thread_num();
#endif
					ThreadFftWork &tw = twork[tid];
					relion_fftw::AlignedBuffer<double> final_buf;
					final_buf.ensure(out_pix);

					#pragma omp for schedule(dynamic, 4)
					for (int lp = 0; lp < n_chunk; lp++)
					{
						if (omp_err != nullptr) continue;
						try
						{
							const int pg = p_begin + lp;
							producePreNorm2D(pg, tw, final_buf.data());
							bool skip_n = false;
							unsigned char *dst_slice = out_buf + static_cast<size_t>(lp) * slice_bytes;
							if (do_extract_helix)
							{
								fusedPostOpsHelical2D(
									final_buf.data(), out_size, out_size,
									pods[pg].hel_a10, pods[pg].hel_a11, bg_helical_radius,
									do_normalise, do_ramp, do_invert_contrast, write_float16,
									dst_slice, out_stats[lp], skip_n);
							}
							else
							{
								fusedPostOpsCircle2D(
									final_buf.data(), out_size, out_size, bg_geom,
									do_normalise, do_ramp, do_invert_contrast, write_float16,
									dst_slice, out_stats[lp], skip_n);
							}
							out_skip_norm[lp] = skip_n ? 1 : 0;
						}
						catch (...)
						{
							std::lock_guard<std::mutex> lk(omp_err_mtx);
							if (!omp_err) omp_err = std::current_exception();
						}
					}
				}
				if (omp_err)
					std::rethrow_exception(omp_err);
			}
			else
			{
				// 100% Bit-Exact RNG Two-Phase Dust Removal in bounded sub-batches (<= 64 MiB FP64)
				const int dust_sub = std::max(1, std::min(n_chunk, std::max(16, static_cast<int>((64ULL << 20) / std::max<size_t>(1, out_pix * sizeof(double))))));
				std::vector<double> fp64_batch(static_cast<size_t>(dust_sub) * out_pix);
				std::vector<double> init_avg(dust_sub), init_std(dust_sub);
				std::vector<std::vector<int>> white_coords(dust_sub), black_coords(dust_sub);

				for (int sub0 = 0; sub0 < n_chunk; sub0 += dust_sub)
				{
					const int sub_n = std::min(dust_sub, n_chunk - sub0);
					const int sub_nt = std::min(nt, sub_n);

					// Phase 1 (Parallel): produce pre-norm boxes + compute initial bg stats + detect outliers in ascending row-major order
					std::exception_ptr omp_err = nullptr;
					std::mutex omp_err_mtx;
					#pragma omp parallel num_threads(sub_nt) if(sub_nt > 1)
					{
						int tid = 0;
#ifdef _OPENMP
						tid = omp_get_thread_num();
#endif
						ThreadFftWork &tw = twork[tid];
						#pragma omp for schedule(dynamic, 4)
						for (int k = 0; k < sub_n; k++)
						{
							if (omp_err != nullptr) continue;
							try
							{
								const int pg = p_begin + sub0 + k;
								double *img = fp64_batch.data() + static_cast<size_t>(k) * out_pix;
								producePreNorm2D(pg, tw, img);
								double avg = 0.0, sd = 0.0;
								if (do_extract_helix)
									computeBgAvgStddevHelical2D(img, out_size, out_size, pods[pg].hel_a10, pods[pg].hel_a11, bg_helical_radius, avg, sd);
								else
									computeBgAvgStddevCircle2D(img, bg_geom, avg, sd);
								init_avg[k] = avg;
								init_std[k] = sd;

								white_coords[k].clear();
								black_coords[k].clear();
								const double w_thr = white_dust_stddev * sd;
								const double b_thr = -black_dust_stddev * sd;
								const bool do_w = (white_dust_stddev > 0.0);
								const bool do_b = (black_dust_stddev > 0.0);
								for (int idx = 0; idx < static_cast<int>(out_pix); idx++)
								{
									const double diff = img[idx] - avg;
									if (do_w && diff > w_thr)
										white_coords[k].push_back(idx);
									else if (do_b && diff < b_thr)
										black_coords[k].push_back(idx);
								}
							}
							catch (...)
							{
								std::lock_guard<std::mutex> lk(omp_err_mtx);
								if (!omp_err) omp_err = std::current_exception();
							}
						}
					}
					if (omp_err)
						std::rethrow_exception(omp_err);

					// Phase 2 (Serial on main thread in exact particle 0..sub_n-1 & row-major pixel order):
					// Draw rnd_gaus(avg, stddev); if white replacement triggers black threshold, insert into
					// black_coords[k] in sorted row-major order before running black pass!
					for (int k = 0; k < sub_n; k++)
					{
						double *img = fp64_batch.data() + static_cast<size_t>(k) * out_pix;
						const double avg = init_avg[k];
						const double sd = init_std[k];
						const double b_thr = -black_dust_stddev * sd;

						if (white_dust_stddev > 0.0)
						{
							for (int idx : white_coords[k])
							{
								const double nv = static_cast<double>(rnd_gaus(static_cast<float>(avg), static_cast<float>(sd)));
								img[idx] = nv;
								if (black_dust_stddev > 0.0 && (nv - avg) < b_thr)
								{
									auto it = std::lower_bound(black_coords[k].begin(), black_coords[k].end(), idx);
									black_coords[k].insert(it, idx);
								}
							}
						}
						if (black_dust_stddev > 0.0)
						{
							for (int idx : black_coords[k])
							{
								img[idx] = static_cast<double>(rnd_gaus(static_cast<float>(avg), static_cast<float>(sd)));
							}
						}
					}

					// Phase 3 (Parallel): fused ramp + norm + invert + stats + quantize
					#pragma omp parallel for num_threads(sub_nt) schedule(dynamic, 4) if(sub_nt > 1)
					for (int k = 0; k < sub_n; k++)
					{
						if (omp_err != nullptr) continue;
						try
						{
							const int lp = sub0 + k;
							const int pg = p_begin + lp;
							const double *img = fp64_batch.data() + static_cast<size_t>(k) * out_pix;
							bool skip_n = false;
							unsigned char *dst_slice = out_buf + static_cast<size_t>(lp) * slice_bytes;
							if (do_extract_helix)
							{
								fusedPostOpsHelical2D(
									img, out_size, out_size,
									pods[pg].hel_a10, pods[pg].hel_a11, bg_helical_radius,
									do_normalise, do_ramp, do_invert_contrast, write_float16,
									dst_slice, out_stats[lp], skip_n);
							}
							else
							{
								fusedPostOpsCircle2D(
									img, out_size, out_size, bg_geom,
									do_normalise, do_ramp, do_invert_contrast, write_float16,
									dst_slice, out_stats[lp], skip_n);
							}
							out_skip_norm[lp] = skip_n ? 1 : 0;
						}
						catch (...)
						{
							std::lock_guard<std::mutex> lk(omp_err_mtx);
							if (!omp_err) omp_err = std::current_exception();
						}
					}
					if (omp_err)
						std::rethrow_exception(omp_err);
				}
			}
		};

		auto processChunk = [&](int p_begin, int n_chunk,
		                        unsigned char *out_buf,
		                        relion_io::MrcsBufferedStackWriter::SliceStats *out_stats,
		                        int *out_skip_norm)
		{
#ifdef _CUDA_ENABLED
			if (gpu_guard.ctx != NULL && !slot.use_double_mic)
			{
				if (!gpu_uploaded_this_mic)
				{
					gpu_uploaded_this_mic = cudaPreprocess2DUploadMicrograph(
						gpu_guard.ctx,
						MULTIDIM_ARRAY(slot.Imic_f()),
						nx_mic, ny_mic,
						(do_ctf && ctf_all_same) ? shared_Fctf_fp64.data() : NULL);
				}
				if (gpu_uploaded_this_mic)
				{
					std::vector<CudaPreprocess2DParticle> gparts(n_chunk);
					for (int k = 0; k < n_chunk; k++)
					{
						const ParticleExtractPOD &pd = pods[p_begin + k];
						gparts[k].xpos = pd.xpos;
						gparts[k].ypos = pd.ypos;
						if (do_ctf && !ctf_all_same)
						{
							const double K1 = static_cast<double>(pd.ctf.getK1());
							gparts[k].ctf.K1_Axx = K1 * pd.ctf.getAxx();
							gparts[k].ctf.K1_2Axy = K1 * 2.0 * pd.ctf.getAxy();
							gparts[k].ctf.K1_Ayy = K1 * pd.ctf.getAyy();
							gparts[k].ctf.K2 = static_cast<double>(pd.ctf.getK2());
							gparts[k].ctf.gamma_const = -static_cast<double>(pd.ctf.getK5()) - static_cast<double>(pd.ctf.getK3());
							gparts[k].ctf.K4 = static_cast<double>(pd.ctf.getK4());
							gparts[k].ctf.scale = do_premultiply_ctf ? 1.0 : static_cast<double>(pd.ctf.scale);
							gparts[k].ctf.dose = static_cast<double>(pd.ctf.dose);
							gparts[k].ctf.inv_s_angpix = 1.0 / (static_cast<double>(my_extract_size) * static_cast<double>(pd.ctf_angpix));
							gparts[k].ctf.og_idx = pd.ctf_og;
						}
					}
					std::vector<CudaPreprocess2DSliceStats> gstats(n_chunk);
					if (cudaPreprocess2DProcessMicrographChunk(
							gpu_guard.ctx, mic_avg,
							gparts.data(), n_chunk,
							ctf_all_same,
							has_dust ? &rnd_gaus : NULL,
							out_buf, gstats.data(), out_skip_norm))
					{
						for (int k = 0; k < n_chunk; k++)
						{
							out_stats[k].min_val = gstats[k].min_val;
							out_stats[k].max_val = gstats[k].max_val;
							out_stats[k].sum_val = gstats[k].sum_val;
							out_stats[k].sum2_val = gstats[k].sum2_val;
							out_stats[k].slice_std = gstats[k].slice_std;
						}
						return;
					}
					// Clean fallback to CPU for this chunk if GPU returned false
					gpu_uploaded_this_mic = false;
				}
			}
#endif
			processChunkCpu(p_begin, n_chunk, out_buf, out_stats, out_skip_norm);
		};

		// Update per-particle MD metadata serially on main thread (exact stock columns & values!)
		auto populateParticleMetadata = [&](MetaDataTable &MDtab)
		{
			FileName fn_img;
			CTF c_copy = mic_ctf_eff;
			for (int ipos = 0; ipos < npos; ipos++)
			{
				MDtab.goToObject(ipos);
				fn_img.compose(ipos + 1, m.fn_mrcs); // 1-based stack numbering
				MDtab.setValue(EMDL_IMAGE_NAME, fn_img, ipos);
				MDtab.setValue(EMDL_MICROGRAPH_NAME, m.fn_mic, ipos);

				if (!MDin_has_optics_group)
					MDtab.setValue(EMDL_IMAGE_OPTICS_GROUP, m.optics_group_1based, ipos);

				if (mic_star_has_ctf)
				{
					if (!MDin_has_ctf || keep_ctf_from_micrographs)
					{
						if (m.has_maxres)
							MDtab.setValue(EMDL_CTF_MAXRES, m.maxres, ipos);
						if (m.has_fom)
							MDtab.setValue(EMDL_CTF_FOM, m.fom, ipos);
						c_copy.write(MDtab);
					}
					if (!MDin_has_beamtilt || keep_ctf_from_micrographs)
					{
						if (m.has_beamtilt_x)
							MDtab.setValue(EMDL_IMAGE_BEAMTILT_X, m.beamtilt_x, ipos);
						if (m.has_beamtilt_y)
							MDtab.setValue(EMDL_IMAGE_BEAMTILT_Y, m.beamtilt_y, ipos);
					}
					if (!MDin_has_tiltgroup && m.has_tilt_class)
						MDtab.setValue(EMDL_PARTICLE_BEAM_TILT_CLASS, m.tilt_class, ipos);
				}

				if (m.has_mic_tilt_angle && (!MDin_has_mic_tilt_angle || keep_ctf_from_micrographs))
					MDtab.setValue(EMDL_MICROGRAPH_TILT_ANGLE, m.mic_tilt_angle, ipos);
				if (m.has_mic_tilt_axis && (!MDin_has_mic_tilt_axis || keep_ctf_from_micrographs))
					MDtab.setValue(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION, m.mic_tilt_axis, ipos);
				if (m.has_mic_ice_thickness && (!MDin_has_mic_ice_thickness || keep_ctf_from_micrographs))
					MDtab.setValue(EMDL_MICROGRAPH_ICE_THICKNESS, m.mic_ice_thickness, ipos);

				if (do_premultiply_ctf && MDtab.containsLabel(EMDL_CTF_SCALEFACTOR))
				{
					RFLOAT sc = 1.0;
					if (MDtab.getValue(EMDL_CTF_SCALEFACTOR, sc, ipos) && sc != 1.0)
						MDtab.setValue(EMDL_CTF_SCALEFACTOR, static_cast<RFLOAT>(1.0), ipos);
				}
			}
		};

		const size_t total_stack_bytes = static_cast<size_t>(npos) * slice_bytes;
		if (total_stack_bytes <= max_inram_stack_bytes)
		{
			// Standard single-shot path (99.9% of micrographs): assemble contiguous stack -> async writer
			FinishedMicSlot ws;
			ws.imic = m.imic;
			ws.fn_mrcs = m.fn_mrcs;
			ws.fn_star = m.fn_star;
			ws.out_nx = out_size;
			ws.out_ny = out_size;
			ws.npos = npos;
			ws.out_angpix = m.output_angpix;
			ws.write_f16 = write_float16;
			ws.retain_mdt = retain_mdts_in_ram;
			ws.payload.resize(total_stack_bytes);

			std::vector<relion_io::MrcsBufferedStackWriter::SliceStats> slice_stats(npos);
			std::vector<int> skip_norms(npos, 0);

			processChunk(0, npos, ws.payload.data(), slice_stats.data(), skip_norms.data());

			// Release micrograph memory immediately before serializing/pushing
			slot.Imic_f.clear();
			slot.Imic_d.clear();

			for (int ipos = 0; ipos < npos; ipos++)
			{
				if (skip_norms[ipos])
					std::cerr << " WARNING! Stddev of image  is zero! Skipping normalisation..." << std::endl;
			}

			reduceStackHeaderStatsRms(slice_stats, out_size, out_size, ws.amin, ws.amax, ws.amean, ws.arms);
			populateParticleMetadata(MD);
			ws.MDout = std::move(MD);

			if (write_q_cap > 0)
			{
				std::unique_lock<std::mutex> lk(pipe.wq_mtx);
				pipe.wq_cv.wait(lk, [&]() {
					return static_cast<int>(pipe.wq.size()) < write_q_cap || pipe.cancel.load(std::memory_order_acquire);
				});
				lk.unlock();
				pipe.checkWriterError();
				{
					std::lock_guard<std::mutex> lk2(pipe.wq_mtx);
					pipe.wq.push_back(std::move(ws));
				}
				pipe.wq_cv.notify_all();
			}
			else
			{
				writeFinishedSlot(ws);
			}
		}
		else
		{
			// Streaming fallback for extreme micrographs (>256 MiB output stack): bounded RAM chunks
			pipe.drainWriter();
			pipe.checkWriterError();

			relion_io::MrcsBufferedStackWriter writer;
			writer.open(
				m.fn_mrcs, out_size, out_size, m.output_angpix, write_float16,
				relion_io::MrcsBufferedStackWriter::StatsMode::RMS_OF_SLICE_STDDEV);

			const int chunk_cap = std::max(1, static_cast<int>((128ULL << 20) / std::max<size_t>(1, slice_bytes)));
			std::vector<unsigned char> chunk_buf(static_cast<size_t>(chunk_cap) * slice_bytes);
			std::vector<relion_io::MrcsBufferedStackWriter::SliceStats> chunk_stats(chunk_cap);
			std::vector<int> chunk_skip(chunk_cap, 0);

			for (int p0 = 0; p0 < npos; p0 += chunk_cap)
			{
				const int nc = std::min(chunk_cap, npos - p0);
				processChunk(p0, nc, chunk_buf.data(), chunk_stats.data(), chunk_skip.data());
				for (int k = 0; k < nc; k++)
				{
					if (chunk_skip[k])
						std::cerr << " WARNING! Stddev of image  is zero! Skipping normalisation..." << std::endl;
					writer.appendPreconvertedSlice(chunk_buf.data() + static_cast<size_t>(k) * slice_bytes, chunk_stats[k]);
				}
			}
			slot.Imic_f.clear();
			slot.Imic_d.clear();

			// Flush + patch header + verify ::close(fd) == 0 BEFORE atomic STAR write!
			writer.finalize();

			populateParticleMetadata(MD);
			writeStarAtomically(m.fn_star, MD);

			if (retain_mdts_in_ram && m.imic >= 0 && m.imic < static_cast<long int>(cached_mic_mdts.size()))
			{
				cached_mic_mdts[m.imic] = std::move(MD);
				has_cached_mic_mdt[m.imic] = 1;
			}
		}

		if (out_mic_used && m.imic >= 0 && m.imic < static_cast<long int>(out_mic_used->size()))
			(*out_mic_used)[m.imic] = 1;
	}

	// Cleanly drain & join writer and reader threads, propagating any deferred I/O errors
	pipe.finishWriterAndJoin();
	pipe.checkWriterError();
}

void Preprocessing::readCoordinates(FileName fn_coord, MetaDataTable &MD)
{
	MD.clear();

	bool is_star = (fn_coord.getExtension() == "star");
	bool is_box = (fn_coord.getExtension() == "box");

	if (is_star)
	{
		MD.read(fn_coord);
	}
	else
	{
		std::ifstream in(fn_coord.data(), std::ios_base::in);
		if (in.fail())
			REPORT_ERROR((std::string) "Preprocessing::readCoordinates ERROR: File " + fn_coord + " does not exists");

		// Start reading the ifstream at the top
		in.seekg(0);
		std::string line;
		int n = 0;
		while (getline(in, line, '\n'))
		{
			std::vector<std::string> words;
			tokenize(line, words);

			if (is_box)
			{
				if (words.size() < 4)
					REPORT_ERROR("Preprocessing::readCoordinates Unexpected number of words on data line of " + fn_coord);
				int num1 = textToInteger(words[0]);
				int num2 = textToInteger(words[1]);
				int num3 = textToInteger(words[2]);
				int num4 = textToInteger(words[3]);
				int xpos = num1 + num3 / 2;
				int ypos = num2 + num4 / 2;

				MD.addObject();
				MD.setValue(EMDL_IMAGE_COORD_X, (RFLOAT)xpos);
				MD.setValue(EMDL_IMAGE_COORD_Y, (RFLOAT)ypos);
			}
			else // Try reading as plain ASCII....
			{
				if (n == 0)
				{
					int num1, num2, num3;
					if (words.size() > 1 && sscanf(words[0].c_str(), "%d", &num1) && sscanf(words[1].c_str(), "%d", &num2))
					{
						MD.addObject();
						MD.setValue(EMDL_IMAGE_COORD_X, (RFLOAT)num1);
						MD.setValue(EMDL_IMAGE_COORD_Y, (RFLOAT)num2);

						if (words.size() > 2 && sscanf(words[2].c_str(), "%d", &num3))
							MD.setValue(EMDL_IMAGE_COORD_Z, (RFLOAT)num3);
					}
				}
				else
				{
					if (words.size() < 2)
						REPORT_ERROR("Preprocessing::readCoordinates Unexpected number of words on data line of " + fn_coord);

					int num1 = textToInteger(words[0]);
					int num2 = textToInteger(words[1]);
					int num3;

					MD.addObject();
					MD.setValue(EMDL_IMAGE_COORD_X, (RFLOAT)num1);
					MD.setValue(EMDL_IMAGE_COORD_Y, (RFLOAT)num2);
					if (words.size() > 2 && sscanf(words[2].c_str(), "%d", &num3))
						MD.setValue(EMDL_IMAGE_COORD_Z, (RFLOAT)num3);
				}
			}
			n++;
		}
		in.close();
	}
}

void Preprocessing::addOneHelicalSegment(MetaDataTable &MD, RFLOAT xcoord, RFLOAT ycoord, int tube_id,
                                         RFLOAT psi_prior, RFLOAT helix_length, RFLOAT psi_prior_flip_ratio)
{
	MD.addObject();
	MD.setValue(EMDL_IMAGE_COORD_X, xcoord);
	MD.setValue(EMDL_IMAGE_COORD_Y, ycoord);
	MD.setValue(EMDL_PARTICLE_HELICAL_TUBE_ID, tube_id);
	MD.setValue(EMDL_ORIENT_TILT_PRIOR, 90.);
	MD.setValue(EMDL_ORIENT_PSI_PRIOR, psi_prior);
	MD.setValue(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM, helix_length);
	MD.setValue(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO, psi_prior_flip_ratio);
}

void Preprocessing::convertHelicalLineCoordsToMetaDataTable(
	FileName& fn_in, MetaDataTable& MD_out, int& total_segments, int& total_tubes,
	int nr_asu, RFLOAT rise_A, RFLOAT pixel_size_A, RFLOAT Xdim, RFLOAT Ydim, RFLOAT box_size_pix,
	bool bimodal_angular_priors, bool cut_into_segments)
{
	// Check parameters and open files
	if ((nr_asu < 1) || (rise_A < 0.001) || (pixel_size_A < 0.01))
		REPORT_ERROR("Preprocessing::convertHelicalLineCoordsToMetaDataTable: Wrong parameters!");
	if ((box_size_pix < 2) || (Xdim < box_size_pix) || (Ydim < box_size_pix))
		REPORT_ERROR("Preprocessing::convertHelicalLineCoordsToMetaDataTable: Wrong dimensions or box size!");
	if (fn_in.getExtension() != "star")
		REPORT_ERROR("Preprocessing::convertHelicalLineCoordsToMetaDataTable: MetadataTable should have .star extension. Error(s) in " + fn_in);

	// Read input STAR file
	MetaDataTable MD_in;
	MD_in.read(fn_in);
	if (MD_in.numberOfObjects() < 1)
		return;

	if ((!MD_in.containsLabel(EMDL_IMAGE_COORD_X)) || (!MD_in.containsLabel(EMDL_IMAGE_COORD_Y)) ||
		(!MD_in.containsLabel(EMDL_PARTICLE_SELECTION_TYPE)))
		REPORT_ERROR("Preprocessing::convertHelicalLineCoordsToMetaDataTable: Input STAR file does not contain X, Y coordinates or particle selection type! Error(s) in " + fn_in);

	MD_out.clear();
	MD_out.addLabel(EMDL_IMAGE_COORD_X);
	MD_out.addLabel(EMDL_IMAGE_COORD_Y);
	MD_out.addLabel(EMDL_PARTICLE_HELICAL_TUBE_ID);
	MD_out.addLabel(EMDL_ORIENT_TILT_PRIOR);
	MD_out.addLabel(EMDL_ORIENT_PSI_PRIOR);
	MD_out.addLabel(EMDL_PARTICLE_HELICAL_TRACK_LENGTH_ANGSTROM);
	MD_out.addLabel(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO);
	RFLOAT psi_prior_flip_ratio = (bimodal_angular_priors) ? BIMODAL_PSI_PRIOR_FLIP_RATIO : UNIMODAL_PSI_PRIOR_FLIP_RATIO;

	int filament_id = 0;
	RFLOAT filament_length = 0.;
	RFLOAT remaining_step = 0.;
	RFLOAT step_A = nr_asu * rise_A;
	RFLOAT step_pix = step_A / pixel_size_A;

	total_tubes = total_segments = 0;
	int my_type = 0, my_prev_type = 0;
	bool is_first = false;
	RFLOAT my_xcoord, my_ycoord, prev_xcoord, prev_ycoord;
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MD_in)
	{
		MD_in.getValue(EMDL_IMAGE_COORD_X, my_xcoord);
		MD_in.getValue(EMDL_IMAGE_COORD_Y, my_ycoord);
		MD_in.getValue(EMDL_PARTICLE_SELECTION_TYPE, my_type);
		if (my_type != my_prev_type)
		{
			if (is_first)
			{
				std::cerr << "WARNING: encountered a filament with only a single point in " << fn_in << std::endl;
				continue;
			}

			is_first = true;
			filament_length = 0.;
			remaining_step = 0.;
			filament_id++;
			total_tubes++;
			total_segments++;
			addOneHelicalSegment(MD_out, my_xcoord, my_ycoord,
			                     filament_id, 0., filament_length, psi_prior_flip_ratio);
		}
		else
		{
			RFLOAT dist = sqrt((my_xcoord - prev_xcoord) * (my_xcoord - prev_xcoord) + (my_ycoord - prev_ycoord) * (my_ycoord - prev_ycoord));
			RFLOAT added = -remaining_step;
			while (added < dist)
			{
				added += step_pix;
				total_segments++;
				filament_length += step_A;
				RFLOAT new_x = prev_xcoord + (added / dist) * (my_xcoord - prev_xcoord);
				RFLOAT new_y = prev_ycoord + (added / dist) * (my_ycoord - prev_ycoord);
				RFLOAT psi_prior = -RAD2DEG(atan2(my_ycoord - prev_ycoord, my_xcoord - prev_xcoord));
				if (is_first) MD_out.setValue(EMDL_ORIENT_PSI_PRIOR, psi_prior, MD_out.numberOfObjects() - 1);
				addOneHelicalSegment(MD_out, new_x, new_y, filament_id,
				                     psi_prior, filament_length, psi_prior_flip_ratio);
			}
			remaining_step = added - dist;
			is_first = false;
		}

		prev_xcoord = my_xcoord;
		prev_ycoord = my_ycoord;
		my_prev_type = my_type;
	}
}

void Preprocessing::readHelicalCoordinatesWithDims(
	FileName fn_mic, FileName fn_coord, MetaDataTable &MD,
	int xdim, int ydim, int zdim, long int ndim, RFLOAT mic_angpix)
{
	MD.clear();
	bool is_3D = false;
	if (ndim != 1)
		REPORT_ERROR("Preprocessing::readCoordinates ERROR: Extraction of helical segments - " + (std::string)(fn_mic) + " is a stack, not a 2D micrograph or 3D tomogram!");
	if (zdim > 1)
		is_3D = true;

	bool is_star = (fn_coord.getExtension() == "star");
	bool is_box = (fn_coord.getExtension() == "box");
	bool is_coords = (fn_coord.getExtension() == "coords");
	if ((!is_star) && (!is_box) && (!is_coords))
		REPORT_ERROR("Preprocessing::readCoordinates ERROR: Extraction of helical segments - Unknown file extension (RELION *.star, EMAN2 *.box and XIMDISP *.coords are supported).");
	if ((is_3D) && (!is_star))
		REPORT_ERROR("Preprocessing::readCoordinates ERROR: Extraction of 3D helical subtomograms - Only STAR coordinate files are supported!");

	int total_segments, total_tubes;
	if (is_star)
	{
		if (do_startend || do_lines)
		{
			if (is_3D)
				REPORT_ERROR("Preprocessing::readCoordinates ERROR: Cannot extract 3D helical subtomograms from start-end coordinates!");
			if (do_lines) convertHelicalLineCoordsToMetaDataTable(fn_coord, MD, total_segments, total_tubes, helical_nr_asu, helical_rise, mic_angpix, xdim, ydim, extract_size, helical_bimodal_angular_priors, helical_cut_into_segments);
			else convertHelicalTubeCoordsToMetaDataTable(fn_coord, MD, total_segments, total_tubes, helical_nr_asu, helical_rise, mic_angpix, xdim, ydim, extract_size, helical_bimodal_angular_priors, helical_cut_into_segments);
		}
		else
			convertHelicalSegmentCoordsToMetaDataTable(fn_coord, MD, total_segments, is_3D, xdim, ydim, zdim, extract_size, helical_bimodal_angular_priors);
	}
	else if (is_box)
	{
		if (do_startend)
			convertEmanHelicalTubeCoordsToMetaDataTable(fn_coord, MD, total_segments, total_tubes, helical_nr_asu, helical_rise, mic_angpix, xdim, ydim, extract_size, helical_bimodal_angular_priors, helical_cut_into_segments);
		else if (do_lines)
			REPORT_ERROR("ERROR: extracting lines for EMAN box files is not possible");
		else
			convertEmanHelicalSegmentCoordsToMetaDataTable(fn_coord, MD, total_segments, total_tubes, mic_angpix, xdim, ydim, extract_size, helical_bimodal_angular_priors);
	}
	else if (is_coords)
	{
		if (do_startend)
			convertXimdispHelicalTubeCoordsToMetaDataTable(fn_coord, MD, total_segments, total_tubes, helical_nr_asu, helical_rise, mic_angpix, xdim, ydim, extract_size, helical_bimodal_angular_priors, helical_cut_into_segments);
		else if (do_lines)
			REPORT_ERROR("ERROR: extracting lines for Ximdisp coordinate files is not possible");
		else
			convertXimdispHelicalSegmentCoordsToMetaDataTable(fn_coord, MD, total_segments, total_tubes, mic_angpix, xdim, ydim, extract_size, helical_bimodal_angular_priors);
	}
	else
		REPORT_ERROR("Preprocessing::readCoordinates ERROR: Extraction of helical segments - Unknown file extension (RELION *.star, EMAN2 *.box and XIMDISP *.coords are supported).");
}

void Preprocessing::readHelicalCoordinates(FileName fn_mic, FileName fn_coord, MetaDataTable &MD)
{
	MD.clear();

	// Get micrograph name and check it exists
	if (!exists(fn_mic))
	{
		std::cerr << "WARNING: cannot find micrograph file " << fn_mic << std::endl;
		return;
	}

	// Read the header of the micrograph to see X and Y dimensions
	Image<RFLOAT> Imic;
	Imic.read(fn_mic, false, -1, false);

	int xdim, ydim, zdim;
	long int ndim;
	Imic.getDimensions(xdim, ydim, zdim, ndim);
	readHelicalCoordinatesWithDims(fn_mic, fn_coord, MD, xdim, ydim, zdim, ndim, angpix);
}

bool Preprocessing::extractParticlesFromFieldOfView(FileName fn_mic, long int imic)
{
	FileName fn_pre, fn_jobnr, fn_post;
	decomposePipelineFileName(fn_mic, fn_pre, fn_jobnr, fn_post);
	FileName fn_output_img_root = fn_part_dir + fn_post.withoutExtension();
	FileName fn_oristack = fn_post.withoutExtension() + "_extract.mrcs";
	FileName fn_star = fn_output_img_root + "_extract.star";

	if (exists(fn_star) && only_extract_unfinished)
		return true;

	TIMING_TIC(TIMING_READ_COORD);
	MetaDataTable MDin, MDout;
	if (fn_data != "")
	{
		MDin = buildReextractTableForMic(imic, fn_mic, angpix, /*apply_recenter_bounds=*/true);
	}
	else
	{
		FileName fn_coord = micname2coordname[fn_mic];
		if (!exists(fn_coord))
			return false;
		if (do_extract_helix)
			readHelicalCoordinates(fn_mic, fn_coord, MDin);
		else
			readCoordinates(fn_coord, MDin);
	}
	TIMING_TOC(TIMING_READ_COORD);

	if (selection_type > 0)
	{
		if (!MDin.containsLabel(EMDL_PARTICLE_SELECTION_TYPE))
			REPORT_ERROR("ERROR: cannot find rlnParticleSelectionType in coordinate file, but --selection_type argument was specified.");
		MDin = subsetMetaDataTable(MDin, EMDL_PARTICLE_SELECTION_TYPE, selection_type, selection_type);
	}

	if (fabs(extract_minimum_fom + 999.) > 1e-6)
	{
		if (!MDin.containsLabel(EMDL_PARTICLE_AUTOPICK_FOM) && MDin.numberOfObjects() > 0)
			REPORT_ERROR("ERROR: cannot apply minimum threshold for FOM, as input coordinate file does not contain rlnAutopickFigureOfMerit label.");
		MetaDataTable MDcopy;
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDin)
		{
			RFLOAT fom;
			MDin.getValue(EMDL_PARTICLE_AUTOPICK_FOM, fom);
			if (fom > extract_minimum_fom)
				MDcopy.addObject(MDin.getObject(current_object));
		}
		MDin = MDcopy;
	}

	if (MDin.numberOfObjects() > 0)
	{
		TIMING_TIC(TIMING_BIAS_CORRECT);
		if (ABS(extract_bias_x) > 0 || ABS(extract_bias_y) > 0)
		{
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDin)
			{
				RFLOAT xcoor, ycoor;
				MDin.getValue(EMDL_IMAGE_COORD_X, xcoor);
				MDin.getValue(EMDL_IMAGE_COORD_Y, ycoor);
				MDin.setValue(EMDL_IMAGE_COORD_X, xcoor + extract_bias_x);
				MDin.setValue(EMDL_IMAGE_COORD_Y, ycoor + extract_bias_y);
			}
		}
		TIMING_TOC(TIMING_BIAS_CORRECT);

		int npos = MDin.numberOfObjects();
		if (npos < 10)
			std::cerr << "Warning: There are only " << npos << " particles in micrograph " << fn_mic << ". Consider joining multiple micrographs into one group. " << std::endl;

		if (!exists(fn_mic))
		{
			std::cerr << "WARNING: Skipping " << fn_mic << ", which has " << npos << " particles, because cannot find the file..." << std::endl;
			return false;
		}

		if (dimensionality == 3)
		{
			do_ramp = false;
			if (do_phase_flip || do_premultiply_ctf)
				REPORT_ERROR("extractParticlesFromFieldOfView ERROR: cannot do CTF premultiplication or phase flipping as dimensionality is not 2!");
		}

		long int my_current_nr_images = 0;
		RFLOAT all_avg = 0;
		RFLOAT all_stddev = 0;
		RFLOAT all_minval = LARGE_NUMBER;
		RFLOAT all_maxval = -LARGE_NUMBER;

		extractParticlesFromOneMicrograph(MDin, fn_mic, imic, fn_output_img_root, fn_oristack,
				my_current_nr_images, npos, all_avg, all_stddev, all_minval, all_maxval);

		MDout.append(MDin);
		my_current_nr_images += npos;

		TIMING_TOC(TIMING_EXTCT_FROM_FRAME);

		writeStarAtomically(fn_star, MDout);
		return true;
	}
	else
	{
		std::cerr << " WARNING: no particles on micrograph: " << fn_mic << std::endl;
		return false;
	}
}

// Standalone/3D per-micrograph extraction (uses contiguous MrcsBufferedStackWriter for 2D stacks,
// and standard per-volume .mrc writes for 3D subtomograms).
void Preprocessing::extractParticlesFromOneMicrograph(MetaDataTable &MD,
		FileName fn_mic, int imic,
		FileName fn_output_img_root, FileName fn_oristack, long int &my_current_nr_images, long int my_total_nr_images,
		RFLOAT &all_avg, RFLOAT &all_stddev, RFLOAT &all_minval, RFLOAT &all_maxval)
{
	Image<RFLOAT> Ipart, Imic;

	bool MDin_has_optics_group = MD.containsLabel(EMDL_IMAGE_OPTICS_GROUP);
	bool MDin_has_beamtilt = (MD.containsLabel(EMDL_IMAGE_BEAMTILT_X) || MD.containsLabel(EMDL_IMAGE_BEAMTILT_Y));
	bool MDin_has_ctf = MD.containsLabel(EMDL_CTF_DEFOCUSU);
	bool MDin_has_tiltgroup = MD.containsLabel(EMDL_PARTICLE_BEAM_TILT_CLASS);
	bool MDin_has_mic_tilt_angle = MD.containsLabel(EMDL_MICROGRAPH_TILT_ANGLE);
	bool MDin_has_mic_tilt_axis = MD.containsLabel(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION);
	bool MDin_has_mic_ice_thickness = MD.containsLabel(EMDL_MICROGRAPH_ICE_THICKNESS);
	int my_extract_size = (do_phase_flip || do_premultiply_ctf) ? premultiply_ctf_extract_size : extract_size;
	RFLOAT my_angpix = angpix;

	TIMING_TIC(TIMING_READ_IMG);
	Imic.read(fn_mic);
	RFLOAT mic_avg = (do_phase_flip || do_premultiply_ctf || do_recenter
	                  || XSIZE(Imic()) < extract_size || YSIZE(Imic()) < extract_size)
	                 ? Imic().computeAvg() : 0.0;
	TIMING_TOC(TIMING_READ_IMG);

	CTF ctf;
	int optics_group = 0;
	if (mic_star_has_ctf || keep_ctf_from_micrographs)
	{
		ctf.readByGroup(MDmics, &obsModelMic, imic);
		if (do_premultiply_ctf && (!MDin_has_ctf || keep_ctf_from_micrographs))
		{
			if (std::fabs(static_cast<double>(ctf.scale) - 1.0) > 1e-4)
				warnPremultiplyCtfScaleOnce(verb);
			ctf.scale = 1.0;
		}
		optics_group = obsModelMic.getOpticsGroup(MDmics, imic);
		obsModelMic.setBoxSize(optics_group, my_extract_size);
		obsModelMic.opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, my_angpix, optics_group);
	}

	const bool output_is_2d_stack = (dimensionality == 2 || do_project_3d);
	const int out_box = do_rewindow ? window : (do_rescale ? scale : extract_size);
	relion_io::MrcsBufferedStackWriter stack_writer;
	if (output_is_2d_stack)
	{
		stack_writer.open(
			fn_output_img_root + ".mrcs",
			out_box, out_box, output_angpix, write_float16,
			relion_io::MrcsBufferedStackWriter::StatsMode::RMS_OF_SLICE_STDDEV);
	}

	MultidimArray<Complex> FT;
	FourierTransformer transformer;
	int ipos = 0;
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MD)
	{
		RFLOAT dxpos, dypos, dzpos;
		long int xpos, ypos, zpos = 0;
		long int x0, xF, y0, yF, z0 = 0, zF = 0;
		MD.getValue(EMDL_IMAGE_COORD_X, dxpos);
		MD.getValue(EMDL_IMAGE_COORD_Y, dypos);
		xpos = (long int)dxpos;
		ypos = (long int)dypos;

		x0 = xpos + FIRST_XMIPP_INDEX(my_extract_size);
		xF = xpos + LAST_XMIPP_INDEX(my_extract_size);
		y0 = ypos + FIRST_XMIPP_INDEX(my_extract_size);
		yF = ypos + LAST_XMIPP_INDEX(my_extract_size);
		if (dimensionality == 3)
		{
			MD.getValue(EMDL_IMAGE_COORD_Z, dzpos);
			zpos = (long int)dzpos;
			z0 = zpos + FIRST_XMIPP_INDEX(extract_size);
			zF = zpos + LAST_XMIPP_INDEX(extract_size);
		}

		if (!do_recenter)
		{
			if (yF < 0 || y0 >= YSIZE(Imic()) || xF < 0 || x0 >= XSIZE(Imic()) ||
				(dimensionality == 3 && (zF < 0 || z0 >= ZSIZE(Imic()))))
			{
				std::cerr << " micrograph x,y,z,n-size= " << XSIZE(Imic()) << " , " << YSIZE(Imic()) << " , " << ZSIZE(Imic()) << " , " << NSIZE(Imic()) << std::endl;
				std::cerr << " particle position= " << xpos << " , " << ypos;
				if (dimensionality == 3)
					std::cerr << " , " << zpos;
				std::cerr << std::endl;
				REPORT_ERROR("Preprocessing::extractParticlesFromOneFrame ERROR: particle" + integerToString(ipos + 1) + " lies completely outside micrograph " + fn_mic);
			}
		}

		if (MDin_has_ctf && !keep_ctf_from_micrographs)
		{
			ctf.readByGroup(MD, &obsModelPart);
			if (do_premultiply_ctf)
			{
				if (std::fabs(static_cast<double>(ctf.scale) - 1.0) > 1e-4)
					warnPremultiplyCtfScaleOnce(verb);
				ctf.scale = 1.0;
			}
			optics_group = obsModelPart.getOpticsGroup(MD);
			if (obsModelPart.getBoxSize(optics_group) != my_extract_size)
				obsModelPart.setBoxSize(optics_group, my_extract_size);
			obsModelPart.opticsMdt.getValue(EMDL_MICROGRAPH_PIXEL_SIZE, my_angpix, optics_group);
		}

		TIMING_TIC(TIMING_WINDOW);
		if (dimensionality == 3)
			Imic().window(Ipart(), z0, y0, x0, zF, yF, xF);
		else
			Imic().window(Ipart(), y0, x0, yF, xF, mic_avg);
		Ipart().setXmippOrigin();
		TIMING_TOC(TIMING_WINDOW);

		if (do_phase_flip || do_premultiply_ctf)
		{
			transformer.FourierTransform(Ipart(), FT, false);

			MultidimArray<RFLOAT> Fctf;
			Fctf.resize(YSIZE(FT), XSIZE(FT));
			if (do_premultiply_ctf)
				ctf.scale = 1.0;
			ctf.getFftwImage(Fctf, my_extract_size, my_extract_size, my_angpix, false, do_phase_flip, do_ctf_intact_first_peak, true, false);

			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(FT)
			{
				DIRECT_MULTIDIM_ELEM(FT, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
			}

			transformer.inverseFourierTransform(FT, Ipart());

			if (extract_size != premultiply_ctf_extract_size)
			{
				Ipart().window(FIRST_XMIPP_INDEX(extract_size), FIRST_XMIPP_INDEX(extract_size),
				               LAST_XMIPP_INDEX(extract_size), LAST_XMIPP_INDEX(extract_size));
			}
		}

		TIMING_TIC(TIMING_BOUNDARY);
		Ipart().setXmippOrigin();

		if (x0 < 0 || xF >= XSIZE(Imic()))
		{
			FOR_ALL_ELEMENTS_IN_ARRAY3D(Ipart())
			{
				if (j + xpos < 0)
					A3D_ELEM(Ipart(), k, i, j) = A3D_ELEM(Ipart(), k, i, -xpos);
				else if (j + xpos >= XSIZE(Imic()))
					A3D_ELEM(Ipart(), k, i, j) = A3D_ELEM(Ipart(), k, i, XSIZE(Imic()) - xpos - 1);
			}
		}

		if (y0 < 0 || yF >= YSIZE(Imic()))
		{
			FOR_ALL_ELEMENTS_IN_ARRAY3D(Ipart())
			{
				if (i + ypos < 0)
					A3D_ELEM(Ipart(), k, i, j) = A3D_ELEM(Ipart(), k, -ypos, j);
				else if (i + ypos >= YSIZE(Imic()))
					A3D_ELEM(Ipart(), k, i, j) = A3D_ELEM(Ipart(), k, YSIZE(Imic()) - ypos - 1, j);
			}
		}

		if (dimensionality == 3)
		{
			if (z0 < 0 || zF >= ZSIZE(Imic()))
			{
				FOR_ALL_ELEMENTS_IN_ARRAY3D(Ipart())
				{
					if (k + zpos < 0)
						A3D_ELEM(Ipart(), k, i, j) = A3D_ELEM(Ipart(), -zpos, i, j);
					else if (k + zpos >= ZSIZE(Imic()))
						A3D_ELEM(Ipart(), k, i, j) = A3D_ELEM(Ipart(), ZSIZE(Imic()) - zpos - 1, i, j);
				}
			}
		}

		if (dimensionality == 3 && do_project_3d)
		{
			Image<RFLOAT> Iproj(YSIZE(Ipart()), XSIZE(Ipart()));
			Iproj().setXmippOrigin();
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(Ipart())
			{
				DIRECT_A2D_ELEM(Iproj(), i, j) += DIRECT_A3D_ELEM(Ipart(), k, i, j);
			}
			Ipart = Iproj;
		}
		TIMING_TOC(TIMING_BOUNDARY);

		RFLOAT tilt_deg = 0., psi_deg = 0.;
		if (do_extract_helix)
		{
			MD.getValue(EMDL_ORIENT_TILT_PRIOR, tilt_deg);
			MD.getValue(EMDL_ORIENT_PSI_PRIOR, psi_deg);
		}

		TIMING_TIC(TIMING_PRE_IMG_OPS);
		if (output_is_2d_stack)
		{
			Ipart().setXmippOrigin();
			if (do_rescale) rescale(Ipart, scale);
			if (do_rewindow) rewindow(Ipart, window);
			Ipart().setXmippOrigin();
			if (do_normalise)
			{
				RFLOAT bg_helical_radius = (helical_tube_outer_diameter * 0.5) / angpix;
				if (do_rescale)
					bg_helical_radius *= scale / extract_size;
				normalise(Ipart, bg_radius, white_dust_stddev, black_dust_stddev, do_ramp,
				          do_extract_helix, bg_helical_radius, tilt_deg, psi_deg);
			}
			if (do_invert_contrast) invert_contrast(Ipart);
			if (sizeof(RFLOAT) == sizeof(double))
			{
				stack_writer.appendSliceFromFP64(reinterpret_cast<const double *>(MULTIDIM_ARRAY(Ipart())));
			}
			else
			{
				const size_t np = static_cast<size_t>(NZYXSIZE(Ipart()));
				std::vector<double> tmp(np);
				const RFLOAT *src = MULTIDIM_ARRAY(Ipart());
				for (size_t k = 0; k < np; k++) tmp[k] = static_cast<double>(src[k]);
				stack_writer.appendSliceFromFP64(tmp.data());
			}
		}
		else
		{
			performPerImageOperations(Ipart, fn_output_img_root, my_current_nr_images + ipos, my_total_nr_images,
			                          tilt_deg, psi_deg, all_avg, all_stddev, all_minval, all_maxval);
		}
		TIMING_TOC(TIMING_PRE_IMG_OPS);

		TIMING_TIC(TIMING_REST);
		FileName fn_img;
		if (Ipart().getDim() == 3)
			fn_img.compose(fn_output_img_root, my_current_nr_images + ipos + 1, "mrc");
		else
			fn_img.compose(my_current_nr_images + ipos + 1, fn_output_img_root + ".mrcs");
		MD.setValue(EMDL_IMAGE_NAME, fn_img);
		MD.setValue(EMDL_MICROGRAPH_NAME, fn_mic);

		if (!MDin_has_optics_group)
		{
			int og_1b;
			MDmics.getValue(EMDL_IMAGE_OPTICS_GROUP, og_1b, imic);
			MD.setValue(EMDL_IMAGE_OPTICS_GROUP, og_1b);
		}

		if (mic_star_has_ctf)
		{
			if (!MDin_has_ctf || keep_ctf_from_micrographs)
			{
				RFLOAT maxres, fom;
				if (MDmics.containsLabel(EMDL_CTF_MAXRES))
				{
					MDmics.getValue(EMDL_CTF_MAXRES, maxres, imic);
					MD.setValue(EMDL_CTF_MAXRES, maxres);
				}
				if (MDmics.containsLabel(EMDL_CTF_FOM))
				{
					MDmics.getValue(EMDL_CTF_FOM, fom, imic);
					MD.setValue(EMDL_CTF_FOM, fom);
				}
				ctf.write(MD);
			}

			if (!MDin_has_beamtilt || keep_ctf_from_micrographs)
			{
				RFLOAT tilt_x, tilt_y;
				if (MDmics.containsLabel(EMDL_IMAGE_BEAMTILT_X))
				{
					MDmics.getValue(EMDL_IMAGE_BEAMTILT_X, tilt_x, imic);
					MD.setValue(EMDL_IMAGE_BEAMTILT_X, tilt_x);
				}
				if (MDmics.containsLabel(EMDL_IMAGE_BEAMTILT_Y))
				{
					MDmics.getValue(EMDL_IMAGE_BEAMTILT_Y, tilt_y, imic);
					MD.setValue(EMDL_IMAGE_BEAMTILT_Y, tilt_y);
				}
			}

			if (!MDin_has_tiltgroup && MDmics.containsLabel(EMDL_PARTICLE_BEAM_TILT_CLASS))
			{
				int tilt_class;
				MDmics.getValue(EMDL_PARTICLE_BEAM_TILT_CLASS, tilt_class, imic);
				MD.setValue(EMDL_PARTICLE_BEAM_TILT_CLASS, tilt_class);
			}
		}

		if (MDmics.containsLabel(EMDL_MICROGRAPH_TILT_ANGLE) && (!MDin_has_mic_tilt_angle || keep_ctf_from_micrographs))
		{
			RFLOAT tilt_ang;
			if (MDmics.getValue(EMDL_MICROGRAPH_TILT_ANGLE, tilt_ang, imic))
				MD.setValue(EMDL_MICROGRAPH_TILT_ANGLE, tilt_ang);
		}
		if (MDmics.containsLabel(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION) && (!MDin_has_mic_tilt_axis || keep_ctf_from_micrographs))
		{
			RFLOAT tilt_axis;
			if (MDmics.getValue(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION, tilt_axis, imic))
				MD.setValue(EMDL_MICROGRAPH_TILT_AXIS_DIRECTION, tilt_axis);
		}
		if (MDmics.containsLabel(EMDL_MICROGRAPH_ICE_THICKNESS) && (!MDin_has_mic_ice_thickness || keep_ctf_from_micrographs))
		{
			RFLOAT ice_thick;
			if (MDmics.getValue(EMDL_MICROGRAPH_ICE_THICKNESS, ice_thick, imic))
				MD.setValue(EMDL_MICROGRAPH_ICE_THICKNESS, ice_thick);
		}

		if (do_premultiply_ctf && MD.containsLabel(EMDL_CTF_SCALEFACTOR))
		{
			RFLOAT sc = 1.0;
			if (MD.getValue(EMDL_CTF_SCALEFACTOR, sc) && sc != 1.0)
				MD.setValue(EMDL_CTF_SCALEFACTOR, static_cast<RFLOAT>(1.0));
		}
		TIMING_TOC(TIMING_REST);

		ipos++;
	}

	if (output_is_2d_stack)
		stack_writer.finalize();
}

void Preprocessing::runOperateOnInputFile()
{
	Image<RFLOAT> Iout;
	long int Nimg;

	if (fn_operate_in.isStarFile())
	{
		REPORT_ERROR("ERROR: this functionality is no longer supported on STAR files. You can still operate on image stacks.");
	}
	else
	{
		Iout.read(fn_operate_in, false);
		Nimg = NSIZE(Iout());
	}

	int in_nx = 0, in_ny = 0, in_nz = 1;
	long int in_nn = 0;
	Iout.getDimensions(in_nx, in_ny, in_nz, in_nn);

	// Fix stock bug: initialize angpix & output_angpix cleanly from input header (default 1.0)
	RFLOAT in_angpix = 1.0;
	if (Iout.MDMainHeader.containsLabel(EMDL_IMAGE_SAMPLINGRATE_X))
	{
		Iout.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, in_angpix);
		if (!(in_angpix > 0.0) || !std::isfinite(in_angpix))
			in_angpix = 1.0;
	}
	angpix = in_angpix;
	output_angpix = in_angpix;
	if (do_rescale && in_nx > 0)
		output_angpix *= static_cast<RFLOAT>(in_nx) / static_cast<RFLOAT>(scale);

	// Fallback cleanly for 3D volumes or empty input
	if (in_nz > 1 || Nimg <= 0)
	{
		Image<RFLOAT> Ipart;
		RFLOAT all_avg = 0, all_stddev = 0, all_minval = LARGE_NUMBER, all_maxval = -LARGE_NUMBER;
		init_progress_bar(Nimg);
		int barstep = XMIPP_MAX(1, Nimg / 120);
		for (long int i = 0; i < Nimg; i++)
		{
			Ipart.clear();
			Ipart.read(fn_operate_in, true, i);
			performPerImageOperations(Ipart, fn_operate_out.withoutExtension(), i, Nimg,
			                          0., 0., all_avg, all_stddev, all_minval, all_maxval);
			if (i % barstep == 0) progress_bar(i);
		}
		progress_bar(Nimg);
		std::cout << " Done writing to " << fn_operate_out << std::endl;
		return;
	}

	// 2D stack fast path: MrcsFastReader sequential reads + OpenMP/GPU + MrcsBufferedStackWriter(RMS_OF_SLICE_STDDEV)
	if (do_rescale && in_nx != in_ny)
		REPORT_ERROR("windowFourierTransform ERROR: the Fourier transform should be of an image with equal sizes in all dimensions!");

	const int post_res_ny = do_rescale ? scale : in_ny;
	const int post_res_nx = do_rescale ? scale : in_nx;
	const int out_ny = do_rewindow ? window : post_res_ny;
	const int out_nx = do_rewindow ? window : post_res_nx;

	if (do_normalise && 2 * bg_radius > out_nx)
		REPORT_ERROR("normalise ERROR: 2*bg_radius is larger than image size!");

	BgCircleGeom bg_geom;
	if (do_normalise)
	{
		bg_geom.build(out_ny, out_nx, bg_radius);
		if (!bg_geom.valid)
			REPORT_ERROR("image.cpp::calculateBackgroundAvgStddev(): No pixels in background are found. Radius of circular mask is too large.");
	}

	ScopedFftwPlanThreads fftw_guard(1);
	fftw_plan plan_res_r2c = NULL, plan_res_c2r = NULL;
	if (do_rescale)
	{
		plan_res_r2c = relion_fftw::AlignedPlanCache2D::getR2C(in_ny, in_nx);
		plan_res_c2r = relion_fftw::AlignedPlanCache2D::getC2R(scale, scale);
	}

	const bool has_dust = do_normalise && (white_dust_stddev > 0.0 || black_dust_stddev > 0.0);
	const size_t in_pix = static_cast<size_t>(in_ny) * static_cast<size_t>(in_nx);
	const size_t out_pix = static_cast<size_t>(out_ny) * static_cast<size_t>(out_nx);
	const size_t out_slice_bytes = out_pix * (write_float16 ? 2ULL : 4ULL);

	// Check if MrcsFastReader can stream this stack sequentially without per-slice reopens
	bool use_fast_mrcs_in = false;
	if (MrcsFastReader::isFastMrcsEligible(fn_operate_in, 1))
	{
		const FileName clean_path = MrcsFastReader::stripFormatSuffix(fn_operate_in);
		int test_fd = ::open(clean_path.c_str(), O_RDONLY);
		if (test_fd >= 0)
		{
			MrcsFastReader::MrcsStackMeta meta;
			if (MrcsFastReader::parseMrcHeader(test_fd, meta) &&
				meta.nx == in_nx && meta.ny == in_ny && meta.nz == Nimg)
			{
				use_fast_mrcs_in = true;
			}
			::close(test_fd);
		}
	}

	// Optional opt-in GPU context when --gpu && do_rescale && square even box
#ifdef _CUDA_ENABLED
	struct GpuOpGuard
	{
		CudaPreprocess2DContext *ctx = NULL;
		~GpuOpGuard()
		{
			if (ctx) { cudaPreprocess2DDestroy(ctx); ctx = NULL; }
		}
	} gpu_op;

	if (do_gpu && do_rescale && in_nx == in_ny && (in_nx & 1) == 0 && (out_nx & 1) == 0 && out_nx == out_ny)
	{
		CudaPreprocess2DConfig gcfg{};
		gcfg.gpu_dev_id = gpu_dev_id;
		gcfg.min_free_bytes = min_free_gpu_bytes;
		gcfg.extract_size = in_nx;
		gcfg.ctf_extract_size = in_nx;
		gcfg.scale = scale;
		gcfg.window = do_rewindow ? window : scale;
		gcfg.out_size = out_nx;
		gcfg.do_ctf = 0;
		gcfg.do_phase_flip = 0;
		gcfg.do_ctf_intact_first_peak = 0;
		gcfg.do_rescale = 1;
		gcfg.do_rewindow = do_rewindow ? 1 : 0;
		gcfg.do_normalise = do_normalise ? 1 : 0;
		gcfg.do_ramp = do_ramp ? 1 : 0;
		gcfg.do_invert_contrast = do_invert_contrast ? 1 : 0;
		gcfg.bg_radius = bg_radius;
		gcfg.white_dust_stddev = white_dust_stddev;
		gcfg.black_dust_stddev = black_dust_stddev;
		gcfg.write_float16 = write_float16 ? 1 : 0;
		gcfg.init_mic_pixels = 0;
		gcfg.is_operate_mode = 1;

		std::string fail_reason;
		gpu_op.ctx = cudaPreprocess2DCreate(gcfg, NULL, 0, fail_reason);
		if (!gpu_op.ctx && verb > 0)
		{
			std::cerr << " + WARNING: GPU --operate_on unavailable (" << fail_reason
			          << "); falling back to CPU (--j " << nr_threads << ")." << std::endl;
		}
	}
#endif

	const FileName fn_out_mrcs = fn_operate_out.withoutExtension() + ".mrcs";
	relion_io::MrcsBufferedStackWriter writer;
	writer.open(
		fn_out_mrcs, out_nx, out_ny, output_angpix, write_float16,
		relion_io::MrcsBufferedStackWriter::StatsMode::RMS_OF_SLICE_STDDEV);

	const size_t max_in_batch_bytes = 64ULL << 20;
	const int batch_cap = std::max(1, std::min<int>(256, static_cast<int>(max_in_batch_bytes / std::max<size_t>(1, in_pix * sizeof(float)))));

	std::vector<float> in_batch_f32(static_cast<size_t>(batch_cap) * in_pix);
	std::vector<uint8_t> raw_scratch;
	std::vector<unsigned char> out_batch(static_cast<size_t>(batch_cap) * out_slice_bytes);
	std::vector<relion_io::MrcsBufferedStackWriter::SliceStats> batch_stats(batch_cap);
	std::vector<int> batch_skip_norm(batch_cap, 0);

	// Per-thread aligned scratch
	const int max_omp = std::max(1, nr_threads);
	struct OpThreadWork
	{
		relion_fftw::AlignedBuffer<double> real_a;
		relion_fftw::AlignedBuffer<double> real_b;
		relion_fftw::AlignedBuffer<fftw_complex> ft_a;
		relion_fftw::AlignedBuffer<fftw_complex> ft_b;
	};
	std::vector<OpThreadWork> twork(max_omp);
	const size_t max_real = std::max(in_pix, std::max(static_cast<size_t>(post_res_ny) * post_res_nx, out_pix));
	for (int t = 0; t < max_omp; t++)
	{
		twork[t].real_a.ensure(max_real);
		twork[t].real_b.ensure(max_real);
		if (do_rescale)
		{
			twork[t].ft_a.ensure(static_cast<size_t>(in_ny) * static_cast<size_t>(in_nx / 2 + 1));
			twork[t].ft_b.ensure(static_cast<size_t>(scale) * static_cast<size_t>(scale / 2 + 1));
		}
	}

	// Open fallback fImageHandler once if non-MRC
	fImageHandler hFileFallback;
	if (!use_fast_mrcs_in)
		hFileFallback.openFile(fn_operate_in, WRITE_READONLY);

	init_progress_bar(Nimg);
	const long int barstep = XMIPP_MAX(1L, Nimg / 120);
	long int next_bar = 0;

	for (long int i0 = 0; i0 < Nimg; i0 += batch_cap)
	{
		const int nb = static_cast<int>(std::min<long int>(batch_cap, Nimg - i0));

		// Read batch of float32 slices sequentially
		bool read_ok = false;
		if (use_fast_mrcs_in)
		{
			std::vector<MrcsFastReader::SliceRequest> reqs(nb);
			for (int k = 0; k < nb; k++)
			{
				reqs[k].slice_idx = i0 + k;
				reqs[k].dst_index = static_cast<size_t>(k);
			}
			read_ok = MrcsFastReader::readSortedStackRaw(
				fn_operate_in, reqs, raw_scratch,
				[&](size_t dst_idx, const uint8_t *raw_ptr, const MrcsFastReader::MrcsStackMeta &meta) -> bool
				{
					MrcsFastReader::decodeSlice<float>(
						raw_ptr, in_pix, meta.mode, meta.swap,
						in_batch_f32.data() + dst_idx * in_pix);
					return true;
				});
		}
		if (!read_ok)
		{
			if (use_fast_mrcs_in)
			{
				use_fast_mrcs_in = false;
				hFileFallback.openFile(fn_operate_in, WRITE_READONLY);
			}
			Image<float> If;
			for (int k = 0; k < nb; k++)
			{
				If.clear();
				if (hFileFallback.isTiff || hFileFallback.fimg == NULL)
					If.read(fn_operate_in, true, i0 + k);
				else
					If.readFromOpenFile(fn_operate_in, hFileFallback, i0 + k);
				std::memcpy(in_batch_f32.data() + static_cast<size_t>(k) * in_pix,
				            MULTIDIM_ARRAY(If()), in_pix * sizeof(float));
			}
		}

		bool done_on_gpu = false;
#ifdef _CUDA_ENABLED
		if (gpu_op.ctx != NULL)
		{
			std::vector<CudaPreprocess2DSliceStats> gstats(nb);
			if (cudaPreprocess2DProcessOperateChunk(
					gpu_op.ctx, in_batch_f32.data(), nb,
					has_dust ? &rnd_gaus : NULL,
					out_batch.data(), gstats.data(), batch_skip_norm.data()))
			{
				for (int k = 0; k < nb; k++)
				{
					batch_stats[k].min_val = gstats[k].min_val;
					batch_stats[k].max_val = gstats[k].max_val;
					batch_stats[k].sum_val = gstats[k].sum_val;
					batch_stats[k].sum2_val = gstats[k].sum2_val;
					batch_stats[k].slice_std = gstats[k].slice_std;
				}
				done_on_gpu = true;
			}
		}
#endif

		if (!done_on_gpu)
		{
			const int nt = std::min(max_omp, nb);
			auto prepOneSlice = [&](int k, OpThreadWork &tw, double *dst_fp64)
			{
				double *cur = tw.real_a.data();
				double *alt = tw.real_b.data();
				const float *src = in_batch_f32.data() + static_cast<size_t>(k) * in_pix;
				for (size_t p = 0; p < in_pix; p++)
					cur[p] = static_cast<double>(src[p]);
				if (do_rescale)
				{
					rescaleAligned2D(cur, in_nx, tw.ft_a.data(), tw.ft_b.data(), alt, scale, plan_res_r2c, plan_res_c2r);
					std::swap(cur, alt);
				}
				if (do_rewindow)
				{
					rewindow2D(cur, post_res_ny, post_res_nx,
					           FIRST_XMIPP_INDEX(in_ny), FIRST_XMIPP_INDEX(in_nx),
					           dst_fp64, window);
				}
				else if (dst_fp64 != cur)
				{
					std::memcpy(dst_fp64, cur, out_pix * sizeof(double));
				}
			};

			if (!has_dust)
			{
				#pragma omp parallel num_threads(nt) if(nt > 1)
				{
					int tid = 0;
#ifdef _OPENMP
					tid = omp_get_thread_num();
#endif
					OpThreadWork &tw = twork[tid];
					relion_fftw::AlignedBuffer<double> final_buf;
					final_buf.ensure(out_pix);
					#pragma omp for schedule(dynamic, 4)
					for (int k = 0; k < nb; k++)
					{
						prepOneSlice(k, tw, final_buf.data());
						bool skip_n = false;
						fusedPostOpsCircle2D(
							final_buf.data(), out_ny, out_nx, bg_geom,
							do_normalise, do_ramp, do_invert_contrast, write_float16,
							out_batch.data() + static_cast<size_t>(k) * out_slice_bytes,
							batch_stats[k], skip_n);
						batch_skip_norm[k] = skip_n ? 1 : 0;
					}
				}
			}
			else
			{
				std::vector<double> fp64_batch(static_cast<size_t>(nb) * out_pix);
				std::vector<double> init_avg(nb), init_std(nb);
				std::vector<std::vector<int>> white_coords(nb), black_coords(nb);

				#pragma omp parallel num_threads(nt) if(nt > 1)
				{
					int tid = 0;
#ifdef _OPENMP
					tid = omp_get_thread_num();
#endif
					OpThreadWork &tw = twork[tid];
					#pragma omp for schedule(dynamic, 4)
					for (int k = 0; k < nb; k++)
					{
						double *img = fp64_batch.data() + static_cast<size_t>(k) * out_pix;
						prepOneSlice(k, tw, img);
						double avg = 0.0, sd = 0.0;
						computeBgAvgStddevCircle2D(img, bg_geom, avg, sd);
						init_avg[k] = avg;
						init_std[k] = sd;
						const double w_thr = white_dust_stddev * sd;
						const double b_thr = -black_dust_stddev * sd;
						const bool do_w = (white_dust_stddev > 0.0);
						const bool do_b = (black_dust_stddev > 0.0);
						for (int idx = 0; idx < static_cast<int>(out_pix); idx++)
						{
							const double diff = img[idx] - avg;
							if (do_w && diff > w_thr)
								white_coords[k].push_back(idx);
							else if (do_b && diff < b_thr)
								black_coords[k].push_back(idx);
						}
					}
				}

				for (int k = 0; k < nb; k++)
				{
					double *img = fp64_batch.data() + static_cast<size_t>(k) * out_pix;
					const double avg = init_avg[k];
					const double sd = init_std[k];
					const double b_thr = -black_dust_stddev * sd;
					if (white_dust_stddev > 0.0)
					{
						for (int idx : white_coords[k])
						{
							const double nv = static_cast<double>(rnd_gaus(static_cast<float>(avg), static_cast<float>(sd)));
							img[idx] = nv;
							if (black_dust_stddev > 0.0 && (nv - avg) < b_thr)
							{
								auto it = std::lower_bound(black_coords[k].begin(), black_coords[k].end(), idx);
								black_coords[k].insert(it, idx);
							}
						}
					}
					if (black_dust_stddev > 0.0)
					{
						for (int idx : black_coords[k])
							img[idx] = static_cast<double>(rnd_gaus(static_cast<float>(avg), static_cast<float>(sd)));
					}
				}

				#pragma omp parallel for num_threads(nt) schedule(dynamic, 4) if(nt > 1)
				for (int k = 0; k < nb; k++)
				{
					bool skip_n = false;
					fusedPostOpsCircle2D(
						fp64_batch.data() + static_cast<size_t>(k) * out_pix,
						out_ny, out_nx, bg_geom,
						do_normalise, do_ramp, do_invert_contrast, write_float16,
						out_batch.data() + static_cast<size_t>(k) * out_slice_bytes,
						batch_stats[k], skip_n);
					batch_skip_norm[k] = skip_n ? 1 : 0;
				}
			}
		}

		for (int k = 0; k < nb; k++)
		{
			if (batch_skip_norm[k])
				std::cerr << " WARNING! Stddev of image " << fn_operate_in << " is zero! Skipping normalisation..." << std::endl;
			writer.appendPreconvertedSlice(out_batch.data() + static_cast<size_t>(k) * out_slice_bytes, batch_stats[k]);
		}

		if (i0 + nb >= next_bar)
		{
			progress_bar(i0 + nb);
			while (next_bar <= i0 + nb) next_bar += barstep;
		}
	}

	writer.finalize();
	progress_bar(Nimg);
	std::cout << " Done writing to " << fn_operate_out << std::endl;
}

void Preprocessing::performPerImageOperations(
		Image<RFLOAT> &Ipart,
		FileName fn_output_img_root,
		long int image_nr,
		long int nr_of_images,
		RFLOAT tilt_deg,
		RFLOAT psi_deg,
		RFLOAT &all_avg,
		RFLOAT &all_stddev,
		RFLOAT &all_minval,
		RFLOAT &all_maxval)
{
	Ipart().setXmippOrigin();

	if (do_rescale) rescale(Ipart, scale);

	if (do_rewindow) rewindow(Ipart, window);

	Ipart().setXmippOrigin();

	TIMING_TIC(TIMING_NORMALIZE);
	if (do_normalise)
	{
		RFLOAT bg_helical_radius = (helical_tube_outer_diameter * 0.5) / angpix;
		if (do_rescale)
			bg_helical_radius *= scale / extract_size;
		normalise(Ipart, bg_radius, white_dust_stddev, black_dust_stddev, do_ramp,
		          do_extract_helix, bg_helical_radius, tilt_deg, psi_deg);
	}
	TIMING_TOC(TIMING_NORMALIZE);

	TIMING_TIC(TIMING_INV_CONT);
	if (do_invert_contrast) invert_contrast(Ipart);
	TIMING_TOC(TIMING_INV_CONT);

	RFLOAT avg, stddev, minval, maxval;
	TIMING_TIC(TIMING_COMP_STATS);
	Ipart().computeStats(avg, stddev, minval, maxval);
	TIMING_TOC(TIMING_COMP_STATS);

	if (Ipart().getDim() == 3)
	{
		Ipart.MDMainHeader.setValue(EMDL_IMAGE_STATS_MIN, minval);
		Ipart.MDMainHeader.setValue(EMDL_IMAGE_STATS_MAX, maxval);
		Ipart.MDMainHeader.setValue(EMDL_IMAGE_STATS_AVG, avg);
		Ipart.MDMainHeader.setValue(EMDL_IMAGE_STATS_STDDEV, stddev);
		Ipart.setSamplingRateInHeader(output_angpix);

		TIMING_TIC(TIMING_PER_IMG_OP_WRITE);
		FileName fn_img;
		fn_img.compose(fn_output_img_root, image_nr + 1, "mrc");
		Ipart.write(fn_img, -1, false, WRITE_OVERWRITE, write_float16 ? Float16 : Float);
		TIMING_TOC(TIMING_PER_IMG_OP_WRITE);
	}
	else
	{
		all_minval = XMIPP_MIN(minval, all_minval);
		all_maxval = XMIPP_MAX(maxval, all_maxval);
		all_avg += avg;
		all_stddev += stddev * stddev;

		if (image_nr == (nr_of_images - 1))
		{
			all_avg /= nr_of_images;
			all_stddev = sqrt(all_stddev / nr_of_images);
			Ipart.MDMainHeader.setValue(EMDL_IMAGE_STATS_MIN, all_minval);
			Ipart.MDMainHeader.setValue(EMDL_IMAGE_STATS_MAX, all_maxval);
			Ipart.MDMainHeader.setValue(EMDL_IMAGE_STATS_AVG, all_avg);
			Ipart.MDMainHeader.setValue(EMDL_IMAGE_STATS_STDDEV, all_stddev);
			Ipart.setSamplingRateInHeader(output_angpix);
		}

		TIMING_TIC(TIMING_PER_IMG_OP_WRITE);
		if (image_nr == 0)
			Ipart.write(fn_output_img_root + ".mrcs", -1, (nr_of_images > 1), WRITE_OVERWRITE, write_float16 ? Float16 : Float);
		else
			Ipart.write(fn_output_img_root + ".mrcs", -1, false, WRITE_APPEND, write_float16 ? Float16 : Float);
		TIMING_TOC(TIMING_PER_IMG_OP_WRITE);
	}
}

void Preprocessing::filterReextractBounds(MetaDataTable &MDresult, int mic_xdim, int mic_ydim, int mic_zdim) const
{
	MetaDataTable MDcopy;
	MDcopy.setName(MDresult.getName());
	const long int nobj = MDresult.numberOfObjects();
	MDcopy.reserve(static_cast<size_t>(nobj));
	for (long int r = 0; r < nobj; r++)
	{
		RFLOAT xcoord = 0., ycoord = 0., zcoord = 0.;
		MDresult.getValue(EMDL_IMAGE_COORD_X, xcoord, r);
		MDresult.getValue(EMDL_IMAGE_COORD_Y, ycoord, r);
		if (dimensionality == 3)
			MDresult.getValue(EMDL_IMAGE_COORD_Z, zcoord, r);

		if (ycoord >= 0 && ycoord < mic_ydim && xcoord >= 0 && xcoord < mic_xdim)
		{
			if (dimensionality == 2 || (zcoord >= 0 && zcoord < mic_zdim))
				MDcopy.addObject(MDresult.getObject(r));
		}
	}
	MDresult = MDcopy;
}

MetaDataTable Preprocessing::buildReextractTableForMic(
	long int imic, FileName fn_mic, RFLOAT mic_angpix,
	bool apply_recenter_bounds, int mic_xdim, int mic_ydim, int mic_zdim)
{
	FileName fn_pre, fn_jobnr, fn_post;
	decomposePipelineFileName(fn_mic, fn_pre, fn_jobnr, fn_post);

	MetaDataTable MDresult;
	std::vector<long int> matched_rows;

	if (reextract_index)
	{
		if (imic >= 0 && imic < static_cast<long int>(reextract_index->mic_pat_id.size()))
		{
			const int pid = reextract_index->mic_pat_id[imic];
			reextract_index->collectRowsForPattern(pid, fn_post.empty(), matched_rows);
		}
		else if (fn_post.empty())
		{
			reextract_index->collectRowsForPattern(-1, true, matched_rows);
		}
		else
		{
			auto it = reextract_index->pat_to_id.find(std::string(fn_post));
			if (it != reextract_index->pat_to_id.end())
			{
				reextract_index->collectRowsForPattern(it->second, false, matched_rows);
			}
			else
			{
				// Fallback if called with a micrograph not in MDmics
				const long int n_img = MDimg.numberOfObjects();
				for (long int r = 0; r < n_img; r++)
				{
					FileName fn_mic_in_particle_star;
					MDimg.getValue(EMDL_MICROGRAPH_NAME, fn_mic_in_particle_star, r);
					if (fn_mic_in_particle_star.contains(fn_post))
						matched_rows.push_back(r);
				}
			}
		}
	}
	else
	{
		const long int n_img = MDimg.numberOfObjects();
		for (long int r = 0; r < n_img; r++)
		{
			FileName fn_mic_in_particle_star;
			MDimg.getValue(EMDL_MICROGRAPH_NAME, fn_mic_in_particle_star, r);
			if (fn_mic_in_particle_star.contains(fn_post))
				matched_rows.push_back(r);
		}
	}

	if (!matched_rows.empty())
	{
		MDresult.reserve(matched_rows.size());
		for (long int r : matched_rows)
			MDresult.addObject(MDimg.getObject(r));
	}

	RFLOAT particle_angpix, rescale_fndata = 1.0;
	if (MDresult.numberOfObjects() > 0)
	{
		MDresult.goToObject(0);

		const bool do_contains_xy = (MDresult.containsLabel(EMDL_ORIENT_ORIGIN_X_ANGSTROM) && MDresult.containsLabel(EMDL_ORIENT_ORIGIN_Y_ANGSTROM));
		const bool do_contains_z = (MDresult.containsLabel(EMDL_ORIENT_ORIGIN_Z_ANGSTROM));

		if (do_recenter && !do_contains_xy)
			REPORT_ERROR("Preprocessing::initialise ERROR: input _data.star file does not contain rlnOriginX/YAngst for re-centering.");

		RFLOAT xoff, yoff, zoff, rot, tilt, psi, xcoord, ycoord, zcoord, diffx, diffy, diffz;
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDresult)
		{
			int optics_group = obsModelMic.getOpticsGroup(MDresult);
			particle_angpix = obsModelPart.getPixelSize(optics_group);
			rescale_fndata = particle_angpix / mic_angpix;

			if (do_reset_offsets)
			{
				RFLOAT zero = 0.;
				if (do_contains_xy)
				{
					MDresult.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, zero);
					MDresult.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, zero);
				}
				if (do_contains_z)
				{
					MDresult.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zero);
				}
			}
			else if (ABS(rescale_fndata - 1.) > 1e-6 || do_recenter)
			{
				Matrix1D<RFLOAT> my_projected_center(3);
				my_projected_center.initZeros();

				MDresult.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff);
				MDresult.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff);

				xoff /= particle_angpix;
				yoff /= particle_angpix;

				if (do_recenter && (fabs(recenter_x) > 0. || fabs(recenter_y) > 0. || fabs(recenter_z) > 0.))
				{
					MDresult.getValue(EMDL_ORIENT_ROT, rot);
					MDresult.getValue(EMDL_ORIENT_TILT, tilt);
					MDresult.getValue(EMDL_ORIENT_PSI, psi);

					Matrix1D<RFLOAT> my_center(3);
					Matrix2D<RFLOAT> A3D;
					XX(my_center) = recenter_x;
					YY(my_center) = recenter_y;
					ZZ(my_center) = recenter_z;
					if (ref_angpix > 0)
						my_center = my_center * (ref_angpix / particle_angpix);
					Euler_angles2matrix(rot, tilt, psi, A3D, false);
					my_projected_center = A3D * my_center;
				}

				xoff -= XX(my_projected_center);
				yoff -= YY(my_projected_center);
				xoff *= rescale_fndata;
				yoff *= rescale_fndata;

				if (do_recenter)
				{
					MDresult.getValue(EMDL_IMAGE_COORD_X, xcoord);
					MDresult.getValue(EMDL_IMAGE_COORD_Y, ycoord);

					diffx = xoff - ROUND(xoff);
					diffy = yoff - ROUND(yoff);
					xcoord -= ROUND(xoff);
					ycoord -= ROUND(yoff);
					xoff = diffx;
					yoff = diffy;
					MDresult.setValue(EMDL_IMAGE_COORD_X, xcoord);
					MDresult.setValue(EMDL_IMAGE_COORD_Y, ycoord);
				}

				MDresult.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, mic_angpix * xoff);
				MDresult.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, mic_angpix * yoff);
				if (do_contains_z)
				{
					MDresult.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zoff);
					zoff /= particle_angpix;
					zoff -= ZZ(my_projected_center);
					zoff *= rescale_fndata;

					if (do_recenter)
					{
						MDresult.getValue(EMDL_IMAGE_COORD_Z, zcoord);
						diffz = zoff - ROUND(zoff);
						zcoord -= ROUND(zoff);
						zoff = diffz;
						MDresult.setValue(EMDL_IMAGE_COORD_Z, zcoord);
					}
					MDresult.setValue(EMDL_ORIENT_ORIGIN_Z, mic_angpix * zoff);
				}
			}
		}

		if (do_recenter && apply_recenter_bounds)
		{
			if (mic_xdim <= 0 || mic_ydim <= 0)
			{
				Image<RFLOAT> Imic;
				Imic.read(fn_mic, false);
				mic_xdim = static_cast<int>(XSIZE(Imic()));
				mic_ydim = static_cast<int>(YSIZE(Imic()));
				mic_zdim = static_cast<int>(ZSIZE(Imic()));
			}
			filterReextractBounds(MDresult, mic_xdim, mic_ydim, mic_zdim);
		}
	}

	return MDresult;
}

// Get the coordinate file from a given micrograph filename from MDdata
MetaDataTable Preprocessing::getCoordinateMetaDataTable(FileName fn_mic)
{
	return buildReextractTableForMic(-1, fn_mic, angpix, /*apply_recenter_bounds=*/true);
}

// Get the coordinate filename from the micrograph filename
FileName Preprocessing::getOutputFileNameRoot(FileName fn_mic)
{
	FileName fn_pre, fn_jobnr, fn_post;
	decomposePipelineFileName(fn_mic, fn_pre, fn_jobnr, fn_post);
	FileName fn_part = fn_part_dir + fn_post.withoutExtension();
	return fn_part;
}
