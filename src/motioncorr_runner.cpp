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
#include <omp.h>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <mutex>
#include <sstream>
#include <thread>
#include <unistd.h>

#include "src/motioncorr_runner.h"
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_mem_utils.h"
#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/acc/cuda/cuda_motioncorr.h"
#elif _HIP_ENABLED
#include "src/acc/hip/hip_mem_utils.h"
#endif
#include "src/micrograph_model.h"
#include "src/matrix2d.h"
#include "src/matrix1d.h"
#include "src/fftw_plan_cache.h"
#include "src/mrcs_writer.h"
#include <src/jaz/single_particle/movie_loader.h> // includes src/renderEER.h (unguarded)
#include <src/jaz/single_particle/img_proc/image_op.h>
#include <src/jaz/single_particle/new_ft.h>
#include "src/funcs.h"

namespace
{

static bool isMotionCorrEnvFlagTrue(const char *name)
{
	const char *env = std::getenv(name);
	if (env == NULL || env[0] == '\0')
		return false;
	return !(env[0] == '0' && env[1] == '\0');
}

// SPA-U3 runtime toggle: RELION_MC_GPU_PIPE=0|1|2 (default 1; forced 0 under RELION_STOCK_PARITY=1)
static int getMcGpuPipeEnvMode()
{
#ifndef _CUDA_ENABLED
	return 0;
#else
	if (isMotionCorrEnvFlagTrue("RELION_STOCK_PARITY"))
		return 0;
	const char *env = std::getenv("RELION_MC_GPU_PIPE");
	if (env == NULL || env[0] == '\0')
		return 1;
	const int v = std::atoi(env);
	if (v <= 0) return 0;
	if (v >= 2) return 2;
	return 1;
#endif
}

static bool isStackUnwinding()
{
#if __cplusplus >= 201703L
	return std::uncaught_exceptions() > 0;
#else
	return std::uncaught_exception();
#endif
}

// Deterministic serial hot-pixel RNG repair: MUST run strictly on the main thread
// in exact stock order ((i, j) row-major outer, iframe inner) for 100% bit-exact RNG parity!
static void applySerialHotPixelRepair(
	float * const *dst_ptrs,
	const bool *bptr,
	const std::vector<int> &all_bad_x,
	const std::vector<int> &all_bad_y,
	RFLOAT mean,
	RFLOAT stdev,
	int nx_raw,
	int ny_raw,
	int n_frames,
	bool isEER)
{
	const size_t n_all_total = all_bad_x.size();
	if (n_all_total == 0) return;

	const RFLOAT frame_mean = mean / static_cast<RFLOAT>(n_frames);
	const RFLOAT frame_std = stdev / static_cast<RFLOAT>(n_frames);
	const int NUM_MIN_OK = 6;
	const int D_MAX = isEER ? 4 : 2;
	int nb_off[100];

	for (size_t k = 0; k < n_all_total; k++)
	{
		const int i = all_bad_y[k];
		const int j = all_bad_x[k];
		int n_ok = 0;
		for (int dy = -D_MAX; dy <= D_MAX; dy++)
		{
			const int y = i + dy;
			if (y < 0 || y >= ny_raw) continue;
			const bool *brow = bptr + static_cast<size_t>(y) * static_cast<size_t>(nx_raw);
			for (int dx = -D_MAX; dx <= D_MAX; dx++)
			{
				const int x = j + dx;
				if (x < 0 || x >= nx_raw || brow[x]) continue;
				nb_off[n_ok++] = y * nx_raw + x;
			}
		}
		const size_t pix_off = static_cast<size_t>(i) * static_cast<size_t>(nx_raw) + static_cast<size_t>(j);
		if (n_ok > NUM_MIN_OK)
		{
			for (int iframe = 0; iframe < n_frames; iframe++)
			{
				float *fdat = dst_ptrs[iframe];
				fdat[pix_off] = fdat[nb_off[std::rand() % n_ok]];
			}
		}
		else
		{
			for (int iframe = 0; iframe < n_frames; iframe++)
			{
				dst_ptrs[iframe][pix_off] = rnd_gaus(static_cast<float>(frame_mean), static_cast<float>(frame_std));
			}
		}
	}
}

#ifdef _CUDA_ENABLED
static float halfBitsToFloat(uint16_t h)
{
	const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
	const uint32_t exp  = (h >> 10) & 0x1Fu;
	const uint32_t mant = h & 0x03FFu;
	uint32_t bits = 0;
	if (exp == 0)
	{
		if (mant == 0)
		{
			bits = sign;
		}
		else
		{
			uint32_t m = mant;
			int e = -14;
			while ((m & 0x0400u) == 0) { m <<= 1; e--; }
			m &= 0x03FFu;
			bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
		}
	}
	else if (exp == 31)
	{
		bits = sign | 0x7F800000u | (mant << 13);
	}
	else
	{
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}
	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(float));
	return out;
}

static void writeMrc2DAtomically(
	const FileName &fn_out,
	const CudaMotionCorrOutputImage &img,
	double output_angpix)
{
	unsigned char hdr[1024];
	relion_io::MrcsBufferedStackWriter::buildMrc2DStackHeader(
		hdr, img.nx, img.ny, 1, output_angpix, img.is_float16,
		img.stats.min_val, img.stats.max_val, img.stats.avg_val, img.stats.std_val);

	static std::atomic<uint64_t> tmp_seq(0);
	std::ostringstream oss;
	oss << fn_out << ".tmp." << static_cast<long>(::getpid()) << "."
	    << tmp_seq.fetch_add(1, std::memory_order_relaxed);
	const std::string tmp_path = oss.str();

	int fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0666);
	if (fd < 0)
		REPORT_ERROR("writeMrc2DAtomically: failed to open " + tmp_path + ": " + std::strerror(errno));

	try
	{
		relion_io::writeAllFd(fd, hdr, sizeof(hdr), tmp_path);
		if (img.is_float16)
			relion_io::writeAllFd(fd, img.data_f16.data(), img.data_f16.size() * sizeof(uint16_t), tmp_path);
		else
			relion_io::writeAllFd(fd, img.data_f32.data(), img.data_f32.size() * sizeof(float), tmp_path);
	}
	catch (...)
	{
		::close(fd);
		::unlink(tmp_path.c_str());
		throw;
	}

	if (::close(fd) != 0)
	{
		const int err = errno;
		::unlink(tmp_path.c_str());
		REPORT_ERROR("writeMrc2DAtomically: close failed on " + tmp_path + ": " + std::strerror(err));
	}

	if (::rename(tmp_path.c_str(), fn_out.c_str()) != 0)
	{
		const int err = errno;
		::unlink(tmp_path.c_str());
		REPORT_ERROR("writeMrc2DAtomically: rename failed on " + fn_out + ": " + std::strerror(err));
	}
}

static void verifyGpuOutputImageParity(
	const char *label,
	const CudaMotionCorrOutputImage &a,
	const CudaMotionCorrOutputImage &b,
	double tol,
	double &out_max_abs)
{
	out_max_abs = 0.0;
	if (a.nx != b.nx || a.ny != b.ny || a.is_float16 != b.is_float16)
		REPORT_ERROR(std::string("RELION_MC_GPU_PIPE=2 self-check failed: ") + label + " shape/format mismatch.");

	auto checkStat = [&](const char *sname, double sa, double sb) {
		if (!std::isfinite(sa) || !std::isfinite(sb) || std::fabs(sa - sb) > tol)
		{
			std::ostringstream oss;
			oss << "RELION_MC_GPU_PIPE=2 self-check failed on " << label << "." << sname
			    << ": pipe=" << sa << " sync=" << sb << " diff=" << std::fabs(sa - sb) << " > " << tol;
			REPORT_ERROR(oss.str());
		}
	};
	checkStat("min", a.stats.min_val, b.stats.min_val);
	checkStat("max", a.stats.max_val, b.stats.max_val);
	checkStat("avg", a.stats.avg_val, b.stats.avg_val);
	checkStat("std", a.stats.std_val, b.stats.std_val);

	if (!a.is_float16)
	{
		if (a.data_f32.size() != b.data_f32.size())
			REPORT_ERROR(std::string("RELION_MC_GPU_PIPE=2 self-check failed: ") + label + " f32 size mismatch.");
		double mx = 0.0;
		for (size_t i = 0; i < a.data_f32.size(); i++)
		{
			const float va = a.data_f32[i];
			const float vb = b.data_f32[i];
			if (!std::isfinite(va) || !std::isfinite(vb))
				REPORT_ERROR(std::string("RELION_MC_GPU_PIPE=2 self-check failed: non-finite pixel in ") + label);
			const double d = std::fabs(static_cast<double>(va) - static_cast<double>(vb));
			if (d > mx) mx = d;
		}
		out_max_abs = mx;
		if (mx > tol)
		{
			std::ostringstream oss;
			oss << "RELION_MC_GPU_PIPE=2 self-check failed on " << label
			    << ": max_abs=" << mx << " > " << tol;
			REPORT_ERROR(oss.str());
		}
	}
	else
	{
		if (a.data_f16.size() != b.data_f16.size())
			REPORT_ERROR(std::string("RELION_MC_GPU_PIPE=2 self-check failed: ") + label + " f16 size mismatch.");
		double mx = 0.0;
		for (size_t i = 0; i < a.data_f16.size(); i++)
		{
			const float va = halfBitsToFloat(a.data_f16[i]);
			const float vb = halfBitsToFloat(b.data_f16[i]);
			if (!std::isfinite(va) || !std::isfinite(vb))
				REPORT_ERROR(std::string("RELION_MC_GPU_PIPE=2 self-check failed: non-finite f16 pixel in ") + label);
			const double d = std::fabs(static_cast<double>(va) - static_cast<double>(vb));
			if (d > mx) mx = d;
			const double f16_tol = std::max(tol, 1.5e-3 * std::max(1.0, std::fabs(static_cast<double>(va))));
			if (d > f16_tol)
			{
				std::ostringstream oss;
				oss << "RELION_MC_GPU_PIPE=2 self-check failed on " << label
				    << " (f16): diff=" << d << " > " << f16_tol;
				REPORT_ERROR(oss.str());
			}
		}
		out_max_abs = mx;
	}
}

static void verifyGpuPipeSelfCheck(
	const FileName &fn_mic,
	const CudaMotionCorrResult &pipe_res,
	const CudaMotionCorrResult &sync_res,
	const std::vector<CudaMotionCorrPatchResult> &pipe_patches,
	const std::vector<CudaMotionCorrPatchResult> &sync_patches,
	bool pipe_has_poly,
	bool sync_has_poly,
	const double pipe_cx[18],
	const double pipe_cy[18],
	const double sync_cx[18],
	const double sync_cy[18],
	std::ostream &logfile,
	int verb)
{
	const double img_tol = 1e-5;
	const double shift_tol = 1e-6;

	if (pipe_res.has_DW != sync_res.has_DW ||
	    pipe_res.has_noDW != sync_res.has_noDW ||
	    pipe_res.has_even_odd != sync_res.has_even_odd ||
	    pipe_res.has_ps != sync_res.has_ps)
		REPORT_ERROR("RELION_MC_GPU_PIPE=2 self-check failed: output presence flags differ from sync path.");

	double max_img_diff = 0.0, cur_diff = 0.0;
	if (pipe_res.has_DW)
	{
		verifyGpuOutputImageParity("img_DW", pipe_res.img_DW, sync_res.img_DW, img_tol, cur_diff);
		max_img_diff = std::max(max_img_diff, cur_diff);
	}
	if (pipe_res.has_noDW)
	{
		verifyGpuOutputImageParity("img_noDW", pipe_res.img_noDW, sync_res.img_noDW, img_tol, cur_diff);
		max_img_diff = std::max(max_img_diff, cur_diff);
	}
	if (pipe_res.has_even_odd)
	{
		verifyGpuOutputImageParity("img_even", pipe_res.img_even, sync_res.img_even, img_tol, cur_diff);
		max_img_diff = std::max(max_img_diff, cur_diff);
		verifyGpuOutputImageParity("img_odd", pipe_res.img_odd, sync_res.img_odd, img_tol, cur_diff);
		max_img_diff = std::max(max_img_diff, cur_diff);
	}
	if (pipe_res.has_ps)
	{
		if (pipe_res.ps_data.size() != sync_res.ps_data.size())
			REPORT_ERROR("RELION_MC_GPU_PIPE=2 self-check failed: ps_data size mismatch.");
		double ps_mx = 0.0;
		for (size_t i = 0; i < pipe_res.ps_data.size(); i++)
		{
			const float va = pipe_res.ps_data[i];
			const float vb = sync_res.ps_data[i];
			if (!std::isfinite(va) || !std::isfinite(vb))
				REPORT_ERROR("RELION_MC_GPU_PIPE=2 self-check failed: non-finite ps_data pixel.");
			const double d = std::fabs(static_cast<double>(va) - static_cast<double>(vb));
			if (d > ps_mx) ps_mx = d;
		}
		if (ps_mx > img_tol)
		{
			std::ostringstream oss;
			oss << "RELION_MC_GPU_PIPE=2 self-check failed on ps_data: max_abs=" << ps_mx << " > " << img_tol;
			REPORT_ERROR(oss.str());
		}
		max_img_diff = std::max(max_img_diff, ps_mx);
	}

	auto checkVec = [&](const char *vname, const std::vector<double> &va, const std::vector<double> &vb, double &max_out) {
		if (va.size() != vb.size())
			REPORT_ERROR(std::string("RELION_MC_GPU_PIPE=2 self-check failed: ") + vname + " length mismatch.");
		for (size_t i = 0; i < va.size(); i++)
		{
			if (!std::isfinite(va[i]) || !std::isfinite(vb[i]))
				REPORT_ERROR(std::string("RELION_MC_GPU_PIPE=2 self-check failed: non-finite value in ") + vname);
			const double d = std::fabs(va[i] - vb[i]);
			if (d > max_out) max_out = d;
			if (d > shift_tol)
			{
				std::ostringstream oss;
				oss << "RELION_MC_GPU_PIPE=2 self-check failed on " << vname << "[" << i << "]: pipe="
				    << va[i] << " sync=" << vb[i] << " diff=" << d << " > " << shift_tol;
				REPORT_ERROR(oss.str());
			}
		}
	};

	double max_shift_diff = 0.0;
	checkVec("global_xshifts", pipe_res.global_xshifts, sync_res.global_xshifts, max_shift_diff);
	checkVec("global_yshifts", pipe_res.global_yshifts, sync_res.global_yshifts, max_shift_diff);

	if (pipe_patches.size() != sync_patches.size())
		REPORT_ERROR("RELION_MC_GPU_PIPE=2 self-check failed: patch result count mismatch.");
	for (size_t p = 0; p < pipe_patches.size(); p++)
	{
		if (pipe_patches[p].converged != sync_patches[p].converged)
			REPORT_ERROR("RELION_MC_GPU_PIPE=2 self-check failed: patch convergence flag mismatch.");
		checkVec("local_xshifts", pipe_patches[p].local_xshifts, sync_patches[p].local_xshifts, max_shift_diff);
		checkVec("local_yshifts", pipe_patches[p].local_yshifts, sync_patches[p].local_yshifts, max_shift_diff);
	}
	if (pipe_has_poly != sync_has_poly)
		REPORT_ERROR("RELION_MC_GPU_PIPE=2 self-check failed: local polynomial acceptance mismatch.");
	if (pipe_has_poly)
	{
		for (int k = 0; k < 18; k++)
		{
			if (!std::isfinite(pipe_cx[k]) || !std::isfinite(sync_cx[k]) ||
			    !std::isfinite(pipe_cy[k]) || !std::isfinite(sync_cy[k]))
				REPORT_ERROR("RELION_MC_GPU_PIPE=2 self-check failed: non-finite polynomial coefficient.");
			const double dx = std::fabs(pipe_cx[k] - sync_cx[k]);
			const double dy = std::fabs(pipe_cy[k] - sync_cy[k]);
			max_shift_diff = std::max(max_shift_diff, std::max(dx, dy));
			if (dx > shift_tol || dy > shift_tol)
			{
				std::ostringstream oss;
				oss << "RELION_MC_GPU_PIPE=2 self-check failed on poly coeff[" << k << "]: dx="
				    << dx << " dy=" << dy << " > " << shift_tol;
				REPORT_ERROR(oss.str());
			}
		}
	}

	logfile << "RELION_MC_GPU_PIPE=2 self-check PASSED for " << fn_mic
	        << " (max_img_abs=" << max_img_diff << ", max_shift_abs=" << max_shift_diff << ")" << std::endl;
	if (verb > 0)
	{
		std::cout << " + RELION_MC_GPU_PIPE=2 self-check PASSED (" << fn_mic
		          << ", max_img_abs=" << max_img_diff
		          << ", max_shift_abs=" << max_shift_diff << ")" << std::endl;
	}
}
#endif

} // anonymous namespace

// ============================================================================
// SPA-U3 Reusable 2-Slot Host Frame Pool, Depth-1 Host Prep Producer,
// and Depth-1 Async Output Writer (MRC + PS + STAR)
// ============================================================================

struct MotioncorrRunner::HostFrameSlot
{
	int cap_nx = 0;
	int cap_ny = 0;
	int cap_frames = 0;
	std::vector<float> frame_buf; // contiguous [n_frames * ny_raw * nx_raw]

	MultidimArray<float> Isum;
	MultidimArray<bool> bBad;

	bool valid = false;
	bool too_few_groups = false;
	FileName fn_mic;
	bool is_eer = false;
	int nx_raw = 0;
	int ny_raw = 0;
	int nn = 0;
	int n_frames = 0;
	int n_groups = 0;
	std::vector<int> frames;

	bool hotpixels_computed = false;
	RFLOAT mean = 0.0;
	RFLOAT stdev = 0.0;
	RFLOAT threshold = 0.0;
	std::vector<int> hotpixel_x;
	std::vector<int> hotpixel_y;
	std::vector<int> all_bad_x;
	std::vector<int> all_bad_y;
	std::exception_ptr exc;

	uint64_t allocatedBytes() const
	{
		return static_cast<uint64_t>(frame_buf.capacity()) * sizeof(float)
		     + static_cast<uint64_t>(Isum.nzyxdim) * sizeof(float)
		     + static_cast<uint64_t>(bBad.nzyxdim) * sizeof(bool);
	}

	void ensureFrameBuffer(int nx, int ny, int nf)
	{
		const size_t need = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nf);
		if (frame_buf.size() < need)
			frame_buf.resize(need);
		cap_nx = nx;
		cap_ny = ny;
		cap_frames = nf;
	}

	void resetMovieMetadata()
	{
		valid = false;
		too_few_groups = false;
		hotpixels_computed = false;
		nx_raw = ny_raw = nn = n_frames = n_groups = 0;
		frames.clear();
		mean = stdev = threshold = 0.0;
		hotpixel_x.clear();
		hotpixel_y.clear();
		all_bad_x.clear();
		all_bad_y.clear();
		exc = nullptr;
	}

	void clearBuffers()
	{
		std::vector<float>().swap(frame_buf);
		Isum.clear();
		bBad.clear();
		cap_nx = cap_ny = cap_frames = 0;
		resetMovieMetadata();
	}
};

struct MotioncorrRunner::HostFramePool
{
	HostFrameSlot slots[2];

	uint64_t currentPoolBytes() const
	{
		return slots[0].allocatedBytes() + slots[1].allocatedBytes();
	}

	void clearAll()
	{
		slots[0].clearBuffers();
		slots[1].clearBuffers();
	}
};

class MotioncorrRunner::HostPrepPipeline
{
public:
	struct Request
	{
		FileName fn_mic;
		int target_slot = 0;
		int first_frame_sum = 1;
		int last_frame_sum = -1;
		int group = 1;
		int eer_upsampling = 1;
		int eer_grouping = 40;
		int n_threads = 1;
		int max_io_threads = -1;
		int local_mpi_ranks = 1;
		bool skip_defect = false;
		int hotpixel_sigma = 6;
		// Read-only snapshot of GainDefectCache (guaranteed immutable while prep thread runs)
		int cached_nx = 0;
		int cached_ny = 0;
		bool cached_is_eer = false;
		int cached_eer_upsampling = -1;
		const float *gain_f32 = NULL;
		bool has_static_bad = false;
		const bool *bBad_static_ptr = NULL;
		uint64_t pool_bytes_snapshot = 0;
	};

	explicit HostPrepPipeline(HostFramePool &pool)
		: pool_(pool), stop_(false), cancel_(false),
		  has_req_(false), busy_(false), has_ready_(false), ready_slot_idx_(-1)
	{}

	~HostPrepPipeline()
	{
		stop();
	}

	HostPrepPipeline(const HostPrepPipeline &) = delete;
	HostPrepPipeline &operator=(const HostPrepPipeline &) = delete;

	void enqueue(const Request &req)
	{
		startIfNeeded();
		{
			std::lock_guard<std::mutex> lk(mu_);
			pending_req_ = req;
			has_req_ = true;
			has_ready_ = false;
			ready_fn_ = "";
			ready_slot_idx_ = -1;
		}
		cv_work_.notify_one();
	}

	HostFrameSlot *take(const FileName &fn_mic, int &out_slot_idx)
	{
		std::unique_lock<std::mutex> lk(mu_);
		cv_done_.wait(lk, [&]() {
			if (stop_ || cancel_) return true;
			if (has_ready_ && ready_fn_ == fn_mic && !busy_ && !has_req_) return true;
			if (busy_ || has_req_) return false;
			return true;
		});

		if (has_ready_ && ready_fn_ == fn_mic && ready_slot_idx_ >= 0 && ready_slot_idx_ < 2)
		{
			const int s = ready_slot_idx_;
			has_ready_ = false;
			ready_fn_ = "";
			ready_slot_idx_ = -1;
			if (pool_.slots[s].valid)
			{
				out_slot_idx = s;
				return &pool_.slots[s];
			}
		}
		return NULL;
	}

	void stop()
	{
		{
			std::lock_guard<std::mutex> lk(mu_);
			cancel_ = true;
			stop_ = true;
			has_req_ = false;
		}
		cv_work_.notify_all();
		cv_done_.notify_all();
		if (worker_.joinable())
			worker_.join();
		std::lock_guard<std::mutex> lk(mu_);
		busy_ = false;
		has_ready_ = false;
		ready_fn_ = "";
		ready_slot_idx_ = -1;
	}

private:
	void startIfNeeded()
	{
		if (!worker_.joinable())
		{
			stop_ = false;
			cancel_ = false;
			worker_ = std::thread(&HostPrepPipeline::workerLoop, this);
		}
	}

	void workerLoop()
	{
		while (true)
		{
			Request req;
			{
				std::unique_lock<std::mutex> lk(mu_);
				cv_work_.wait(lk, [&]() { return stop_ || has_req_; });
				if (stop_)
					return;
				req = pending_req_;
				has_req_ = false;
				busy_ = true;
				active_fn_ = req.fn_mic;
				has_ready_ = false;
				ready_fn_ = "";
				ready_slot_idx_ = -1;
			}

			HostFrameSlot &slot = pool_.slots[req.target_slot & 1];
			slot.resetMovieMetadata();
			slot.fn_mic = req.fn_mic;

			try
			{
				const bool isEER = EERRenderer::isEER(req.fn_mic);
				const bool isCompressedMRC = CompressedMRCReader::isCompressedMRC(req.fn_mic);
				slot.is_eer = isEER;

				// Only prep if compatible with immutable GainDefectCache snapshot (no race on cache!)
				if (isEER == req.cached_is_eer &&
				    (!isEER || req.eer_upsampling == req.cached_eer_upsampling))
				{
					const int prep_thr = (req.n_threads >= 4) ? (req.n_threads - 1) : std::max(1, req.n_threads);
					int io_thr = prep_thr;
					if (req.max_io_threads > 0 && io_thr > req.max_io_threads)
						io_thr = req.max_io_threads;

					const int frame0 = req.first_frame_sum - 1;
					const int req_fc = (req.last_frame_sum > 0)
						? std::max(0, req.last_frame_sum - req.first_frame_sum + 1) : -1;

					MovieLoader::MovieStreamSession session;
					session.openHeader(req.fn_mic, frame0, req_fc, isEER, req.eer_upsampling, req.eer_grouping,
					                   /*saveMem=*/false, isCompressedMRC ? 1 : io_thr,
					                   NULL, /*clamp_frames=*/true, req.local_mpi_ranks);

					const int nx_raw = static_cast<int>(session.getWidth());
					const int ny_raw = static_cast<int>(session.getHeight());
					const int nn = session.getTotalFrames();

					if (nx_raw == req.cached_nx && ny_raw == req.cached_ny)
					{
						slot.nx_raw = nx_raw;
						slot.ny_raw = ny_raw;
						slot.nn = nn;
						slot.frames.clear();
						for (int i = 0; i < nn; i++)
						{
							const int frame = i + 1;
							if (frame < req.first_frame_sum) continue;
							if (req.last_frame_sum > 0 && frame > req.last_frame_sum) continue;
							slot.frames.push_back(i);
						}
						slot.n_frames = static_cast<int>(slot.frames.size());
						slot.n_groups = slot.n_frames / req.group;

						if (slot.n_groups < 3)
						{
							session.close();
							slot.too_few_groups = true;
							slot.valid = true;
						}
						else
						{
							const size_t raw_elems = static_cast<size_t>(nx_raw) * static_cast<size_t>(ny_raw);
							const size_t need_elems = static_cast<size_t>(slot.n_frames) * raw_elems;
							const uint64_t movie_bytes = static_cast<uint64_t>(need_elems) * sizeof(float);

							bool ram_ok = true;
							if (slot.frame_buf.size() < need_elems)
							{
								const uint64_t avail_eff =
									MovieLoader::getPerRankAvailableRamBytes(req.local_mpi_ranks) + req.pool_bytes_snapshot;
								if (2ULL * movie_bytes > static_cast<uint64_t>(avail_eff * 0.60))
									ram_ok = false;
							}

							if (ram_ok && !cancel_.load(std::memory_order_relaxed))
							{
								session.attachCorrections(NULL, NULL, NULL, -1.0, /*negate=*/false, req.gain_f32);
								slot.ensureFrameBuffer(nx_raw, ny_raw, slot.n_frames);
								std::vector<float*> dst_ptrs(slot.n_frames);
								for (int f = 0; f < slot.n_frames; f++)
									dst_ptrs[f] = slot.frame_buf.data() + static_cast<size_t>(f) * raw_elems;

								session.readBatchInto(0, slot.n_frames, dst_ptrs.data());
								session.close();

								if (!req.skip_defect && !cancel_.load(std::memory_order_relaxed))
								{
									slot.Isum.resizeNoCp(1, 1, ny_raw, nx_raw);
									float *isum_ptr = MULTIDIM_ARRAY(slot.Isum);
									#pragma omp parallel for schedule(static) num_threads(prep_thr)
									for (int iy = 0; iy < ny_raw; iy++)
									{
										const size_t row_off = static_cast<size_t>(iy) * static_cast<size_t>(nx_raw);
										float *sum_row = isum_ptr + row_off;
										std::memcpy(sum_row, dst_ptrs[0] + row_off, static_cast<size_t>(nx_raw) * sizeof(float));
										for (int iframe = 1; iframe < slot.n_frames; iframe++)
										{
											const float *fr = dst_ptrs[iframe] + row_off;
											for (int ix = 0; ix < nx_raw; ix++)
												sum_row[ix] += fr[ix];
										}
									}

									const size_t npix = raw_elems;
									RFLOAT mean = 0.0, stdev = 0.0;
									#pragma omp parallel for schedule(static) reduction(+:mean) num_threads(prep_thr)
									for (size_t n = 0; n < npix; n++)
										mean += static_cast<RFLOAT>(isum_ptr[n]);
									mean /= static_cast<RFLOAT>(npix);

									#pragma omp parallel for schedule(static) reduction(+:stdev) num_threads(prep_thr)
									for (size_t n = 0; n < npix; n++)
									{
										const RFLOAT d = static_cast<RFLOAT>(isum_ptr[n]) - mean;
										stdev += d * d;
									}
									stdev = std::sqrt(stdev / static_cast<RFLOAT>(npix));
									const RFLOAT threshold = mean + req.hotpixel_sigma * stdev;

									slot.mean = mean;
									slot.stdev = stdev;
									slot.threshold = threshold;

									slot.bBad.resizeNoCp(1, 1, ny_raw, nx_raw);
									bool *bptr = MULTIDIM_ARRAY(slot.bBad);
									if (req.has_static_bad && req.bBad_static_ptr != NULL)
										std::memcpy(bptr, req.bBad_static_ptr, npix * sizeof(bool));
									else
										std::memset(bptr, 0, npix * sizeof(bool));

									std::vector<std::vector<int>> row_hot_x(ny_raw);
									std::vector<std::vector<int>> row_all_x(ny_raw);
									#pragma omp parallel for schedule(static) num_threads(prep_thr)
									for (int iy = 0; iy < ny_raw; iy++)
									{
										const size_t row_off = static_cast<size_t>(iy) * static_cast<size_t>(nx_raw);
										const float *srow = isum_ptr + row_off;
										bool *brow = bptr + row_off;
										auto &hx = row_hot_x[iy];
										auto &ax = row_all_x[iy];
										for (int ix = 0; ix < nx_raw; ix++)
										{
											if (brow[ix])
											{
												ax.push_back(ix);
											}
											else if (static_cast<RFLOAT>(srow[ix]) > threshold)
											{
												brow[ix] = true;
												hx.push_back(ix);
												ax.push_back(ix);
											}
										}
									}

									size_t n_hot_total = 0, n_all_total = 0;
									for (int iy = 0; iy < ny_raw; iy++)
									{
										n_hot_total += row_hot_x[iy].size();
										n_all_total += row_all_x[iy].size();
									}
									slot.hotpixel_x.clear();
									slot.hotpixel_y.clear();
									slot.hotpixel_x.reserve(n_hot_total);
									slot.hotpixel_y.reserve(n_hot_total);
									slot.all_bad_x.clear();
									slot.all_bad_y.clear();
									slot.all_bad_x.reserve(n_all_total);
									slot.all_bad_y.reserve(n_all_total);
									for (int iy = 0; iy < ny_raw; iy++)
									{
										for (int ix : row_hot_x[iy])
										{
											slot.hotpixel_x.push_back(ix);
											slot.hotpixel_y.push_back(iy);
										}
										for (int ix : row_all_x[iy])
										{
											slot.all_bad_x.push_back(ix);
											slot.all_bad_y.push_back(iy);
										}
									}
									slot.hotpixels_computed = true;
								}
								if (!cancel_.load(std::memory_order_relaxed))
									slot.valid = true;
							}
							else
							{
								session.close();
							}
						}
					}
					else
					{
						session.close();
					}
				}
			}
			catch (...)
			{
				slot.exc = std::current_exception();
				slot.valid = true;
			}

			{
				std::lock_guard<std::mutex> lk(mu_);
				busy_ = false;
				active_fn_ = "";
				if (!cancel_.load(std::memory_order_relaxed) && slot.valid)
				{
					has_ready_ = true;
					ready_fn_ = req.fn_mic;
					ready_slot_idx_ = req.target_slot & 1;
				}
			}
			cv_done_.notify_all();
		}
	}

	HostFramePool &pool_;
	std::thread worker_;
	std::mutex mu_;
	std::condition_variable cv_work_;
	std::condition_variable cv_done_;
	bool stop_;
	std::atomic<bool> cancel_;
	bool has_req_;
	bool busy_;
	bool has_ready_;
	Request pending_req_;
	FileName active_fn_;
	FileName ready_fn_;
	int ready_slot_idx_;
};

class MotioncorrRunner::AsyncOutputWriter
{
public:
	struct MrcJob
	{
		bool has_ps = false;
		FileName fn_ps;
		int ps_size = 0;
		double ps_angpix_out = 0.0;
		std::vector<float> ps_data;

#ifdef _CUDA_ENABLED
		bool has_noDW = false;
		FileName fn_noDW;
		CudaMotionCorrOutputImage img_noDW;

		bool has_even_odd = false;
		FileName fn_odd;
		FileName fn_even;
		CudaMotionCorrOutputImage img_odd;
		CudaMotionCorrOutputImage img_even;

		bool has_DW = false;
		FileName fn_DW;
		CudaMotionCorrOutputImage img_DW;
#endif
		double output_angpix = 1.0;
	};

	AsyncOutputWriter() : busy_(false), stop_(false) {}

	~AsyncOutputWriter()
	{
		abort();
	}

	AsyncOutputWriter(const AsyncOutputWriter &) = delete;
	AsyncOutputWriter &operator=(const AsyncOutputWriter &) = delete;

	void waitDone(bool allow_throw = true)
	{
		std::exception_ptr e;
		{
			std::unique_lock<std::mutex> lk(mu_);
			cv_idle_.wait(lk, [&]() { return queue_.empty() && !busy_; });
			e = err_;
			err_ = nullptr;
		}
		if (allow_throw && e)
			std::rethrow_exception(e);
	}

	void enqueueMrc(MrcJob &&job)
	{
		startIfNeeded();
		Task t;
		t.is_star = false;
		t.mrc = std::move(job);
		{
			std::lock_guard<std::mutex> lk(mu_);
			queue_.push_back(std::move(t));
		}
		cv_work_.notify_one();
	}

	void enqueueStar(const Micrograph &mic, const FileName &fn_star)
	{
		startIfNeeded();
		Task t;
		t.is_star = true;
		t.mic = mic; // deep copy (clones model)
		t.fn_star = fn_star;
		{
			std::lock_guard<std::mutex> lk(mu_);
			queue_.push_back(std::move(t));
		}
		cv_work_.notify_one();
	}

	std::exception_ptr stopAndTakeError()
	{
		std::exception_ptr e;
		{
			std::unique_lock<std::mutex> lk(mu_);
			cv_idle_.wait(lk, [&]() { return queue_.empty() && !busy_; });
			stop_ = true;
			e = err_;
			err_ = nullptr;
		}
		cv_work_.notify_all();
		if (worker_.joinable())
			worker_.join();
		return e;
	}

	void abort()
	{
		{
			std::lock_guard<std::mutex> lk(mu_);
			queue_.clear();
			stop_ = true;
		}
		cv_work_.notify_all();
		if (worker_.joinable())
			worker_.join();
		std::lock_guard<std::mutex> lk(mu_);
		busy_ = false;
		err_ = nullptr;
	}

private:
	struct Task
	{
		bool is_star = false;
		MrcJob mrc;
		Micrograph mic;
		FileName fn_star;
	};

	void startIfNeeded()
	{
		if (!worker_.joinable())
		{
			stop_ = false;
			worker_ = std::thread(&AsyncOutputWriter::workerLoop, this);
		}
	}

	static void executeMrcJob(const MrcJob &job)
	{
		if (job.has_ps)
		{
			Image<float> PS_sum(job.ps_size, job.ps_size);
			std::memcpy(MULTIDIM_ARRAY(PS_sum()), job.ps_data.data(),
			            job.ps_data.size() * sizeof(float));
			PS_sum.setSamplingRateInHeader(job.ps_angpix_out, job.ps_angpix_out);
			PS_sum.write(job.fn_ps);
		}
#ifdef _CUDA_ENABLED
		if (job.has_noDW)
		{
			writeMrc2DAtomically(job.fn_noDW, job.img_noDW, job.output_angpix);
			if (job.has_even_odd)
			{
				writeMrc2DAtomically(job.fn_odd, job.img_odd, job.output_angpix);
				writeMrc2DAtomically(job.fn_even, job.img_even, job.output_angpix);
			}
		}
		if (job.has_DW)
		{
			writeMrc2DAtomically(job.fn_DW, job.img_DW, job.output_angpix);
		}
#endif
	}

	void workerLoop()
	{
#ifdef _OPENMP
		omp_set_num_threads(1);
#endif
		while (true)
		{
			Task task;
			{
				std::unique_lock<std::mutex> lk(mu_);
				cv_work_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
				if (stop_ && queue_.empty())
					return;
				task = std::move(queue_.front());
				queue_.pop_front();
				busy_ = true;
			}

			try
			{
				if (task.is_star)
					task.mic.write(task.fn_star);
				else
					executeMrcJob(task.mrc);
			}
			catch (...)
			{
				std::lock_guard<std::mutex> lk(mu_);
				if (!err_) err_ = std::current_exception();
			}

			{
				std::lock_guard<std::mutex> lk(mu_);
				busy_ = false;
			}
			cv_idle_.notify_all();
		}
	}

	std::thread worker_;
	std::mutex mu_;
	std::condition_variable cv_work_;
	std::condition_variable cv_idle_;
	std::deque<Task> queue_;
	bool busy_;
	bool stop_;
	std::exception_ptr err_;
};

MotioncorrRunner::MotioncorrRunner()
	: verb(1),
	  n_threads(1),
	  max_io_threads(-1),
	  is_tomo(false),
	  do_skip_logfile(false),
	  do_own(false),
	  interpolate_shifts(false),
	  write_float16(false),
	  max_iter(5),
	  save_noDW(false),
	  do_motioncor2(false),
	  first_frame_ali(1),
	  last_frame_ali(-1),
	  first_frame_sum(1),
	  last_frame_sum(-1),
	  grouping_for_ps(-1),
	  ps_size(512),
	  bin_factor(1.0),
	  early_binning(false),
	  bfactor(150.0),
	  ccf_downsample(0.0),
	  dose_motionstats_cutoff(4.0),
	  do_dose_weighting(false),
	  voltage(-1.0),
	  dose_per_frame(1.0),
	  pre_exposure(0.0),
	  gain_rotation(0),
	  gain_flip(0),
	  skip_defect(false),
	  patch_x(1),
	  patch_y(1),
	  group(1),
	  angpix(-1.0),
	  continue_old(false),
	  do_at_most(-1),
	  even_odd_split(false),
	  eer_upsampling(1),
	  eer_grouping(40),
	  devCount(0),
	  do_gpu_own(false),
	  gpu_flag_present(false),
	  gpu_dev_id(-1),
	  min_free_gpu_bytes(0),
	  mpi_rank(0),
	  local_mpi_ranks(1),
	  ranks_on_this_gpu(1),
	  shared_gpu_alloc_counter(NULL),
	  last_movie_frame_bytes(0),
	  gpu_fallback_warned_(false),
	  last_movie_used_async_writer_(false),
	  gpu_pipe_self_checked_(false)
{
}

MotioncorrRunner::~MotioncorrRunner()
{
	releaseGpuEngineInternal(false);
}

int MotioncorrRunner::getEffectiveGpuPipeMode() const
{
	if (!do_own || !do_gpu_own || gpu_dev_id < 0)
		return 0;
	return getMcGpuPipeEnvMode();
}

void MotioncorrRunner::stopHostPrep()
{
	if (host_prep_)
		host_prep_->stop();
}

void MotioncorrRunner::flushAsyncWriter(bool allow_throw)
{
	if (async_writer_)
		async_writer_->waitDone(allow_throw);
}

void MotioncorrRunner::releaseGpuEngineInternal(bool allow_throw)
{
	stopHostPrep();
	host_prep_.reset();

	std::exception_ptr write_err;
	if (async_writer_)
	{
		if (allow_throw)
			write_err = async_writer_->stopAndTakeError();
		else
			async_writer_->abort();
		async_writer_.reset();
	}
	last_movie_used_async_writer_ = false;

	if (host_frame_pool_)
	{
		host_frame_pool_->clearAll();
		host_frame_pool_.reset();
	}

#ifdef _CUDA_ENABLED
	if (gpu_engine_)
	{
		gpu_engine_->release();
		gpu_engine_.reset();
	}
#endif
	shared_gpu_alloc_counter = NULL;

	if (allow_throw && write_err)
		std::rethrow_exception(write_err);
}

void MotioncorrRunner::releaseGpuEngine()
{
	releaseGpuEngineInternal(!isStackUnwinding());
}

void MotioncorrRunner::computeMicMotionStats(const Micrograph &mic, RFLOAT dose_cutoff,
                                             RFLOAT &sum_total, RFLOAT &sum_early, RFLOAT &sum_late)
{
	const RFLOAT cutoff_frame = (dose_cutoff - mic.pre_exposure) / mic.dose_per_frame;
	sum_total = 0.;
	sum_early = 0.;
	sum_late = 0.;

	RFLOAT x = 0., y = 0., xold = 0., yold = 0.;
	for (RFLOAT frame = 1.; frame <= mic.getNframes(); frame += 1.)
	{
		if (mic.getShiftAt(frame, 0., 0., x, y, false, false) != 0)
			continue;
		if (frame >= 2.)
		{
			const RFLOAT d = sqrt((x - xold) * (x - xold) + (y - yold) * (y - yold));
			sum_total += d;
			if (frame <= cutoff_frame)
				sum_early += d;
			else
				sum_late += d;
		}
		xold = x;
		yold = y;
	}
}

//#define TIMING
#ifdef TIMING
	#define RCTIC(label) (MCtimer.tic(label))
	#define RCTOC(label) (MCtimer.toc(label))

	Timer MCtimer;
	int TIMING_READ_GAIN = MCtimer.setNew("read gain");
	int TIMING_READ_MOVIE = MCtimer.setNew("read movie");
	int TIMING_APPLY_GAIN = MCtimer.setNew("apply gain");
	int TIMING_INITIAL_SUM = MCtimer.setNew("initial sum");
	int TIMING_DETECT_HOT = MCtimer.setNew("detect hot pixels");
	int TIMING_FIX_DEFECT = MCtimer.setNew("fix defects");
	int TIMING_GLOBAL_FFT = MCtimer.setNew("global FFT");
	int TIMING_POWER_SPECTRUM = MCtimer.setNew("power spectrum");
	int TIMING_POWER_SPECTRUM_SUM = MCtimer.setNew("power - sum");
	int TIMING_POWER_SPECTRUM_SQUARE = MCtimer.setNew("power - square");
	int TIMING_POWER_SPECTRUM_CROP = MCtimer.setNew("power - crop");
	int TIMING_POWER_SPECTRUM_RESIZE = MCtimer.setNew("power - resize");
	int TIMING_GLOBAL_ALIGNMENT = MCtimer.setNew("global alignment");
	int TIMING_GLOBAL_IFFT = MCtimer.setNew("global iFFT");
	int TIMING_PREP_PATCH = MCtimer.setNew("prepare patch");
	int TIMING_CLIP_PATCH = MCtimer.setNew("prep patch - clip (in thread)");
	int TIMING_PATCH_FFT = MCtimer.setNew("prep patch - FFT (in thread)");
	int TIMING_PATCH_ALIGN = MCtimer.setNew("patch alignment");
	int TIMING_PREP_WEIGHT = MCtimer.setNew("align - prep weight");
	int TIMING_MAKE_REF = MCtimer.setNew("align - make reference");
	int TIMING_CCF_CALC = MCtimer.setNew("align - calc CCF (in thread)");
	int TIMING_CCF_IFFT = MCtimer.setNew("align - iFFT CCF (in thread)");
	int TIMING_CCF_FIND_MAX = MCtimer.setNew("align - argmax CCF (in thread)");
	int TIMING_FOURIER_SHIFT = MCtimer.setNew("align - shift in Fourier space");
	int TIMING_FIT_POLYNOMIAL = MCtimer.setNew("fit polynomial");
	int TIMING_DOSE_WEIGHTING = MCtimer.setNew("dose weighting");
	int TIMING_DW_WEIGHT = MCtimer.setNew("dw - calc weight");
	int TIMING_DW_IFFT = MCtimer.setNew("dw - iFFT");
	int TIMING_REAL_SPACE_INTERPOLATION = MCtimer.setNew("real space interpolation");
	int TIMING_BINNING = MCtimer.setNew("binning");
//	int TIMING_ = MCtimer.setNew("");

#else
	#define RCTIC(label)
	#define RCTOC(label)
#endif

void MotioncorrRunner::read(int argc, char **argv, int rank)
{
	parser.setCommandLine(argc, argv);
	int gen_section = parser.addSection("General options");
	fn_in = parser.getOption("--i", "STAR file with all input micrographs, the tomography tilt series, or a Linux wildcard with all micrographs to operate on");
	fn_out = parser.getOption("--o", "Name for the output directory", "MotionCorr");
	do_skip_logfile = parser.checkOption("--skip_logfile", "Skip generation of tracks-part of the logfile.pdf");
	n_threads = textToInteger(parser.getOption("--j", "Number of threads per movie (= process)", "1"));
	max_io_threads = textToInteger(parser.getOption("--max_io_threads", "Limit the number of IO threads.", "-1"));
	continue_old = parser.checkOption("--only_do_unfinished", "Only run motion correction for those micrographs for which there is not yet an output micrograph.");
	do_at_most = textToInteger(parser.getOption("--do_at_most", "Only process at most this number of (unprocessed) micrographs.", "-1"));
	grouping_for_ps = textToInteger(parser.getOption("--grouping_for_ps", "Group this number of frames and write summed power spectrum. -1 == do not write", "-1"));
	ps_size = textToInteger(parser.getOption("--ps_size", "Output size of power spectrum", "512"));
	if (ps_size % 2 != 0) REPORT_ERROR("--ps_size must be an even number.");
	first_frame_sum =  textToInteger(parser.getOption("--first_frame_sum", "First movie frame used in output sum (start at 1)", "1"));
	if (first_frame_sum < 1) first_frame_sum = 1;
	last_frame_sum =  textToInteger(parser.getOption("--last_frame_sum", "Last movie frame used in output sum (0 or negative: use all)", "-1"));
	eer_grouping = textToInteger(parser.getOption("--eer_grouping", "EER grouping", "40"));
	eer_upsampling = textToInteger(parser.getOption("--eer_upsampling", "EER upsampling (1 = physical or 2 = 2x super-resolution)", "1"));

	int motioncor2_section = parser.addSection("MOTIONCOR2 options");
	do_motioncor2 = parser.checkOption("--use_motioncor2", "Use Shawn Zheng's MOTIONCOR2.");
	fn_motioncor2_exe = parser.getOption("--motioncor2_exe","Location of MOTIONCOR2 executable (or through RELION_MOTIONCOR2_EXECUTABLE environment variable)","");
	bin_factor =  textToFloat(parser.getOption("--bin_factor", "Binning factor (can be non-integer)", "1"));
	bfactor =  textToFloat(parser.getOption("--bfactor", "B-factor (in pix^2) that will be used inside MOTIONCOR2", "150"));
	fn_gain_reference = parser.getOption("--gainref","Location of MRC file with the gain reference to be applied","");
	gain_rotation = textToInteger(parser.getOption("--gain_rot", "Rotate the gain reference this number times 90 degrees clock-wise (in relion_display). This is same as MotionCor2's RotGain. 0, 1, 2 or 3", "0"));
	gain_flip = textToInteger(parser.getOption("--gain_flip", "Flip the gain reference. This is same as MotionCor2's FlipGain. 0, 1 (flip Y == upside down) or 2 (flip X == left to right)", "0"));
	patch_x = textToInteger(parser.getOption("--patch_x", "Patching in X-direction for MOTIONCOR2", "1"));
	patch_y = textToInteger(parser.getOption("--patch_y", "Patching in Y-direction for MOTIONCOR2", "1"));
	group = textToInteger(parser.getOption("--group_frames", "Average together this many frames before calculating the beam-induced shifts", "1"));
	fn_defect = parser.getOption("--defect_file","Location of a MOTIONCOR2-style detector defect file (x y w h) or a defect map (1 means bad)", "");
	fn_archive = parser.getOption("--archive","Location of the directory for archiving movies in 4-byte MRC format","");
 	even_odd_split = parser.checkOption("--even_odd_split", "Generate two images summed from odd and even movie frames. Later used for denoising in tomography.");
	fn_other_motioncor2_args = parser.getOption("--other_motioncor2_args", "Additional arguments to MOTIONCOR2", "");
	gpu_ids = parser.getOption("--gpu", "Device ids for each MPI-thread, e.g 0:1:2:3 (also opt-in GPU acceleration for --use_own)", "");
	gpu_flag_present = parser.checkOption("--gpu", "");

	int doseweight_section = parser.addSection("Dose-weighting options");
	do_dose_weighting = parser.checkOption("--dose_weighting", "Use dose-weighting scheme");
	angpix = textToFloat(parser.getOption("--angpix", "Pixel size in Angstroms", "-1"));
	voltage = textToFloat(parser.getOption("--voltage","Voltage (in kV) for dose-weighting", "-1"));
	dose_per_frame = textToFloat(parser.getOption("--dose_per_frame", "Electron dose (in electrons/A2/frame) for dose-weighting", "1"));
	pre_exposure = textToFloat(parser.getOption("--preexposure", "Pre-exposure (in electrons/A2) for dose-weighting", "0"));

	parser.addSection("Own motion correction options");
	do_own = parser.checkOption("--use_own", "Use our own implementation of motion correction");
	double raw_free_gpu_mb = textToDouble(parser.getOption("--free_gpu_memory",
		"GPU device memory (in Mb) to leave free after allocation (opt-in --use_own --gpu).", "0"));
	if (!std::isfinite(raw_free_gpu_mb) || raw_free_gpu_mb < 0.0 || raw_free_gpu_mb > 1e12)
		REPORT_ERROR("Invalid --free_gpu_memory value.");
	min_free_gpu_bytes = static_cast<size_t>(raw_free_gpu_mb * 1024.0 * 1024.0);
	write_float16  = parser.checkOption("--float16", "Write in half-precision 16 bit floating point numbers (MRC mode 12), instead of 32 bit (MRC mode 0).");
	skip_defect = parser.checkOption("--skip_defect", "Skip hot pixel detection");
	save_noDW = parser.checkOption("--save_noDW", "Save aligned but non dose weighted micrograph");
	max_iter = textToInteger(parser.getOption("--max_iter", "Maximum number of iterations for alignment. Only valid with --use_own", "5"));
	if (max_iter != 5 && !do_own)
		REPORT_ERROR("--max_iter is valid only with --do_own");
	interpolate_shifts = parser.checkOption("--interpolate_shifts", "(EXPERIMENTAL) Interpolate shifts");
	ccf_downsample = textToFloat(parser.getOption("--ccf_downsample", "(EXPERT) Downsampling rate of CC map. default = 0 = automatic based on B factor", "0"));
	if (parser.checkOption("--early_binning", "Do binning before alignment to reduce memory usage. This might dampen signal near Nyquist. (ON by default)"))
		std::cerr << "Since RELION 3.1, --early_binning is on by default. Use --no_early_binning to disable it." << std::endl;

	early_binning = !parser.checkOption("--no_early_binning", "Disable --early_binning");
	if (fabs(bin_factor - 1) < 0.01)
		early_binning = false;

	if ((!do_motioncor2 && !do_own) || (do_motioncor2 && do_own))
		REPORT_ERROR("You have to choose either UCSF MotionCor2 or RELION's own implementation.");
	if (write_float16 && do_motioncor2)
		REPORT_ERROR("UCSF MotionCor2 cannot write in float16.");
	if (write_float16 && grouping_for_ps <= 0)
		REPORT_ERROR("When writing in float16, you have to write power spectra for CTFFIND.");

	dose_motionstats_cutoff = textToFloat(parser.getOption("--dose_motionstats_cutoff", "Electron dose (in electrons/A2) at which to distinguish early/late global accumulated motion in output statistics", "4."));
	if (ccf_downsample > 1) REPORT_ERROR("--ccf_downsample cannot exceed 1.");
	if (skip_defect && !do_own) REPORT_ERROR("--skip_decet is valid only for --use_own");

	mpi_rank = rank;
	do_gpu_own = do_own && gpu_flag_present && !isMotionCorrEnvFlagTrue("RELION_NO_GPU_MOTIONCORR");
	// Initialise verb for non-parallel execution
	verb = 1;

	// Check for errors in the command-line option
	if (parser.checkForErrors())
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
}

void MotioncorrRunner::usage()
{
	parser.writeUsage(std::cout);
}

void MotioncorrRunner::initialiseCommonPreScan(
	std::vector<FileName> &fn_mic_given_all,
	std::vector<int> &optics_group_given_all,
	std::vector<RFLOAT> &pre_exp_given_all)
{
	relionInitCpuThreading(n_threads);
	EERRenderer::silenceTIFFWarnings();

	if (fn_defect.getExtension() == "txt" && detectSerialEMDefectText(fn_defect))
	{
		std::cerr << "ERROR: The defect file seems to be a SerialEM's defect file. This format is different from the MotionCor2's format (x y w h)." << std::endl;
		std::cerr << "       You can convert it to a defect map by IMOD utilities e.g. \"clip defect -D defect.txt -f tif movie.mrc defect_map.tif\"." << std::endl;
		std::cerr << "       See explanations in the SerialEM manual." << std::endl;
		REPORT_ERROR("The defect file is in the SerialEM format, not MotionCor2's format (x y w h). See above for details.");
	}

	if (do_motioncor2)
	{
		// Get the MOTIONCOR2 executable
		if (fn_motioncor2_exe == "")
		{
			char * penv;
			penv = getenv ("RELION_MOTIONCOR2_EXECUTABLE");
			if (penv!= NULL)
				fn_motioncor2_exe = (std::string)penv;
			else
				REPORT_ERROR("ERROR: You have to specify the path to MotionCor2 as --motioncor2_exe or the RELION_MOTIONCOR2_EXECUTABLE variable");
		}

		if (fn_other_motioncor2_args.contains("RotGain") || fn_other_motioncor2_args.contains("FlipGain"))
		{
			REPORT_ERROR("You supplied -RotGain and/or -FlipGain to MotionCor2. Please use --gain_rot and--gain_flip instead.");
		}

		if (grouping_for_ps > 0)
		{
			REPORT_ERROR("Save sum of power spectra (--grouping_for_ps) is not available with UCSF MotionCor2.");
		}

		if (verb > 0 && fn_other_motioncor2_args.contains("Mag"))
		{
			std::cerr << "WARNING: You are applying anisotropic magnification correction (-Mag) in MotionCor2." << std::endl;
			std::cerr << "WARNING: The current version of Bayesian Polishing does not support anisotropic magnification correction." << std::endl;
			std::cerr << "WARNING: Thus, particles will revert to an un-corrected state when you run Bayesian Polishing." << std::endl;
		}
	}
	else if (do_own)
	{
		if (patch_x <= 0 || patch_y <= 0) {
			REPORT_ERROR("The number of patches must be a positive integer.");
		}
		if (patch_x == 2 || patch_y == 2) {
			// If patch_x == patch_y == 1, the user actually wants global alignment alone, so do not warn.
			if (verb > 0)
				std::cerr << "The number of patches is too small (<= 2). Patch based alignment will be skipped." << std::endl;
		}
		if (even_odd_split && do_dose_weighting && !save_noDW)
		{
			if (verb > 0)
			{
				std::cerr << "WARNING: --even_odd_split with --dose_weighting and --use_own requires --save_noDW to write _EVN.mrc and _ODD.mrc files." << std::endl;
				std::cerr << "WARNING: Because --save_noDW was not specified, _EVN.mrc/_ODD.mrc files and their STAR columns will not be written." << std::endl;
			}
		}
	}
	else
	{
		REPORT_ERROR(" ERROR: You have to specify which programme to use through either --use_motioncor2 or --use_own");
	}

	if (!fn_in.isStarFile() && angpix < 0)
	{
		REPORT_ERROR("ERROR: when not providing an input STAR file, it is mandatory to provide the pixel size in Angstroms through --angpix.");
	}
	if (!fn_in.isStarFile() && voltage < 0.)
	{
		REPORT_ERROR("ERROR: when not providing an input STAR file, it is mandatory to provide the voltage in kV through --voltage.");
	}

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	if (do_motioncor2)
	{
		if (gpu_ids.length() > 0)
			untangleDeviceIDs(gpu_ids, allThreadIDs);
		else if (verb>0)
			std::cout << "gpu-ids not specified, threads will automatically be mapped to devices (incrementally)."<< std::endl;
		HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
	}
#endif

	// Set up which micrograph movies to process
	is_tomo = false;
	fn_mic_given_all.clear();
	optics_group_given_all.clear();
	pre_exp_given_all.clear();

	if (fn_in.isStarFile())
	{
		MetaDataTable MDin;

		// Check if this is a TomographyExperiment starfile, and if so, unpack into one large metadatatable
		if (tomogramSet.read(fn_in, 1))
		{
			is_tomo = true;
			tomogramSet.generateSingleMetaDataTable(MDin, obsModel);
		}
		else
		{
			ObservationModel::loadSafely(fn_in, obsModel, MDin, "movies", verb);
		}
		if (MDin.numberOfObjects() == 0)
		{
			REPORT_ERROR("ERROR: no input movies to work on.");
		}

		if (MDin.numberOfObjects() > 0 && !MDin.containsLabel(EMDL_MICROGRAPH_MOVIE_NAME))
			REPORT_ERROR("The input STAR file does not contain the rlnMicrographMovieName column. Are you sure you imported files as movies, not single frame images?");

		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDin)
		{
			FileName fn_mic;
			MDin.getValue(EMDL_MICROGRAPH_MOVIE_NAME, fn_mic);
			fn_mic_given_all.push_back(fn_mic);

			int optics_group;
			MDin.getValue(EMDL_IMAGE_OPTICS_GROUP, optics_group);
			optics_group_given_all.push_back(optics_group);

			RFLOAT my_pre_exposure;
			if (MDin.getValue(EMDL_MICROGRAPH_PRE_EXPOSURE, my_pre_exposure))
				pre_exp_given_all.push_back(my_pre_exposure);
			else
				pre_exp_given_all.push_back(0.0);
		}
	}
	else
	{
		fn_in.globFiles(fn_mic_given_all);
		optics_group_given_all.resize(fn_mic_given_all.size(), 1);
		pre_exp_given_all.resize(fn_mic_given_all.size(), 0.0);
		obsModel.opticsMdt.clear();
		obsModel.opticsMdt.addObject();
	}

	// Make sure obsModel.opticsMdt has all the necessary information
	if (!obsModel.opticsMdt.containsLabel(EMDL_CTF_VOLTAGE))
	{
		if (voltage < 0.)
		{
			REPORT_ERROR("ERROR: the input STAR file does not contain the acceleration voltage, and no voltage is given through --voltage.");
		}
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(obsModel.opticsMdt)
		{
			obsModel.opticsMdt.setValue(EMDL_CTF_VOLTAGE, voltage);
		}
	}
	if (!obsModel.opticsMdt.containsLabel(EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE))
	{
		if (angpix < 0.)
		{
			REPORT_ERROR("ERROR: the input STAR file does not contain the pixel size, and no pixel size is given through --angpix.");
		}
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(obsModel.opticsMdt)
		{
			obsModel.opticsMdt.setValue(EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE, angpix);
		}
	}

	// Make sure fn_out ends with a slash
	if (fn_out[fn_out.length() - 1] != '/')
		fn_out += "/";
}

void MotioncorrRunner::buildWorkListsFromFlags(
	const std::vector<FileName> &fn_mic_given_all,
	const std::vector<int> &optics_group_given_all,
	const std::vector<RFLOAT> &pre_exp_given_all,
	const std::vector<uint8_t> &flags)
{
	fn_ori_micrographs.clear();
	optics_group_ori_micrographs.clear();
	pre_exposure_micrographs.clear();

	fn_micrographs.clear();
	optics_group_micrographs.clear();
	pre_exposure_todo.clear();
	ori_index_for_micrographs.clear();
	cached_motion_stats.clear();

	for (size_t imic = 0; imic < fn_mic_given_all.size(); imic++)
	{
		const bool process_this = (flags[imic] & 1u) != 0;
		const bool ignore_this  = (flags[imic] & 2u) != 0;

		long int ori_idx = -1;
		if (!ignore_this)
		{
			ori_idx = static_cast<long int>(fn_ori_micrographs.size());
			fn_ori_micrographs.push_back(fn_mic_given_all[imic]);
			optics_group_ori_micrographs.push_back(optics_group_given_all[imic]);
			pre_exposure_micrographs.push_back(pre_exp_given_all[imic]);
		}

		if (process_this)
		{
			fn_micrographs.push_back(fn_mic_given_all[imic]);
			optics_group_micrographs.push_back(optics_group_given_all[imic]);
			pre_exposure_todo.push_back(pre_exp_given_all[imic]);
			ori_index_for_micrographs.push_back(ori_idx);
		}
	}
}

void MotioncorrRunner::initialiseResolveOwnGpu()
{
	gpu_dev_id = -1;
	if (!do_own)
	{
		do_gpu_own = false;
		return;
	}
	if (gpu_flag_present && isMotionCorrEnvFlagTrue("RELION_NO_GPU_MOTIONCORR"))
	{
		if (verb > 0)
			std::cout << " + RELION_NO_GPU_MOTIONCORR is set - running --use_own on CPU." << std::endl;
		do_gpu_own = false;
		return;
	}
	if (!do_gpu_own)
		return; // Strictly opt-in: ZERO CUDA calls when --gpu is omitted!

#ifdef _CUDA_ENABLED
	std::vector<int> resolved_devs;
	if (cudaResolveGpuDevices(gpu_ids, resolved_devs) && !resolved_devs.empty())
	{
		gpu_dev_id = resolved_devs[static_cast<size_t>(mpi_rank) % resolved_devs.size()];
		if (verb > 0)
		{
			std::cout << " + Using opt-in GPU acceleration for --use_own (--gpu '" << gpu_ids
			          << "'), rank " << mpi_rank << " assigned CUDA device " << gpu_dev_id << std::endl;
		}
	}
	else
	{
		if (verb > 0)
			std::cerr << "WARNING: Could not resolve CUDA GPU device(s) for --gpu '" << gpu_ids
			          << "' - falling back to CPU for --use_own." << std::endl;
		do_gpu_own = false;
		gpu_dev_id = -1;
	}
#else
	if (verb > 0)
		std::cerr << "WARNING: --gpu requested for --use_own, but RELION was compiled without CUDA - running on CPU." << std::endl;
	do_gpu_own = false;
	gpu_dev_id = -1;
#endif
}

void MotioncorrRunner::printInitialiseSummary()
{
	if (verb > 0)
	{
		if (do_motioncor2)
			std::cout << " Using MOTIONCOR2 executable in: " << fn_motioncor2_exe << std::endl;
		else if (do_own)
			std::cout << " Using our own implementation based on MOTIONCOR2 algorithm" << std::endl;
		std::cout << " to correct beam-induced motion for the following micrographs: " << std::endl;
		if (continue_old)
			std::cout << " (skipping all micrographs for which a corrected movie already exists) " << std::endl;
		for (unsigned int i = 0; i < fn_micrographs.size(); ++i)
			std::cout << "  * " << fn_micrographs[i] << std::endl;
	}
}

void MotioncorrRunner::initialise()
{
	std::vector<FileName> fn_mic_given_all;
	std::vector<int> optics_group_given_all;
	std::vector<RFLOAT> pre_exp_given_all;
	initialiseCommonPreScan(fn_mic_given_all, optics_group_given_all, pre_exp_given_all);

	std::vector<uint8_t> flags(fn_mic_given_all.size(), 0);
	bool warned = false;
	long count_to_process = 0;

	for (size_t imic = 0; imic < fn_mic_given_all.size(); imic++)
	{
		bool ignore_this = false;
		bool process_this = true;

		if (continue_old)
		{
			FileName fn_avg = getOutputFileNames(fn_mic_given_all[imic]);
			const bool expect_even_odd = even_odd_split && (!do_own || !do_dose_weighting || save_noDW);
			const bool expect_nodw = do_dose_weighting && save_noDW;
			if (exists(fn_avg) && exists(fn_avg.withoutExtension() + ".star") &&
			    (!expect_nodw || exists(fn_avg.withoutExtension() + "_noDW.mrc")) &&
			    (grouping_for_ps <= 0 || exists(fn_avg.withoutExtension() + "_PS.mrc")) &&
			    (!expect_even_odd || (exists(fn_avg.withoutExtension() + "_EVN.mrc") &&
			                          exists(fn_avg.withoutExtension() + "_ODD.mrc"))))
			{
				process_this = false;
			}
		}

		if (do_at_most >= 0 && count_to_process >= do_at_most)
		{
			if (process_this)
			{
				ignore_this = true;
				process_this = false;
				if (!warned)
				{
					warned = true;
					std::cout << "NOTE: processing of some micrographs will be skipped as requested by --do_at_most" << std::endl;
				}
			}
		}

		if (process_this) count_to_process++;
		flags[imic] = static_cast<uint8_t>((process_this ? 1u : 0u) | (ignore_this ? 2u : 0u));
	}

	buildWorkListsFromFlags(fn_mic_given_all, optics_group_given_all, pre_exp_given_all, flags);

	// Make all output directories if necessary
	FileName prevdir = "";
	for (size_t i = 0; i < fn_micrographs.size(); i++)
	{
		FileName newdir = getOutputFileNames(fn_micrographs[i]);
		if (!newdir.contains("/")) continue;
		newdir = newdir.beforeLastOf("/");

		if (newdir != prevdir)
		{
			mktree(newdir);
			prevdir = newdir;
		}
	}

	initialiseResolveOwnGpu();
	printInitialiseSummary();
}

void MotioncorrRunner::prepareGainReference(bool write_gain)
{
	if (fn_gain_reference == "") return;
	if (fn_gain_reference.getExtension().find("dm") != std::string::npos)
		REPORT_ERROR("Gain reference in Digital Micrograph format is not supported in RELION. Although UCSF MotionCor2 accepts it, you cannot run Bayesian Polishing afterwards. Please convert the gain reference to MRC format by other programs, for example, dm2mrc in IMOD or e2proc2d.py in EMAN2.");

	if (gain_rotation == 0 && gain_flip == 0) return;

	// Need gain rotation and/or flipping

	FileName fn_new_gain = fn_out + "gain.mrc";
	if (write_gain)
	{
		Image<RFLOAT> Iin, Iout;
		Iin.read(fn_gain_reference);

		if (gain_rotation == 0)
			Iout() = Iin();
		else if (gain_rotation == 1)
			ImageOp::rotate90(Iin(), Iout());
		else if (gain_rotation == 2)
			ImageOp::rotate180(Iin(), Iout());
		else if (gain_rotation == 3)
			ImageOp::rotate270(Iin(), Iout());
		else
			REPORT_ERROR("--gain_rotation must be 0, 1, 2 or 3.");

		Iin() = Iout();
		if (gain_flip == 0)
			Iout() = Iin();
		else if (gain_flip == 1)
			ImageOp::flipY(Iin(), Iout());
		else if (gain_flip == 2)
			ImageOp::flipX(Iin(), Iout());
		else
			REPORT_ERROR("--gain_flip must be 0, 1 or 2");

		// Since this is called after initialise(), we can assume that fn_out directory is already present
		Iout.write(fn_new_gain);
		std::cout << "Applied rotation and/or flipping to the gain reference and saved to " << fn_new_gain << std::endl;
	}

	fn_gain_reference =fn_new_gain;
}

FileName MotioncorrRunner::getOutputFileNames(FileName fn_mic, bool continue_even_odd)
{
	// If there are any dots in the filename, replace them by underscores
	FileName fn_root = fn_mic.withoutExtension();

	size_t pos = 0;
	while (true)
	{
		pos = fn_root.find(".");
		if (pos == std::string::npos)
			break;
		fn_root.replace(pos, 1, "_");
	}
	if (continue_even_odd)
	{
		return fn_out + fn_root + "_EVN.mrc";
	}
	else
	{
	return fn_out + fn_root + ".mrc";
	}
}

void MotioncorrRunner::run()
{
	prepareGainReference(true);

	int barstep = 1;
	if (verb > 0)
	{
		if (do_own)
			std::cout << " Correcting beam-induced motions using our own implementation ..." << std::endl;
		else if (do_motioncor2)
			std::cout << " Correcting beam-induced motions using Shawn Zheng's MOTIONCOR2 ..." << std::endl;
		else
			REPORT_ERROR("Bug: by now it should be clear whether to use UCSF MotionCor2 or RELION's own implementation...");

		init_progress_bar(fn_micrographs.size());
		barstep = XMIPP_MAX(1, fn_micrographs.size() / 60);
	}

	const int mc_gpu_pipe = getEffectiveGpuPipeMode();
	const bool use_host_prep = do_own && (mc_gpu_pipe > 0) && (fn_micrographs.size() > 1);

	MovieLoader::AsyncMoviePrefetcher prefetcher;
	const bool use_prefetch = do_own && !use_host_prep && !fn_micrographs.empty()
	                        && (MovieLoader::AsyncMoviePrefetcher::getMoviePrefetchMode() > 0)
	                        && !isMotionCorrEnvFlagTrue("RELION_NO_MOVIE_PREFETCH");

	struct RunCleanupGuard
	{
		MovieLoader::AsyncMoviePrefetcher &pf;
		MotioncorrRunner *self;
		bool active;
		~RunCleanupGuard()
		{
			if (!active) return;
			pf.stop();
			self->releaseGpuEngineInternal(false);
		}
	} run_guard{prefetcher, this, true};

	auto enqueueOne = [&](long int next_idx)
	{
		if (!use_prefetch || next_idx < 0 || next_idx >= static_cast<long int>(fn_micrographs.size()))
			return;
		prefetcher.setRamBudget(local_mpi_ranks, last_movie_frame_bytes);
		MovieLoader::AsyncMoviePrefetcher::Request req;
		req.movieFn = fn_micrographs[next_idx];
		req.isEER = EERRenderer::isEER(req.movieFn);
		req.eer_upsampling = eer_upsampling;
		req.eer_grouping = eer_grouping;
		req.frame0 = first_frame_sum - 1;
		req.fc = (last_frame_sum > 0) ? std::max(0, last_frame_sum - first_frame_sum + 1) : -1;
		req.clamp_frames = true;
		prefetcher.enqueue(req);
	};

	// Kick off cold-start prefetch for movie 0 immediately
	if (use_prefetch)
		enqueueOne(0);

	for (long int imic = 0; imic < static_cast<long int>(fn_micrographs.size()); imic++)
	{
		if (verb > 0 && imic % barstep == 0)
			progress_bar(imic);

		// Abort through the pipeline_control system
		if (pipeline_control_check_abort_job())
		{
			prefetcher.stop();
			run_guard.active = false;
			releaseGpuEngineInternal(false);
			exit(RELION_EXIT_ABORTED);
		}

		// Get angpix and voltage from the optics groups:
		obsModel.opticsMdt.getValue(EMDL_CTF_VOLTAGE, voltage, optics_group_micrographs[imic] - 1);
		obsModel.opticsMdt.getValue(EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE, angpix, optics_group_micrographs[imic] - 1);

		const RFLOAT my_pre_exp = pre_exposure + ((imic < static_cast<long int>(pre_exposure_todo.size())) ? pre_exposure_todo[imic] : 0.0);

		bool result = false;
		if (do_own)
		{
			Micrograph mic;
			mic.pre_exposure = my_pre_exp;
			if (use_host_prep)
			{
				HostFrameSlot *prep_slot = NULL;
				int slot_idx = static_cast<int>(imic & 1);
				if (host_prep_)
				{
					prep_slot = host_prep_->take(fn_micrographs[imic], slot_idx);
					if (prep_slot == NULL)
						slot_idx = static_cast<int>(imic & 1);
				}

				const long int next_imic = imic + 1;
				const int next_slot_idx = slot_idx ^ 1;
				auto kickNextMoviePrep = [&]()
				{
					if (next_imic >= static_cast<long int>(fn_micrographs.size()))
						return;
					if (!gain_defect_cache_.valid || !host_frame_pool_)
						return;
					const uint64_t pool_bytes = host_frame_pool_->currentPoolBytes();
					const uint64_t avail_eff =
						MovieLoader::getPerRankAvailableRamBytes(local_mpi_ranks) + pool_bytes;
					if (last_movie_frame_bytes == 0 ||
					    2ULL * last_movie_frame_bytes > static_cast<uint64_t>(avail_eff * 0.60))
						return;

					if (!host_prep_)
						host_prep_.reset(new HostPrepPipeline(*host_frame_pool_));

					HostPrepPipeline::Request preq;
					preq.fn_mic = fn_micrographs[next_imic];
					preq.target_slot = next_slot_idx;
					preq.first_frame_sum = first_frame_sum;
					preq.last_frame_sum = last_frame_sum;
					preq.group = group;
					preq.eer_upsampling = eer_upsampling;
					preq.eer_grouping = eer_grouping;
					preq.n_threads = n_threads;
					preq.max_io_threads = max_io_threads;
					preq.local_mpi_ranks = local_mpi_ranks;
					preq.skip_defect = skip_defect;
					preq.hotpixel_sigma = 6;
					preq.cached_nx = gain_defect_cache_.nx;
					preq.cached_ny = gain_defect_cache_.ny;
					preq.cached_is_eer = gain_defect_cache_.is_eer;
					preq.cached_eer_upsampling = gain_defect_cache_.eer_upsampling;
					preq.gain_f32 = (fn_gain_reference != "") ? MULTIDIM_ARRAY(gain_defect_cache_.Igain()) : NULL;
					preq.has_static_bad = gain_defect_cache_.has_static_bad;
					preq.bBad_static_ptr = gain_defect_cache_.has_static_bad
						? MULTIDIM_ARRAY(gain_defect_cache_.bBad_static) : NULL;
					preq.pool_bytes_snapshot = pool_bytes;
					host_prep_->enqueue(preq);
				};

				result = executeOwnMotionCorrectionInternal(
					fn_micrographs[imic], mic, NULL, prep_slot, slot_idx, kickNextMoviePrep);
			}
			else
			{
				MovieLoader::ReusableMoviePayload payload;
				bool have_payload = false;
				if (use_prefetch)
				{
					have_payload = prefetcher.take(fn_micrographs[imic], payload);
					if (imic + 1 < static_cast<long int>(fn_micrographs.size()))
						enqueueOne(imic + 1);
				}
				result = executeOwnMotionCorrectionWithPrefetch(fn_micrographs[imic], mic, have_payload ? &payload : NULL);
			}

			if (result)
			{
				saveModel(mic);
				plotShifts(fn_micrographs[imic], mic);
				if (imic < static_cast<long int>(ori_index_for_micrographs.size()) && ori_index_for_micrographs[imic] >= 0)
				{
					MicMotionStats st;
					st.ori_imic = ori_index_for_micrographs[imic];
					computeMicMotionStats(mic, dose_motionstats_cutoff, st.sum_total, st.sum_early, st.sum_late);
					cached_motion_stats[st.ori_imic] = st;
				}
			}
		}
		else if (do_motioncor2)
		{
			Micrograph mic(fn_micrographs[imic], fn_gain_reference, bin_factor, eer_upsampling, eer_grouping);
			mic.pre_exposure = my_pre_exp;
			result = executeMotioncor2(mic);
			if (result)
			{
				saveModel(mic);
				plotShifts(fn_micrographs[imic], mic);
				if (imic < static_cast<long int>(ori_index_for_micrographs.size()) && ori_index_for_micrographs[imic] >= 0)
				{
					MicMotionStats st;
					st.ori_imic = ori_index_for_micrographs[imic];
					computeMicMotionStats(mic, dose_motionstats_cutoff, st.sum_total, st.sum_early, st.sum_late);
					cached_motion_stats[st.ori_imic] = st;
				}
			}
		}
		else
			REPORT_ERROR("Bug: by now it should be clear whether to use MotionCor2 or own implementation ...");
	}

	prefetcher.stop();
	run_guard.active = false;
	releaseGpuEngineInternal(true);

	if (verb > 0)
		progress_bar(fn_micrographs.size());

	// Make a logfile with the shifts in pdf format and write output STAR files
	generateLogFilePDFAndWriteStarFiles();

#ifdef TIMING
	MCtimer.printTimes(false);
#endif
#ifdef TIMING_FFTW
	timer_fftw.printTimes(false);
#endif
}

bool MotioncorrRunner::executeMotioncor2(Micrograph &mic, int rank)
{
	FileName fn_mic = mic.getMovieFilename();
	FileName fn_avg = getOutputFileNames(fn_mic);

	FileName fn_out = fn_avg.withoutExtension() + ".out";
	FileName fn_log = fn_avg.withoutExtension() + ".log";
	FileName fn_err = fn_avg.withoutExtension() + ".err";
	FileName fn_cmd = fn_avg.withoutExtension() + ".com";

	std::string command = fn_motioncor2_exe + " ";

	if (fn_mic.getExtension() == "tif" || fn_mic.getExtension() == "tiff")
		command += " -InTiff " + fn_mic;
	else
		command += " -InMrc " + fn_mic;

	command += " -OutMrc " + fn_avg;
        command += " -LogFile " + fn_avg.withoutExtension();
	command += " -Bft " + floatToString(bfactor);
	command += " -PixSize " + floatToString(angpix);

	command += " -Patch " + integerToString(patch_x) + " " + integerToString(patch_y);

	if (group > 1)
		command += " -Group " + integerToString(group);

	if (fn_gain_reference != "")
		command += " -Gain " + fn_gain_reference;

	// Throw away first few frames?
	if (first_frame_sum > 1)
		command += " -Throw " + integerToString(first_frame_sum - 1);

	// Always take the first frame to be aligned as the origin of the motion
	command += " -FmRef 0";

	// Throw away last few frames?
	if (last_frame_sum > 0)
	{
		// Read in header of the movie, to see how many frames it has
		Image<RFLOAT> Ihead;
		Ihead.read(fn_mic, false, -1, false, true); // select_img -1, mmap false, is_2D true
		int n_frames = NSIZE(Ihead());

		int trunc = n_frames - last_frame_sum;
		if (trunc < 0)
			REPORT_ERROR("ERROR: movie " + fn_mic + " does not have enough frames.");
		command += " -Trunc " + integerToString(trunc);
	}

	if (bin_factor > 1)
		command += " -FtBin " + floatToString(bin_factor);

	if (do_dose_weighting)
	{
		command += " -Kv " + floatToString(voltage);
		command += " -FmDose " + floatToString(dose_per_frame);
		command += " -InitDose " + floatToString(mic.pre_exposure);
	}

	if (fn_defect != "")
	{
		if (fn_defect.getExtension() == "txt")
			command += " -DefectFile " + fn_defect;
		else
			command += " -DefectMap " + fn_defect;
	}
	
	if (even_odd_split)
	{
		command += " -SplitSum 1 ";
	}
	
	if (fn_archive != "")
		command += " -ArcDir " + fn_archive;

	if (fn_other_motioncor2_args.length() > 0)
		command += " " + fn_other_motioncor2_args;

	if ( allThreadIDs.size() == 0)
	{
		// Automated mapping
		command += " -Gpu " + integerToString(rank % devCount);
	}
	else
	{
		if (rank >= allThreadIDs.size())
			REPORT_ERROR("ERROR: not enough MPI nodes specified for the GPU IDs.");

		command += " -Gpu ";
		for (int igpu = 0; igpu < allThreadIDs[rank].size(); igpu++)
			command += allThreadIDs[rank][igpu] + " ";
	}

	command += " >> " + fn_out + " 2>> " + fn_err;

	// Save the command that was executed
	std::ofstream fh;
	fh.open(fn_cmd.c_str(), std::ios::out);
	fh << command << std::endl;
	fh.close();

	if (system(command.c_str()))
	{
		std::cerr << " WARNING: there was an error executing: " << command << std::endl;
		return false;
	}
	else
	{
		if (do_dose_weighting)
		{
			FileName fn_tmp = fn_avg.withoutExtension() + "_noDW.mrc";
			if (save_noDW) // Move .mrc to _noDW.mrc filename
			{
				if (std::rename(fn_avg.c_str(), fn_tmp.c_str()))
				{
					std::cerr << "ERROR in renaming " << fn_avg << " to " << fn_tmp << ".\n";
					std::cerr << std::strerror(errno) << std::endl;
					return false;
				}
			}
			else // or just delete it
			{
				if (std::remove(fn_avg.c_str()))
				{
					std::cerr << "ERROR in removing non-dose weighted image " << fn_avg << ".\n";
					std::cerr << std::strerror(errno) << std::endl;
					return false;
				}
			}

			fn_tmp = fn_avg.withoutExtension() + "_DWS.mrc";
			if (exists(fn_tmp))
				std::remove(fn_tmp.c_str()); // failure does not matter

			// Move _DW.mrc to .mrc filename
			fn_tmp = fn_avg.withoutExtension() + "_DW.mrc";
			if (std::rename(fn_tmp.c_str(), fn_avg.c_str()))
			{
				std::cerr << "ERROR in renaming " << fn_tmp << " to " << fn_avg << ".\n";
				std::cerr << std::strerror(errno) << std::endl;
				return false;
			}
		}

		// Also analyse the shifts
		getShiftsMotioncor2(fn_out, mic);
	}

	// Success!
	return true;
}

void MotioncorrRunner::getShiftsMotioncor2(FileName fn_log, Micrograph &mic)
{
	std::ifstream in(fn_log.data(), std::ios_base::in);
	if (in.fail())
		return;

	std::string line;

	// Start reading the ifstream at the top
	in.seekg(0);

	// Read through the shifts file
	int frame = first_frame_sum; // 1-indexed
	bool have_found_final = false;
	while (getline(in, line, '\n'))
	{
	// ignore all commented lines, just read first two lines with data
		if (line.find("Full-frame alignment shift") != std::string::npos)
		{
			have_found_final = true;
		}
		else if (have_found_final)
		{
			size_t shiftpos = line.find("shift:");
			if (shiftpos != std::string::npos)
			{
				std::vector<std::string> words;
				tokenize(line.substr(shiftpos+7), words);;
    				if (words.size() < 2)
    				{
    					std::cerr << " fn_log= " << fn_log << std::endl;
    					REPORT_ERROR("ERROR: unexpected number of words on line from MOTIONCORR logfile: " + line);
    				}
 		   		mic.setGlobalShift(frame, textToFloat(words[0]), textToFloat(words[1]));
				frame++;
			}
			else
			{
				// Stop now
				break;
			}
		}
	}

	// If no shifts were found with the version 1.5 method, attempt the version 1.6 method
	if (!have_found_final)
	{
		// Reset and start parsing for version 1.6 style data
		in.clear();
		in.seekg(0);

		while (getline(in, line))
		{
			if (line.find("Frame") != std::string::npos && line.find("x Shift") != std::string::npos)
			{
				while (getline(in, line) && !line.empty())
				{
					std::istringstream ss(line);
					float x_shift, y_shift;
					ss >> frame >> x_shift >> y_shift;
					if (ss.fail())
					{
						std::cerr << " fn_log= " << fn_log << std::endl;
						REPORT_ERROR("Error: Unexpected line format in 1.6 global shifts: " + line);
					}
					mic.setGlobalShift(frame, x_shift, y_shift);
				}
				break;
			}
		}
	}
	in.close();

	mic.first_frame = first_frame_sum;

	// Read local shifts
	FileName fn_patch = fn_log.withoutExtension() + "0-Patch-Patch.log";
	if (!exists(fn_patch)) {
		std::cerr << "warning: failed to load local shifts from MotionCor2 logfile, but this does not affect further processing: " << fn_patch << std::endl;
		return;
	}

	in.open(fn_patch.c_str(), std::ios_base::in);
	in.seekg(0);

	while (getline(in, line, '\n'))
	{
		if (line.find("#") != std::string::npos) continue;

		std::vector<std::string> words;
		tokenize(line, words);
    		if (words.size() != 7) continue;

		mic.patchZ.push_back(textToFloat(words[0]) + first_frame_sum - 1); // 1-indexed
		mic.patchX.push_back(textToFloat(words[1]));
		mic.patchY.push_back(textToFloat(words[2]));
		mic.localShiftX.push_back(textToFloat(words[3]));
		mic.localShiftY.push_back(textToFloat(words[4]));
		mic.localFitX.push_back(textToFloat(words[5]));
		mic.localFitY.push_back(textToFloat(words[6]));
	}
}

// Plot the shifts
void MotioncorrRunner::plotShifts(FileName fn_mic, Micrograph &mic)
{
	const RFLOAT SCALE = 40;
	RFLOAT shift_scale = SCALE;

	// Global shift
	FileName fn_eps = fn_out + fn_mic.withoutExtension() + "_shifts.eps";
	CPlot2D *plot2D=new CPlot2D(fn_eps);
 	plot2D->SetXAxisSize(600);
 	plot2D->SetYAxisSize(600);
	plot2D->SetDrawLegend(false);
	plot2D->SetFlipY(true);

 	CDataSet dataSet;
	dataSet.SetDrawMarker(false);
	dataSet.SetDatasetColor(0.0,0.0,1.0);
	RFLOAT xshift, yshift;

	const RFLOAT xcenter = mic.getWidth() / 2.0;
	const RFLOAT ycenter = mic.getHeight() / 2.0;
	for (int j = mic.first_frame, jlim = mic.getNframes(); j <= jlim; j++) // 1-indexed
	{
		if (mic.getShiftAt(j, 0, 0, xshift, yshift, false) == 0) {
			CDataPoint point(xcenter + shift_scale * xshift, ycenter + shift_scale * yshift);
			dataSet.AddDataPoint(point);
		}
	}
	plot2D->AddDataSet(dataSet);

	// Mark starting point
	if (mic.getShiftAt(mic.first_frame, 0, 0, xshift, yshift, false) == 0) {
		CDataSet dataSetStart;
		dataSetStart.SetDrawMarker(true);
		dataSetStart.SetMarkerSize(5);
		dataSetStart.SetDatasetColor(1.0,0.0,0.0);
		CDataPoint point2(xcenter + shift_scale * xshift, ycenter + shift_scale * yshift);
		dataSetStart.AddDataPoint(point2);
		plot2D->AddDataSet(dataSetStart);
	}

	// Local shifts
	const int n_local = mic.localShiftX.size();
	int i = 0;
	while (i < n_local) {
		CDataSet patch_start;
		patch_start.SetDrawMarker(true);
		patch_start.SetMarkerSize(5);
		patch_start.SetDatasetColor(1.0,0.0,0.0);

		CDataSet fit, obs;
		const int start = i;
		fit.SetDrawMarker(false);
		fit.SetDatasetColor(0.0,0.0,0.0);
		obs.SetDrawMarker(false);
		obs.SetDatasetColor(0.5,0.5,0.5);
//		std::cout << "New trace" << std::endl;
		while (i < n_local) {
//			std::cout << mic.patchX[i] << " " << mic.patchY[i] << " " << mic.patchZ[i] << " " << mic.localShiftX[i] << " " << mic.localShiftY[i] << std::endl;
			if ((mic.patchX[start] != mic.patchX[i]) || (mic.patchY[start] != mic.patchY[i])) {
//				std::cout << "End of a trace" << std::endl;
				break; // start again from this frame
			}
			CDataPoint p_obs(mic.patchX[start] + shift_scale * mic.localShiftX[i], mic.patchY[start] + shift_scale * mic.localShiftY[i]);
			obs.AddDataPoint(p_obs);
			CDataPoint p_fit(mic.patchX[start] + shift_scale * mic.localFitX[i], mic.patchY[start] + shift_scale * mic.localFitY[i]);
			fit.AddDataPoint(p_fit);
			if (i == start) patch_start.AddDataPoint(p_fit);
			i++;
		}
		plot2D->AddDataSet(obs);
		plot2D->AddDataSet(fit);

		plot2D->AddDataSet(patch_start);
	}

	char title[256];
	snprintf(title, 255, "X (in pixels; trajectory scaled by %.0f)", shift_scale);
	plot2D->SetXAxisTitle(title);
	title[0] = 'Y';
	plot2D->SetYAxisTitle(title);

	plot2D->OutputPostScriptPlot(fn_eps);

	delete plot2D;
}

void MotioncorrRunner::saveModel(Micrograph &mic) {
	mic.angpix = angpix;
	mic.voltage = voltage;
	mic.dose_per_frame = dose_per_frame;
	mic.fnDefect = fn_defect;

	FileName fn_avg = getOutputFileNames(mic.getMovieFilename());
	FileName fn_star = fn_avg.withoutExtension() + ".star";

	if (last_movie_used_async_writer_ && async_writer_)
	{
		last_movie_used_async_writer_ = false;
		async_writer_->enqueueStar(mic, fn_star);
		return;
	}
	last_movie_used_async_writer_ = false;
	mic.write(fn_star);
}

void MotioncorrRunner::generateLogFilePDFAndWriteStarFiles()
{
	flushAsyncWriter(true);

	long int barstep = XMIPP_MAX(1, fn_ori_micrographs.size() / 60);
	if (verb > 0)
	{
		std::cout << " Generating joint STAR file ... " << std::endl;
		init_progress_bar(fn_ori_micrographs.size());
	}

	// Also write out the output star files
	MDavg.clear();
	MDmov.clear();

	for (long int imic = 0; imic < static_cast<long int>(fn_ori_micrographs.size()); imic++)
	{
		// For output STAR file
		FileName fn_avg = getOutputFileNames(fn_ori_micrographs[imic]);
		auto it_cached = cached_motion_stats.find(imic);
		const bool have_cached = (it_cached != cached_motion_stats.end());
		if (have_cached || exists(fn_avg))
		{
			MDavg.addObject();
			if (do_dose_weighting && save_noDW)
			{
				FileName fn_avg_wodose = fn_avg.withoutExtension() + "_noDW.mrc";
				MDavg.setValue(EMDL_MICROGRAPH_NAME_WODOSE, fn_avg_wodose);
			}
			if (grouping_for_ps > 0)
			{
				MDavg.setValue(EMDL_CTF_POWER_SPECTRUM, fn_avg.withoutExtension() + "_PS.mrc");
			}
			if (is_tomo)
			{
				if (even_odd_split && (!do_own || !do_dose_weighting || save_noDW))
				{
					FileName even_micrograph = fn_avg.withoutExtension() + "_EVN.mrc";
					FileName odd_micrograph = fn_avg.withoutExtension() + "_ODD.mrc";
					MDavg.setValue(EMDL_MICROGRAPH_EVEN, even_micrograph);
					MDavg.setValue(EMDL_MICROGRAPH_ODD, odd_micrograph);
				}
				MDavg.setValue(EMDL_MICROGRAPH_PRE_EXPOSURE, pre_exposure_micrographs[imic]);
			}
			MDavg.setValue(EMDL_MICROGRAPH_NAME, fn_avg);
			MDavg.setValue(EMDL_MICROGRAPH_METADATA_NAME, fn_avg.withoutExtension() + ".star");
			MDavg.setValue(EMDL_IMAGE_OPTICS_GROUP, optics_group_ori_micrographs[imic]);

			if (have_cached)
			{
				MDavg.setValue(EMDL_MICROGRAPH_ACCUM_MOTION_TOTAL, it_cached->second.sum_total);
				MDavg.setValue(EMDL_MICROGRAPH_ACCUM_MOTION_EARLY, it_cached->second.sum_early);
				MDavg.setValue(EMDL_MICROGRAPH_ACCUM_MOTION_LATE, it_cached->second.sum_late);
			}
			else
			{
				FileName fn_star = fn_avg.withoutExtension() + ".star";
				if (exists(fn_star))
				{
					Micrograph mic(fn_star);
					RFLOAT sum_total = 0., sum_early = 0., sum_late = 0.;
					computeMicMotionStats(mic, dose_motionstats_cutoff, sum_total, sum_early, sum_late);
					MDavg.setValue(EMDL_MICROGRAPH_ACCUM_MOTION_TOTAL, sum_total);
					MDavg.setValue(EMDL_MICROGRAPH_ACCUM_MOTION_EARLY, sum_early);
					MDavg.setValue(EMDL_MICROGRAPH_ACCUM_MOTION_LATE, sum_late);
				}
			}
		}

		if (verb > 0 && imic % 60 == 0) progress_bar(imic);
	}

    if (verb > 0) progress_bar(fn_ori_micrographs.size());

	// Write out STAR files at the end
	// In the opticsMdt, set EMDL_MICROGRAPH_PIXEL_SIZE (i.e. possibly binned pixel size) for SPA and EMDL_TOMO_TILT_SERIES_PIXEL_SIZE for STA
	// Keep EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE for MTF correction
	if (is_tomo)
    {
        FOR_ALL_OBJECTS_IN_METADATA_TABLE(tomogramSet.globalTable)
        {
            RFLOAT my_angpix;
            tomogramSet.globalTable.getValue(EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE, my_angpix);
            my_angpix *= bin_factor;
            tomogramSet.globalTable.setValue(EMDL_TOMO_TILT_SERIES_PIXEL_SIZE, my_angpix);
        }
        if (tomogramSet.globalTable.containsLabel(EMDL_MICROGRAPH_PIXEL_SIZE))
            tomogramSet.globalTable.deactivateLabel(EMDL_MICROGRAPH_PIXEL_SIZE);
        tomogramSet.convertBackFromSingleMetaDataTable(MDavg);
        tomogramSet.write(fn_out+"corrected_tilt_series.star");
        if (verb > 0) std::cout << " Written: " << fn_out << "corrected_tilt_series.star" << std::endl;
    }
    else
    {
        FOR_ALL_OBJECTS_IN_METADATA_TABLE(obsModel.opticsMdt)
	    {
            RFLOAT my_angpix;
            obsModel.opticsMdt.getValue(EMDL_MICROGRAPH_ORIGINAL_PIXEL_SIZE, my_angpix);
            my_angpix *= bin_factor;
            obsModel.opticsMdt.setValue(EMDL_MICROGRAPH_PIXEL_SIZE, my_angpix);
    	}
        obsModel.save(MDavg, fn_out + "corrected_micrographs.star", "micrographs");
        if (verb > 0) std::cout << " Written: " << fn_out << "corrected_micrographs.star" << std::endl;
    }

	if (verb > 0) std::cout << " Now generating logfile.pdf ... " << std::endl;

	// Now generate EPS plot with histograms and combine all EPS into a logfile.pdf
	std::vector<EMDLabel> plot_labels;
	plot_labels.push_back(EMDL_MICROGRAPH_ACCUM_MOTION_TOTAL);
	plot_labels.push_back(EMDL_MICROGRAPH_ACCUM_MOTION_EARLY);
	plot_labels.push_back(EMDL_MICROGRAPH_ACCUM_MOTION_LATE);
	FileName fn_eps, fn_eps_root = fn_out + "corrected_micrographs";
	std::vector<FileName> all_fn_eps;
	for (int i = 0; i < plot_labels.size(); i++)
	{
		EMDLabel label = plot_labels[i];
		if (MDavg.containsLabel(label))
		{
			// Values for all micrographs
			CPlot2D *plot2Db=new CPlot2D(EMDL::label2Str(label) + " for all micrographs");
			MDavg.addToCPlot2D(plot2Db, EMDL_UNDEFINED, label, 1.);
			plot2Db->SetDrawLegend(false);
			fn_eps = fn_eps_root + "_all_" + EMDL::label2Str(label) + ".eps";
			plot2Db->OutputPostScriptPlot(fn_eps);
			all_fn_eps.push_back(fn_eps);
			delete plot2Db;
			if (MDavg.numberOfObjects() > 3)
			{
				// Histogram
				std::vector<RFLOAT> histX, histY;
				CPlot2D *plot2D=new CPlot2D("");
				MDavg.columnHistogram(label,histX,histY, 0, plot2D);
				fn_eps = fn_eps_root + "_hist_" + EMDL::label2Str(label) + ".eps";
				plot2D->OutputPostScriptPlot(fn_eps);
				all_fn_eps.push_back(fn_eps);
				delete plot2D;
			}
		}
	}
	if (do_skip_logfile)
	{

		// Just have the overall headers only in the output PDF file
		joinMultipleEPSIntoSinglePDF(fn_out + "logfile.pdf", all_fn_eps);

	}
	else
	{

		// Always calculate the new overall headers at the top of the PDF file
		joinMultipleEPSIntoSinglePDF(fn_out + "header.pdf", all_fn_eps);

		// Combine all EPS into a single logfile.pdf
		// Only loop over fn_micrographs, not fn_ori_micrographs, so only the new ones for do_at_most or only_do_unfinished
		all_fn_eps.clear();
		FileName fn_prev="";
		for (long int i = 0; i < fn_micrographs.size(); i++)
		{
			if (fn_prev != fn_micrographs[i].beforeLastOf("/"))
			{
				fn_prev = fn_micrographs[i].beforeLastOf("/");
				all_fn_eps.push_back(fn_out + fn_prev+"/*.eps");
			}
		}

		joinMultipleEPSIntoSinglePDF(fn_out + "batch.pdf", all_fn_eps);

		// Concatenate all PDFs of the batches
		std::vector<FileName> fn_pdfs;
		if (exists(fn_out + "all_batches.pdf")) fn_pdfs.push_back(fn_out + "all_batches.pdf");
		fn_pdfs.push_back(fn_out + "batch.pdf");
		concatenatePDFfiles(fn_out + "all_batches.pdf", fn_pdfs);

		// Put header in front of comabined batches
		concatenatePDFfiles(fn_out + "logfile.pdf", fn_out + "header.pdf", fn_out + "all_batches.pdf");

	}


	if (verb > 0 )
	{
		std::cout << " Done! Written: " << fn_out << "logfile.pdf" << std::endl;
	}
}

void MotioncorrRunner::ensureGainDefectCache(int nx, int ny, bool isEER, void *eer_renderer_ptr, const FileName &fn_mic)
{
	GainDefectCache &c = gain_defect_cache_;
	if (c.valid &&
	    c.fn_gain == std::string(fn_gain_reference) &&
	    c.fn_defect == std::string(fn_defect) &&
	    c.nx == nx && c.ny == ny &&
	    c.is_eer == isEER &&
	    (!isEER || c.eer_upsampling == eer_upsampling))
	{
		return;
	}

	c.valid = false;
	c.fn_gain = std::string(fn_gain_reference);
	c.fn_defect = std::string(fn_defect);
	c.nx = nx;
	c.ny = ny;
	c.is_eer = isEER;
	c.eer_upsampling = eer_upsampling;
	c.Igain.clear();
	c.bBad_static.clear();
	c.static_bad_u8.clear();
	c.has_static_bad = false;

	RCTIC(TIMING_READ_GAIN);
	if (fn_gain_reference != "")
	{
		if (isEER)
		{
			EERRenderer *ren = static_cast<EERRenderer*>(eer_renderer_ptr);
			if (ren != NULL)
				ren->loadEERGain(fn_gain_reference, c.Igain());
			else
			{
				EERRenderer tmp_ren;
				tmp_ren.read(fn_mic, eer_upsampling);
				tmp_ren.loadEERGain(fn_gain_reference, c.Igain());
			}
		}
		else
		{
			c.Igain.read(fn_gain_reference);
		}

		if (XSIZE(c.Igain()) != nx || YSIZE(c.Igain()) != ny)
		{
			std::cerr << "fn_mic: " << fn_mic << " nx = " << nx << " ny = " << ny
			          << " gain nx = " << XSIZE(c.Igain()) << " gain ny = " << YSIZE(c.Igain()) << std::endl;
			REPORT_ERROR("The size of the image and the size of the gain reference do not match. Make sure the gain reference has been rotated if necessary.");
		}
	}
	RCTOC(TIMING_READ_GAIN);

	if (!skip_defect && (fn_defect != "" || fn_gain_reference != ""))
	{
		c.bBad_static.initZeros(ny, nx);
		if (fn_defect != "")
		{
			fillDefectMask(c.bBad_static, fn_defect, n_threads);
		}
		if (fn_gain_reference != "")
		{
			const float *gptr = MULTIDIM_ARRAY(c.Igain());
			bool *bptr = MULTIDIM_ARRAY(c.bBad_static);
			const size_t npix = static_cast<size_t>(nx) * static_cast<size_t>(ny);
			#pragma omp parallel for schedule(static) num_threads(n_threads)
			for (size_t n = 0; n < npix; n++)
			{
				if (gptr[n] == 0.0f)
					bptr[n] = true;
			}
		}

		const size_t npix = static_cast<size_t>(nx) * static_cast<size_t>(ny);
		const bool *bptr = MULTIDIM_ARRAY(c.bBad_static);
		c.static_bad_u8.resize(npix);
		long int cnt_bad = 0;
		#pragma omp parallel for schedule(static) reduction(+:cnt_bad) num_threads(n_threads)
		for (size_t n = 0; n < npix; n++)
		{
			const unsigned char v = bptr[n] ? 1u : 0u;
			c.static_bad_u8[n] = v;
			cnt_bad += v;
		}
		c.has_static_bad = (cnt_bad > 0);
	}

	c.valid = true;
}

bool MotioncorrRunner::executeOwnMotionCorrection(Micrograph &mic)
{
	return executeOwnMotionCorrectionWithPrefetch(mic.getMovieFilename(), mic, NULL);
}

bool MotioncorrRunner::executeOwnMotionCorrectionWithPrefetch(
	const FileName &fn_mic, Micrograph &mic, void *prefetched_payload_ptr)
{
	return executeOwnMotionCorrectionInternal(
		fn_mic, mic, prefetched_payload_ptr, NULL, 0, std::function<void()>());
}

bool MotioncorrRunner::executeOwnMotionCorrectionInternal(
	const FileName &fn_mic,
	Micrograph &mic,
	void *prefetched_payload_ptr,
	HostFrameSlot *prepared_slot,
	int fallback_pool_slot,
	const std::function<void()> &on_before_gpu_execute)
{
	last_movie_used_async_writer_ = false;
	const int mc_gpu_pipe = getEffectiveGpuPipeMode();
	(void)on_before_gpu_execute;

	FileName fn_avg = getOutputFileNames(fn_mic);
	FileName fn_avg_noDW = fn_avg.withoutExtension() + "_noDW.mrc";
	FileName fn_log = fn_avg.withoutExtension() + ".log";
	FileName fn_ps = fn_avg.withoutExtension() + "_PS.mrc";
	std::ofstream logfile;
	logfile.open(fn_log);

	const bool use_prepared = (prepared_slot != NULL && prepared_slot->valid);
	if (use_prepared && prepared_slot->exc)
		std::rethrow_exception(prepared_slot->exc);

	const bool isEER = use_prepared ? prepared_slot->is_eer : EERRenderer::isEER(fn_mic);
	const bool isCompressedMRC = use_prepared ? false : CompressedMRCReader::isCompressedMRC(fn_mic);

	int n_io_threads = n_threads;
	logfile << "Working on " << fn_mic << " with " << n_threads << " thread(s)." << std::endl << std::endl;
	if (max_io_threads > 0 && n_io_threads > max_io_threads)
	{
		n_io_threads = max_io_threads;
		logfile << "Limitted the number of IO threads per movie to " << n_io_threads << " thread(s)." << std::endl;
	}

	const int hotpixel_sigma = 6;
	const int fit_rmsd_threshold = 10; // px
	const RFLOAT output_angpix = angpix * bin_factor;
	RFLOAT prescaling = 1.0;

	const int frame0 = first_frame_sum - 1;
	const int req_fc = (last_frame_sum > 0) ? std::max(0, last_frame_sum - first_frame_sum + 1) : -1;

	MovieLoader::MovieStreamSession session;
	int nx_raw = 0, ny_raw = 0, nn = 0;
	std::vector<int> frames; // 0-indexed

	if (use_prepared)
	{
		nx_raw = prepared_slot->nx_raw;
		ny_raw = prepared_slot->ny_raw;
		nn = prepared_slot->nn;
		frames = prepared_slot->frames;
	}
	else
	{
		// Single-open movie loading via Wave 8/9 MovieStreamSession
		MovieLoader::ReusableMoviePayload *prefetched =
			static_cast<MovieLoader::ReusableMoviePayload*>(prefetched_payload_ptr);
		session.openHeader(fn_mic, frame0, req_fc, isEER, eer_upsampling, eer_grouping,
		                   /*saveMem=*/false, isCompressedMRC ? 1 : n_io_threads,
		                   prefetched, /*clamp_frames=*/true, local_mpi_ranks);
		// Release caller's extra shared_ptr copy immediately so session.releaseRawBytes() truly frees RAM
		if (prefetched != NULL)
			prefetched->clear();

		nx_raw = static_cast<int>(session.getWidth());
		ny_raw = static_cast<int>(session.getHeight());
		nn = session.getTotalFrames();
	}

	if (!mic.ready)
	{
		const RFLOAT saved_pre_exp = mic.pre_exposure;
		mic.setMovieMetadata(fn_mic, fn_gain_reference, bin_factor, nx_raw, ny_raw, nn,
		                     eer_upsampling, eer_grouping);
		mic.pre_exposure = saved_pre_exp;
	}

	// Which frames to use?
	logfile << "Movie size: X = " << nx_raw << " Y = " << ny_raw << " N = " << nn << std::endl;
	logfile << "Frames to be used:";
	if (use_prepared)
	{
		for (int f : frames)
			logfile << " " << (f + 1);
	}
	else
	{
		for (int i = 0; i < nn; i++)
		{
			const int frame = i + 1;
			if (frame < first_frame_sum) continue;
			if (last_frame_sum > 0 && frame > last_frame_sum) continue;
			frames.push_back(i);
			logfile << " " << frame;
		}
	}
	logfile << std::endl;

	const int n_frames = static_cast<int>(frames.size());
	const uint64_t raw_frame_bytes = static_cast<uint64_t>(nx_raw) * static_cast<uint64_t>(ny_raw) * sizeof(float);
	const uint64_t movie_bytes = static_cast<uint64_t>(std::max(1, n_frames)) * raw_frame_bytes;
	last_movie_frame_bytes = movie_bytes;

	// Setup grouping
	logfile << "Frame grouping: n_frames = " << n_frames << ", requested group size = " << group << std::endl;
	const int n_groups = n_frames / group;
	if (n_groups < 3)
	{
		if (!use_prepared)
			session.close();
		std::cerr << "Skipped " << fn_mic << ": too few frames (" << n_groups << " < 3) after grouping . Probably the movie is truncated or you made a mistake in frame grouping." << std::endl;
		return false;
	}
	int n_remaining = n_frames % group;
	std::vector<int> group_start(n_groups, 0), group_size(n_groups, group);
	while (n_remaining > 0)
	{
		for (int i = n_groups - 1; i >= 1 && n_remaining > 0; i--)
		{
			group_size[i]++;
			n_remaining--;
		}
	}
	for (int i = 1; i < n_groups; i++)
	{
		group_start[i] = group_start[i - 1] + group_size[i - 1];
	}
	logfile << " | ";
	for (int i = 0, igroup = 0; i < n_frames; i++)
	{
		logfile << frames[i] + 1 << " "; // make 1-indexed
		if (i == group_start[igroup] + group_size[igroup] - 1)
		{
			logfile << "| ";
			igroup++;
		}
	}
	logfile << std::endl;
	if (n_frames % group != 0)
	{
		logfile << "Some groups contain more than the requested number of frames (" << group << ") because the number of frames (" << n_frames << ") was not divisible." << std::endl;
		logfile << "If you want to ignore remaining frame(s) instead, use --last_frame_sum to discard last frame(s)." << std::endl;
	}
	logfile << "interpolate_shifts = " << interpolate_shifts << std::endl;
	logfile << std::endl;

	// Load & cache gain reference + static defect mask (fn_defect | Igain == 0)
	const float *gain_f32 = NULL;
	if (use_prepared)
	{
		gain_f32 = (fn_gain_reference != "") ? MULTIDIM_ARRAY(gain_defect_cache_.Igain()) : NULL;
	}
	else
	{
		ensureGainDefectCache(nx_raw, ny_raw, isEER, session.getEerRenderer(), fn_mic);
		gain_f32 = (fn_gain_reference != "") ? MULTIDIM_ARRAY(gain_defect_cache_.Igain()) : NULL;
		session.attachCorrections(NULL, NULL, NULL, -1.0, /*negate=*/false, gain_f32);
	}

	// Working dimensions after optional early_binning, and final dimensions after optional late binning
	int nx = nx_raw;
	int ny = ny_raw;
	if (early_binning)
	{
		nx = static_cast<int>(nx / bin_factor);
		ny = static_cast<int>(ny / bin_factor);
		if (nx % 2 != 0 || ny % 2 != 0)
			REPORT_ERROR("The dimensions of the image after binning must be even");
		prescaling = bin_factor;
	}

	const bool do_local = (patch_x > 2) && (patch_y > 2);
	const bool late_binning = (!early_binning && bin_factor != 1.0);
	int out_nx = nx, out_ny = ny;
	if (late_binning)
	{
		out_nx = static_cast<int>(nx / bin_factor);
		out_ny = static_cast<int>(ny / bin_factor);
		if (out_nx % 2 != 0 || out_ny % 2 != 0)
			REPORT_ERROR("The dimensions of the image after binning must be even");
	}

	// Reusable helper: exact CPU SVD 18-param polynomial model fitting (used by both CPU and GPU paths)
	struct PatchFitInput
	{
		int iy, ix;
		int x_start, x_end, y_start, y_end;
		int x_center, y_center;
		bool converged;
		std::vector<double> iter_rmsds;
		std::vector<RFLOAT> local_xshifts;
		std::vector<RFLOAT> local_yshifts;
	};

	auto fitLocalModelFromPatches = [&](const std::vector<PatchFitInput> &pinputs,
	                                    Micrograph &target_mic,
	                                    std::ostream &local_log,
	                                    double out_coeffX[18],
	                                    double out_coeffY[18]) -> bool
	{
		std::vector<RFLOAT> patch_xshifts, patch_yshifts, patch_frames, patch_xs, patch_ys;
		int ipatch = 1;
		for (const auto &p : pinputs)
		{
			local_log << "Patch (" << p.iy + 1 << ", " << p.ix + 1 << "): " << ipatch << " / " << patch_x * patch_y;
			local_log << ", X range = [" << p.x_start << ", " << p.x_end << "), Y range = [" << p.y_start << ", " << p.y_end << ")";
			local_log << ", Center = (" << p.x_center << ", " << p.y_center << ")" << std::endl;
			ipatch++;
			for (size_t it = 0; it < p.iter_rmsds.size(); it++)
				local_log << " Iteration " << (it + 1) << ": RMSD = " << p.iter_rmsds[it] << " px" << std::endl;

			if (!p.converged) continue;

			std::vector<RFLOAT> lx = p.local_xshifts;
			std::vector<RFLOAT> ly = p.local_yshifts;
			std::vector<RFLOAT> interpolated_xshifts(n_frames), interpolated_yshifts(n_frames);
			interpolateShifts(group_start, group_size, lx, ly, n_frames, interpolated_xshifts, interpolated_yshifts);
			if (interpolate_shifts)
			{
				for (int iframe = 0; iframe < n_frames; iframe++)
				{
					interpolated_xshifts[iframe] -= interpolated_xshifts[0];
					interpolated_yshifts[iframe] -= interpolated_yshifts[0];
				}
				for (int iframe = 0; iframe < n_frames; iframe++)
				{
					patch_xshifts.push_back(interpolated_xshifts[iframe]);
					patch_yshifts.push_back(interpolated_yshifts[iframe]);
					patch_frames.push_back(iframe);
					patch_xs.push_back(p.x_center);
					patch_ys.push_back(p.y_center);
				}
			}
			else
			{
				for (int igroup = 0; igroup < n_groups; igroup++)
				{
					patch_xshifts.push_back(lx[igroup] - interpolated_xshifts[0]);
					patch_yshifts.push_back(ly[igroup] - interpolated_yshifts[0]);
					const RFLOAT middle_frame = group_start[igroup] + group_size[igroup] / 2.0;
					patch_frames.push_back(middle_frame);
					patch_xs.push_back(p.x_center);
					patch_ys.push_back(p.y_center);
				}
			}
		}

		RCTIC(TIMING_FIT_POLYNOMIAL);
		const int n_obs = static_cast<int>(patch_frames.size());
		const int n_params = 18;
		if (n_obs <= n_params)
		{
			std::cerr << fn_mic << ": too few valid local trajectories to fit local motion model." << std::endl;
			target_mic.model = NULL;
			RCTOC(TIMING_FIT_POLYNOMIAL);
			return false;
		}

		Matrix2D<RFLOAT> matA(n_obs, n_params);
		Matrix1D<RFLOAT> vecX(n_obs), vecY(n_obs), coeffX(n_params), coeffY(n_params);
		for (int i = 0; i < n_obs; i++)
		{
			VEC_ELEM(vecX, i) = patch_xshifts[i];
			VEC_ELEM(vecY, i) = patch_yshifts[i];

			const RFLOAT x = patch_xs[i] / nx - 0.5;
			const RFLOAT y = patch_ys[i] / ny - 0.5;
			const RFLOAT z = patch_frames[i];
			const RFLOAT x2 = x * x, y2 = y * y, xy = x * y, z2 = z * z;
			const RFLOAT z3 = z2 * z;

			MAT_ELEM(matA, i, 0)  =      z;
			MAT_ELEM(matA, i, 1)  =      z2;
			MAT_ELEM(matA, i, 2)  =      z3;
			MAT_ELEM(matA, i, 3)  = x  * z;
			MAT_ELEM(matA, i, 4)  = x  * z2;
			MAT_ELEM(matA, i, 5)  = x  * z3;
			MAT_ELEM(matA, i, 6)  = x2 * z;
			MAT_ELEM(matA, i, 7)  = x2 * z2;
			MAT_ELEM(matA, i, 8)  = x2 * z3;
			MAT_ELEM(matA, i, 9)  = y  * z;
			MAT_ELEM(matA, i, 10) = y  * z2;
			MAT_ELEM(matA, i, 11) = y  * z3;
			MAT_ELEM(matA, i, 12) = y2 * z;
			MAT_ELEM(matA, i, 13) = y2 * z2;
			MAT_ELEM(matA, i, 14) = y2 * z3;
			MAT_ELEM(matA, i, 15) = xy * z;
			MAT_ELEM(matA, i, 16) = xy * z2;
			MAT_ELEM(matA, i, 17) = xy * z3;
		}

		const RFLOAT EPS = 1e-10;
		solve(matA, vecX, coeffX, EPS);
		solve(matA, vecY, coeffY, EPS);

		ThirdOrderPolynomialModel *model = new ThirdOrderPolynomialModel();
		model->coeffX = coeffX;
		model->coeffY = coeffY;

		const RFLOAT corners[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
		const RFLOAT dx = 1.0 / nx, dy = 1.0 / ny;
		const RFLOAT MAXIMUM_TOLERANCE = 3; // px
		RFLOAT largest_delta = 0;
		for (int z = 0; z < n_frames; z++)
		{
			RFLOAT x1, x2, x3, y1, y2, y3;
			for (int ic = 0; ic < 4; ic++)
			{
				model->getShiftAt(z, corners[ic][0], corners[ic][1], x1, y1);
				model->getShiftAt(z, corners[ic][0] + dx, corners[ic][1], x2, y2);
				model->getShiftAt(z, corners[ic][0], corners[ic][1] + dy, x3, y3);
				if (largest_delta < fabs(x2 - x1)) largest_delta = fabs(x2 - x1);
				if (largest_delta < fabs(x3 - x1)) largest_delta = fabs(x3 - x1);
				if (largest_delta < fabs(y2 - y1)) largest_delta = fabs(y2 - y1);
				if (largest_delta < fabs(y3 - y1)) largest_delta = fabs(y3 - y1);
			}
			if (largest_delta > MAXIMUM_TOLERANCE) break;
		}
		if (largest_delta > MAXIMUM_TOLERANCE)
		{
			std::cerr << fn_mic << ": could not fit a reasonable local motion model (delta > " << largest_delta << "). Global trajectory alone is used." << std::endl;
			delete model;
			target_mic.model = NULL;
			RCTOC(TIMING_FIT_POLYNOMIAL);
			return false;
		}
		target_mic.model = model;

		RFLOAT rms_x = 0, rms_y = 0;
		for (int i = 0; i < n_obs; i++)
		{
			RFLOAT x_fitted, y_fitted;
			const RFLOAT x = patch_xs[i] / nx - 0.5;
			const RFLOAT y = patch_ys[i] / ny - 0.5;
			const RFLOAT z = patch_frames[i];
			model->getShiftAt(z, x, y, x_fitted, y_fitted);
			rms_x += (patch_xshifts[i] - x_fitted) * (patch_xshifts[i] - x_fitted);
			rms_y += (patch_yshifts[i] - y_fitted) * (patch_yshifts[i] - y_fitted);

			target_mic.patchX.push_back(patch_xs[i] * prescaling);
			target_mic.patchY.push_back(patch_ys[i] * prescaling);
			target_mic.patchZ.push_back(z + first_frame_sum); // 1-indexed
			target_mic.localShiftX.push_back(patch_xshifts[i] * prescaling);
			target_mic.localShiftY.push_back(patch_yshifts[i] * prescaling);
			target_mic.localFitX.push_back(x_fitted * prescaling);
			target_mic.localFitY.push_back(y_fitted * prescaling);
		}
		rms_x = std::sqrt(rms_x / n_obs) * prescaling;
		rms_y = std::sqrt(rms_y / n_obs) * prescaling;
		local_log << std::endl << "Polynomial fit RMSD: X = " << rms_x << " px Y = " << rms_y << " px" << std::endl;
		if (rms_x >= fit_rmsd_threshold || rms_y >= fit_rmsd_threshold)
		{
			local_log << "The polynomial motion model did not explain the observation very well." << std::endl;
			local_log << "Local correction is disabled for this micrograph." << std::endl;
			delete target_mic.model;
			target_mic.model = NULL;
			for (size_t i = 0; i < target_mic.localFitX.size(); i++)
			{
				target_mic.localFitX[i] = 0;
				target_mic.localFitY[i] = 0;
			}
			RCTOC(TIMING_FIT_POLYNOMIAL);
			return false;
		}
		for (int k = 0; k < 18; k++)
		{
			out_coeffX[k] = static_cast<double>(coeffX(k));
			out_coeffY[k] = static_cast<double>(coeffY(k));
		}
		RCTOC(TIMING_FIT_POLYNOMIAL);
		return true;
	};

	// Helper: decode all frames on host (optionally into reusable HostFramePool slot!) +
	// single-Isum iy-strip hot-pixel detect + deterministic serial RNG repair strictly on main thread!
	std::vector<Image<float>> Iframes;
	HostFrameSlot *active_pool_slot = NULL;
	bool used_pool_slot = false;
	bool frames_ready_on_host = false;

	if (use_prepared)
	{
		active_pool_slot = prepared_slot;
		used_pool_slot = true;
		if (!skip_defect && prepared_slot->hotpixels_computed)
		{
			logfile << "In unaligned sum, Mean = " << prepared_slot->mean
			        << " Std = " << prepared_slot->stdev
			        << " Hotpixel threshold = " << prepared_slot->threshold << std::endl;
			mic.hotpixelX.insert(mic.hotpixelX.end(),
			                     prepared_slot->hotpixel_x.begin(), prepared_slot->hotpixel_x.end());
			mic.hotpixelY.insert(mic.hotpixelY.end(),
			                     prepared_slot->hotpixel_y.begin(), prepared_slot->hotpixel_y.end());
			logfile << "Detected " << prepared_slot->hotpixel_x.size() << " hot pixels to be corrected." << std::endl;

			// CRITICAL RNG INVARIANT: serial hot-pixel RNG repair runs STRICTLY on main thread!
			RCTIC(TIMING_FIX_DEFECT);
			const size_t raw_elems = static_cast<size_t>(nx_raw) * static_cast<size_t>(ny_raw);
			std::vector<float*> dst_ptrs(n_frames);
			for (int f = 0; f < n_frames; f++)
				dst_ptrs[f] = prepared_slot->frame_buf.data() + static_cast<size_t>(f) * raw_elems;
			applySerialHotPixelRepair(
				dst_ptrs.data(), MULTIDIM_ARRAY(prepared_slot->bBad),
				prepared_slot->all_bad_x, prepared_slot->all_bad_y,
				prepared_slot->mean, prepared_slot->stdev,
				nx_raw, ny_raw, n_frames, isEER);
			RCTOC(TIMING_FIX_DEFECT);
			logfile << "Fixed hot pixels." << std::endl;
		}
		frames_ready_on_host = true;
	}

	auto decodeAndRepairOnHost = [&](bool prefer_pool_slot)
	{
		RCTIC(TIMING_READ_MOVIE);
		const size_t raw_elems = static_cast<size_t>(nx_raw) * static_cast<size_t>(ny_raw);
		std::vector<float*> dst_ptrs(n_frames);

		HostFrameSlot *pool_slot = NULL;
		if (prefer_pool_slot && mc_gpu_pipe > 0)
		{
			if (!host_frame_pool_)
				host_frame_pool_.reset(new HostFramePool());
			const uint64_t avail_eff =
				MovieLoader::getPerRankAvailableRamBytes(local_mpi_ranks) + host_frame_pool_->currentPoolBytes();
			if (movie_bytes <= static_cast<uint64_t>(avail_eff * 0.45))
			{
				pool_slot = &host_frame_pool_->slots[fallback_pool_slot & 1];
				pool_slot->resetMovieMetadata();
				pool_slot->ensureFrameBuffer(nx_raw, ny_raw, n_frames);
				for (int f = 0; f < n_frames; f++)
					dst_ptrs[f] = pool_slot->frame_buf.data() + static_cast<size_t>(f) * raw_elems;
			}
		}

		if (pool_slot == NULL)
		{
			Iframes.resize(n_frames);
			for (int iframe = 0; iframe < n_frames; iframe++)
			{
				Iframes[iframe]().resizeNoCp(1, 1, ny_raw, nx_raw);
				dst_ptrs[iframe] = MULTIDIM_ARRAY(Iframes[iframe]());
			}
		}

		session.readBatchInto(0, n_frames, dst_ptrs.data());
		// Immediately release raw_bytes / EER buffers after decode!
		session.close();
		RCTOC(TIMING_READ_MOVIE);

		if (!skip_defect)
		{
			// Single Isum buffer accumulated by iy-strips in exact iframe = 0..n_frames-1 order!
			RCTIC(TIMING_INITIAL_SUM);
			MultidimArray<float> local_Isum;
			MultidimArray<float> &Isum_ref = (pool_slot != NULL) ? pool_slot->Isum : local_Isum;
			Isum_ref.resizeNoCp(1, 1, ny_raw, nx_raw);
			float *isum_ptr = MULTIDIM_ARRAY(Isum_ref);
			#pragma omp parallel for schedule(static) num_threads(n_threads)
			for (int iy = 0; iy < ny_raw; iy++)
			{
				const size_t row_off = static_cast<size_t>(iy) * static_cast<size_t>(nx_raw);
				float *sum_row = isum_ptr + row_off;
				std::memcpy(sum_row, dst_ptrs[0] + row_off, static_cast<size_t>(nx_raw) * sizeof(float));
				for (int iframe = 1; iframe < n_frames; iframe++)
				{
					const float *fr = dst_ptrs[iframe] + row_off;
					for (int ix = 0; ix < nx_raw; ix++)
						sum_row[ix] += fr[ix];
				}
			}
			RCTOC(TIMING_INITIAL_SUM);

			RCTIC(TIMING_DETECT_HOT);
			const size_t npix = raw_elems;
			RFLOAT mean = 0.0, stdev = 0.0;
			#pragma omp parallel for schedule(static) reduction(+:mean) num_threads(n_threads)
			for (size_t n = 0; n < npix; n++)
				mean += static_cast<RFLOAT>(isum_ptr[n]);
			mean /= static_cast<RFLOAT>(npix);

			#pragma omp parallel for schedule(static) reduction(+:stdev) num_threads(n_threads)
			for (size_t n = 0; n < npix; n++)
			{
				const RFLOAT d = static_cast<RFLOAT>(isum_ptr[n]) - mean;
				stdev += d * d;
			}
			stdev = std::sqrt(stdev / static_cast<RFLOAT>(npix));
			const RFLOAT threshold = mean + hotpixel_sigma * stdev;
			logfile << "In unaligned sum, Mean = " << mean << " Std = " << stdev << " Hotpixel threshold = " << threshold << std::endl;

			MultidimArray<bool> local_bBad;
			MultidimArray<bool> &bBad_ref = (pool_slot != NULL) ? pool_slot->bBad : local_bBad;
			bBad_ref.resizeNoCp(1, 1, ny_raw, nx_raw);
			bool *bptr = MULTIDIM_ARRAY(bBad_ref);
			if (gain_defect_cache_.has_static_bad)
				std::memcpy(bptr, MULTIDIM_ARRAY(gain_defect_cache_.bBad_static), npix * sizeof(bool));
			else
				std::memset(bptr, 0, npix * sizeof(bool));

			// Parallel row scan -> exact row-major compact bad-pixel list & hotpixel list
			// (excludes fn_defect and Igain == 0 from mic.hotpixelX/Y!)
			std::vector<std::vector<int>> row_hot_x(ny_raw);
			std::vector<std::vector<int>> row_all_x(ny_raw);
			#pragma omp parallel for schedule(static) num_threads(n_threads)
			for (int iy = 0; iy < ny_raw; iy++)
			{
				const size_t row_off = static_cast<size_t>(iy) * static_cast<size_t>(nx_raw);
				const float *srow = isum_ptr + row_off;
				bool *brow = bptr + row_off;
				auto &hx = row_hot_x[iy];
				auto &ax = row_all_x[iy];
				for (int ix = 0; ix < nx_raw; ix++)
				{
					if (brow[ix])
					{
						ax.push_back(ix);
					}
					else if (static_cast<RFLOAT>(srow[ix]) > threshold)
					{
						brow[ix] = true;
						hx.push_back(ix);
						ax.push_back(ix);
					}
				}
			}

			size_t n_hot_total = 0, n_all_total = 0;
			for (int iy = 0; iy < ny_raw; iy++)
			{
				n_hot_total += row_hot_x[iy].size();
				n_all_total += row_all_x[iy].size();
			}
			mic.hotpixelX.reserve(mic.hotpixelX.size() + n_hot_total);
			mic.hotpixelY.reserve(mic.hotpixelY.size() + n_hot_total);
			std::vector<int> all_bad_x, all_bad_y;
			all_bad_x.reserve(n_all_total);
			all_bad_y.reserve(n_all_total);
			for (int iy = 0; iy < ny_raw; iy++)
			{
				for (int ix : row_hot_x[iy])
				{
					mic.hotpixelX.push_back(ix);
					mic.hotpixelY.push_back(iy);
				}
				for (int ix : row_all_x[iy])
				{
					all_bad_x.push_back(ix);
					all_bad_y.push_back(iy);
				}
			}

			logfile << "Detected " << n_hot_total << " hot pixels to be corrected." << std::endl;
			if (pool_slot == NULL)
				local_Isum.clear();
			RCTOC(TIMING_DETECT_HOT);

			// Deterministic serial repair: exact stock RNG order ((i, j) row-major outer, iframe inner)
			RCTIC(TIMING_FIX_DEFECT);
			applySerialHotPixelRepair(
				dst_ptrs.data(), bptr, all_bad_x, all_bad_y,
				mean, stdev, nx_raw, ny_raw, n_frames, isEER);
			RCTOC(TIMING_FIX_DEFECT);
			logfile << "Fixed hot pixels." << std::endl;
		}

		if (pool_slot != NULL)
		{
			active_pool_slot = pool_slot;
			used_pool_slot = true;
		}
		frames_ready_on_host = true;
	};

	// =========================================================================
	// Opt-in Phase 1B + SPA-U3 GPU Execution Path (--use_own --gpu)
	// =========================================================================
#ifdef _CUDA_ENABLED
	if (do_gpu_own && gpu_dev_id >= 0)
	{
		if (do_dose_weighting)
		{
			if (std::abs(voltage - 300) > 2 && std::abs(voltage - 200) > 2 && std::abs(voltage - 100) > 2)
				REPORT_ERROR("Sorry, dose weighting is supported only for 300, 200 or 100 kV");
		}

		// Determine whether frames are pre-decoded on host (or already pre-decoded in HostPrepPipeline)
		const uint64_t existing_pool_bytes = host_frame_pool_ ? host_frame_pool_->currentPoolBytes() : 0ULL;
		const uint64_t per_rank_avail_eff =
			MovieLoader::getPerRankAvailableRamBytes(local_mpi_ranks) + existing_pool_bytes;
		const bool want_overlap_predecode =
			(mc_gpu_pipe > 0) && static_cast<bool>(on_before_gpu_execute) &&
			(2ULL * movie_bytes <= static_cast<uint64_t>(per_rank_avail_eff * 0.60));
		const bool host_predecode_for_gpu =
			frames_ready_on_host ||
			((!skip_defect) && (movie_bytes <= static_cast<uint64_t>(per_rank_avail_eff * 0.45))) ||
			want_overlap_predecode;

		std::vector<const float*> host_ptrs;
		if (host_predecode_for_gpu)
		{
			if (!frames_ready_on_host)
				decodeAndRepairOnHost(/*prefer_pool_slot=*/(mc_gpu_pipe > 0));
			host_ptrs.resize(n_frames);
			const size_t raw_elems = static_cast<size_t>(nx_raw) * static_cast<size_t>(ny_raw);
			if (used_pool_slot && active_pool_slot != NULL)
			{
				for (int f = 0; f < n_frames; f++)
					host_ptrs[f] = active_pool_slot->frame_buf.data() + static_cast<size_t>(f) * raw_elems;
			}
			else
			{
				for (int f = 0; f < n_frames; f++)
					host_ptrs[f] = MULTIDIM_ARRAY(Iframes[f]());
			}
		}

		CudaMotionCorrConfig gcfg;
		gcfg.gpu_dev_id = gpu_dev_id;
		gcfg.min_free_gpu_bytes = min_free_gpu_bytes;
		gcfg.ranks_on_this_gpu = std::max(1, ranks_on_this_gpu);
		gcfg.shared_gpu_alloc_counter = shared_gpu_alloc_counter;
		gcfg.nx_raw = nx_raw;
		gcfg.ny_raw = ny_raw;
		gcfg.n_frames = n_frames;
		gcfg.nx = nx;
		gcfg.ny = ny;
		gcfg.early_binning = early_binning;
		gcfg.bin_factor = bin_factor;
		gcfg.prescaling = static_cast<double>(prescaling);
		gcfg.out_nx = out_nx;
		gcfg.out_ny = out_ny;
		gcfg.late_binning = late_binning;
		gcfg.bfactor = bfactor;
		gcfg.ccf_downsample = ccf_downsample;
		gcfg.max_iter = max_iter;
		gcfg.do_local = do_local;
		gcfg.patch_x = patch_x;
		gcfg.patch_y = patch_y;
		gcfg.n_groups = n_groups;
		gcfg.group_start = group_start;
		gcfg.group_size = group_size;
		gcfg.skip_defect = skip_defect;
		gcfg.is_eer = isEER;
		gcfg.hotpixel_sigma = hotpixel_sigma;
		gcfg.grouping_for_ps = grouping_for_ps;
		gcfg.ps_size = ps_size;
		gcfg.ps_angpix_in = (!early_binning) ? angpix : (angpix * bin_factor);
		gcfg.do_dose_weighting = do_dose_weighting;
		gcfg.save_noDW = save_noDW;
		gcfg.even_odd_split = even_odd_split;
		gcfg.write_float16 = write_float16;
		gcfg.dw_angpix = angpix * static_cast<double>(prescaling);
		gcfg.gpu_pipe_mode = (mc_gpu_pipe > 0) ? 1 : 0;
		gcfg.n_host_threads = n_threads;
		gcfg.replay_last_pass1_rng = false;
		if (do_dose_weighting)
		{
			gcfg.doses.resize(n_frames);
			for (int iframe = 0; iframe < n_frames; iframe++)
			{
				double d = mic.pre_exposure + dose_per_frame * (frames[iframe] + 1);
				if (std::abs(voltage - 200) <= 2) d /= 0.8;
				else if (std::abs(voltage - 100) <= 2) d /= 0.64;
				gcfg.doses[iframe] = d;
			}
		}

		if (!gpu_engine_)
			gpu_engine_.reset(new CudaMotionCorrEngine());

		const bool do_self_check = (mc_gpu_pipe == 2) && !gpu_pipe_self_checked_;
		std::vector<CudaMotionCorrPatchResult> pipe_patches_saved;
		bool pipe_has_poly_saved = false;
		double pipe_cx_saved[18] = {0}, pipe_cy_saved[18] = {0};

		std::ostringstream local_log_buf;
		auto model_fitter = [&](const std::vector<CudaMotionCorrPatchResult> &gpu_patches,
		                        double out_cx[18], double out_cy[18]) -> bool
		{
			if (do_self_check)
				pipe_patches_saved = gpu_patches;
			std::vector<PatchFitInput> pinputs;
			pinputs.reserve(gpu_patches.size());
			for (const auto &gp : gpu_patches)
			{
				PatchFitInput pi;
				pi.iy = gp.iy; pi.ix = gp.ix;
				pi.x_start = gp.x_start; pi.x_end = gp.x_end;
				pi.y_start = gp.y_start; pi.y_end = gp.y_end;
				pi.x_center = gp.x_center; pi.y_center = gp.y_center;
				pi.converged = gp.converged;
				pi.iter_rmsds = gp.iter_rmsds;
				pi.local_xshifts.assign(gp.local_xshifts.begin(), gp.local_xshifts.end());
				pi.local_yshifts.assign(gp.local_yshifts.begin(), gp.local_yshifts.end());
				pinputs.push_back(std::move(pi));
			}
			const bool ok_fit = fitLocalModelFromPatches(pinputs, mic, local_log_buf, out_cx, out_cy);
			if (do_self_check)
			{
				pipe_has_poly_saved = ok_fit;
				if (ok_fit)
				{
					std::memcpy(pipe_cx_saved, out_cx, sizeof(pipe_cx_saved));
					std::memcpy(pipe_cy_saved, out_cy, sizeof(pipe_cy_saved));
				}
			}
			return ok_fit;
		};

		int last_f_end = -1;
		auto frame_reader = [&](int f_start, int cnt, float * const *dst_ptrs)
		{
			if (isCompressedMRC && f_start < last_f_end)
			{
				session.openHeader(fn_mic, frame0, req_fc, isEER, eer_upsampling, eer_grouping,
				                   false, 1, NULL, true, local_mpi_ranks);
				session.attachCorrections(NULL, NULL, NULL, -1.0, false, gain_f32);
			}
			session.readBatchInto(f_start, cnt, dst_ptrs);
			last_f_end = f_start + cnt;
		};

		const unsigned char *static_mask_ptr = gain_defect_cache_.has_static_bad
			? gain_defect_cache_.static_bad_u8.data() : NULL;

		// Overlap Movie N+1 background decode + Isum + hot-pixel scan with Movie N GPU execution!
		// Safe ONLY when Movie N is already decoded in active_pool_slot (session closed, disjoint slot).
		if (on_before_gpu_execute && host_predecode_for_gpu && used_pool_slot)
			on_before_gpu_execute();

		CudaMotionCorrResult gres;
		std::string gpu_fail;
		const bool gpu_ok = gpu_engine_->execute(
			gcfg,
			host_predecode_for_gpu ? host_ptrs.data() : NULL,
			frame_reader,
			static_mask_ptr,
			model_fitter,
			gres,
			gpu_fail);

		if (gpu_ok && do_self_check)
		{
			// RELION_MC_GPU_PIPE=2 live self-check on first movie: compare pipelined GPU output
			// against synchronous RELION_MC_GPU_PIPE=0 path on identical inputs!
			CudaMotionCorrConfig gcfg_sync = gcfg;
			gcfg_sync.gpu_pipe_mode = 0;
			gcfg_sync.replay_last_pass1_rng = (!host_predecode_for_gpu && !skip_defect);

			std::vector<CudaMotionCorrPatchResult> sync_patches_saved;
			bool sync_has_poly_saved = false;
			double sync_cx_saved[18] = {0}, sync_cy_saved[18] = {0};
			Micrograph mic_sync_scratch;
			std::ostringstream sync_log_dummy;

			auto model_fitter_sync = [&](const std::vector<CudaMotionCorrPatchResult> &gpu_patches,
			                             double out_cx[18], double out_cy[18]) -> bool
			{
				sync_patches_saved = gpu_patches;
				std::vector<PatchFitInput> pinputs;
				pinputs.reserve(gpu_patches.size());
				for (const auto &gp : gpu_patches)
				{
					PatchFitInput pi;
					pi.iy = gp.iy; pi.ix = gp.ix;
					pi.x_start = gp.x_start; pi.x_end = gp.x_end;
					pi.y_start = gp.y_start; pi.y_end = gp.y_end;
					pi.x_center = gp.x_center; pi.y_center = gp.y_center;
					pi.converged = gp.converged;
					pi.iter_rmsds = gp.iter_rmsds;
					pi.local_xshifts.assign(gp.local_xshifts.begin(), gp.local_xshifts.end());
					pi.local_yshifts.assign(gp.local_yshifts.begin(), gp.local_yshifts.end());
					pinputs.push_back(std::move(pi));
				}
				const bool ok_fit = fitLocalModelFromPatches(pinputs, mic_sync_scratch, sync_log_dummy, out_cx, out_cy);
				sync_has_poly_saved = ok_fit;
				if (ok_fit)
				{
					std::memcpy(sync_cx_saved, out_cx, sizeof(sync_cx_saved));
					std::memcpy(sync_cy_saved, out_cy, sizeof(sync_cy_saved));
				}
				return ok_fit;
			};

			CudaMotionCorrResult gres_sync;
			std::string sync_fail;
			const bool sync_ok = gpu_engine_->execute(
				gcfg_sync,
				host_predecode_for_gpu ? host_ptrs.data() : NULL,
				frame_reader,
				static_mask_ptr,
				model_fitter_sync,
				gres_sync,
				sync_fail);

			if (!sync_ok)
				REPORT_ERROR("RELION_MC_GPU_PIPE=2 self-check failed: synchronous reference GPU execution failed: " + sync_fail);

			verifyGpuPipeSelfCheck(
				fn_mic, gres, gres_sync,
				pipe_patches_saved, sync_patches_saved,
				pipe_has_poly_saved, sync_has_poly_saved,
				pipe_cx_saved, pipe_cy_saved,
				sync_cx_saved, sync_cy_saved,
				logfile, verb);
			gpu_pipe_self_checked_ = true;
		}

		if (gpu_ok)
		{
			Iframes.clear();
			if (!use_prepared)
				session.close();

			if (gres.has_hotpixel_stats)
			{
				logfile << "In unaligned sum, Mean = " << gres.sum_mean << " Std = " << gres.sum_std
				        << " Hotpixel threshold = " << gres.hot_threshold << std::endl;
				mic.hotpixelX.insert(mic.hotpixelX.end(), gres.hotpixel_x.begin(), gres.hotpixel_x.end());
				mic.hotpixelY.insert(mic.hotpixelY.end(), gres.hotpixel_y.begin(), gres.hotpixel_y.end());
				logfile << "Detected " << gres.hotpixel_x.size() << " hot pixels to be corrected." << std::endl;
				logfile << "Fixed hot pixels." << std::endl;
			}
			if (early_binning)
				logfile << "Image size after binning: X = " << nx << " Y = " << ny << std::endl;

			if (gres.has_ps)
			{
				logfile << "Written the power spectrum for CTF estimation: " << fn_ps << std::endl;
				logfile << "The pixel size for CTF estimation: " << gres.ps_angpix_out << std::endl;
			}

			logfile << std::endl << "Global alignment:" << std::endl;
			for (size_t it = 0; it < gres.global_iter_rmsds.size(); it++)
				logfile << " Iteration " << (it + 1) << ": RMSD = " << gres.global_iter_rmsds[it] << " px" << std::endl;

			for (int i = 0; i < n_frames; i++)
				mic.setGlobalShift(frames[i] + 1,
				                   static_cast<RFLOAT>(gres.global_xshifts[i] * prescaling),
				                   static_cast<RFLOAT>(gres.global_yshifts[i] * prescaling));

			logfile << std::endl << "Local alignments:" << std::endl;
			logfile << "Patches: X = " << patch_x << " Y = " << patch_y << std::endl;
			if (!do_local)
			{
				logfile << "Too few patches to do local alignments. Local alignment is skipped." << std::endl;
				mic.model = NULL;
			}
			else
			{
				logfile << local_log_buf.str();
			}

			const FileName fn_nodw_out = (!do_dose_weighting) ? fn_avg : fn_avg_noDW;
			const FileName fn_odd_out = fn_avg.withoutExtension() + "_ODD.mrc";
			const FileName fn_even_out = fn_avg.withoutExtension() + "_EVN.mrc";

			if (gres.has_noDW)
			{
				logfile << "Summing frames before dose weighting: ";
				for (int f = 0; f < n_frames; f++) logfile << ".";
				logfile << " done" << std::endl;
				logfile << "Written aligned but non-dose weighted sum to " << fn_nodw_out << std::endl;
				if (gres.has_even_odd)
				{
					logfile << "Written aligned but non-dose weighted sum of odd frames to " << fn_odd_out << std::endl;
					logfile << "Written aligned but non-dose weighted sum of even frames to " << fn_even_out << std::endl;
				}
			}

			if (gres.has_DW)
			{
				logfile << "Pre-exposure: = " << pre_exposure << std::endl;
				logfile << "Summing frames after dose weighting: ";
				for (int f = 0; f < n_frames; f++) logfile << ".";
				logfile << " done" << std::endl;
				logfile << "Written aligned and dose-weighted sum to " << fn_avg << std::endl;
			}

			if (mc_gpu_pipe > 0)
			{
				// Depth-1 async writer: join previous movie's writer BEFORE starting current movie's write!
				if (!async_writer_)
					async_writer_.reset(new AsyncOutputWriter());
				async_writer_->waitDone(true);

				AsyncOutputWriter::MrcJob job;
				job.output_angpix = static_cast<double>(output_angpix);
				if (gres.has_ps)
				{
					job.has_ps = true;
					job.fn_ps = fn_ps;
					job.ps_size = ps_size;
					job.ps_angpix_out = gres.ps_angpix_out;
					job.ps_data = std::move(gres.ps_data);
				}
				if (gres.has_noDW)
				{
					job.has_noDW = true;
					job.fn_noDW = fn_nodw_out;
					job.img_noDW = std::move(gres.img_noDW);
					if (gres.has_even_odd)
					{
						job.has_even_odd = true;
						job.fn_odd = fn_odd_out;
						job.fn_even = fn_even_out;
						job.img_odd = std::move(gres.img_odd);
						job.img_even = std::move(gres.img_even);
					}
				}
				if (gres.has_DW)
				{
					job.has_DW = true;
					job.fn_DW = fn_avg;
					job.img_DW = std::move(gres.img_DW);
				}
				async_writer_->enqueueMrc(std::move(job));
				last_movie_used_async_writer_ = true;
			}
			else
			{
				if (gres.has_ps)
				{
					Image<float> PS_sum(ps_size, ps_size);
					std::memcpy(MULTIDIM_ARRAY(PS_sum()), gres.ps_data.data(),
					            gres.ps_data.size() * sizeof(float));
					PS_sum.setSamplingRateInHeader(gres.ps_angpix_out, gres.ps_angpix_out);
					PS_sum.write(fn_ps);
				}
				if (gres.has_noDW)
				{
					writeMrc2DAtomically(fn_nodw_out, gres.img_noDW, static_cast<double>(output_angpix));
					if (gres.has_even_odd)
					{
						writeMrc2DAtomically(fn_odd_out, gres.img_odd, static_cast<double>(output_angpix));
						writeMrc2DAtomically(fn_even_out, gres.img_even, static_cast<double>(output_angpix));
					}
				}
				if (gres.has_DW)
				{
					writeMrc2DAtomically(fn_avg, gres.img_DW, static_cast<double>(output_angpix));
				}
			}

			mic.first_frame = frames[0] + 1;
			return true;
		}
		else
		{
			// Tier 3 graceful CPU fallback!
			if (!gpu_fallback_warned_)
			{
				gpu_fallback_warned_ = true;
				std::cerr << "WARNING: GPU MotionCorr fallback to CPU for " << fn_mic
				          << " (" << gpu_fail << ")" << std::endl;
			}
			logfile << "WARNING: GPU MotionCorr unavailable (" << gpu_fail << "); falling back to CPU." << std::endl;
			// Clean any partial local trajectories populated by model_fitter before CPU rerun
			if (mic.model != NULL) { delete mic.model; mic.model = NULL; }
			mic.patchX.clear(); mic.patchY.clear(); mic.patchZ.clear();
			mic.localShiftX.clear(); mic.localShiftY.clear();
			mic.localFitX.clear(); mic.localFitY.clear();
			if (used_pool_slot && frames_ready_on_host && Iframes.empty() && active_pool_slot != NULL)
			{
				Iframes.resize(n_frames);
				const size_t raw_elems = static_cast<size_t>(nx_raw) * static_cast<size_t>(ny_raw);
				for (int f = 0; f < n_frames; f++)
				{
					Iframes[f]().resizeNoCp(1, 1, ny_raw, nx_raw);
					std::memcpy(MULTIDIM_ARRAY(Iframes[f]()),
					            active_pool_slot->frame_buf.data() + static_cast<size_t>(f) * raw_elems,
					            raw_elems * sizeof(float));
				}
			}
			if (!frames_ready_on_host && isCompressedMRC)
			{
				session.openHeader(fn_mic, frame0, req_fc, isEER, eer_upsampling, eer_grouping,
				                   false, 1, NULL, true, local_mpi_ranks);
				session.attachCorrections(NULL, NULL, NULL, -1.0, false, gain_f32);
			}
		}
	}
#endif

	// =========================================================================
	// Phase 1A Optimized CPU / FFTW / OpenMP Path
	// =========================================================================
	if (!frames_ready_on_host)
	{
		decodeAndRepairOnHost(/*prefer_pool_slot=*/false);
	}
	else if (used_pool_slot && Iframes.empty() && active_pool_slot != NULL)
	{
		Iframes.resize(n_frames);
		const size_t raw_elems = static_cast<size_t>(nx_raw) * static_cast<size_t>(ny_raw);
		for (int f = 0; f < n_frames; f++)
		{
			Iframes[f]().resizeNoCp(1, 1, ny_raw, nx_raw);
			std::memcpy(MULTIDIM_ARRAY(Iframes[f]()),
			            active_pool_slot->frame_buf.data() + static_cast<size_t>(f) * raw_elems,
			            raw_elems * sizeof(float));
		}
	}

	if (early_binning)
		logfile << "Image size after binning: X = " << nx << " Y = " << ny << std::endl;

	// Global Forward FFT with AlignedFloatPlanCache2D and low-RAM early_binning scratch cap
	std::vector<MultidimArray<fComplex>> Fframes(n_frames);
	RCTIC(TIMING_GLOBAL_FFT);
	{
		fftwf_plan plan_r2c = relion_fftw::AlignedFloatPlanCache2D::getUnalignedR2C(ny_raw, nx_raw);
		const int nfx_raw = nx_raw / 2 + 1;
		const int nfx_work = nx / 2 + 1;
		const size_t full_f_elems = static_cast<size_t>(ny_raw) * static_cast<size_t>(nfx_raw);
		const size_t full_f_bytes = full_f_elems * sizeof(fftwf_complex);

		int fft_threads = n_threads;
		if (early_binning)
		{
			const uint64_t avail_per_rank = MovieLoader::getPerRankAvailableRamBytes(local_mpi_ranks);
			const uint64_t scratch_cap = std::max<uint64_t>(full_f_bytes, static_cast<uint64_t>(avail_per_rank * 0.25));
			const int max_conc = std::max(1, static_cast<int>(scratch_cap / std::max<uint64_t>(1ULL, full_f_bytes)));
			fft_threads = std::min(n_threads, max_conc);
		}

		#pragma omp parallel num_threads(fft_threads)
		{
			relion_fftw::AlignedBuffer<fftwf_complex> Fscratch;
			if (early_binning)
				Fscratch.ensure(full_f_elems);

			#pragma omp for schedule(dynamic, 1)
			for (int iframe = 0; iframe < n_frames; iframe++)
			{
				Fframes[iframe].resizeNoCp(1, 1, ny, nfx_work);
				if (!early_binning)
				{
					relion_fftw::AlignedFloatPlanCache2D::executeR2C(
						plan_r2c, MULTIDIM_ARRAY(Iframes[iframe]()),
						reinterpret_cast<fftwf_complex*>(MULTIDIM_ARRAY(Fframes[iframe])),
						ny_raw, nx_raw, true);
				}
				else
				{
					relion_fftw::AlignedFloatPlanCache2D::executeR2C(
						plan_r2c, MULTIDIM_ARRAY(Iframes[iframe]()),
						Fscratch.data(), ny_raw, nx_raw, true);
					// Inline cropInFourierSpace from Fscratch -> Fframes[iframe]
					const fComplex *src = reinterpret_cast<const fComplex*>(Fscratch.data());
					fComplex *dst = MULTIDIM_ARRAY(Fframes[iframe]);
					const int half_ny = ny / 2;
					for (int y = 0; y < half_ny; y++)
					{
						std::memcpy(dst + static_cast<size_t>(y) * static_cast<size_t>(nfx_work),
						            src + static_cast<size_t>(y) * static_cast<size_t>(nfx_raw),
						            static_cast<size_t>(nfx_work) * sizeof(fComplex));
					}
					for (int y = half_ny; y < ny; y++)
					{
						std::memcpy(dst + static_cast<size_t>(y) * static_cast<size_t>(nfx_work),
						            src + static_cast<size_t>(ny_raw - ny + y) * static_cast<size_t>(nfx_raw),
						            static_cast<size_t>(nfx_work) * sizeof(fComplex));
					}
				}
				Iframes[iframe].clear();
			}
		}
		Iframes.clear();
	}
	RCTOC(TIMING_GLOBAL_FFT);

	// Power spectrum for CTF estimation (2x fewer abs() via Hermitian symmetry + cached FFTW plans, preserveInput=false)
	RCTIC(TIMING_POWER_SPECTRUM);
	if (grouping_for_ps > 0)
	{
		const RFLOAT target_pixel_size = 1.4; // value from CTFFIND 4.1
		const int nfx_work = nx / 2 + 1;

		RCTIC(TIMING_POWER_SPECTRUM_SUM);
		Image<float> PS_sum(nx, ny);
		PS_sum().initZeros();
		PS_sum().setXmippOrigin();

		const int half_nx = nx / 2;
		const int half_ny = ny / 2;
		float *ps_data = MULTIDIM_ARRAY(PS_sum());

		for (int g_start = 0; g_start < n_frames; g_start += grouping_for_ps)
		{
			const int g_end = std::min(g_start + grouping_for_ps, n_frames);
			auto sumMag = [&](int fy, int fx) -> float
			{
				const size_t off = static_cast<size_t>(fy) * static_cast<size_t>(nfx_work) + static_cast<size_t>(fx);
				float re = MULTIDIM_ARRAY(Fframes[g_start])[off].real;
				float im = MULTIDIM_ARRAY(Fframes[g_start])[off].imag;
				for (int f = g_start + 1; f < g_end; f++)
				{
					re += MULTIDIM_ARRAY(Fframes[f])[off].real;
					im += MULTIDIM_ARRAY(Fframes[f])[off].imag;
				}
				return std::sqrt(re * re + im * im);
			};

			if ((nx & 1) == 0 && (ny & 1) == 0)
			{
				// Row r = 0 (logical i = -ny/2 -> Fourier row ny/2) & Row r = ny/2 (logical i = 0 -> Fourier row 0)
				auto doSelfRow = [&](int phys_r, int fy)
				{
					float *row = ps_data + static_cast<size_t>(phys_r) * static_cast<size_t>(nx);
					row[0] += sumMag(fy, half_nx);
					row[half_nx] += sumMag(fy, 0);
					for (int j = 1; j < half_nx; j++)
					{
						const float mag = sumMag(fy, j);
						row[half_nx + j] += mag;
						row[half_nx - j] += mag;
					}
				};
				doSelfRow(0, half_ny);
				doSelfRow(half_ny, 0);

				// Paired rows i in [1, ny/2 - 1] -> exact Hermitian 2x abs() reduction!
				#pragma omp parallel for schedule(static) num_threads(n_threads)
				for (int i = 1; i < half_ny; i++)
				{
					float *row_pos = ps_data + static_cast<size_t>(half_ny + i) * static_cast<size_t>(nx);
					float *row_neg = ps_data + static_cast<size_t>(half_ny - i) * static_cast<size_t>(nx);
					const int fy_pos = i;
					const int fy_neg = ny - i;

					row_pos[0] += sumMag(fy_neg, half_nx);
					row_neg[0] += sumMag(fy_pos, half_nx);
					row_pos[half_nx] += sumMag(fy_neg, 0);
					row_neg[half_nx] += sumMag(fy_pos, 0);

					for (int j = 1; j < half_nx; j++)
					{
						const float v1 = sumMag(fy_pos, j);
						const float v2 = sumMag(fy_neg, j);
						row_pos[half_nx + j] += v1;
						row_neg[half_nx - j] += v1;
						row_neg[half_nx + j] += v2;
						row_pos[half_nx - j] += v2;
					}
				}
			}
			else
			{
				#pragma omp parallel for schedule(static) num_threads(n_threads)
				for (long int i = STARTINGY(PS_sum()); i <= FINISHINGY(PS_sum()); i++)
				{
					for (long int j = STARTINGX(PS_sum()); j <= FINISHINGX(PS_sum()); j++)
					{
						if (j > 0)
						{
							const int fy = (i < 0) ? (static_cast<int>(i) + ny) : static_cast<int>(i);
							A2D_ELEM(PS_sum(), i, j) += sumMag(fy, static_cast<int>(j));
						}
						else
						{
							const int mi = -static_cast<int>(i);
							const int fy = (mi < 0) ? (mi + ny) : mi;
							A2D_ELEM(PS_sum(), i, j) += sumMag(fy, -static_cast<int>(j));
						}
					}
				}
			}
		}
		RCTOC(TIMING_POWER_SPECTRUM_SUM);

		// 1. Make it square (cached plans, preserveInput = false)
		RCTIC(TIMING_POWER_SPECTRUM_SQUARE);
		MultidimArray<fComplex> F_ps, F_ps_small;
		const int ps_size_square = XMIPP_MIN(nx, ny);
		if (nx != ny)
		{
			F_ps.resizeNoCp(1, 1, ny, nx / 2 + 1);
			fftwf_plan p_r2c = relion_fftw::AlignedFloatPlanCache2D::getUnalignedR2C(ny, nx);
			relion_fftw::AlignedFloatPlanCache2D::executeR2C(
				p_r2c, MULTIDIM_ARRAY(PS_sum()),
				reinterpret_cast<fftwf_complex*>(MULTIDIM_ARRAY(F_ps)), ny, nx, true);

			F_ps_small.resizeNoCp(1, 1, ps_size_square, ps_size_square / 2 + 1);
			cropInFourierSpace(F_ps, F_ps_small);
			F_ps.clear();

			PS_sum().resizeNoCp(1, 1, ps_size_square, ps_size_square);
			fftwf_plan p_c2r = relion_fftw::AlignedFloatPlanCache2D::getUnalignedC2R(ps_size_square, ps_size_square);
			relion_fftw::AlignedFloatPlanCache2D::executeC2R(
				p_c2r, reinterpret_cast<fftwf_complex*>(MULTIDIM_ARRAY(F_ps_small)),
				MULTIDIM_ARRAY(PS_sum()));
		}
		RCTOC(TIMING_POWER_SPECTRUM_SQUARE);

		// 2. Crop the center
		RCTIC(TIMING_POWER_SPECTRUM_CROP);
		RFLOAT ps_angpix = (!early_binning) ? angpix : angpix * bin_factor;
		int nx_needed = XSIZE(PS_sum());
		if (ps_angpix < target_pixel_size)
		{
			nx_needed = CEIL(ps_size_square * ps_angpix / target_pixel_size);
			nx_needed += nx_needed % 2;
			ps_angpix = XSIZE(PS_sum()) * ps_angpix / nx_needed;
		}
		Image<float> PS_sum_cropped(nx_needed, nx_needed);
		PS_sum().setXmippOrigin();
		PS_sum_cropped().setXmippOrigin();
		FOR_ALL_ELEMENTS_IN_ARRAY2D(PS_sum_cropped())
			A2D_ELEM(PS_sum_cropped(), i, j) = A2D_ELEM(PS_sum(), i, j);
		RCTOC(TIMING_POWER_SPECTRUM_CROP);

		// 3. Downsample (cached plans, preserveInput = false)
		RCTIC(TIMING_POWER_SPECTRUM_RESIZE);
		F_ps.resizeNoCp(1, 1, nx_needed, nx_needed / 2 + 1);
		fftwf_plan p_r2c2 = relion_fftw::AlignedFloatPlanCache2D::getUnalignedR2C(nx_needed, nx_needed);
		relion_fftw::AlignedFloatPlanCache2D::executeR2C(
			p_r2c2, MULTIDIM_ARRAY(PS_sum_cropped()),
			reinterpret_cast<fftwf_complex*>(MULTIDIM_ARRAY(F_ps)), nx_needed, nx_needed, true);

		F_ps_small.resizeNoCp(1, 1, ps_size, ps_size / 2 + 1);
		cropInFourierSpace(F_ps, F_ps_small);
		F_ps.clear();

		PS_sum().resizeNoCp(1, 1, ps_size, ps_size);
		fftwf_plan p_c2r2 = relion_fftw::AlignedFloatPlanCache2D::getUnalignedC2R(ps_size, ps_size);
		relion_fftw::AlignedFloatPlanCache2D::executeC2R(
			p_c2r2, reinterpret_cast<fftwf_complex*>(MULTIDIM_ARRAY(F_ps_small)),
			MULTIDIM_ARRAY(PS_sum()));
		RCTOC(TIMING_POWER_SPECTRUM_RESIZE);

		// 4. Write
		PS_sum.setSamplingRateInHeader(ps_angpix, ps_angpix);
		PS_sum.write(fn_ps);
		logfile << "Written the power spectrum for CTF estimation: " << fn_ps << std::endl;
		logfile << "The pixel size for CTF estimation: " << ps_angpix << std::endl;
	}
	RCTOC(TIMING_POWER_SPECTRUM);

	// Global alignment
	std::vector<RFLOAT> xshifts(n_frames, 0.0), yshifts(n_frames, 0.0);
	logfile << std::endl << "Global alignment:" << std::endl;
	RCTIC(TIMING_GLOBAL_ALIGNMENT);
	alignPatch(Fframes, nx, ny, bfactor / (prescaling * prescaling), xshifts, yshifts, logfile, n_threads);
	RCTOC(TIMING_GLOBAL_ALIGNMENT);
	for (int i = 0; i < n_frames; i++)
	{
		mic.setGlobalShift(frames[i] + 1, xshifts[i] * prescaling, yshifts[i] * prescaling); // 1-indexed
	}

	// Decide whether to skip wasted global IFFT OR stream global IFFT (64 GiB RAM protection!)
	const bool need_pre_dw_real = do_local || !do_dose_weighting || save_noDW;
	const uint64_t work_frame_bytes = static_cast<uint64_t>(nx) * static_cast<uint64_t>(ny) * sizeof(float);
	const uint64_t movie_work_bytes = static_cast<uint64_t>(n_frames) * work_frame_bytes;
	const uint64_t avail_now = MovieLoader::getPerRankAvailableRamBytes(local_mpi_ranks);
	// Check 2 * n_frames * frame_bytes > 0.70 * MemAvailable_before_F / R_local (only relevant when Fframes must stay alive)
	const bool stream_global_ifft = need_pre_dw_real && do_dose_weighting &&
		((2ULL * movie_work_bytes > static_cast<uint64_t>((avail_now + movie_work_bytes) * 0.70)) ||
		 (movie_work_bytes > static_cast<uint64_t>(avail_now * 0.65)));

	fftwf_plan plan_work_c2r_unaligned = relion_fftw::AlignedFloatPlanCache2D::getUnalignedC2R(ny, nx);
	fftwf_plan plan_work_c2r_aligned = relion_fftw::AlignedFloatPlanCache2D::getC2R(ny, nx);

	// Global IFFT (only when needed and NOT in low-RAM streaming mode!)
	if (need_pre_dw_real && !stream_global_ifft)
	{
		RCTIC(TIMING_GLOBAL_IFFT);
		const int nfx_work = nx / 2 + 1;
		const size_t comp_elems = static_cast<size_t>(ny) * static_cast<size_t>(nfx_work);
		Iframes.resize(n_frames);
		#pragma omp parallel num_threads(n_threads)
		{
			relion_fftw::AlignedBuffer<fftwf_complex> c_copy;
			if (do_dose_weighting)
				c_copy.ensure(comp_elems);

			#pragma omp for schedule(dynamic, 1)
			for (int iframe = 0; iframe < n_frames; iframe++)
			{
				Iframes[iframe]().resizeNoCp(1, 1, ny, nx);
				if (!do_dose_weighting)
				{
					// Fframes is never needed again -> destructive C2R (preserveInput=false) & immediate free!
					relion_fftw::AlignedFloatPlanCache2D::executeC2R(
						plan_work_c2r_unaligned,
						reinterpret_cast<fftwf_complex*>(MULTIDIM_ARRAY(Fframes[iframe])),
						MULTIDIM_ARRAY(Iframes[iframe]()));
					Fframes[iframe].clear();
				}
				else
				{
					std::memcpy(c_copy.data(), MULTIDIM_ARRAY(Fframes[iframe]), comp_elems * sizeof(fftwf_complex));
					relion_fftw::AlignedFloatPlanCache2D::executeC2R(
						plan_work_c2r_unaligned, c_copy.data(), MULTIDIM_ARRAY(Iframes[iframe]()));
				}
			}
		}
		RCTOC(TIMING_GLOBAL_IFFT);
	}

	// Local patch alignment
	logfile << std::endl << "Local alignments:" << std::endl;
	logfile << "Patches: X = " << patch_x << " Y = " << patch_y << std::endl;
	if (!do_local)
	{
		logfile << "Too few patches to do local alignments. Local alignment is skipped." << std::endl;
		mic.model = NULL;
	}
	else
	{
		const int patch_nx = nx / patch_x, patch_ny = ny / patch_y;
		const int n_patches = patch_x * patch_y;
		const RFLOAT scaled_B = bfactor / (prescaling * prescaling);

		struct PatchGeom
		{
			int iy, ix;
			int x_start, x_end, y_start, y_end;
			int pnx, pny;
			int x_center, y_center;
			int ccf_nx, ccf_ny, ccf_nfx, ccf_nfy;
		};
		std::vector<PatchGeom> pgeoms;
		pgeoms.reserve(n_patches);
		for (int iy = 0; iy < patch_y; iy++)
		{
			for (int ix = 0; ix < patch_x; ix++)
			{
				int x_start = ix * patch_nx, y_start = iy * patch_ny;
				int x_end = std::min(x_start + patch_nx, nx);
				int y_end = std::min(y_start + patch_ny, ny);
				if ((x_end - x_start) % 2 == 1)
				{
					if (x_end == nx) x_start++;
					else x_end--;
				}
				if ((y_end - y_start) % 2 == 1)
				{
					if (y_end == ny) y_start++;
					else y_end--;
				}
				PatchGeom pg;
				pg.iy = iy; pg.ix = ix;
				pg.x_start = x_start; pg.x_end = x_end;
				pg.y_start = y_start; pg.y_end = y_end;
				pg.pnx = x_end - x_start;
				pg.pny = y_end - y_start;
				pg.x_center = (x_start + x_end - 1) / 2;
				pg.y_center = (y_start + y_end - 1) / 2;

				float ccf_req = static_cast<float>(ccf_downsample);
				if (ccf_downsample <= 0.0)
					ccf_req = static_cast<float>(std::sqrt(-std::log(1E-8) / (2.0 * scaled_B)));
				pg.ccf_nx = findGoodSize(static_cast<int>(pg.pnx * ccf_req));
				pg.ccf_ny = findGoodSize(static_cast<int>(pg.pny * ccf_req));
				if (pg.ccf_nx > pg.pnx) pg.ccf_nx = pg.pnx;
				if (pg.ccf_ny > pg.pny) pg.ccf_ny = pg.pny;
				if (pg.ccf_nx % 2 == 1) pg.ccf_nx++;
				if (pg.ccf_ny % 2 == 1) pg.ccf_ny++;
				pg.ccf_nfx = pg.ccf_nx / 2 + 1;
				pg.ccf_nfy = pg.ccf_ny;
				pgeoms.push_back(pg);
			}
		}

		// Pre-warm FFTW plans for all unique patch sizes BEFORE the parallel region
		for (const auto &pg : pgeoms)
		{
			(void)relion_fftw::AlignedFloatPlanCache2D::getR2C(pg.pny, pg.pnx);
			(void)relion_fftw::AlignedFloatPlanCache2D::getC2R(pg.ccf_ny, pg.ccf_nx);
		}

		std::vector<PatchFitInput> pinputs(n_patches);

		if (stream_global_ifft)
		{
			// Low-RAM streaming mode (super-resolution movies): stream C2R in chunks B=2..4 into single Igroup,
			// clip all patches per group, extract compact (ccf_nfy, ccf_nfx) cubes, then align patches in parallel!
			std::vector<std::vector<MultidimArray<fComplex>>> Fpatches_all(n_patches);
			for (int p = 0; p < n_patches; p++)
				Fpatches_all[p].resize(n_groups);

			const int nfx_work = nx / 2 + 1;
			const size_t comp_elems = static_cast<size_t>(ny) * static_cast<size_t>(nfx_work);
			const size_t real_elems = static_cast<size_t>(ny) * static_cast<size_t>(nx);
			const int B_stream = std::min(std::min(4, n_threads), std::max(1, n_frames));
			std::vector<relion_fftw::AlignedBuffer<fftwf_complex>> c_bufs(B_stream);
			std::vector<relion_fftw::AlignedBuffer<float>> r_bufs(B_stream);
			for (int b = 0; b < B_stream; b++)
			{
				c_bufs[b].ensure(comp_elems);
				r_bufs[b].ensure(real_elems);
			}
			MultidimArray<float> Igroup(ny, nx);

			for (int igroup = 0; igroup < n_groups; igroup++)
			{
				Igroup.initZeros();
				float *igrp_ptr = MULTIDIM_ARRAY(Igroup);
				const int g0 = group_start[igroup];
				const int g_end = g0 + group_size[igroup];
				for (int f = g0; f < g_end; f += B_stream)
				{
					const int cnt = std::min(B_stream, g_end - f);
					#pragma omp parallel for schedule(static) num_threads(cnt) if(cnt > 1)
					for (int b = 0; b < cnt; b++)
					{
						std::memcpy(c_bufs[b].data(), MULTIDIM_ARRAY(Fframes[f + b]), comp_elems * sizeof(fftwf_complex));
						relion_fftw::AlignedFloatPlanCache2D::executeC2R(
							plan_work_c2r_aligned, c_bufs[b].data(), r_bufs[b].data());
					}
					#pragma omp parallel for schedule(static) num_threads(n_threads)
					for (size_t idx = 0; idx < real_elems; idx++)
					{
						float s = igrp_ptr[idx];
						for (int b = 0; b < cnt; b++)
							s += r_bufs[b].data()[idx];
						igrp_ptr[idx] = s;
					}
				}

				#pragma omp parallel num_threads(n_threads)
				{
					relion_fftw::AlignedBuffer<float> p_real;
					relion_fftw::AlignedBuffer<fftwf_complex> p_fft;
					#pragma omp for schedule(dynamic, 1)
					for (int p = 0; p < n_patches; p++)
					{
						const PatchGeom &pg = pgeoms[p];
						const size_t p_npix = static_cast<size_t>(pg.pnx) * static_cast<size_t>(pg.pny);
						const int p_nfx = pg.pnx / 2 + 1;
						p_real.ensure(p_npix);
						p_fft.ensure(static_cast<size_t>(pg.pny) * static_cast<size_t>(p_nfx));
						for (int py = 0; py < pg.pny; py++)
						{
							std::memcpy(p_real.data() + static_cast<size_t>(py) * static_cast<size_t>(pg.pnx),
							            igrp_ptr + static_cast<size_t>(pg.y_start + py) * static_cast<size_t>(nx) + static_cast<size_t>(pg.x_start),
							            static_cast<size_t>(pg.pnx) * sizeof(float));
						}
						fftwf_plan pr2c = relion_fftw::AlignedFloatPlanCache2D::getR2C(pg.pny, pg.pnx);
						relion_fftw::AlignedFloatPlanCache2D::executeR2C(pr2c, p_real.data(), p_fft.data(), pg.pny, pg.pnx, true);

						Fpatches_all[p][igroup].resizeNoCp(1, 1, pg.ccf_nfy, pg.ccf_nfx);
						const fComplex *src = reinterpret_cast<const fComplex*>(p_fft.data());
						fComplex *dst = MULTIDIM_ARRAY(Fpatches_all[p][igroup]);
						const int ccf_half = pg.ccf_nfy / 2;
						for (int y = 0; y < pg.ccf_nfy; y++)
						{
							const int ly = (y > ccf_half) ? (y - pg.ccf_nfy + pg.pny) : y;
							std::memcpy(dst + static_cast<size_t>(y) * static_cast<size_t>(pg.ccf_nfx),
							            src + static_cast<size_t>(ly) * static_cast<size_t>(p_nfx),
							            static_cast<size_t>(pg.ccf_nfx) * sizeof(fComplex));
						}
					}
				}
			}

			// Parallelize alignPatch across all patches
			#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
			for (int p = 0; p < n_patches; p++)
			{
				const PatchGeom &pg = pgeoms[p];
				PatchFitInput &pi = pinputs[p];
				pi.iy = pg.iy; pi.ix = pg.ix;
				pi.x_start = pg.x_start; pi.x_end = pg.x_end;
				pi.y_start = pg.y_start; pi.y_end = pg.y_end;
				pi.x_center = pg.x_center; pi.y_center = pg.y_center;
				pi.local_xshifts.assign(n_groups, 0.0);
				pi.local_yshifts.assign(n_groups, 0.0);

				std::ostringstream plog;
				pi.converged = alignPatch(Fpatches_all[p], pg.pnx, pg.pny, scaled_B,
				                          pi.local_xshifts, pi.local_yshifts, plog, /*omp_threads=*/1);
				// Parse iteration RMSDs for deterministic ordered logging
				std::istringstream iss(plog.str());
				std::string tok;
				while (std::getline(iss, tok))
				{
					size_t eq = tok.find('=');
					if (eq != std::string::npos)
						pi.iter_rmsds.push_back(std::atof(tok.c_str() + eq + 1));
				}
				Fpatches_all[p].clear();
			}
		}
		else
		{
			// Normal mode: parallelize patch_y * patch_x patches directly across OpenMP threads!
			#pragma omp parallel num_threads(n_threads)
			{
				relion_fftw::AlignedBuffer<float> p_real;
				relion_fftw::AlignedBuffer<fftwf_complex> p_fft;

				#pragma omp for schedule(dynamic, 1)
				for (int p = 0; p < n_patches; p++)
				{
					const PatchGeom &pg = pgeoms[p];
					const size_t p_npix = static_cast<size_t>(pg.pnx) * static_cast<size_t>(pg.pny);
					const int p_nfx = pg.pnx / 2 + 1;
					p_real.ensure(p_npix);
					p_fft.ensure(static_cast<size_t>(pg.pny) * static_cast<size_t>(p_nfx));

					fftwf_plan pr2c = relion_fftw::AlignedFloatPlanCache2D::getR2C(pg.pny, pg.pnx);
					std::vector<MultidimArray<fComplex>> Fpatches(n_groups);

					for (int igroup = 0; igroup < n_groups; igroup++)
					{
						const int g0 = group_start[igroup];
						const int g_end = g0 + group_size[igroup];
						float *pr = p_real.data();
						// First frame in group copies directly; remaining frames accumulate
						const float *f0_data = MULTIDIM_ARRAY(Iframes[g0]());
						for (int py = 0; py < pg.pny; py++)
						{
							std::memcpy(pr + static_cast<size_t>(py) * static_cast<size_t>(pg.pnx),
							            f0_data + static_cast<size_t>(pg.y_start + py) * static_cast<size_t>(nx) + static_cast<size_t>(pg.x_start),
							            static_cast<size_t>(pg.pnx) * sizeof(float));
						}
						for (int iframe = g0 + 1; iframe < g_end; iframe++)
						{
							const float *fi_data = MULTIDIM_ARRAY(Iframes[iframe]());
							for (int py = 0; py < pg.pny; py++)
							{
								float *dst_row = pr + static_cast<size_t>(py) * static_cast<size_t>(pg.pnx);
								const float *src_row = fi_data + static_cast<size_t>(pg.y_start + py) * static_cast<size_t>(nx) + static_cast<size_t>(pg.x_start);
								for (int px = 0; px < pg.pnx; px++)
									dst_row[px] += src_row[px];
							}
						}

						relion_fftw::AlignedFloatPlanCache2D::executeR2C(pr2c, pr, p_fft.data(), pg.pny, pg.pnx, true);

						// Extract compact (ccf_nfy, ccf_nfx) sub-cube (keeps alignPatch in L2/L3 cache!)
						Fpatches[igroup].resizeNoCp(1, 1, pg.ccf_nfy, pg.ccf_nfx);
						const fComplex *src = reinterpret_cast<const fComplex*>(p_fft.data());
						fComplex *dst = MULTIDIM_ARRAY(Fpatches[igroup]);
						const int ccf_half = pg.ccf_nfy / 2;
						for (int y = 0; y < pg.ccf_nfy; y++)
						{
							const int ly = (y > ccf_half) ? (y - pg.ccf_nfy + pg.pny) : y;
							std::memcpy(dst + static_cast<size_t>(y) * static_cast<size_t>(pg.ccf_nfx),
							            src + static_cast<size_t>(ly) * static_cast<size_t>(p_nfx),
							            static_cast<size_t>(pg.ccf_nfx) * sizeof(fComplex));
						}
					}

					PatchFitInput &pi = pinputs[p];
					pi.iy = pg.iy; pi.ix = pg.ix;
					pi.x_start = pg.x_start; pi.x_end = pg.x_end;
					pi.y_start = pg.y_start; pi.y_end = pg.y_end;
					pi.x_center = pg.x_center; pi.y_center = pg.y_center;
					pi.local_xshifts.assign(n_groups, 0.0);
					pi.local_yshifts.assign(n_groups, 0.0);

					std::ostringstream plog;
					pi.converged = alignPatch(Fpatches, pg.pnx, pg.pny, scaled_B,
					                          pi.local_xshifts, pi.local_yshifts, plog, /*omp_threads=*/1);
					std::istringstream iss(plog.str());
					std::string tok;
					while (std::getline(iss, tok))
					{
						size_t eq = tok.find('=');
						if (eq != std::string::npos)
							pi.iter_rmsds.push_back(std::atof(tok.c_str() + eq + 1));
					}
				}
			}
		}

		double dummy_cx[18], dummy_cy[18];
		fitLocalModelFromPatches(pinputs, mic, logfile, dummy_cx, dummy_cy);
	}

	// =========================================================================
	// Non-dose-weighted sum (Eliminated Irefframes! Fixed --no_early_binning + save_noDW bug!)
	// =========================================================================
	Image<float> Iref, Iref_odd, Iref_even;
	if (!do_dose_weighting || save_noDW)
	{
		Iref().initZeros(ny, nx);
		if (even_odd_split)
		{
			Iref_even().initZeros(ny, nx);
			Iref_odd().initZeros(ny, nx);
		}

		RCTIC(TIMING_REAL_SPACE_INTERPOLATION);
		logfile << "Summing frames before dose weighting: ";
		if (stream_global_ifft)
		{
			const int nfx_work = nx / 2 + 1;
			const size_t comp_elems = static_cast<size_t>(ny) * static_cast<size_t>(nfx_work);
			const size_t real_elems = static_cast<size_t>(ny) * static_cast<size_t>(nx);
			const int B_stream = std::min(std::min(4, n_threads), std::max(1, n_frames));
			std::vector<relion_fftw::AlignedBuffer<fftwf_complex>> c_bufs(B_stream);
			std::vector<relion_fftw::AlignedBuffer<float>> r_bufs(B_stream);
			for (int b = 0; b < B_stream; b++)
			{
				c_bufs[b].ensure(comp_elems);
				r_bufs[b].ensure(real_elems);
			}
			for (int f0 = 0; f0 < n_frames; f0 += B_stream)
			{
				const int cnt = std::min(B_stream, n_frames - f0);
				#pragma omp parallel for schedule(static) num_threads(cnt) if(cnt > 1)
				for (int b = 0; b < cnt; b++)
				{
					std::memcpy(c_bufs[b].data(), MULTIDIM_ARRAY(Fframes[f0 + b]), comp_elems * sizeof(fftwf_complex));
					relion_fftw::AlignedFloatPlanCache2D::executeC2R(
						plan_work_c2r_aligned, c_bufs[b].data(), r_bufs[b].data());
				}
				std::vector<const float*> ptrs(cnt);
				for (int b = 0; b < cnt; b++) ptrs[b] = r_bufs[b].data();
				realSpaceInterpolationIntoSum(
					Iref,
					even_odd_split ? &Iref_even : NULL,
					even_odd_split ? &Iref_odd : NULL,
					ptrs, f0, nx, ny, mic.model, /*is_noDW=*/true, &logfile);
			}
		}
		else
		{
			std::vector<const float*> ptrs(n_frames);
			for (int f = 0; f < n_frames; f++)
				ptrs[f] = MULTIDIM_ARRAY(Iframes[f]());
			realSpaceInterpolationIntoSum(
				Iref,
				even_odd_split ? &Iref_even : NULL,
				even_odd_split ? &Iref_odd : NULL,
				ptrs, 0, nx, ny, mic.model, /*is_noDW=*/true, &logfile);
			if (!do_dose_weighting)
				Iframes.clear();
		}
		logfile << " done" << std::endl;
		RCTOC(TIMING_REAL_SPACE_INTERPOLATION);

		// Apply late binning AFTER summing frames (fixes upstream --no_early_binning + save_noDW corruption!)
		RCTIC(TIMING_BINNING);
		if (late_binning)
		{
			binNonSquareImage(Iref, bin_factor);
			if (even_odd_split)
			{
				binNonSquareImage(Iref_even, bin_factor);
				binNonSquareImage(Iref_odd, bin_factor);
			}
		}
		RCTOC(TIMING_BINNING);

		Iref.setSamplingRateInHeader(output_angpix, output_angpix);
		Iref.write(!do_dose_weighting ? fn_avg : fn_avg_noDW, -1, false, WRITE_OVERWRITE, write_float16 ? Float16 : Float);
		logfile << "Written aligned but non-dose weighted sum to " << (!do_dose_weighting ? fn_avg : fn_avg_noDW) << std::endl;

		if (even_odd_split)
		{
			Iref_odd.setSamplingRateInHeader(output_angpix, output_angpix);
			Iref_even.setSamplingRateInHeader(output_angpix, output_angpix);
			Iref_odd.write(fn_avg.withoutExtension() + "_ODD.mrc", -1, false, WRITE_OVERWRITE, write_float16 ? Float16 : Float);
			Iref_even.write(fn_avg.withoutExtension() + "_EVN.mrc", -1, false, WRITE_OVERWRITE, write_float16 ? Float16 : Float);
			logfile << "Written aligned but non-dose weighted sum of odd frames to " << (fn_avg.withoutExtension() + "_ODD.mrc") << std::endl;
			logfile << "Written aligned but non-dose weighted sum of even frames to " << (fn_avg.withoutExtension() + "_EVN.mrc") << std::endl;
			Iref_odd.clear();
			Iref_even.clear();
		}
	}

	// =========================================================================
	// Dose weighting + final dose-weighted sum
	// =========================================================================
	if (do_dose_weighting)
	{
		RCTIC(TIMING_DOSE_WEIGHTING);
		if (std::abs(voltage - 300) > 2 && std::abs(voltage - 200) > 2 && std::abs(voltage - 100) > 2)
		{
			REPORT_ERROR("Sorry, dose weighting is supported only for 300, 200 or 100 kV");
		}

		logfile << "Pre-exposure: = " << pre_exposure << std::endl;

		std::vector<RFLOAT> doses(n_frames);
		for (int iframe = 0; iframe < n_frames; iframe++)
		{
			doses[iframe] = mic.pre_exposure + dose_per_frame * (frames[iframe] + 1);
			if (std::abs(voltage - 200) <= 2)
				doses[iframe] /= 0.8;
			else if (std::abs(voltage - 100) <= 2)
				doses[iframe] /= 0.64;
		}

		RCTIC(TIMING_DW_WEIGHT);
		doseWeighting(Fframes, doses, angpix * prescaling);
		RCTOC(TIMING_DW_WEIGHT);

		Iref().initZeros(ny, nx);

		if (stream_global_ifft || Iframes.empty())
		{
			// Stream destructive C2R (preserveInput=false) in chunks directly into fused realSpaceInterpolation!
			Iframes.clear();
			const size_t real_elems = static_cast<size_t>(ny) * static_cast<size_t>(nx);
			const int B_stream = std::min(std::min(4, n_threads), std::max(1, n_frames));
			std::vector<relion_fftw::AlignedBuffer<float>> r_bufs(B_stream);
			for (int b = 0; b < B_stream; b++)
				r_bufs[b].ensure(real_elems);

			RCTIC(TIMING_REAL_SPACE_INTERPOLATION);
			logfile << "Summing frames after dose weighting: ";
			for (int f0 = 0; f0 < n_frames; f0 += B_stream)
			{
				const int cnt = std::min(B_stream, n_frames - f0);
				#pragma omp parallel for schedule(static) num_threads(cnt) if(cnt > 1)
				for (int b = 0; b < cnt; b++)
				{
					relion_fftw::AlignedFloatPlanCache2D::executeC2R(
						plan_work_c2r_unaligned,
						reinterpret_cast<fftwf_complex*>(MULTIDIM_ARRAY(Fframes[f0 + b])),
						r_bufs[b].data());
					Fframes[f0 + b].clear();
				}
				std::vector<const float*> ptrs(cnt);
				for (int b = 0; b < cnt; b++) ptrs[b] = r_bufs[b].data();
				realSpaceInterpolationIntoSum(
					Iref, NULL, NULL, ptrs, f0, nx, ny, mic.model, /*is_noDW=*/false, &logfile);
			}
			logfile << " done" << std::endl;
			RCTOC(TIMING_REAL_SPACE_INTERPOLATION);
			RCTOC(TIMING_DOSE_WEIGHTING);
		}
		else
		{
			// Normal RAM mode: destructive C2R directly into existing Iframes (preserveInput=false!) & immediate Fframes free
			RCTIC(TIMING_DW_IFFT);
			#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
			for (int iframe = 0; iframe < n_frames; iframe++)
			{
				Iframes[iframe]().resizeNoCp(1, 1, ny, nx);
				relion_fftw::AlignedFloatPlanCache2D::executeC2R(
					plan_work_c2r_unaligned,
					reinterpret_cast<fftwf_complex*>(MULTIDIM_ARRAY(Fframes[iframe])),
					MULTIDIM_ARRAY(Iframes[iframe]()));
				Fframes[iframe].clear();
			}
			RCTOC(TIMING_DW_IFFT);
			RCTOC(TIMING_DOSE_WEIGHTING);

			RCTIC(TIMING_REAL_SPACE_INTERPOLATION);
			logfile << "Summing frames after dose weighting: ";
			std::vector<const float*> ptrs(n_frames);
			for (int f = 0; f < n_frames; f++)
				ptrs[f] = MULTIDIM_ARRAY(Iframes[f]());
			realSpaceInterpolationIntoSum(
				Iref, NULL, NULL, ptrs, 0, nx, ny, mic.model, /*is_noDW=*/false, &logfile);
			logfile << " done" << std::endl;
			RCTOC(TIMING_REAL_SPACE_INTERPOLATION);
			Iframes.clear();
		}

		RCTIC(TIMING_BINNING);
		if (late_binning)
			binNonSquareImage(Iref, bin_factor);
		RCTOC(TIMING_BINNING);

		Iref.setSamplingRateInHeader(output_angpix, output_angpix);
		Iref.write(fn_avg, -1, false, WRITE_OVERWRITE, write_float16 ? Float16 : Float);
		logfile << "Written aligned and dose-weighted sum to " << fn_avg << std::endl;
	}

	// Set the start frame for the local motion model (1-indexed)
	mic.first_frame = frames[0] + 1;
	return true;
}

void MotioncorrRunner::interpolateShifts(std::vector<int> &group_start, std::vector<int> &group_size,
                                         std::vector<RFLOAT> &xshifts, std::vector<RFLOAT> &yshifts,
                                         int n_frames,
                                         std::vector<RFLOAT> &interpolated_xshifts, std::vector<RFLOAT> &interpolated_yshifts) {
	const int n_groups = group_start.size();
	if (n_groups < 2) REPORT_ERROR("Assert failed for n_groups >= 2");
	std::vector<RFLOAT> centers(n_groups);

	// Calculate anchor points
	for (int igroup = 0; igroup < n_groups; igroup++) {
		centers[igroup] = group_start[igroup] + group_size[igroup] / 2.0;
#ifdef DEBUG_OWN
		std::cout << "igroup = " << igroup << " center " << centers[igroup] << " x " << xshifts[igroup] << " y " << yshifts[igroup] << std::endl;
#endif
	}

	// Inter-/Extra-polate
	int cur_group = 0;
	for (int iframe = 0; iframe < n_frames; iframe++) {
		if (cur_group < n_groups - 2 && iframe >= centers[cur_group + 1]) cur_group++; // don't go to the last group

		// This formula can be used for both interpolation and extrapolation
		interpolated_xshifts[iframe] = (xshifts[cur_group] * (centers[cur_group + 1] - iframe) +
		                                xshifts[cur_group + 1] * (iframe - centers[cur_group])) /
		                               (centers[cur_group + 1] - centers[cur_group]);
		interpolated_yshifts[iframe] = (yshifts[cur_group] * (centers[cur_group + 1] - iframe) +
		                                yshifts[cur_group + 1] * (iframe - centers[cur_group])) /
		                               (centers[cur_group + 1] - centers[cur_group]);
#ifdef DEBUG_OWN
		std::cout << "iframe = " << iframe << " igroup " << cur_group << " x " << interpolated_xshifts[iframe] << " y " << interpolated_yshifts[iframe] << std::endl;
#endif
	}
}

void MotioncorrRunner::realSpaceInterpolationIntoSum(
	Image<float> &Isum,
	Image<float> *Ieven,
	Image<float> *Iodd,
	const std::vector<const float*> &frame_ptrs,
	int f0,
	int nx,
	int ny,
	MotionModel *model,
	bool is_noDW,
	std::ostream *logfile)
{
	const int n_batch = static_cast<int>(frame_ptrs.size());
	if (n_batch <= 0) return;

	if (logfile != NULL)
	{
		for (int b = 0; b < n_batch; b++)
			(*logfile) << ".";
		(*logfile) << std::flush;
	}

	int model_version = MOTION_MODEL_NULL;
	if (model != NULL)
		model_version = model->getModelVersion();

	float *sum_ptr = MULTIDIM_ARRAY(Isum());
	float *even_ptr = (Ieven != NULL) ? MULTIDIM_ARRAY((*Ieven)()) : NULL;
	float *odd_ptr  = (Iodd  != NULL) ? MULTIDIM_ARRAY((*Iodd)())  : NULL;
	const bool do_eo = (even_ptr != NULL && odd_ptr != NULL);

	if (model_version == MOTION_MODEL_NULL)
	{
		#pragma omp parallel for schedule(static) num_threads(n_threads)
		for (int iy = 0; iy < ny; iy++)
		{
			const size_t row_off = static_cast<size_t>(iy) * static_cast<size_t>(nx);
			float *srow = sum_ptr + row_off;
			float *erow = do_eo ? (even_ptr + row_off) : NULL;
			float *orow = do_eo ? (odd_ptr  + row_off) : NULL;
			for (int b = 0; b < n_batch; b++)
			{
				const float *frow = frame_ptrs[b] + row_off;
				for (int ix = 0; ix < nx; ix++)
					srow[ix] += frow[ix];
				if (do_eo)
				{
					float *trow = (((f0 + b) & 1) == 0) ? erow : orow;
					for (int ix = 0; ix < nx; ix++)
						trow[ix] += frow[ix];
				}
			}
		}
		return;
	}

	if (model_version == MOTION_MODEL_THIRD_ORDER_POLYNOMIAL)
	{
		const ThirdOrderPolynomialModel *poly = static_cast<const ThirdOrderPolynomialModel*>(model);
		const Matrix1D<RFLOAT> &coeffX = poly->coeffX;
		const Matrix1D<RFLOAT> &coeffY = poly->coeffY;

		struct FrameC
		{
			RFLOAT x0, x1, x2, x3, x4, x5;
			RFLOAT y0, y1, y2, y3, y4, y5;
		};
		std::vector<FrameC> fc(n_batch);
		for (int b = 0; b < n_batch; b++)
		{
			const RFLOAT z = static_cast<RFLOAT>(f0 + b);
			const RFLOAT z2 = z * z;
			const RFLOAT z3 = z * z2;
			fc[b].x0 = coeffX(0)  * z + coeffX(1)  * z2 + coeffX(2)  * z3;
			fc[b].x1 = coeffX(3)  * z + coeffX(4)  * z2 + coeffX(5)  * z3;
			fc[b].x2 = coeffX(6)  * z + coeffX(7)  * z2 + coeffX(8)  * z3;
			fc[b].x3 = coeffX(9)  * z + coeffX(10) * z2 + coeffX(11) * z3;
			fc[b].x4 = coeffX(12) * z + coeffX(13) * z2 + coeffX(14) * z3;
			fc[b].x5 = coeffX(15) * z + coeffX(16) * z2 + coeffX(17) * z3;
			fc[b].y0 = coeffY(0)  * z + coeffY(1)  * z2 + coeffY(2)  * z3;
			fc[b].y1 = coeffY(3)  * z + coeffY(4)  * z2 + coeffY(5)  * z3;
			fc[b].y2 = coeffY(6)  * z + coeffY(7)  * z2 + coeffY(8)  * z3;
			fc[b].y3 = coeffY(9)  * z + coeffY(10) * z2 + coeffY(11) * z3;
			fc[b].y4 = coeffY(12) * z + coeffY(13) * z2 + coeffY(14) * z3;
			fc[b].y5 = coeffY(15) * z + coeffY(16) * z2 + coeffY(17) * z3;
		}

		const RFLOAT inv_nx = static_cast<RFLOAT>(1.0) / static_cast<RFLOAT>(nx);
		const RFLOAT inv_ny = static_cast<RFLOAT>(1.0) / static_cast<RFLOAT>(ny);
		const int X_TILE = 1024;

		// Tile by iy-strips across OpenMP threads, with iframe inner (keeps destination tile in L1 cache!)
		#pragma omp parallel for schedule(static) num_threads(n_threads)
		for (int iy = 0; iy < ny; iy++)
		{
			const RFLOAT y = static_cast<RFLOAT>(iy) * inv_ny - static_cast<RFLOAT>(0.5);
			const size_t row_off = static_cast<size_t>(iy) * static_cast<size_t>(nx);
			float *srow = sum_ptr + row_off;
			float *erow = do_eo ? (even_ptr + row_off) : NULL;
			float *orow = do_eo ? (odd_ptr  + row_off) : NULL;

			for (int ix_start = 0; ix_start < nx; ix_start += X_TILE)
			{
				const int ix_end = std::min(ix_start + X_TILE, nx);
				for (int b = 0; b < n_batch; b++)
				{
					const FrameC &c = fc[b];
					const RFLOAT xb = c.x0 + (c.x3 + c.x4 * y) * y;
					const RFLOAT xl = c.x1 + c.x5 * y;
					const RFLOAT xq = c.x2;
					const RFLOAT yb = c.y0 + (c.y3 + c.y4 * y) * y;
					const RFLOAT yl = c.y1 + c.y5 * y;
					const RFLOAT yq = c.y2;

					const float *fdat = frame_ptrs[b];
					float *eo_row = do_eo ? ((((f0 + b) & 1) == 0) ? erow : orow) : NULL;

					for (int ix = ix_start; ix < ix_end; ix++)
					{
						const RFLOAT x = static_cast<RFLOAT>(ix) * inv_nx - static_cast<RFLOAT>(0.5);
						const RFLOAT x_fitted = static_cast<RFLOAT>(ix) - (xb + (xl + xq * x) * x);
						const RFLOAT y_fitted = static_cast<RFLOAT>(iy) - (yb + (yl + yq * x) * x);

						bool valid = true;
						int x0, y0;
						if (!(x_fitted >= 0.0)) { x0 = 0; valid = false; }
						else if (x_fitted >= nx - 1) { x0 = nx - 1; valid = false; }
						else { x0 = FLOOR(x_fitted); }

						if (!(y_fitted >= 0.0)) { y0 = 0; valid = false; }
						else if (y_fitted >= ny - 1) { y0 = ny - 1; valid = false; }
						else { y0 = FLOOR(y_fitted); }

						if (!valid)
						{
							const float vf = fdat[static_cast<size_t>(y0) * static_cast<size_t>(nx) + static_cast<size_t>(x0)];
							srow[ix] += vf;
							if (eo_row != NULL) eo_row[ix] += vf;
							continue;
						}

						const int x1 = x0 + 1;
						const int y1 = y0 + 1;
						const RFLOAT fx = x_fitted - x0;
						const RFLOAT fy = y_fitted - y0;

						const float *r0 = fdat + static_cast<size_t>(y0) * static_cast<size_t>(nx);
						const float *r1 = fdat + static_cast<size_t>(y1) * static_cast<size_t>(nx);
						const RFLOAT d00 = r0[x0];
						const RFLOAT d01 = r0[x1];
						const RFLOAT d10 = r1[x0];
						const RFLOAT d11 = r1[x1];
						const RFLOAT dx0 = LIN_INTERP(fx, d00, d01);
						const RFLOAT dx1 = LIN_INTERP(fx, d10, d11);
						const RFLOAT val = LIN_INTERP(fy, dx0, dx1);

						if (is_noDW)
						{
							const float vf = static_cast<float>(val);
							srow[ix] += vf;
							if (eo_row != NULL) eo_row[ix] += vf;
						}
						else
						{
							srow[ix] = static_cast<float>(static_cast<RFLOAT>(srow[ix]) + val);
						}
					}
				}
			}
		}
		return;
	}

	// General MotionModel fallback (fixing stock L1978/L2155 `y1 >= ny - 1` typo!)
	#pragma omp parallel for schedule(static) num_threads(n_threads)
	for (int iy = 0; iy < ny; iy++)
	{
		const RFLOAT y = static_cast<RFLOAT>(iy) / ny - 0.5;
		const size_t row_off = static_cast<size_t>(iy) * static_cast<size_t>(nx);
		float *srow = sum_ptr + row_off;
		float *erow = do_eo ? (even_ptr + row_off) : NULL;
		float *orow = do_eo ? (odd_ptr  + row_off) : NULL;

		for (int b = 0; b < n_batch; b++)
		{
			const RFLOAT z = static_cast<RFLOAT>(f0 + b);
			const float *fdat = frame_ptrs[b];
			float *eo_row = do_eo ? ((((f0 + b) & 1) == 0) ? erow : orow) : NULL;

			for (int ix = 0; ix < nx; ix++)
			{
				const RFLOAT x = static_cast<RFLOAT>(ix) / nx - 0.5;
				RFLOAT x_fitted, y_fitted;
				model->getShiftAt(z, x, y, x_fitted, y_fitted);
				x_fitted = ix - x_fitted;
				y_fitted = iy - y_fitted;

				int x0 = FLOOR(x_fitted);
				int y0 = FLOOR(y_fitted);
				const int x1 = x0 + 1;
				const int y1 = y0 + 1;
				bool valid = true;

				if (x0 < 0 || x1 < 0) { x0 = 0; valid = false; }
				if (y0 < 0 || y1 < 0) { y0 = 0; valid = false; }
				if (x1 >= nx || x0 >= nx - 1) { x0 = nx - 1; valid = false; }
				if (y1 >= ny || y0 >= ny - 1) { y0 = ny - 1; valid = false; }

				if (!valid)
				{
					const float vf = fdat[static_cast<size_t>(y0) * static_cast<size_t>(nx) + static_cast<size_t>(x0)];
					srow[ix] += vf;
					if (eo_row != NULL) eo_row[ix] += vf;
					continue;
				}

				const RFLOAT fx = x_fitted - x0;
				const RFLOAT fy = y_fitted - y0;
				const RFLOAT d00 = fdat[static_cast<size_t>(y0) * static_cast<size_t>(nx) + static_cast<size_t>(x0)];
				const RFLOAT d01 = fdat[static_cast<size_t>(y0) * static_cast<size_t>(nx) + static_cast<size_t>(x1)];
				const RFLOAT d10 = fdat[static_cast<size_t>(y1) * static_cast<size_t>(nx) + static_cast<size_t>(x0)];
				const RFLOAT d11 = fdat[static_cast<size_t>(y1) * static_cast<size_t>(nx) + static_cast<size_t>(x1)];
				const RFLOAT dx0 = LIN_INTERP(fx, d00, d01);
				const RFLOAT dx1 = LIN_INTERP(fx, d10, d11);
				const RFLOAT val = LIN_INTERP(fy, dx0, dx1);

				if (is_noDW)
				{
					const float vf = static_cast<float>(val);
					srow[ix] += vf;
					if (eo_row != NULL) eo_row[ix] += vf;
				}
				else
				{
					srow[ix] = static_cast<float>(static_cast<RFLOAT>(srow[ix]) + val);
				}
			}
		}
	}
}

void MotioncorrRunner::realSpaceInterpolation_withoutsum(std::vector<Image<float> > &Ialignedframes, std::vector<Image<float> > &Iframes, MotionModel *model, std::ostream &logfile) {
	int model_version = MOTION_MODEL_NULL;
	if (model != NULL) {
		model_version = model->getModelVersion();
	}

	const int n_frames = Iframes.size();
	if (model_version == MOTION_MODEL_NULL) {
		// Simple sum
		for (int iframe = 0; iframe < n_frames; iframe++) {
			logfile << "." << std::flush;

			#pragma omp parallel for num_threads(n_threads)
//			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Isum()) {
//				DIRECT_MULTIDIM_ELEM(Isum(), n) += DIRECT_MULTIDIM_ELEM(Iframes[iframe](), n);
//			}
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Ialignedframes[iframe]()) {
				DIRECT_MULTIDIM_ELEM(Ialignedframes[iframe](), n) += DIRECT_MULTIDIM_ELEM(Iframes[iframe](), n);
			}
		}
	} else if (model_version == MOTION_MODEL_THIRD_ORDER_POLYNOMIAL) { // Optimised code
		ThirdOrderPolynomialModel *polynomial_model = (ThirdOrderPolynomialModel*)model;
		realSpaceInterpolation_ThirdOrderPolynomial_withoutsum(Ialignedframes, Iframes, *polynomial_model, logfile);
	} else { // general code
		const int nx = XSIZE(Iframes[0]()), ny = YSIZE(Iframes[0]());
		for (int iframe = 0; iframe < n_frames; iframe++) {
			logfile << "." << std::flush;
			const RFLOAT z = iframe;

			#pragma omp parallel for num_threads(n_threads)
			for (int iy = 0; iy < ny; iy++) {
				const RFLOAT y = (RFLOAT)iy / ny - 0.5;
				for (int ix = 0; ix < nx; ix++) {
					const RFLOAT x = (RFLOAT)ix / nx - 0.5;
					bool valid = true;

					RFLOAT x_fitted, y_fitted;
					model->getShiftAt(z, x, y, x_fitted, y_fitted);
					x_fitted = ix - x_fitted; y_fitted = iy - y_fitted;

					int x0 = FLOOR(x_fitted);
					int y0 = FLOOR(y_fitted);
					const int x1 = x0 + 1;
					const int y1 = y0 + 1;

					// some conditions might seem redundant but necessary when overflow happened
					if (x0 < 0 || x1 < 0) {x0 = 0; valid = false;}
					if (y0 < 0 || y1 < 0) {y0 = 0; valid = false;}
					if (x1 >= nx || x0 >= nx - 1) {x0 = nx - 1; valid = false;}
					if (y1 >= ny || y0 >= ny - 1) {y0 = ny - 1; valid = false;}
					if (!valid) {
/*						DIRECT_A2D_ELEM(Isum(), iy, ix) += DIRECT_A2D_ELEM(Iframes[iframe](), y0, x0);
						if (std::isnan(DIRECT_A2D_ELEM(Isum(), iy, ix))) {
							std::cerr << "ix = " << ix << " xfit = " << x_fitted << " iy = " << iy << " ifit = " << y_fitted << std::endl;
						}
*/						DIRECT_A2D_ELEM(Ialignedframes[iframe](), iy, ix) += DIRECT_A2D_ELEM(Iframes[iframe](), y0, x0);
						if (std::isnan(DIRECT_A2D_ELEM(Ialignedframes[iframe](), iy, ix))) {
							std::cerr << "ix = " << ix << " xfit = " << x_fitted << " iy = " << iy << " ifit = " << y_fitted << std::endl;
						}

						continue;
					}

					const RFLOAT fx = x_fitted - x0;
					const RFLOAT fy = y_fitted - y0;

					const RFLOAT d00 = DIRECT_A2D_ELEM(Iframes[iframe](), y0, x0);
					const RFLOAT d01 = DIRECT_A2D_ELEM(Iframes[iframe](), y0, x1);
					const RFLOAT d10 = DIRECT_A2D_ELEM(Iframes[iframe](), y1, x0);
					const RFLOAT d11 = DIRECT_A2D_ELEM(Iframes[iframe](), y1, x1);

					const RFLOAT dx0 = LIN_INTERP(fx, d00, d01);
					const RFLOAT dx1 = LIN_INTERP(fx, d10, d11);
					const RFLOAT val = LIN_INTERP(fy, dx0, dx1);
#ifdef DEBUG_OWN
					if (std::isnan(val)) {
						std::cerr << "ix = " << ix << " xfit = " << x_fitted << " iy = " << iy << " ifit = " << y_fitted << " d00 " << d00 << " d01 " << d01 << " d10 " << d10 << " d11 " << d11 << " dx0 " << dx0 << " dx1 " << dx1 << std::endl;
					}
#endif
					//DIRECT_A2D_ELEM(Isum(), iy, ix) += val;
					DIRECT_A2D_ELEM(Ialignedframes[iframe](), iy, ix) += val;
				} // y
			} // x
		} // frame
	} // general model
}

void MotioncorrRunner::realSpaceInterpolation_ThirdOrderPolynomial_withoutsum(std::vector<Image<float> > &Ialignedframes, std::vector<Image<float> > &Iframes, ThirdOrderPolynomialModel &model, std::ostream &logfile) {
	const int n_frames = Iframes.size();
	const int nx = XSIZE(Iframes[0]()), ny = YSIZE(Iframes[0]());
	const Matrix1D<RFLOAT> coeffX = model.coeffX, coeffY = model.coeffY;

	for (int iframe = 0; iframe < n_frames; iframe++) {
		logfile << "." << std::flush;

		const RFLOAT z = iframe, z2 = iframe * iframe;
		const RFLOAT z3 = z * z2;
		// Common terms
		const RFLOAT x_C0 = coeffX(0)  * z + coeffX(1)  * z2 + coeffX(2)  * z3;
		const RFLOAT x_C1 = coeffX(3)  * z + coeffX(4)  * z2 + coeffX(5)  * z3;
		const RFLOAT x_C2 = coeffX(6)  * z + coeffX(7)  * z2 + coeffX(8)  * z3;
		const RFLOAT x_C3 = coeffX(9)  * z + coeffX(10) * z2 + coeffX(11) * z3;
		const RFLOAT x_C4 = coeffX(12) * z + coeffX(13) * z2 + coeffX(14) * z3;
		const RFLOAT x_C5 = coeffX(15) * z + coeffX(16) * z2 + coeffX(17) * z3;
		const RFLOAT y_C0 = coeffY(0)  * z + coeffY(1)  * z2 + coeffY(2)  * z3;
		const RFLOAT y_C1 = coeffY(3)  * z + coeffY(4)  * z2 + coeffY(5)  * z3;
		const RFLOAT y_C2 = coeffY(6)  * z + coeffY(7)  * z2 + coeffY(8)  * z3;
		const RFLOAT y_C3 = coeffY(9)  * z + coeffY(10) * z2 + coeffY(11) * z3;
		const RFLOAT y_C4 = coeffY(12) * z + coeffY(13) * z2 + coeffY(14) * z3;
		const RFLOAT y_C5 = coeffY(15) * z + coeffY(16) * z2 + coeffY(17) * z3;

		#pragma omp parallel for num_threads(n_threads)
		for (int iy = 0; iy < ny; iy++) {
			const RFLOAT y = (RFLOAT)iy / ny - 0.5;
			for (int ix = 0; ix < nx; ix++) {
				const RFLOAT x = (RFLOAT)ix / nx - 0.5;
				bool valid = true;

				RFLOAT x_fitted = x_C0 + (x_C1 + x_C2 * x) * x + (x_C3 + x_C4 * y + x_C5 * x) * y;
				RFLOAT y_fitted = y_C0 + (y_C1 + y_C2 * x) * x + (y_C3 + y_C4 * y + y_C5 * x) * y;

#ifdef VALIDATE_OPTIMISED_CODE
				RFLOAT x_fitted2, y_fitted2;
				model.getShiftAt(z, x, y, x_fitted2, y_fitted2);
				if (abs(x_fitted - x_fitted2) > 1E-4 || abs(y_fitted - y_fitted2) > 1E-4) {
					std::cout << "error at " << x << ", " << y << " : " << x_fitted << " " << x_fitted2 << " " << y_fitted << " " << y_fitted2 << std::endl;
				}
#endif
				x_fitted = ix - x_fitted; y_fitted = iy - y_fitted;

				int x0 = FLOOR(x_fitted);
				int y0 = FLOOR(y_fitted);
				const int x1 = x0 + 1;
				const int y1 = y0 + 1;

				// some conditions might seem redundant but necessary when overflow happened
				if (x0 < 0 || x1 < 0) {x0 = 0; valid = false;}
				if (y0 < 0 || y1 < 0) {y0 = 0; valid = false;}
				if (x1 >= nx || x0 >= nx - 1) {x0 = nx - 1; valid = false;}
				if (y1 >= ny || y0 >= ny - 1) {y0 = ny - 1; valid = false;}
				if (!valid) {
/*					DIRECT_A2D_ELEM(Isum(), iy, ix) += DIRECT_A2D_ELEM(Iframes[iframe](), y0, x0);
#ifdef DEBUG_OWN
					if (std::isnan(DIRECT_A2D_ELEM(Isum(), iy, ix))) {
						std::cerr << "ix = " << ix << " xfit = " << x_fitted << " iy = " << iy << " ifit = " << y_fitted << std::endl;
					}
#endif
*/					DIRECT_A2D_ELEM(Ialignedframes[iframe](), iy, ix) += DIRECT_A2D_ELEM(Iframes[iframe](), y0, x0);
#ifdef DEBUG_OWN
					if (std::isnan(DIRECT_A2D_ELEM(Ialignedframes[iframe](), iy, ix))) {
						std::cerr << "ix = " << ix << " xfit = " << x_fitted << " iy = " << iy << " ifit = " << y_fitted << std::endl;
					}
#endif
					continue;
				}

				const RFLOAT fx = x_fitted - x0;
				const RFLOAT fy = y_fitted - y0;

//				std::cout << "ix = " << ix << " xfit = " << x_fitted << " iy = " << iy << " ifit = " << y_fitted << std::endl;
				const RFLOAT d00 = DIRECT_A2D_ELEM(Iframes[iframe](), y0, x0);
				const RFLOAT d01 = DIRECT_A2D_ELEM(Iframes[iframe](), y0, x1);
				const RFLOAT d10 = DIRECT_A2D_ELEM(Iframes[iframe](), y1, x0);
				const RFLOAT d11 = DIRECT_A2D_ELEM(Iframes[iframe](), y1, x1);

				const RFLOAT dx0 = LIN_INTERP(fx, d00, d01);
				const RFLOAT dx1 = LIN_INTERP(fx, d10, d11);
				const RFLOAT val = LIN_INTERP(fy, dx0, dx1);
#ifdef DEBUG_OWN
				if (std::isnan(val)) {
					std::cerr << "ix = " << ix << " xfit = " << x_fitted << " iy = " << iy << " ifit = " << y_fitted << " d00 " << d00 << " d01 " << d01 << " d10 " << d10 << " d11 " << d11 << " dx0 " << dx0 << " dx1 " << dx1 << std::endl;
				}
#endif
				//DIRECT_A2D_ELEM(Isum(), iy, ix) += val;
				DIRECT_A2D_ELEM(Ialignedframes[iframe](), iy, ix) += val;
			}
		}
	}
}

void MotioncorrRunner::realSpaceInterpolation(Image <float> &Isum, std::vector<Image<float> > &Iframes, MotionModel *model, std::ostream &logfile) {
	const int n_frames = static_cast<int>(Iframes.size());
	if (n_frames <= 0) return;
	const int nx = XSIZE(Iframes[0]()), ny = YSIZE(Iframes[0]());
	std::vector<const float*> ptrs(n_frames);
	for (int f = 0; f < n_frames; f++)
		ptrs[f] = MULTIDIM_ARRAY(Iframes[f]());
	realSpaceInterpolationIntoSum(Isum, NULL, NULL, ptrs, 0, nx, ny, model, /*is_noDW=*/false, &logfile);
}

void MotioncorrRunner::realSpaceInterpolation_ThirdOrderPolynomial(Image <float> &Isum, std::vector<Image<float> > &Iframes, ThirdOrderPolynomialModel &model, std::ostream &logfile) {
	realSpaceInterpolation(Isum, Iframes, &model, logfile);
}

bool MotioncorrRunner::alignPatch(std::vector<MultidimArray<fComplex> > &Fframes, const int pnx, const int pny, const RFLOAT scaled_B, std::vector<RFLOAT> &xshifts, std::vector<RFLOAT> &yshifts, std::ostream &logfile, int omp_threads) {
	const int eff_threads = (omp_threads > 0) ? omp_threads : n_threads;
	MultidimArray<fComplex> Fref;
	MultidimArray<float> weight;
	std::vector<RFLOAT> cur_xshifts, cur_yshifts;
	bool converged = false;

	// Parameters
	int search_range = 50; // px
	const RFLOAT tolerance = 0.5; // px
	const RFLOAT EPS = 1e-15;

	// Shifts within an iteration
	const int n_frames = static_cast<int>(xshifts.size());
	cur_xshifts.resize(n_frames);
	cur_yshifts.resize(n_frames);

	if (pny % 2 == 1 || pnx % 2 == 1) {
		REPORT_ERROR("Patch size must be even");
	}

	// Calculate the size of down-sampled CCF
	float ccf_requested_scale = static_cast<float>(ccf_downsample);
	if (ccf_downsample <= 0) {
		ccf_requested_scale = static_cast<float>(sqrt(-log(1E-8) / (2 * scaled_B))); // exp(-2 B max_dist^2) = 1E-8
	}
	int ccf_nx = findGoodSize(int(pnx * ccf_requested_scale)), ccf_ny = findGoodSize(int(pny * ccf_requested_scale));
	if (ccf_nx > pnx) ccf_nx = pnx;
	if (ccf_ny > pny) ccf_ny = pny;
	if (ccf_nx % 2 == 1) ccf_nx++;
	if (ccf_ny % 2 == 1) ccf_ny++;
	const int ccf_nfx = ccf_nx / 2 + 1, ccf_nfy = ccf_ny;
	const int ccf_nfy_half = ccf_ny / 2;
	const RFLOAT ccf_scale_x = (RFLOAT)pnx / ccf_nx;
	const RFLOAT ccf_scale_y = (RFLOAT)pny / ccf_ny;
	search_range /= (ccf_scale_x > ccf_scale_y) ? ccf_scale_x : ccf_scale_y;
	if (search_range * 2 + 1 > ccf_nx) search_range = ccf_nx / 2 - 1;
	if (search_range * 2 + 1 > ccf_ny) search_range = ccf_ny / 2 - 1;

	// Preserve exact stock L2340 quirk: weight uses full-patch nfx_orig = pnx / 2 + 1, nfy_orig = pny!
	// Supports both full-size Fframes (arr_nfy == pny) and pre-cropped CCF sub-cubes (arr_nfy == ccf_nfy).
	const int nfx_orig = pnx / 2 + 1;
	const int nfy_orig = pny;
	const int arr_nfy = YSIZE(Fframes[0]);

	Fref.resizeNoCp(1, 1, ccf_nfy, ccf_nfx);
	weight.resizeNoCp(1, 1, ccf_nfy, ccf_nfx);

	// Initialize B factor weight
	RCTIC(TIMING_PREP_WEIGHT);
	#pragma omp parallel for schedule(static) num_threads(eff_threads) if(eff_threads > 1)
	for (int y = 0; y < ccf_nfy; y++) {
		const int ly = (y > ccf_nfy_half) ? (y - ccf_nfy) : y;
		const RFLOAT ly2 = ly * (RFLOAT)ly / (nfy_orig * (RFLOAT)nfy_orig);
		float *wrow = &DIRECT_A2D_ELEM(weight, y, 0);

		for (int x = 0; x < ccf_nfx; x++) {
			const RFLOAT dist2 = ly2 + x * (RFLOAT)x / (nfx_orig * (RFLOAT)nfx_orig);
			wrow[x] = static_cast<float>(exp(-2.0 * dist2 * scaled_B));
		}
	}
	RCTOC(TIMING_PREP_WEIGHT);

	// Cached 32-byte aligned 1-threaded C2R plan (executed on fftwf_malloc AlignedBuffers; preserveInput=false!)
	fftwf_plan plan_ccf_c2r = relion_fftw::AlignedFloatPlanCache2D::getC2R(ccf_ny, ccf_nx);
	const size_t ccf_comp_elems = static_cast<size_t>(ccf_nfy) * static_cast<size_t>(ccf_nfx);
	const size_t ccf_real_elems = static_cast<size_t>(ccf_ny) * static_cast<size_t>(ccf_nx);

	std::vector<relion_fftw::AlignedBuffer<fftwf_complex>> Fccs_buf(eff_threads);
	std::vector<relion_fftw::AlignedBuffer<float>> Iccs_buf(eff_threads);
	for (int t = 0; t < eff_threads; t++)
	{
		Fccs_buf[t].ensure(ccf_comp_elems);
		Iccs_buf[t].ensure(ccf_real_elems);
	}

	for (int iter = 1; iter <= max_iter; iter++) {
		// Flipped Fref reduction: row-contiguous iframe loop (exact 0..n_frames-1 order, SIMD-friendly!)
		RCTIC(TIMING_MAKE_REF);
		#pragma omp parallel for schedule(static) num_threads(eff_threads) if(eff_threads > 1)
		for (int y = 0; y < ccf_nfy; y++) {
			const int ly = (y > ccf_nfy_half) ? (y - ccf_nfy + arr_nfy) : y;
			fComplex *ref_row = &DIRECT_A2D_ELEM(Fref, y, 0);
			const fComplex *f0_row = &DIRECT_A2D_ELEM(Fframes[0], ly, 0);
			std::memcpy(ref_row, f0_row, static_cast<size_t>(ccf_nfx) * sizeof(fComplex));
			for (int iframe = 1; iframe < n_frames; iframe++) {
				const fComplex *fi_row = &DIRECT_A2D_ELEM(Fframes[iframe], ly, 0);
				for (int x = 0; x < ccf_nfx; x++) {
					ref_row[x].real += fi_row[x].real;
					ref_row[x].imag += fi_row[x].imag;
				}
			}
		}
		RCTOC(TIMING_MAKE_REF);

		#pragma omp parallel for schedule(static) num_threads(eff_threads) if(eff_threads > 1)
		for (int iframe = 0; iframe < n_frames; iframe++) {
			const int tid = (eff_threads > 1) ? omp_get_thread_num() : 0;
			fftwf_complex *fcc_ptr = Fccs_buf[tid].data();
			float *icc_ptr = Iccs_buf[tid].data();

			RCTIC(TIMING_CCF_CALC);
			for (int y = 0; y < ccf_nfy; y++) {
				const int ly = (y > ccf_nfy_half) ? (y - ccf_nfy + arr_nfy) : y;
				const fComplex *ref_row = &DIRECT_A2D_ELEM(Fref, y, 0);
				const fComplex *f_row   = &DIRECT_A2D_ELEM(Fframes[iframe], ly, 0);
				const float *w_row      = &DIRECT_A2D_ELEM(weight, y, 0);
				fftwf_complex *out_row  = fcc_ptr + static_cast<size_t>(y) * static_cast<size_t>(ccf_nfx);

				for (int x = 0; x < ccf_nfx; x++) {
					const float dr = ref_row[x].real - f_row[x].real;
					const float di = ref_row[x].imag - f_row[x].imag;
					const float fr = f_row[x].real;
					const float fi = f_row[x].imag;
					const float w  = w_row[x];
					// (Fref - Fframe) * conj(Fframe) * weight
					out_row[x][0] = (dr * fr + di * fi) * w;
					out_row[x][1] = (di * fr - dr * fi) * w;
				}
			}
			RCTOC(TIMING_CCF_CALC);

			RCTIC(TIMING_CCF_IFFT);
			relion_fftw::AlignedFloatPlanCache2D::executeC2R(plan_ccf_c2r, fcc_ptr, icc_ptr);
			RCTOC(TIMING_CCF_IFFT);

			RCTIC(TIMING_CCF_FIND_MAX);
			RFLOAT maxval = -1E30;
			int posx = 0, posy = 0;
			for (int y = -search_range; y <= search_range; y++) {
				const int iy = (y < 0) ? ccf_ny + y : y;
				const float *irow = icc_ptr + static_cast<size_t>(iy) * static_cast<size_t>(ccf_nx);

				for (int x = -search_range; x <= search_range; x++) {
					const int ix = (x < 0) ? ccf_nx + x : x;
					const RFLOAT val = irow[ix];
					if (val > maxval) {
						posx = x; posy = y;
						maxval = val;
					}
				}
			}

			int ipx_n = posx - 1, ipx = posx, ipx_p = posx + 1;
			int ipy_n = posy - 1, ipy = posy, ipy_p = posy + 1;
			if (ipx_n < 0) ipx_n += ccf_nx;
			if (ipx < 0)   ipx += ccf_nx;
			if (ipx_p < 0) ipx_p += ccf_nx;
			if (ipy_n < 0) ipy_n += ccf_ny;
			if (ipy < 0)   ipy += ccf_ny;
			if (ipy_p < 0) ipy_p += ccf_ny;

			// Quadratic interpolation by Jasenko (exact > 1e-15 check)
			RFLOAT vp = icc_ptr[static_cast<size_t>(ipy) * static_cast<size_t>(ccf_nx) + static_cast<size_t>(ipx_p)];
			RFLOAT vn = icc_ptr[static_cast<size_t>(ipy) * static_cast<size_t>(ccf_nx) + static_cast<size_t>(ipx_n)];
			if (std::abs(vp + vn - 2.0 * maxval) > EPS) {
				cur_xshifts[iframe] = posx - 0.5 * (vp - vn) / (vp + vn - 2.0 * maxval);
			} else {
				cur_xshifts[iframe] = posx;
			}

			vp = icc_ptr[static_cast<size_t>(ipy_p) * static_cast<size_t>(ccf_nx) + static_cast<size_t>(ipx)];
			vn = icc_ptr[static_cast<size_t>(ipy_n) * static_cast<size_t>(ccf_nx) + static_cast<size_t>(ipx)];
			if (std::abs(vp + vn - 2.0 * maxval) > EPS) {
				cur_yshifts[iframe] = posy - 0.5 * (vp - vn) / (vp + vn - 2.0 * maxval);
			} else {
				cur_yshifts[iframe] = posy;
			}
			cur_xshifts[iframe] *= ccf_scale_x;
			cur_yshifts[iframe] *= ccf_scale_y;
			RCTOC(TIMING_CCF_FIND_MAX);
		}

		// Set origin
		RFLOAT x_sumsq = 0, y_sumsq = 0;
		for (int iframe = n_frames - 1; iframe >= 0; iframe--) { // do frame 0 last!
			cur_xshifts[iframe] -= cur_xshifts[0];
			cur_yshifts[iframe] -= cur_yshifts[0];
			x_sumsq += cur_xshifts[iframe] * cur_xshifts[iframe];
			y_sumsq += cur_yshifts[iframe] * cur_yshifts[iframe];
		}
		cur_xshifts[0] = 0; cur_yshifts[0] = 0;

		for (int iframe = 0; iframe < n_frames; iframe++) {
			xshifts[iframe] += cur_xshifts[iframe];
			yshifts[iframe] += cur_yshifts[iframe];
		}

		// Apply shifts BEFORE checking convergence (exact shift-before-break!)
		RCTIC(TIMING_FOURIER_SHIFT);
		#pragma omp parallel for schedule(static) num_threads(eff_threads) if(eff_threads > 1)
		for (int iframe = 1; iframe < n_frames; iframe++) {
			shiftNonSquareImageInFourierTransform(Fframes[iframe], -cur_xshifts[iframe] / pnx, -cur_yshifts[iframe] / pny);
		}
		RCTOC(TIMING_FOURIER_SHIFT);

		// Test convergence
		const RFLOAT rmsd = std::sqrt((x_sumsq + y_sumsq) / n_frames);
		logfile << " Iteration " << iter << ": RMSD = " << rmsd << " px" << std::endl;

		if (rmsd < tolerance) {
			converged = true;
			break;
		}
	}

	return converged;
}

int MotioncorrRunner::findGoodSize(int request) {
	// numbers that do not contain large prime numbers
	const int good_numbers[] = {192, 216, 256, 288, 324,
	                            384, 432, 486, 512, 576, 648,
	                            768, 800, 864, 972, 1024,
	                            1296, 1536, 1728, 1944,
	                            2048, 2304, 2592, 3072, 3200,
	                            3456, 3888, 4096, 4608, 5000, 5184,
	                            6144, 6250, 6400, 6912, 7776, 8192,
	                            9216, 10240, 12288, 12500, -1};
	//return request; // DEBUG

	for (int i = 0; good_numbers[i] != -1; i++) {
		if (good_numbers[i] < request) continue;
		else return good_numbers[i];
	}
	return request; // return as it is
}

// dose is equivalent dose at 300 kV at the END of the frame.
// This implements the model by Timothy Grant & Nikolaus Grigorieff on eLife, 2015
// doi: 10.7554/eLife.06980
// Row-tiled + x-tiled with explicit DC (0,0) NaN guard (inv_Ne = 0.0 -> exp(-0.0) = 1.0)
// and FP64 2-exp recurrence for uniform frame doses.
void MotioncorrRunner::doseWeighting(std::vector<MultidimArray<fComplex> > &Fframes, std::vector<RFLOAT> doses, RFLOAT apix) {
	const int nfx = XSIZE(Fframes[0]), nfy = YSIZE(Fframes[0]);
	const int nfy_half = nfy / 2;
	const RFLOAT nfy2 = (RFLOAT)nfy * nfy;
	const RFLOAT nfx2 = (RFLOAT)(nfx - 1) * (nfx - 1) * 4; // assuming nx is even
	const int n_frames = static_cast<int>(Fframes.size());
	const RFLOAT A = 0.245, B = -1.665, C = 2.81;

	bool is_uniform = (n_frames >= 1);
	const RFLOAT dose0 = (n_frames >= 1) ? doses[0] : 0.0;
	const RFLOAT ddose = (n_frames >= 2) ? (doses[1] - doses[0]) : 0.0;
	if (n_frames >= 3)
	{
		const RFLOAT tol = 1e-12 * std::max<RFLOAT>(1.0, std::abs(doses[n_frames - 1]));
		for (int f = 2; f < n_frames; f++)
		{
			if (std::abs(doses[f] - (dose0 + f * ddose)) > tol)
			{
				is_uniform = false;
				break;
			}
		}
	}

	const int X_TILE = 256;
	std::atomic<bool> has_nan(false);
	#pragma omp parallel num_threads(n_threads)
	{
		std::vector<RFLOAT> inv_Ne_tile(X_TILE);
		std::vector<RFLOAT> w_tile(X_TILE);
		std::vector<RFLOAT> r_tile(X_TILE);
		std::vector<RFLOAT> sum2_tile(X_TILE);
		std::vector<float> norm_tile(X_TILE);
		std::vector<float> wf_tile(static_cast<size_t>(n_frames) * static_cast<size_t>(X_TILE));

		#pragma omp for schedule(static)
		for (int y = 0; y < nfy; y++)
		{
			if (has_nan.load(std::memory_order_relaxed)) continue;
			const int ly = (y > nfy_half) ? (y - nfy) : y;
			const RFLOAT ly2 = static_cast<RFLOAT>(ly) * ly / nfy2;

			for (int x0 = 0; x0 < nfx; x0 += X_TILE)
			{
				const int xlen = std::min(X_TILE, nfx - x0);

				// 1. Compute inv_Ne (DC (0,0): inv_Ne = 0.0 -> exp(-0.0) = 1.0, zero NaN!)
				for (int xt = 0; xt < xlen; xt++)
				{
					const int x = x0 + xt;
					const RFLOAT dinv2 = ly2 + static_cast<RFLOAT>(x) * x / nfx2;
					if (dinv2 == 0.0)
					{
						inv_Ne_tile[xt] = 0.0;
					}
					else
					{
						const RFLOAT dinv = std::sqrt(dinv2) / apix;
						const RFLOAT Ne = (A * std::pow(dinv, B) + C) * 2.0;
						inv_Ne_tile[xt] = static_cast<RFLOAT>(1.0) / Ne;
					}
					sum2_tile[xt] = 0.0;
				}

				// 2. Compute per-frame weights & sum_weight_sq in FP64
				if (is_uniform)
				{
					for (int xt = 0; xt < xlen; xt++)
					{
						const RFLOAT inv_Ne = inv_Ne_tile[xt];
						w_tile[xt] = std::exp(-dose0 * inv_Ne);
						r_tile[xt] = std::exp(-ddose * inv_Ne);
					}
					for (int iframe = 0; iframe < n_frames; iframe++)
					{
						float *wf_row = wf_tile.data() + static_cast<size_t>(iframe) * static_cast<size_t>(X_TILE);
						for (int xt = 0; xt < xlen; xt++)
						{
							const RFLOAT w = w_tile[xt];
							sum2_tile[xt] += w * w;
							wf_row[xt] = static_cast<float>(w);
							w_tile[xt] = w * r_tile[xt];
						}
					}
				}
				else
				{
					for (int iframe = 0; iframe < n_frames; iframe++)
					{
						float *wf_row = wf_tile.data() + static_cast<size_t>(iframe) * static_cast<size_t>(X_TILE);
						const RFLOAT df = doses[iframe];
						for (int xt = 0; xt < xlen; xt++)
						{
							const RFLOAT w = std::exp(-df * inv_Ne_tile[xt]);
							sum2_tile[xt] += w * w;
							wf_row[xt] = static_cast<float>(w);
						}
					}
				}

				for (int xt = 0; xt < xlen; xt++)
				{
					const RFLOAT s = std::sqrt(sum2_tile[xt]);
					if (std::isnan(s))
						has_nan.store(true, std::memory_order_relaxed);
					norm_tile[xt] = static_cast<float>(s);
				}

				// 3. Apply row-contiguous frame-outer (preserves exact stock *= wf; /= sf semantics)
				const size_t row_base = static_cast<size_t>(y) * static_cast<size_t>(nfx) + static_cast<size_t>(x0);
				for (int iframe = 0; iframe < n_frames; iframe++)
				{
					fComplex *frow = MULTIDIM_ARRAY(Fframes[iframe]) + row_base;
					const float *wf_row = wf_tile.data() + static_cast<size_t>(iframe) * static_cast<size_t>(X_TILE);
					for (int xt = 0; xt < xlen; xt++)
					{
						const float wf = wf_row[xt];
						const float sf = norm_tile[xt];
						frow[xt].real = (frow[xt].real * wf) / sf;
						frow[xt].imag = (frow[xt].imag * wf) / sf;
					}
				}
			}
		}
	}
	if (has_nan.load(std::memory_order_relaxed))
		REPORT_ERROR("MotioncorrRunner::doseWeighting: sum_weight_sq is NaN.");
}

// shiftx, shifty is relative to the (real space) image size
void MotioncorrRunner::shiftNonSquareImageInFourierTransform(MultidimArray<fComplex> &frame, RFLOAT shiftx, RFLOAT shifty) {
	const int nfx = XSIZE(frame), nfy = YSIZE(frame);
	const int nfy_half = nfy / 2;
	const RFLOAT twoPI = 2 * PI;

// Reduce calls to SINCOS from nfx * nfy to nfx + nfy
#define USE_TABLE
#ifdef USE_TABLE
	std::vector<RFLOAT> sinx(nfx), cosx(nfx), siny(nfy), cosy(nfy);
	for (int y = 0; y < nfy; y++) {
		int ly = y;
		if (y > nfy_half) ly = y - nfy;

		const RFLOAT phase_y = twoPI * ly * shifty;
		#ifdef RELION_SINGLE_PRECISION
		SINCOSF(phase_y, &siny[y], &cosy[y]);
		#else
		SINCOS(phase_y, &siny[y], &cosy[y]);
		#endif
	}
	for (int x = 0; x < nfx; x++) {
		const RFLOAT phase_x = twoPI * x * shiftx;
		#ifdef RELION_SINGLE_PRECISION
		SINCOSF(phase_x, &sinx[x], &cosx[x]);
		#else
		SINCOS(phase_x, &sinx[x], &cosx[x]);
		#endif
	}
#endif

	for (int y = 0; y < nfy; y++) {
#ifndef USE_TABLE
		int ly = y;
		if (y > nfy_half) ly = y - nfy;
#endif
		for (int x = 0; x < nfx; x++) {
			RFLOAT a, b, c, d, ac, bd, ab_cd;
#ifdef USE_TABLE
			b = sinx[x] * cosy[y] + cosx[x] * siny[y];
			a = cosx[x] * cosy[y] - sinx[x] * siny[y];
#else
			RFLOAT phase_shift = twoPI * (x * shiftx + ly * shifty);
			#ifdef RELION_SINGLE_PRECISION
			SINCOSF(phase_shift, &b, &a);
			#else
			SINCOS(phase_shift, &b, &a);
			#endif
#endif
			c = DIRECT_A2D_ELEM(frame, y, x).real;
			d = DIRECT_A2D_ELEM(frame, y, x).imag;
			ac = a * c;
			bd = b * d;
			ab_cd = (a + b) * (c + d); // (ab_cd-ac-bd = ad+bc : but needs 4 multiplications)
			DIRECT_A2D_ELEM(frame, y, x) = fComplex(ac - bd, ab_cd - ac - bd);
		}
	}
}

// Iwork is overwritten (uses cached AlignedFloatPlanCache2D with preserveInput=false)
void MotioncorrRunner::binNonSquareImage(Image<float> &Iwork, RFLOAT bin_factor) {
	const int nx = XSIZE(Iwork()), ny = YSIZE(Iwork());
	int new_nx = static_cast<int>(nx / bin_factor), new_ny = static_cast<int>(ny / bin_factor);
	if (new_nx % 2 != 0 || new_ny % 2 != 0) {
		// Do not adjust the size because it might lead to non-square pixels
		REPORT_ERROR("The dimensions of the image after binning must be even");
	}
#ifdef DEBUG_OWN
	std::cout << "Binning from X = " << nx << " Y = " << ny << " to X = " << new_nx << " Y = " << new_ny << std::endl;
#endif
	MultidimArray<fComplex> Fref(ny, nx / 2 + 1), Fbinned(new_ny, new_nx / 2 + 1);
	fftwf_plan p_r2c = relion_fftw::AlignedFloatPlanCache2D::getUnalignedR2C(ny, nx);
	relion_fftw::AlignedFloatPlanCache2D::executeR2C(
		p_r2c, MULTIDIM_ARRAY(Iwork()),
		reinterpret_cast<fftwf_complex*>(MULTIDIM_ARRAY(Fref)), ny, nx, true);

	cropInFourierSpace(Fref, Fbinned);
	Fref.clear();

	Iwork().resizeNoCp(1, 1, new_ny, new_nx);
	fftwf_plan p_c2r = relion_fftw::AlignedFloatPlanCache2D::getUnalignedC2R(new_ny, new_nx);
	relion_fftw::AlignedFloatPlanCache2D::executeC2R(
		p_c2r, reinterpret_cast<fftwf_complex*>(MULTIDIM_ARRAY(Fbinned)),
		MULTIDIM_ARRAY(Iwork()));
}

bool MotioncorrRunner::detectSerialEMDefectText(FileName fn_defect)
{
	std::ifstream f_defect(fn_defect);
	if (!f_defect.is_open())
		REPORT_ERROR("Failed to open a defect file: " + fn_defect);

	std::string line;
	bool ret = false;

	while (std::getline(f_defect, line))
	{
		if (line.find("CameraSize") != std::string::npos ||
		    line.find("RotationAndFlip") != std::string::npos ||
		    line.find("K2Type") != std::string::npos ||
		    line.find("Bad") != std::string::npos)
		{
			ret = true;
			break;
		}
	}

	f_defect.close();
	return ret;
}

void MotioncorrRunner::fillDefectMask(MultidimArray<bool> &bBad, FileName fn_defect, int n_threads)
{
	const int ny = YSIZE(bBad), nx = XSIZE(bBad);

	FileName ext = fn_defect.getExtension();
	if (ext == "txt")
	{
		// UCSF MotionCor2 style defect file (x y w h)
		std::ifstream f_defect(fn_defect);
		if (!f_defect.is_open())
			REPORT_ERROR("Failed to open a defect file: " + fn_defect);

		// TODO: error handling !!
		while (!f_defect.eof()) {
			int x, y, w, h;
			f_defect >> x >> y >> w >> h;
			for (int iy = y, ylim = y + h; iy < ylim; iy++)
			{
				if (iy < 0 || iy >= ny) continue;
				for (int ix = x, xlim = x + w; ix < xlim; ix++)
				{
					if (ix < 0 || ix >= nx) continue;
					DIRECT_A2D_ELEM(bBad, iy, ix) = true;
				}
			}
		}

		f_defect.close();
	}
	else
	{
		// Defect map
		Image<float> Idefect;
		Idefect.read(fn_defect);
		if (ny != YSIZE(Idefect()) || nx != XSIZE(Idefect()))
			REPORT_ERROR("The size of the defect map is not the same as that of the movie.");

		#pragma omp parallel for num_threads(n_threads)
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(bBad)
		{
			if (DIRECT_MULTIDIM_ELEM(Idefect(), n) != 0)
				DIRECT_MULTIDIM_ELEM(bBad, n) = true;
		}
	}
}
