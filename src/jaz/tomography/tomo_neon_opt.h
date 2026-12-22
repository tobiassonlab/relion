#ifndef RELION_TOMO_NEON_OPT_H
#define RELION_TOMO_NEON_OPT_H

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <omp.h>
#include <src/error.h>

namespace relion_tomo
{

inline int parseToggleEnv(const char* name, int default_val)
{
	const char* sp = std::getenv("RELION_STOCK_PARITY");
	if (sp && sp[0] != '\0' && std::atoi(sp) != 0)
		return 0;

	const char* val = std::getenv(name);
	if (!val || val[0] == '\0')
		return default_val;
	int parsed = std::atoi(val);
	if (parsed < 0) parsed = 0;
	if (parsed > 2) parsed = 2;
	return parsed;
}

// Wave 1: Cross-cutting Jaz tomography CPU/FFTW/I/O optimizations
// 0 = off (stock behavior), 1 = on (default), 2 = live self-check vs stock path
inline int cpuOptMode()
{
	static const int mode = parseToggleEnv("RELION_TOMO_CPU_OPT", 1);
	return mode;
}

// Category B upstream Stock RELION 5.1.1 math bug compatibility escape hatch
// 0 = bugs fixed (default), 1 = reproduce upstream Stock 5.1.1 math bugs for differential verification
inline bool stockBugCompat()
{
	static const bool compat = []() {
		const char* val = std::getenv("RELION_TOMO_STOCK_BUG_COMPAT");
		return (val && val[0] != '\0' && std::atoi(val) != 0);
	}();
	return compat;
}

// Wave 3/4 GPU runtime toggles (0 = force CPU fallback, 1 = GPU on when --gpu requested, 2 = live self-check vs CPU)
inline int reconPartGpuMode()
{
	static const int mode = parseToggleEnv("RELION_TOMO_RECON_PART_GPU", 1);
	return mode;
}

// Analytical dominant-axis plane-slab FP64 backprojection kernel for reconstruct_particle --gpu:
// 0 = force gather kernel, 1 = auto (plane-slab for boxSize >= 128, gather otherwise), 2 = always plane-slab
inline int reconPartPlaneMode()
{
	static const int mode = parseToggleEnv("RELION_TOMO_RECON_PART_PLANE", 1);
	return mode;
}

inline int reconTomoGpuMode()
{
	static const int mode = parseToggleEnv("RELION_TOMO_RECON_TOMO_GPU", 1);
	return mode;
}

inline int subtomoGpuMode()
{
	static const int mode = parseToggleEnv("RELION_TOMO_SUBTOMO_GPU", 1);
	return mode;
}

inline int ctfRefineGpuMode()
{
	static const int mode = parseToggleEnv("RELION_TOMO_CTF_GPU", 1);
	return mode;
}

inline int alignGpuMode()
{
	static const int mode = parseToggleEnv("RELION_TOMO_ALIGN_GPU", 1);
	return mode;
}

// OpenMP-safe self-check failure reporting:
// Never throws across an active OpenMP parallel boundary (which would call std::terminate()).
// When inside OpenMP, records the first failure atomically so checkPendingSelfCheckError()
// throws cleanly immediately after the parallel region exits.
struct SelfCheckErrorState
{
	std::atomic<bool> failed{false};
	std::mutex mu;
	std::string msg;
};

inline SelfCheckErrorState& selfCheckErrorState()
{
	static SelfCheckErrorState state;
	return state;
}

inline void reportSelfCheckFailure(const std::string& msg)
{
	if (!omp_in_parallel())
	{
		REPORT_ERROR_STR(msg);
	}
	SelfCheckErrorState& st = selfCheckErrorState();
	std::lock_guard<std::mutex> lk(st.mu);
	if (!st.failed.load(std::memory_order_relaxed))
	{
		st.msg = msg;
		st.failed.store(true, std::memory_order_release);
		std::cerr << "ERROR (deferred from OpenMP self-check): " << msg << std::endl;
	}
}

inline void checkPendingSelfCheckError()
{
	SelfCheckErrorState& st = selfCheckErrorState();
	if (st.failed.load(std::memory_order_acquire))
	{
		std::string err;
		{
			std::lock_guard<std::mutex> lk(st.mu);
			err = st.msg;
			st.msg.clear();
			st.failed.store(false, std::memory_order_release);
		}
		if (!err.empty())
		{
			REPORT_ERROR_STR(err);
		}
	}
}

} // namespace relion_tomo

#endif // RELION_TOMO_NEON_OPT_H
