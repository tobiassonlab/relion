// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef A2_BATCH_DRIVER_CUH_
#define A2_BATCH_DRIVER_CUH_
/*
 * A2/A0/A7/A9 staged batched global coarse scoring driver
 * (adapted from genisvalentin/relion relion-opt-v16, GPLv2;
 *  integrated with RELION-5 Neon dynamic 3-tier allocator, capped classStreams,
 *  savedFineEulers reuse, multi-GPU device-keyed cuBLASLt, and Version B guards).
 */
#include "src/acc/cuda/a2_batch.cuh"
#include "src/acc/cuda/e2_local_batch.cuh"
#include <unordered_map>

#if A2_COMPILED
#include "src/acc/cuda/e1_batched_fine.cuh"

namespace a2 {
inline int selectDevice(int dev)
{
	int prev = -1;
	HANDLE_ERROR(cudaGetDevice(&prev));
	if (dev >= 0 && dev != prev)
		HANDLE_ERROR(cudaSetDevice(dev));
	return prev;
}
inline void restoreDevice(int prev, int dev)
{
	if (dev >= 0 && prev >= 0 && dev != prev)
		HANDLE_ERROR(cudaSetDevice(prev));
}
} // namespace a2

void MlDeviceBundle::a2ReleaseCache()
{
	a2_2dReleaseCache();
	a2::BundleCache *bc = (a2::BundleCache *) a2cache;
	if (bc == NULL) return;
	const int prev = a2::selectDevice(device_id);
	HANDLE_ERROR(cudaDeviceSynchronize());
	for (size_t c = 0; c < bc->e.size(); c++)
	{
		if (bc->e[c].alloc != NULL)
		{
			allocator->free(bc->e[c].alloc);
			bc->e[c].alloc = NULL;
		}
	}
	delete bc;
	a2cache = NULL;
	a2::restoreDevice(prev, device_id);
}

void MlOptimiserCuda::a2ReleaseThread()
{
	a2::ThreadState *ts = (a2::ThreadState *) a2thread;
	if (ts == NULL) return;
	const int dev = ts->device >= 0 ? ts->device : device_id;
	const int prev = a2::selectDevice(dev);
	HANDLE_ERROR(cudaDeviceSynchronize());
	if (ts->dstats != nullptr)
	{
		unsigned long long h[4] = {0, 0, 0, 0};
		HANDLE_ERROR(cudaMemcpy(h, ts->dstats, sizeof(h), cudaMemcpyDeviceToHost));
		a2::stats().rescore_entries += h[0];
		a2::stats().rescore_overflow += h[1];
		a2::stats().rescore_entries_total += h[2];
		a2::stats().rescore_negative += h[3];
	}
	if (ts->lt != nullptr)
		cublasLtDestroy(ts->lt);
	if (ts->a0_hcnt != nullptr)
		cudaFreeHost(ts->a0_hcnt);
	if (ts->a0_ev != nullptr)
		cudaEventDestroy(ts->a0_ev);
	if (ts->h != nullptr)
	{
		cublasStatus_t s = cublasDestroy(ts->h);
		if (s != CUBLAS_STATUS_SUCCESS)
			std::fprintf(stderr, "A2: WARNING cublasDestroy returned status %d on device %d\n", (int)s, dev);
	}
	if (ts->ws != nullptr)
		ts->allocator->free(ts->ws);
	delete ts;
	a2thread = NULL;
	a2::restoreDevice(prev, dev);
}

namespace a2 {

static std::mutex g_create_mutex;
static std::atomic<int> g_log_alloc{0}, g_log_cublas{0}, g_log_ws{0}, g_log_mismatch{0}, g_log_geom{0};
static std::atomic<int> g_log_no_tf32{0};

// 3-tier runtime free-VRAM admission helper (single source of truth on CudaCustomAllocator):
//   Tier 0 (Abundant: avail >= 4 GiB && freePerThr >= 512 MiB): full A2/E2 batching (E1 fineTile <= kRing=4)
//   Tier 1 (Moderate-tight: 2 GiB <= avail < 4 GiB || 200 MiB <= freePerThr < 512 MiB):
//           cap A2 B <= 4, E2/E1 B <= 8 (E1 fineTile <= kRing=4)
//   Tier 2 (Very tight: avail < 2 GiB || freePerThr < 200 MiB):
//           targetB = 1 (bypass doBlock batch staging -> productionParticle)
inline int effectiveVramTier(const CudaCustomAllocator *alloc)
{
	return (alloc != nullptr) ? alloc->getVramAdmissionTier() : 0;
}

inline int effectiveBatchSize(const CudaCustomAllocator *alloc, int baseBatch, bool isLocalOrE1)
{
	const int tier = effectiveVramTier(alloc);
	if (tier >= 2)
		return 1;
	if (tier == 1)
		return std::min(baseBatch, isLocalOrE1 ? 8 : 4);
	return baseBatch;
}

inline BundleCache *bundleCache(MlDeviceBundle *bundle, int nr_classes)
{
	std::lock_guard<std::mutex> lk(g_create_mutex);
	if (bundle->a2cache == NULL)
	{
		BundleCache *bc = new BundleCache();
		bc->e.resize(nr_classes);
		bundle->a2cache = (void *) bc;
	}
	return (BundleCache *) bundle->a2cache;
}

struct GlobalPlanKey
{
	uint64_t m[9];
	bool operator==(const GlobalPlanKey &o) const
	{
		for (int i = 0; i < 9; i++)
			if (m[i] != o.m[i]) return false;
		return true;
	}
};

struct GlobalPlanKeyHash
{
	size_t operator()(const GlobalPlanKey &k) const
	{
		uint64_t h = 0x9e3779b97f4a7c15ull;
		for (int i = 0; i < 9; i++)
			h ^= e2::splitmix64Host(k.m[i] + (uint64_t)i * 0x517cc1b727220a95ull) + (h << 6) + (h >> 2);
		return (size_t)h;
	}
};

using GlobalPlanMap = std::unordered_map<GlobalPlanKey, std::unique_ptr<std::vector<AccProjectorPlan>>, GlobalPlanKeyHash>;

inline void destroyGlobalPlanMap(void *p)
{
	delete static_cast<GlobalPlanMap *>(p);
}

// Per-(bundle, L_mat) cached full-sphere coarse AccProjectorPlan vector for PRIOR_ROTTILT_PSI
// iterations where a particle searches all O_global = NrDirections() * NrPsiSamplings() orientations
// with strictly positive priors in canonical 0..N-1 order. Keyed by exact 9-element L_mat bits so
// multi-optics-group AFIS datasets sharing pixel size/mag share 1 plan instead of duplicating per OG.
template <class MlClass>
inline const std::vector<AccProjectorPlan> *getCachedFullGlobalPlans(
	MlClass *accMLO,
	int optics_group,
	OptimisationParamters &op,
	const SamplingParameters &sp)
{
	MlOptimiser *baseMLO = accMLO->baseMLO;
	const int nr_classes = baseMLO->mymodel.nr_classes;
	if (sp.iclass_min != 0 || sp.iclass_max != (unsigned long)(nr_classes - 1) || sp.nr_images != 1)
		return nullptr;

	const size_t n_dirs = (size_t)baseMLO->sampling.NrDirections();
	const size_t n_psis = (size_t)baseMLO->sampling.NrPsiSamplings();
	if (n_dirs == 0 || n_psis == 0)
		return nullptr;
	if (op.pointer_dir_nonzeroprior.size() != n_dirs || op.pointer_psi_nonzeroprior.size() != n_psis ||
	    op.directions_prior.size() != n_dirs || op.psi_prior.size() != n_psis)
		return nullptr;
	if (sp.idir_min != 0 || sp.idir_max + 1 != n_dirs || sp.ipsi_min != 0 || sp.ipsi_max + 1 != n_psis)
		return nullptr;
	for (size_t i = 0; i < n_dirs; i++)
		if (op.pointer_dir_nonzeroprior[i] != (int)i || !(op.directions_prior[i] > 0.))
			return nullptr;
	for (size_t i = 0; i < n_psis; i++)
		if (op.pointer_psi_nonzeroprior[i] != (int)i || !(op.psi_prior[i] > 0.))
			return nullptr;

	Matrix2D<RFLOAT> mag;
	mag.initIdentity(3);
	mag = baseMLO->mydata.obsModel.applyAnisoMag(mag, optics_group);
	mag = baseMLO->mydata.obsModel.applyScaleDifference(mag, optics_group, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);

	GlobalPlanKey pkey{};
	for (int i = 0; i < 9; i++)
	{
		double v = (double)mag.mdata[i];
		if (v == 0.0) v = 0.0; // canonicalize -0.0 -> +0.0
		uint64_t bits = 0;
		std::memcpy(&bits, &v, sizeof(bits));
		pkey.m[i] = bits;
	}

	BundleCache *bc = bundleCache(accMLO->bundle, nr_classes);
	std::lock_guard<std::mutex> lk(bc->m);
	if (bc->global_plans == nullptr)
	{
		bc->global_plans = static_cast<void *>(new GlobalPlanMap());
		bc->destroy_global_plans = &destroyGlobalPlanMap;
	}
	auto *gmap = static_cast<GlobalPlanMap *>(bc->global_plans);
	auto it = gmap->find(pkey);
	if (it != gmap->end())
		return it->second.get();

	const size_t o_global = n_dirs * n_psis;
	const size_t plan_bytes = o_global * (9 * sizeof(XFLOAT) + (size_t)nr_classes * sizeof(unsigned long) + 3 * sizeof(XFLOAT));
	if (accMLO->allocator != nullptr && !accMLO->allocator->canServe(plan_bytes, 4, keepFreeBytes() / 4))
		return nullptr;

	std::unique_ptr<std::vector<AccProjectorPlan>> plans(new std::vector<AccProjectorPlan>());
	plans->resize((size_t)nr_classes, (CudaCustomAllocator *)accMLO->getAllocator());
	Matrix2D<RFLOAT> MBL, MBR;
	if (!mag.isIdentity())
		MBL = mag;
	long shared_src_class = -1;
	for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
	{
		if (baseMLO->mymodel.pdf_class[iclass] > 0.)
		{
			const bool can_share = (shared_src_class >= 0 &&
					baseMLO->mymodel.pdf_direction[iclass] == baseMLO->mymodel.pdf_direction[shared_src_class]);
			if (can_share)
			{
				const unsigned long offset_io = (iclass - (unsigned long)shared_src_class) * sp.nr_dir * sp.nr_psi;
				(*plans)[iclass].setupSharingEulers(
						(*plans)[(unsigned long)shared_src_class],
						offset_io);
			}
			else
			{
				(*plans)[iclass].setup(
						baseMLO->sampling,
						op.directions_prior, op.psi_prior,
						op.pointer_dir_nonzeroprior, op.pointer_psi_nonzeroprior,
						NULL,
						baseMLO->mymodel.pdf_class, baseMLO->mymodel.pdf_direction,
						sp.nr_dir, sp.nr_psi,
						sp.idir_min, sp.idir_max,
						sp.ipsi_min, sp.ipsi_max,
						sp.itrans_min, sp.itrans_max,
						0, 1, iclass, true, !IS_NOT_INV,
						baseMLO->do_skip_align, baseMLO->do_skip_rotate,
						baseMLO->mymodel.orientational_prior_mode,
						MBL, MBR);
				if (shared_src_class < 0)
					shared_src_class = (long)iclass;
			}
		}
	}
	// Ensure eulers & iorientclasses are visible across all worker streams on this GPU
	HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
	const std::vector<AccProjectorPlan> *res = plans.get();
	(*gmap)[pkey] = std::move(plans);
	return res;
}

inline ThreadState *threadState(MlOptimiserCuda *inst)
{
	if (inst->a2thread == NULL)
	{
		ThreadState *ts = new ThreadState();
		ts->allocator = inst->allocator;
		HANDLE_ERROR(cudaGetDevice(&ts->device));
		inst->a2thread = (void *) ts;
		if (cublasCreate(&ts->h) != CUBLAS_STATUS_SUCCESS)
		{
			ts->h = nullptr;
			ts->failed = true;
		}
		else
		{
			const size_t wsBytes = (size_t)4 << 20;
			static const size_t wsKeep = (size_t) envInt("RELION_A2_WS_KEEP_FREE_MB", (int) (stageKeepFreeBytes() >> 20)) * (size_t) 1048576;
			ts->ws = inst->allocator->tryAlloc(wsBytes + 256, wsKeep);
			if (ts->ws == nullptr ||
					cublasSetStream(ts->h, cudaStreamPerThread) != CUBLAS_STATUS_SUCCESS ||
					cublasSetMathMode(ts->h, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS ||
					cublasSetWorkspace(ts->h, ts->ws->getPtr(), wsBytes) != CUBLAS_STATUS_SUCCESS)
				ts->failed = true;
			else
			{
				ts->dstats = reinterpret_cast<unsigned long long *>(ts->ws->getPtr() + wsBytes);
				HANDLE_ERROR(cudaMemsetAsync(ts->dstats, 0, 4 * sizeof(unsigned long long), cudaStreamPerThread));
				if (relion_cuda::allowsVoltaPaths(inst->bundle->compute_capability_major) &&
					a7::enabled() && cublasLtCreate(&ts->lt) != CUBLAS_STATUS_SUCCESS)
					ts->lt = nullptr;
			}
		}
		if (ts->failed)
			logOnce(g_log_cublas, "cuBLAS handle/workspace setup failed; using the production coarse kernel");
	}
	return (ThreadState *) inst->a2thread;
}

inline bool geometryOk(long O, long P, long N)
{
	return O > 0 && P > 0 && N > 0 &&
			(size_t)O * 2 * (size_t)P <= (size_t)INT_MAX &&
			(size_t)O * (size_t)N <= (size_t)INT_MAX &&
			(size_t)2 * P * (size_t)N <= (size_t)INT_MAX &&
			(size_t)O * (size_t)N <= (size_t)UINT_MAX;
}

inline bool keptPixels(const AccProjectorKernel &pk, long P, float lmin, float F, std::vector<int> &kept)
{
	kept.clear();
	const double s = (double)lmin - 1e-4 * (double)F;
	if (!(s > 0.) || !std::isfinite(s))
		return false;
	const double pad2 = (double)pk.padding_factor * (double)pk.padding_factor;
	const double lim = (double)pk.maxR2_padded + 1.;
	for (long p = 0; p < P; p++)
	{
		long x = p % pk.imgX;
		long y = p / pk.imgX;
		if (y > pk.maxR)
			y -= pk.imgY;
		if (pad2 * (double)(x * x + y * y) * s < lim)
			kept.push_back((int)p);
	}
	return true;
}

inline long kcheckBuild(MlOptimiserCuda *inst, int c, const ProjKey &key, const XFLOAT *d_eulers, AccProjectorKernel pk,
		const std::vector<int> &kmap, long kept, float lmin, float F)
{
	cudaStream_t st = cudaStreamPerThread;
	const int P = (int)key.P;
	unsigned int *d_f = nullptr;
	HANDLE_ERROR(cudaMalloc(&d_f, sizeof(unsigned int) * 2 * P));
	HANDLE_ERROR(cudaMemsetAsync(d_f, 0, sizeof(unsigned int) * 2 * P, st));
	const int pBlocks = (P + 127) / 128;
	const long chunk = std::max(1L, std::min((long)projChunk(), (long)(INT_MAX / pBlocks)));
	for (long o0 = 0; o0 < key.O; o0 += chunk)
	{
		const int nO = (int)std::min(chunk, key.O - o0);
		kcheck_kernel<<<(unsigned)((long)nO * pBlocks), 128, 0, st>>>(pk, d_eulers, d_f, o0, nO, P, pBlocks);
	}
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
	std::vector<unsigned int> f(2 * (size_t)P);
	HANDLE_ERROR(cudaMemcpyAsync(f.data(), d_f, sizeof(unsigned int) * 2 * P, cudaMemcpyDeviceToHost, st));
	HANDLE_ERROR(cudaStreamSynchronize(st));
	HANDLE_ERROR(cudaFree(d_f));
	long nzDims = 0, nzPix = 0, droppedNz = 0, keptZeroPix = 0, imZeroKept = 0;
	for (int p = 0; p < P; p++)
	{
		const bool nz = f[2 * p] || f[2 * p + 1];
		nzDims += (f[2 * p] != 0) + (f[2 * p + 1] != 0);
		nzPix += nz;
		if (kmap[p] < 0 && nz) droppedNz++;
		if (kmap[p] >= 0 && !nz) keptZeroPix++;
		if (kmap[p] >= 0 && f[2 * p] && !f[2 * p + 1]) imZeroKept++;
	}
	std::fprintf(stderr, "A2_KCHECK device=%d class=%d O=%ld P=%d dropped_nonzero=%ld\n",
			inst->device_id, c, key.O, P, droppedNz);
	stats().kcheck_builds++;
	stats().kcheck_dropped_nonzero += droppedNz;
	return droppedNz;
}

inline ProjEntry *getProj(MlOptimiserCuda *inst, int c, int nr_classes, const ProjKey &key, const XFLOAT *d_eulers,
		AccProjectorKernel pk, AccPtrFactory &ptrFactory)
{
	BundleCache *bc = bundleCache(inst->bundle, nr_classes);
	std::lock_guard<std::mutex> lk(bc->m);
	ProjEntry &e = bc->e[c];
	if (e.valid)
	{
		if (e.key == key) return &e;
		logOnce(g_log_mismatch, "orientation set / pixel table differs from the cached projection matrix; those particles use the production kernel");
		return nullptr;
	}
	if (e.failed) return nullptr;
	const int min_parts = minPartsPerGpu();
	if (min_parts > 0 && inst->baseMLO != nullptr && (size_t)key.O * (size_t)key.P > 8000000ULL)
	{
		MlOptimiser *b = inst->baseMLO;
		const long my_nr_particles = (b->subset_size > 0) ? b->subset_size : b->mydata.numberOfParticles();
		const long n_gpus = std::max<long>(1L, (long)b->gpuDevices.size());
		if (my_nr_particles / n_gpus < (long)min_parts)
		{
			e.failed = true;
			return nullptr;
		}
	}
	cudaStream_t st = cudaStreamPerThread;
	const int P = (int)key.P;

	std::vector<int> kept;
	float lmin = 0.f, F = 0.f;
	bool compact = false;
#ifndef PROJECTOR_NO_TEXTURES
	if (kcompactOn())
	{
		AccPtr<unsigned int> d_g = ptrFactory.make<unsigned int>((size_t)2);
		d_g.allAlloc();
		HANDLE_ERROR(cudaMemsetAsync(~d_g, 0xff, sizeof(unsigned int), st));
		HANDLE_ERROR(cudaMemsetAsync(~d_g + 1, 0, sizeof(unsigned int), st));
		euler_gram_kernel<<<64, 256, 0, st>>>(d_eulers, key.O, ~d_g);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		d_g.cpToHost();
		d_g.streamSync();
		unsigned int hg0 = d_g[0], hg1 = d_g[1];
		std::memcpy(&lmin, &hg0, sizeof(float));
		std::memcpy(&F, &hg1, sizeof(float));
		compact = keptPixels(pk, key.P, lmin, F, kept);
	}
#endif
	std::vector<int> kmap((size_t)P, -1);
	if (compact && kcheck())
	{
		for (size_t j = 0; j < kept.size(); j++) kmap[kept[j]] = (int)j;
		if (kcheckBuild(inst, c, key, d_eulers, pk, kmap, (long)kept.size(), lmin, F) != 0)
		{
			compact = false;
			std::fprintf(stderr, "A2: WARNING dropped pixels with nonzero projection (class %d); compaction disabled for this matrix\n", c);
		}
	}
	if (!compact)
	{
		kept.resize((size_t)P);
		for (int p = 0; p < P; p++) kept[p] = p;
	}
	const long nkept = (long)kept.size();
	const long Pk = compact ? ((nkept + 3) / 4) * 4 : (long)P;
	std::vector<int> idx((size_t)Pk, -1);
	std::fill(kmap.begin(), kmap.end(), -1);
	for (long j = 0; j < nkept; j++) { idx[j] = kept[j]; kmap[kept[j]] = (int)j; }

	auto al = [](size_t b) { return ((b + 255) / 256) * 256; };
	const size_t OPk = (size_t)key.O * (size_t)Pk;
	const size_t b_proj = al(OPk * sizeof(float2)), b_q = al(OPk * sizeof(XFLOAT)), b_idx = al((size_t)Pk * sizeof(int));
	const size_t bytes = b_proj + b_q + b_idx + al((size_t)P * sizeof(int));
	int nr_active_classes = 0;
	if (inst->baseMLO != nullptr)
	{
		for (int ic = 0; ic < nr_classes && ic < (int)inst->baseMLO->mymodel.pdf_class.size(); ic++)
			if (inst->baseMLO->mymodel.pdf_class[ic] > 0.)
				nr_active_classes++;
	}
	if (nr_active_classes < 1)
		nr_active_classes = std::max(1, nr_classes);
	const size_t avail = inst->allocator->getInitFreeBytes();
	const int n_thr = std::max(1, inst->allocator->getThreadHint());
	const size_t projKeepFree = std::max(keepFreeBytes(), (size_t)n_thr * ((size_t)128 << 20));
	const bool classBudgetOk = !(avail > 0 && avail < (4ULL << 30) &&
	                             bytes > avail / (size_t)(nr_active_classes + 1));
	e.alloc = classBudgetOk ? inst->allocator->tryAlloc(bytes, projKeepFree) : nullptr;
	if (e.alloc == nullptr)
	{
		e.failed = true;
		stats().proj_alloc_fail++;
		char msg[256];
		if (!classBudgetOk)
		{
			std::snprintf(msg, sizeof(msg),
					"projection matrix (%.1f MB) skipped by per-class VRAM cap (avail %.1f MB, %d active classes); using the production coarse kernel",
					bytes / 1e6, avail / 1e6, nr_active_classes);
		}
		else
		{
			std::snprintf(msg, sizeof(msg),
					"projection matrix allocation (%.1f MB, keep-free %.0f MB, allocator %.1f MB) failed; using the production coarse kernel",
					bytes / 1e6, projKeepFree / 1e6, inst->allocator->getTotalSize() / 1e6);
		}
		logOnce(g_log_alloc, msg);
		return nullptr;
	}
	e.proj = reinterpret_cast<float2 *>(e.alloc->getPtr());
	e.q = reinterpret_cast<XFLOAT *>(e.alloc->getPtr() + b_proj);
	e.idx = reinterpret_cast<int *>(e.alloc->getPtr() + b_proj + b_q);
	e.kmap = reinterpret_cast<int *>(e.alloc->getPtr() + b_proj + b_q + b_idx);
	e.Pk = Pk;
	e.kept = nkept;
	HANDLE_ERROR(cudaMemcpyAsync(e.idx, idx.data(), (size_t)Pk * sizeof(int), cudaMemcpyHostToDevice, st));
	HANDLE_ERROR(cudaMemcpyAsync(e.kmap, kmap.data(), (size_t)P * sizeof(int), cudaMemcpyHostToDevice, st));
	cudaEvent_t e0, e1;
	HANDLE_ERROR(cudaEventCreate(&e0));
	HANDLE_ERROR(cudaEventCreate(&e1));
	HANDLE_ERROR(cudaEventRecord(e0, st));
	const int pBlocks = (int)((Pk + 127) / 128);
	const long chunk = std::max(1L, std::min((long)projChunk(), (long)(INT_MAX / pBlocks)));
	int launches = 0;
	for (long o0 = 0; o0 < key.O; o0 += chunk, launches++)
	{
		const int nO = (int)std::min(chunk, key.O - o0);
		build_proj_kernel<<<(unsigned)((long)nO * pBlocks), 128, 0, st>>>(pk, d_eulers, e.idx, e.proj, e.q, o0, nO, (int)Pk, pBlocks);
	}
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
	HANDLE_ERROR(cudaEventRecord(e1, st));
	HANDLE_ERROR(cudaEventSynchronize(e1));
	float ms = 0.f;
	HANDLE_ERROR(cudaEventElapsedTime(&ms, e0, e1));
	HANDLE_ERROR(cudaEventDestroy(e0));
	HANDLE_ERROR(cudaEventDestroy(e1));
	e.bytes = bytes;
	e.build_ms = ms;
	e.key = key;
	e.valid = true;
	stats().proj_builds++;
	stats().proj_bytes += bytes;
	stats().proj_build_us += (unsigned long long)(ms * 1000.f);
	stats().proj_P_total += (unsigned long long)P;
	stats().proj_Pk_total += (unsigned long long)Pk;
	return &e;
}

struct Member
{
	unsigned long part_id_sorted;
	long int part_id;
	SamplingParameters sp;
	OptimisationParamters op;
	IndexedDataArray CoarsePassWeights;
	IndexedDataArray FinePassWeights;
	std::vector<IndexedDataArrayMask> FinePassClassMasks;
	ProjectionParams FineProjectionData;
	AccPtr<XFLOAT> Mweight;
	std::vector<AccProjectorPlan> projectorPlans;
	AccPtr<XFLOAT> allWeights, Fimg_, trans_xyz, corr_img, d2c_scratch;
	size_t d2c_per_class = 0;
	size_t d2c_slices = 0;
	unsigned long translation_num = 0, image_size = 0;
	unsigned long weightsPerPart = 0;
	size_t allWeights_size = 0;
	XFLOAT seed = 0;
	std::vector<size_t> classPos;
	std::vector<char> pending;
	std::vector<int> hashSlot;
	bool gemmCapable = false;
	bool usedGemm = false;
	bool usedV3 = false;

	Member(AccPtrFactory &ptrFactory, unsigned long part_id_sorted, long int part_id, unsigned nr_images, bool is_tomo,
			int nr_classes, CudaCustomAllocator *allocator):
		part_id_sorted(part_id_sorted), part_id(part_id),
		op(nr_images, part_id, is_tomo),
		CoarsePassWeights(ptrFactory),
		FinePassWeights(ptrFactory),
		FinePassClassMasks(std::vector<IndexedDataArrayMask>(nr_classes, ptrFactory)),
		FineProjectionData(nr_classes),
		Mweight(ptrFactory.make<XFLOAT>()),
		projectorPlans(0, allocator),
		allWeights(ptrFactory.make<XFLOAT>((size_t)0)),
		Fimg_(ptrFactory.make<XFLOAT>((size_t)0)),
		trans_xyz(ptrFactory.make<XFLOAT>((size_t)0)),
		corr_img(ptrFactory.make<XFLOAT>((size_t)0)),
		d2c_scratch(ptrFactory.make<XFLOAT>((size_t)0)),
		classPos(nr_classes, 0), pending(nr_classes, 0), hashSlot(nr_classes, -1)
	{}

	void releaseCoarseInputs()
	{
		d2c_scratch.freeIfSet();
		Fimg_.freeIfSet();
		trans_xyz.freeIfSet();
		corr_img.freeIfSet();
	}
};

template <class MlClass>
inline AccProjectorKernel makeProjKernel(MlClass *accMLO, Member &m, int iclass)
{
	return AccProjectorKernel::makeKernel(
			accMLO->bundle->projectors[iclass],
			m.op.local_Minvsigma2.xdim,
			m.op.local_Minvsigma2.ydim,
			m.op.local_Minvsigma2.zdim,
			m.op.local_Minvsigma2.xdim - 1);
}

inline bool ccIteration(const MlOptimiser *b) { return (b->iter == 1 && b->do_firstiter_cc) || b->do_always_cc; }

template <class MlClass>
void runProductionCoarse(MlClass *accMLO, Member &m, const std::vector<int> &classes)
{
	SamplingParameters &sp = m.sp;
	OptimisationParamters &op = m.op;
	const size_t trans_x_offset = 0, trans_y_offset = m.translation_num, trans_z_offset = 2 * (size_t)m.translation_num;
	const size_t img_re_offset = 0, img_im_offset = m.image_size;
	const size_t n_cstreams_avail = std::max<size_t>(1, accMLO->classStreams.size());
	const bool have_d2c_scratch = (m.d2c_scratch.getSize() > 0 && m.d2c_slices > 0);
	const size_t eff_streams = have_d2c_scratch ? std::min(n_cstreams_avail, m.d2c_slices) : n_cstreams_avail;
	DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->mainEvent, cudaStreamPerThread));
	const unsigned *d2c_act = nullptr;
	int d2c_act_n = 0;
	if (have_d2c_scratch)
	{
		const i93act::List *al = i93act::coarseList(op.local_Minvsigma2.data, (size_t) m.image_size,
				(size_t) op.local_Minvsigma2.xdim);
		if (al != nullptr)
		{
			d2c_act = al->d;
			d2c_act_n = al->n;
		}
	}
	uint16_t touched_mask = 0;
	for (int iclass : classes)
	{
		const unsigned sidx = (unsigned)((size_t)iclass % eff_streams);
		if (!(touched_mask & (1u << sidx)))
		{
			DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(accMLO->classStreams[sidx], accMLO->mainEvent, 0));
			touched_mask |= (uint16_t)(1u << sidx);
		}
		AccProjectorKernel projKernel = makeProjKernel(accMLO, m, iclass);
		XFLOAT *scr = have_d2c_scratch
				? (~m.d2c_scratch + m.d2c_per_class * (size_t)sidx)
				: nullptr;
		runDiff2KernelCoarse(
				projKernel,
				&(~m.trans_xyz)[trans_x_offset],
				&(~m.trans_xyz)[trans_y_offset],
				&(~m.trans_xyz)[trans_z_offset],
				~m.corr_img,
				&(~m.Fimg_)[img_re_offset],
				&(~m.Fimg_)[img_im_offset],
				~m.projectorPlans[iclass * sp.nr_images + 0].eulers,
				&(~m.allWeights)[m.classPos[iclass]],
				(XFLOAT) op.local_sqrtXi2[0],
				m.projectorPlans[iclass * sp.nr_images + 0].orientation_num,
				m.translation_num,
				m.image_size,
				accMLO->classStreams[sidx],
				ccIteration(accMLO->baseMLO),
				accMLO->dataIs3D,
				scr,
				d2c_act,
				d2c_act_n);
		m.pending[iclass] = 0;
		m.usedV3 = true;
		stats().class_slices_v3++;
	}
	for (unsigned s = 0; s < eff_streams; s++)
	{
		if (touched_mask & (1u << s))
		{
			DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->classEvents[s], accMLO->classStreams[s]));
			DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(cudaStreamPerThread, accMLO->classEvents[s], 0));
		}
	}
}

template <class MlClass>
void stageAPrepare(MlClass *myInstance, Member &m, int thread_id, AccPtrFactory ptrFactory, size_t &stageBytes, int &stageAllocs, bool single_d2c_slice = false)
{
	MlOptimiser *baseMLO = myInstance->baseMLO;
	MlClass *accMLO = myInstance;
	SamplingParameters &sp = m.sp;
	OptimisationParamters &op = m.op;
	const int ibody = 0;
	sp.nr_images = 1;
	if (baseMLO->mydata.is_3D)
		op.FstMulti.resize(sp.nr_images);

	sp.iclass_min = 0;
	sp.iclass_max = baseMLO->mymodel.nr_classes - 1;
	if (baseMLO->do_generate_seeds)
	{
		if (baseMLO->do_firstiter_cc && baseMLO->iter == 1)
		{
			sp.iclass_min = sp.iclass_max = 0;
		}
		else if ((baseMLO->do_firstiter_cc && baseMLO->iter == 2) ||
				(!baseMLO->do_firstiter_cc && baseMLO->iter == 1))
		{
			long int idx = m.part_id_sorted - baseMLO->exp_my_first_part_id;
			if (idx >= (long int)baseMLO->exp_random_class_some_particles.size())
				REPORT_ERROR("BUG: expectationOneParticle idx>random_class_some_particles.size()");
			sp.iclass_min = sp.iclass_max = baseMLO->exp_random_class_some_particles[idx];
		}
	}

	op.metadata_offset = (unsigned)(m.part_id_sorted - baseMLO->exp_my_first_part_id);

	getFourierTransformsAndCtfs<MlClass>(m.part_id, op, sp, baseMLO, myInstance, ptrFactory, ibody, NULL);

	sp.itrans_min = 0;
	sp.itrans_max = baseMLO->sampling.NrTranslationalSamplings() - 1;
	sp.idir_min = sp.ipsi_min = 0;
	sp.idir_max = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior) - 1;
	sp.ipsi_max = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior) - 1;

	op.significant_weight = -1.;

#ifdef TIMING
	if (thread_id == 0)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2_B);
#endif
	sp.current_oversampling = 0;
	sp.nr_dir = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior);
	sp.nr_psi = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
	sp.nr_trans = baseMLO->sampling.NrTranslationalSamplings();
	sp.nr_oversampled_rot = baseMLO->sampling.oversamplingFactorOrientations(sp.current_oversampling);
	sp.nr_oversampled_trans = baseMLO->sampling.oversamplingFactorTranslations(sp.current_oversampling);
#ifdef TIMING
	if (thread_id == 0)
		baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF2_B);
#endif
	op.min_diff2 = 0.;

	m.weightsPerPart = baseMLO->mymodel.nr_classes * sp.nr_dir * sp.nr_psi * sp.nr_trans * sp.nr_oversampled_rot * sp.nr_oversampled_trans;
	const bool needHostMweight = ccIteration(baseMLO);
	if (needHostMweight)
		op.Mweight.resizeNoCp(1, 1, 1, m.weightsPerPart);

#ifdef TIMING
	if (op.part_id == baseMLO->exp_my_first_part_id)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF1);
#endif
	CUSTOM_ALLOCATOR_REGION_NAME("DIFF_COARSE");

	std::vector<MultidimArray<Complex>> dummy;
	std::vector<std::vector<MultidimArray<Complex>>> dummy2;
	MultidimArray<RFLOAT> dummyRF;
	baseMLO->precalculateShiftedImagesCtfsAndInvSigma2s(false, false, op.part_id, sp.current_oversampling, op.metadata_offset,
			sp.itrans_min, sp.itrans_max, op.Fimg, dummy, op.Fctf, op.old_offset, dummy2, dummy2,
			op.local_Fctf, op.local_sqrtXi2, op.local_Minvsigma2, op.FstMulti, dummyRF);

	int optics_group = baseMLO->mydata.getOpticsGroup(op.part_id);

	if (accMLO->generateProjectionPlanOnTheFly)
	{
		const std::vector<AccProjectorPlan> *cached_full =
				(e2::gradResilient() > 0) ? getCachedFullGlobalPlans(accMLO, optics_group, op, sp) : nullptr;
		if (cached_full != nullptr)
		{
			m.projectorPlans = *cached_full;
		}
		else
		{
			m.projectorPlans.resize(baseMLO->mymodel.nr_classes * sp.nr_images, (CudaCustomAllocator *)accMLO->getAllocator());
			Matrix2D<RFLOAT> mag;
			mag.initIdentity(3);
			mag = baseMLO->mydata.obsModel.applyAnisoMag(mag, optics_group);
			mag = baseMLO->mydata.obsModel.applyScaleDifference(mag, optics_group, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);
			Matrix2D<RFLOAT> MBL, MBR;
			if (!mag.isIdentity())
				MBL = mag;
			long shared_src_class = -1;
			for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
			{
				if (baseMLO->mymodel.pdf_class[iclass] > 0.)
				{
					const bool can_share = (shared_src_class >= 0 &&
							baseMLO->mymodel.pdf_direction[iclass] == baseMLO->mymodel.pdf_direction[shared_src_class]);
					if (can_share)
					{
						const unsigned long offset_io = (iclass - (unsigned long)shared_src_class) * sp.nr_dir * sp.nr_psi;
						m.projectorPlans[iclass].setupSharingEulers(
								m.projectorPlans[(unsigned long)shared_src_class],
								offset_io);
					}
					else
					{
						m.projectorPlans[iclass].setup(
								baseMLO->sampling,
								op.directions_prior, op.psi_prior,
								op.pointer_dir_nonzeroprior, op.pointer_psi_nonzeroprior,
								NULL,
								baseMLO->mymodel.pdf_class, baseMLO->mymodel.pdf_direction,
								sp.nr_dir, sp.nr_psi,
								sp.idir_min, sp.idir_max,
								sp.ipsi_min, sp.ipsi_max,
								sp.itrans_min, sp.itrans_max,
								0, 1, iclass, true, !IS_NOT_INV,
								baseMLO->do_skip_align, baseMLO->do_skip_rotate,
								baseMLO->mymodel.orientational_prior_mode,
								MBL, MBR);
						if (shared_src_class < 0)
							shared_src_class = (long)iclass;
					}
				}
			}
		}
	}
	else
		m.projectorPlans = accMLO->bundle->coarseProjectionPlans;

	m.allWeights_size = 0;
	for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
		m.allWeights_size += m.projectorPlans[exp_iclass * sp.nr_images + 0].orientation_num * sp.nr_trans * sp.nr_oversampled_trans;

	m.translation_num = (sp.itrans_max - sp.itrans_min + 1) * sp.nr_oversampled_trans;
	m.image_size = op.local_Minvsigma2.nzyxdim;
	const size_t n_cstreams = std::max<size_t>(1, accMLO->classStreams.size());
	const size_t nr_active_classes = (size_t)(sp.iclass_max - sp.iclass_min + 1);
	if (!accMLO->dataIs3D && d2c_tiled::impl() > 0)
	{
		m.d2c_per_class = d2c_tiled::scratchFloats(m.translation_num, m.image_size);
		m.d2c_slices = single_d2c_slice ? 1 : std::min(nr_active_classes, n_cstreams);
	}

	const bool try_d10 = d10Eligible(baseMLO, accMLO, op, sp, 0);
	stageBytes = sizeof(XFLOAT) * ((try_d10 ? (size_t)0 : (size_t)m.weightsPerPart) + m.allWeights_size + 2 * (size_t)m.image_size + 3 * (size_t)m.translation_num +
			(size_t)m.image_size + m.d2c_per_class * m.d2c_slices);
	stageAllocs = try_d10 ? 5 : 6;
}

template <class MlClass>
void stageAAlloc(MlClass *myInstance, Member &m, int thread_id)
{
	MlOptimiser *baseMLO = myInstance->baseMLO;
	MlClass *accMLO = myInstance;
	SamplingParameters &sp = m.sp;
	OptimisationParamters &op = m.op;

	const bool try_d10 = d10Eligible(baseMLO, accMLO, op, sp, 0);
	if (!try_d10)
	{
		m.Mweight.setSize(m.weightsPerPart);
		if (ccIteration(baseMLO))
			m.Mweight.setHostPtr(op.Mweight.data);
		m.Mweight.deviceAlloc();
		deviceInitValue<XFLOAT>(m.Mweight, std::numeric_limits<XFLOAT>::lowest());
	}

	int optics_group = baseMLO->mydata.getOpticsGroup(op.part_id);
	long int group_id = baseMLO->mydata.getGroupId(op.part_id);
	RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(op.part_id);

	m.allWeights.setSize(m.allWeights_size);
	m.allWeights.accAlloc();
	deviceInitValue<XFLOAT>(m.allWeights, 0);

	const unsigned long translation_num = m.translation_num, image_size = m.image_size;

	size_t trans_x_offset = 0 * (size_t)translation_num;
	size_t trans_y_offset = 1 * (size_t)translation_num;
	size_t trans_z_offset = 2 * (size_t)translation_num;
	size_t img_re_offset = 0 * (size_t)image_size;
	size_t img_im_offset = 1 * (size_t)image_size;

	m.Fimg_.setSize((size_t)image_size * 2);
	m.trans_xyz.setSize((size_t)translation_num * 3);
	m.corr_img.setSize((size_t)image_size);
	m.Fimg_.allAlloc();
	m.trans_xyz.allAlloc();
	m.corr_img.allAlloc();

	if (m.d2c_per_class > 0 && m.d2c_slices > 0)
	{
		m.d2c_scratch.setSize(m.d2c_per_class * m.d2c_slices);
		m.d2c_scratch.deviceAlloc();
	}

	{
		const unsigned long img_id = 0;
		std::vector<RFLOAT> oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;
		for (long int itrans = 0; itrans < (long int)translation_num; itrans++)
		{
			baseMLO->sampling.getTranslationsInPixel(itrans, 0, my_pixel_size, oversampled_translations_x,
					oversampled_translations_y, oversampled_translations_z,
					(baseMLO->do_helical_refine) && (!baseMLO->ignore_helical_symmetry));

			RFLOAT xshift = oversampled_translations_x[0];
			RFLOAT yshift = oversampled_translations_y[0];
			RFLOAT zshift = accMLO->shiftsIs3D ? oversampled_translations_z[0] : 0.;

			m.trans_xyz[trans_x_offset + itrans] = -2 * PI * xshift / (double)baseMLO->image_full_size[optics_group];
			m.trans_xyz[trans_y_offset + itrans] = -2 * PI * yshift / (double)baseMLO->image_full_size[optics_group];
			m.trans_xyz[trans_z_offset + itrans] = -2 * PI * zshift / (double)baseMLO->image_full_size[optics_group];
		}

		XFLOAT scale_correction = baseMLO->do_scale_correction ? baseMLO->mymodel.scale_correction[group_id] : 1;

		const int exp_current_image_size = (baseMLO->strict_highres_exp > 0. || baseMLO->adaptive_oversampling > 0)
				? baseMLO->image_coarse_size[optics_group]
				: baseMLO->image_current_size[optics_group];
		XFLOAT *s10minv = h7s10PassMinv(accMLO, op, m.Fimg_, image_size, exp_current_image_size, optics_group);
		const bool s10host = (s10minv == NULL) || h7s10::checking();
		if (s10host)
			h7s10EnsureHost(op);

		MultidimArray<Complex> Fimg;
		if (s10host)
			windowFourierTransform(op.Fimg[img_id], Fimg, exp_current_image_size);

		for (unsigned long i = 0; s10host && i < image_size; i++)
		{
			XFLOAT pixel_correction = 1.0f / scale_correction;
			if (baseMLO->do_ctf_correction && fabs(op.local_Fctf[img_id].data[i]) > 1e-8)
			{
				if (baseMLO->refs_are_ctf_corrected)
					pixel_correction /= op.local_Fctf[img_id].data[i];
			}
			m.Fimg_[img_re_offset + i] = Fimg.data[i].real * pixel_correction;
			m.Fimg_[img_im_offset + i] = Fimg.data[i].imag * pixel_correction;
		}

		m.trans_xyz.cpToDevice();
		if (s10host)
			buildCorrImage(baseMLO, op, m.corr_img, img_id, group_id);
		if (s10minv != NULL)
			h7s10PassLaunch(baseMLO, accMLO, op, s10minv, m.Fimg_, m.corr_img, image_size, exp_current_image_size,
					group_id, scale_correction);
		else
		{
			m.Fimg_.cpToDevice();
			m.corr_img.cpToDevice();
		}

		if (ccIteration(baseMLO))
			m.seed = (XFLOAT)0;
		else
		{
			m.seed = (XFLOAT)(op.highres_Xi2_img[img_id] / 2.);
			AccUtilities::add<XFLOAT>(
				BLOCK_SIZE,
				m.allWeights.getStream(),
				(XFLOAT*)~m.allWeights,
				m.seed,
				m.allWeights.getSize()
			);
		}
	}

	std::vector<int> classes;
	for (unsigned long iclass = sp.iclass_min, allWeights_pos = 0; iclass <= sp.iclass_max; iclass++)
	{
		m.classPos[iclass] = allWeights_pos;
		if (m.projectorPlans[iclass * sp.nr_images + 0].orientation_num > 0)
		{
			m.pending[iclass] = 1;
			classes.push_back((int)iclass);
			allWeights_pos += m.projectorPlans[iclass * sp.nr_images + 0].orientation_num * translation_num;
		}
	}
	stats().members_total++;
	if (classes.size() > 1)
		stats().members_multiclass++;

	m.gemmCapable = m.d2c_scratch.getSize() > 0 && d2c_tiled::impl() == 1 && !d2c_tiled::dbgMode() && !d2c_tiled::checkMode();
	for (int iclass : classes)
		if (makeProjKernel(accMLO, m, iclass).mdlZ == 0)
			m.gemmCapable = false;
	if (!m.gemmCapable)
	{
		stats().fb_ineligible++;
		runProductionCoarse(accMLO, m, classes);
	}
}

static std::atomic<int> g_dump_count{0};
inline void dumpSlice(int iter, long part_id, int c, const XFLOAT *d_out, size_t n, cudaStream_t st)
{
	if (g_dump_count.fetch_add(1) >= dumpMax()) return;
	std::vector<XFLOAT> h(n);
	HANDLE_ERROR(cudaMemcpyAsync(h.data(), d_out, n * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
	HANDLE_ERROR(cudaStreamSynchronize(st));
	char fn[1024];
	std::snprintf(fn, sizeof(fn), "%s/it%03d_p%07ld_c%02d.f32", dumpDir(), iter, part_id, c);
	FILE *f = std::fopen(fn, "wb");
	if (f) { std::fwrite(h.data(), sizeof(XFLOAT), n, f); std::fclose(f); }
	else std::fprintf(stderr, "A2: WARNING cannot write %s\n", fn);
}

template <class MlClass>
void stageB(MlClass *accMLO, std::vector<std::unique_ptr<Member>> &M, AccPtrFactory ptrFactory)
{
	MlOptimiser *baseMLO = accMLO->baseMLO;
	const int nr_classes = baseMLO->mymodel.nr_classes;
	cudaStream_t st = cudaStreamPerThread;

	std::vector<const XFLOAT *> ptrs;
	std::vector<size_t> sizes;
	for (auto &mp : M)
	{
		Member &m = *mp;
		if (!m.gemmCapable) continue;
		for (int c = 0; c < nr_classes; c++)
		{
			if (!m.pending[c]) continue;
			AccProjectorPlan &pl = m.projectorPlans[c * m.sp.nr_images + 0];
			const XFLOAT *p = ~pl.eulers;
			size_t k = 0;
			for (; k < ptrs.size(); k++) if (ptrs[k] == p) break;
			if (k == ptrs.size()) { ptrs.push_back(p); sizes.push_back(pl.orientation_num * 9); }
			m.hashSlot[c] = (int)k;
		}
	}
	if (ptrs.empty()) return;
	AccPtr<unsigned long long> hashes = ptrFactory.make<unsigned long long>(ptrs.size());
	hashes.allAlloc();
	HANDLE_ERROR(cudaMemsetAsync(~hashes, 0, ptrs.size() * sizeof(unsigned long long), st));
	for (size_t k = 0; k < ptrs.size(); k++)
		hash_kernel<<<64, 256, 0, st>>>(ptrs[k], sizes[k], &(~hashes)[k]);
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
	hashes.cpToHost();
	hashes.streamSync();

	ThreadState *ts = threadState(accMLO);

	for (int c = 0; c < nr_classes; c++)
	{
		std::vector<Member *> group, fallback;
		for (auto &mp : M)
			if (mp->gemmCapable && mp->pending[c])
				group.push_back(mp.get());
		if (group.empty()) continue;

		auto keyOf = [&](Member &m) {
			ProjKey k;
			AccProjectorKernel pk = makeProjKernel(accMLO, m, c);
			k.O = (long)m.projectorPlans[c * m.sp.nr_images + 0].orientation_num;
			k.P = (long)m.image_size;
			k.imgX = pk.imgX; k.imgY = pk.imgY; k.maxR = pk.maxR; k.maxR2_padded = pk.maxR2_padded;
			std::memcpy(&k.padBits, &pk.padding_factor, sizeof(k.padBits));
			k.hash = hashes[m.hashSlot[c]];
			return k;
		};
		const ProjKey key = keyOf(*group[0]);
		std::vector<Member *> batch;
		for (Member *m : group)
		{
			if (keyOf(*m) == key && m->translation_num == group[0]->translation_num)
				batch.push_back(m);
			else
			{
				stats().fb_mismatch++;
				fallback.push_back(m);
			}
		}

		const int B = (int)batch.size();
		const long O = key.O, P = key.P, T = (long)group[0]->translation_num;
		const size_t N = (size_t)T * B;
		bool ok = B >= std::max(1, minGroup());
		if (!ok) stats().fb_small_group += batch.size();
		if (ok && !geometryOk(O, P, (long)N))
		{
			ok = false;
			stats().fb_geometry += batch.size();
			char msg[200];
			std::snprintf(msg, sizeof(msg), "unsupported batched geometry (O=%ld P=%ld N=%zu exceeds 32-bit cuBLAS/index limits); using the production coarse kernel", O, P, N);
			logOnce(g_log_geom, msg);
		}
		ProjEntry *pe = nullptr;
		if (ok && ts->failed) { ok = false; stats().fb_cublas += batch.size(); }
		if (ok)
		{
			pe = getProj(accMLO, c, nr_classes, key, ~group[0]->projectorPlans[c * group[0]->sp.nr_images + 0].eulers,
					makeProjKernel(accMLO, *group[0], c), ptrFactory);
			if (pe == nullptr) { ok = false; stats().fb_no_proj += batch.size(); }
		}

		Workspace ws;
		if (ok)
		{
			const bool cc = ccIteration(baseMLO);
			const bool rescore = rescoreOn() != 0 && !cc;
			const int cap = rescoreCap();
			const int computeMajor = accMLO->bundle->compute_capability_major;
			const bool likeTf32 = !cc && a0Tf32();
			const bool ccTf32 = cc && a9CcTf32();
			int tf = requestTf32(computeMajor, cc, rescore, B, likeTf32, ccTf32);
			if (computeMajor < 8 && requestTf32(8, cc, rescore, B, likeTf32, ccTf32))
				logOnce(g_log_no_tf32, "device does not support TF32; using the FP32 batched GEMM");
			if (tf && rescore)
			{
				if (ts->a0_pendingB > 0)
				{
					HANDLE_ERROR(cudaEventSynchronize(ts->a0_ev));
					int ovf = 0;
					for (int b = 0; b < ts->a0_pendingB; b++) ovf += ts->a0_hcnt[b] > (unsigned int)ts->a0_pendingCap;
					ts->a0_pendingB = 0;
					if (ovf >= 2) { ts->a0_fp32Left = a0FallbackBatches(); stats().a0_overflow_switches++; }
				}
				if (ts->a0_fp32Left > 0) { ts->a0_fp32Left--; tf = 0; stats().a0_fp32_policy++; }
				else if (ts->a0_hcnt == nullptr)
				{
					if (cudaMallocHost((void **)&ts->a0_hcnt, kA0MaxB * sizeof(unsigned int)) != cudaSuccess)
					{
						ts->a0_hcnt = nullptr; tf = 0;
						cudaGetLastError();
					}
					else if (cudaEventCreateWithFlags(&ts->a0_ev, cudaEventDisableTiming) != cudaSuccess)
					{
						cudaFreeHost(ts->a0_hcnt);
						ts->a0_hcnt = nullptr; ts->a0_ev = 0; tf = 0;
						cudaGetLastError();
					}
				}
			}
			auto al = [](size_t floats) { return ((floats + 63) / 64) * 64; };
			const long Pk = pe->Pk;
			const size_t f_rhs = al(2 * (size_t)Pk * N), f_w = al((size_t)Pk * B), f_X = al(N * O), f_R = al((size_t)B * O);
			const size_t f_I = al(N * (sizeof(double) / sizeof(XFLOAT)));
			const size_t f_u = rescore ? al(B) : 0, f_c = rescore ? al(B) : 0, f_l = rescore ? al((size_t)B * cap) : 0;
			if (!ws.get(accMLO->allocator, (f_rhs + f_w + f_X + f_R + f_I + f_u + f_c + f_l) * sizeof(XFLOAT), keepFreeBytes() / 4, st))
			{
				ok = false;
				stats().fb_workspace += batch.size();
				logOnce(g_log_ws, "batch workspace allocation failed; using the production coarse kernel for that block");
			}
			else
			{
				XFLOAT *base = ws.ptr<XFLOAT>();
				float2 *d_rhs = reinterpret_cast<float2 *>(base);
				XFLOAT *d_w = base + f_rhs;
				XFLOAT *d_X = d_w + f_w;
				XFLOAT *d_R = d_X + f_X;
				double *d_I = reinterpret_cast<double *>(d_R + f_R);
				unsigned int *d_u = rescore ? reinterpret_cast<unsigned int *>(d_R + f_R + f_I) : nullptr;
				unsigned int *d_cnt = rescore ? d_u + f_u : nullptr;
				unsigned int *d_list = rescore ? d_cnt + f_c : nullptr;
				for (int b = 0; b < B; b++)
				{
					Member &m = *batch[b];
					AccProjectorKernel pk = makeProjKernel(accMLO, m, c);
					// stageB runs classes sequentially on cudaStreamPerThread: reuse slice 0 of m.d2c_scratch
					XFLOAT *scr = ~m.d2c_scratch;
					d2c_tiled::prepare(scr, &(~m.trans_xyz)[0], &(~m.trans_xyz)[m.translation_num],
							&(~m.Fimg_)[0], &(~m.Fimg_)[m.image_size], ~m.corr_img, (int)T, (int)P, pk, st, false);
					const float2 *img_t = reinterpret_cast<const float2 *>(scr);
					const XFLOAT *fp = scr + 2 * (size_t)T * P + 2 * (size_t)P;
					build_rhs_kernel<<<(unsigned)((Pk + 127) / 128), 128, 0, st>>>(img_t, fp, pe->idx, d_rhs, d_w, (int)T, (int)Pk, b);
					if (!cc)
						image_norm_kernel<<<T, 256, 0, st>>>(img_t, d_I, (int)T, (int)P, b);
				}
				LAUNCH_HANDLE_ERROR(cudaGetLastError());
				const a7::Key k1{ts->device, (int)N, (int)O, (int)(2 * Pk), (int)(2 * Pk), (int)(2 * Pk), (int)N};
				const a7::Key k2{ts->device, B, (int)O, (int)Pk, (int)Pk, (int)Pk, B};
				const size_t a7ws = (size_t)4 << 20;
				auto a7gemm = [&](const a7::Key &k, const float *A, const float *Bm, float *C) {
					a7::Entry *en = nullptr, *ex = nullptr;
					const a7::Plan p = ts->lt == nullptr ? a7::Plan::Default : a7::plan(k, en, ex);
					switch (p)
					{
					case a7::Plan::Lt:
						return a7::gemmLt(ts->h, ts->lt, en, k, A, Bm, C, ts->ws->getPtr(), a7ws, st);
					case a7::Plan::Tune:
					case a7::Plan::Verify:
					{
						CudaCustomAllocator::Alloc *scr = ts->allocator->tryAlloc(((size_t)k.ldc * k.n + 1) * sizeof(float), keepFreeBytes());
						float *sp = scr ? reinterpret_cast<float *>(scr->getPtr()) : nullptr;
						cublasStatus_t s = (p == a7::Plan::Tune) ?
								a7::gemmTune(ts->h, ts->lt, en, ex, k, A, Bm, C, ts->ws->getPtr(), a7ws, st, sp) :
								a7::gemmVerify(ts->h, ts->lt, en, ex, k, A, Bm, C, ts->ws->getPtr(), a7ws, st, sp);
						if (scr) ts->allocator->deferFree(scr, st);
						return s;
					}
					default:
						a7::reg().callsDef += (ts->lt != nullptr);
						return a7::gemmDefault(ts->h, k, A, Bm, C);
					}
				};
				cublasStatus_t s1;
				if (tf)
				{
					const float one = 1.f, zero = 0.f;
					s1 = cublasGemmEx(ts->h, CUBLAS_OP_T, CUBLAS_OP_N, k1.m, k1.n, k1.k, &one, d_rhs, CUDA_R_32F, k1.lda,
							pe->proj, CUDA_R_32F, k1.ldb, &zero, d_X, CUDA_R_32F, k1.ldc, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT);
					stats().a0_tf32_gemms++;
				}
				else
					s1 = a7gemm(k1, reinterpret_cast<const float *>(d_rhs), reinterpret_cast<const float *>(pe->proj), d_X);
				cublasStatus_t s2 = (s1 == CUBLAS_STATUS_SUCCESS) ? a7gemm(k2, d_w, pe->q, d_R) : s1;
				if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS)
				{
					ok = false;
					stats().fb_cublas += batch.size();
					logOnce(g_log_cublas, "cublasGemmEx failed; using the production coarse kernel for that block");
				}
				else
				{
					const size_t OT = (size_t)O * T;
					const unsigned grid = (unsigned)((OT + 255) / 256);
					if (rescore)
					{
						HANDLE_ERROR(cudaMemsetAsync(d_u, 0xff, sizeof(unsigned int) * B, st));
						HANDLE_ERROR(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned int) * B, st));
					}
					for (int b = 0; b < B; b++)
					{
						Member &m = *batch[b];
						XFLOAT *out = &(~m.allWeights)[m.classPos[c]];
						if (cc)
							combine_cc_kernel<<<grid, 256, 0, st>>>(d_X, d_R, out, (int)O, (int)T, B, b, (XFLOAT)D2C_BLOCK_SIZE_REF3D);
						else
							combine_kernel<<<grid, 256, 0, st>>>(d_X, d_R, d_I, out, (int)O, (int)T, B, b, (int)Pk, m.seed, d_u, tf);
						if (rescore)
						{
							const XFLOAT *scr = ~m.d2c_scratch;
							const float2 *img_t = reinterpret_cast<const float2 *>(scr);
							const XFLOAT *fp = scr + 2 * (size_t)T * P + 2 * (size_t)P;
							rescore_select_kernel<<<grid, 256, 0, st>>>(d_R, d_I, out, (int)O, (int)T, B, b, (int)Pk, m.seed,
									tf ? std::max(rescoreWindow(), a0Window()) : rescoreWindow(), d_u, d_cnt, d_list, cap, ts->dstats, tf);
							rescore_kernel<<<128, 256, 0, st>>>(pe->proj, pe->kmap, (int)Pk, img_t, fp, out, (int)O, (int)T, (int)P, b, m.seed,
									d_cnt, d_list, cap, ts->dstats);
						}
						if (dumpDir())
							dumpSlice(baseMLO->iter, m.part_id, c, out, (size_t)O * T, st);
						m.pending[c] = 0;
						m.usedGemm = true;
					}
					if (cc)
					{
						stats().a9_cc_groups++;
						if (tf) stats().a9_cc_tf32++;
					}
					if (tf && rescore)
					{
						HANDLE_ERROR(cudaMemcpyAsync(ts->a0_hcnt, d_cnt, sizeof(unsigned int) * B, cudaMemcpyDeviceToHost, st));
						HANDLE_ERROR(cudaEventRecord(ts->a0_ev, st));
						ts->a0_pendingB = B;
						ts->a0_pendingCap = cap;
						ts->e2_pending_scored = 0;
					}
					LAUNCH_HANDLE_ERROR(cudaGetLastError());
					// RELION_E2_GRAD_RESILIENT=2: live self-check when global A2 handles effective-global PRIOR_ROTTILT_PSI
					if (e2::gradResilient() == 2 && !cc && baseMLO->mymodel.orientational_prior_mode != NOPRIOR && B > 0)
					{
						static std::atomic<unsigned long long> gr_stageb_chk{0};
						if ((gr_stageb_chk.fetch_add(1, std::memory_order_relaxed) & 15ULL) == 0ULL)
						{
							Member &m = *batch[0];
							const size_t otb = (size_t)O * (size_t)T;
							std::vector<XFLOAT> h_a2(otb), h_ref(otb);
							XFLOAT *out = &(~m.allWeights)[m.classPos[c]];
							HANDLE_ERROR(cudaMemcpyAsync(h_a2.data(), out, otb * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
							HANDLE_ERROR(cudaStreamSynchronize(st));
							const bool saved_usedV3 = m.usedV3;
							const unsigned char saved_pending = m.pending[c];
							AccPtr<XFLOAT> c_slice(m.allWeights, m.classPos[c], otb);
							deviceInitValue<XFLOAT>(c_slice, m.seed);
							runProductionCoarse(accMLO, m, std::vector<int>(1, c));
							stats().class_slices_v3.fetch_sub(1, std::memory_order_relaxed);
							m.usedV3 = saved_usedV3;
							m.pending[c] = saved_pending;
							HANDLE_ERROR(cudaMemcpyAsync(h_ref.data(), out, otb * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
							HANDLE_ERROR(cudaStreamSynchronize(st));
							double min_ref = std::numeric_limits<double>::infinity();
							for (size_t i = 0; i < otb; i++)
								if (std::isfinite((double)h_ref[i]) && (double)h_ref[i] < min_ref) min_ref = (double)h_ref[i];
							if (std::isfinite(min_ref))
							{
								const double cut = min_ref + 25.0;
								for (size_t i = 0; i < otb; i++)
								{
									if ((double)h_ref[i] <= cut || (double)h_a2[i] <= cut)
									{
										const double diff = std::fabs((double)h_a2[i] - (double)h_ref[i]);
										const double tol = 1e-3 * std::max(1.0, std::fabs((double)h_ref[i]));
										if (diff > tol)
											REPORT_ERROR("RELION_E2_GRAD_RESILIENT=2 self-check mismatch in global-prior stageB vs d2c_tiled");
									}
								}
							}
							HANDLE_ERROR(cudaMemcpyAsync(out, h_a2.data(), otb * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
							HANDLE_ERROR(cudaStreamSynchronize(st));
						}
					}
					stats().groups++;
					stats().gemm_calls += 2;
					stats().class_slices_gemm += B;
				}
			}
		}
		if (!ok)
			for (Member *m : batch) fallback.push_back(m);
		for (Member *m : fallback)
			runProductionCoarse(accMLO, *m, std::vector<int>(1, c));
	}
}

template <class MlClass>
void stageC(MlClass *myInstance, Member &m, int thread_id, AccPtrFactory ptrFactory)
{
	MlOptimiser *baseMLO = myInstance->baseMLO;
	MlClass *accMLO = myInstance;
	SamplingParameters &sp = m.sp;
	OptimisationParamters &op = m.op;
	const int ibody = 0;
	const bool try_d10 = d10Eligible(baseMLO, accMLO, op, sp, ibody);
	d10cand::SparseCoarseResult d10_res;
	bool d10_used = false;
	if (try_d10)
	{
		std::vector<d10cand::ClassSlice> d10_slices;
		for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
		{
			const size_t onum = m.projectorPlans[iclass * sp.nr_images + 0].orientation_num;
			if (onum > 0)
			{
				d10_slices.push_back({
					~m.projectorPlans[iclass * sp.nr_images + 0].iorientclasses,
					&(~m.allWeights)[m.classPos[iclass]],
					onum,
					(uint32_t)iclass
				});
			}
		}
		AccPtr<XFLOAT> d10_pdf_ori, d10_pdf_off;
		AccPtr<bool>   d10_pdf_ori_z, d10_pdf_off_z;
		d10BuildCoarsePriors(op, sp, baseMLO, accMLO, ptrFactory, d10_pdf_ori, d10_pdf_ori_z, d10_pdf_off, d10_pdf_off_z);
		d10_res = d10cand::runCoarseSparse(
			d10_slices, (size_t)sp.nr_dir, (size_t)sp.nr_psi, (size_t)sp.nr_trans,
			(uint32_t)sp.iclass_min, d10_pdf_ori, d10_pdf_ori_z, d10_pdf_off, d10_pdf_off_z,
			(double)baseMLO->adaptive_fraction, baseMLO->maximum_significants, ptrFactory);
		if (d10_res.ok && d10cand::mode() == 1)
		{
			op.min_diff2 = (RFLOAT)d10_res.min_diff2;
			op.sum_weight = (RFLOAT)d10_res.sum_weight;
			op.significant_weight = (RFLOAT)d10_res.significant_weight;
			op.max_weight = (XFLOAT)d10_res.max_weight;
			op.max_index.coarseIdx = d10_res.max_coarse_idx;
			if (baseMLO->mymodel.nr_bodies == 1)
				DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NR_SIGN) = (RFLOAT)d10_res.nr_significant;
			m.allWeights.freeIfSet();
#ifdef TIMING
			if (op.part_id == baseMLO->exp_my_first_part_id)
				baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF1);
#endif
			d10_used = true;
		}
	}
	if (!d10_used)
	{
		if (m.Mweight.getDevicePtr() == nullptr)
		{
			m.Mweight.setSize(m.weightsPerPart);
			if (ccIteration(baseMLO))
				m.Mweight.setHostPtr(op.Mweight.data);
			m.Mweight.deviceAlloc();
			deviceInitValue<XFLOAT>(m.Mweight, std::numeric_limits<XFLOAT>::lowest());
		}
		const size_t n_cstreams = std::max<size_t>(1, accMLO->classStreams.size());
		DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->mainEvent, cudaStreamPerThread));
		uint16_t touched_mask = 0;
		for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
		{
			if (m.projectorPlans[iclass * sp.nr_images + 0].orientation_num > 0)
			{
				const unsigned sidx = (unsigned)(iclass % n_cstreams);
				if (!(touched_mask & (1u << sidx)))
				{
					DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(accMLO->classStreams[sidx], accMLO->mainEvent, 0));
					touched_mask |= (uint16_t)(1u << sidx);
				}
				mapAllWeightsToMweights(
						~m.projectorPlans[iclass * sp.nr_images + 0].iorientclasses,
						&(~m.allWeights)[m.classPos[iclass]],
						&(~m.Mweight)[0],
						m.projectorPlans[iclass * sp.nr_images + 0].orientation_num,
						m.translation_num,
						accMLO->classStreams[sidx]
						);
			}
		}
		for (unsigned s = 0; s < n_cstreams; s++)
		{
			if (touched_mask & (1u << s))
			{
				DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->classEvents[s], accMLO->classStreams[s]));
				DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(cudaStreamPerThread, accMLO->classEvents[s], 0));
			}
		}
		op.min_diff2 = AccUtilities::getMinOnDevice<XFLOAT>(m.allWeights);
		m.allWeights.freeIfSet();
#ifdef TIMING
		if (op.part_id == baseMLO->exp_my_first_part_id)
			baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF1);
#endif
		convertAllSquaredDifferencesToWeights<MlClass>(0, op, sp, baseMLO, myInstance, m.CoarsePassWeights, m.FinePassClassMasks, m.Mweight, ptrFactory, ibody);
		m.Mweight.freeDeviceIfSet();
		if (try_d10 && d10_res.ok && d10cand::mode() == 2)
		{
			std::vector<d10cand::CandPair> dense_pairs;
			const size_t n_ori = (size_t)sp.nr_dir * (size_t)sp.nr_psi;
			for (unsigned long c = sp.iclass_min; c <= sp.iclass_max; c++)
				for (size_t o = 0; o < n_ori; o++)
				{
					const size_t ioc = (size_t)c * n_ori + o;
					const bool *row = op.Mcoarse_significant.data + ioc * (size_t)sp.nr_trans;
					for (size_t t = 0; t < (size_t)sp.nr_trans; t++)
						if (row[t]) dense_pairs.push_back({(uint32_t)ioc, (uint32_t)t});
				}
			if (dense_pairs != d10_res.sig_pairs)
				REPORT_ERROR("RELION_D10_SPARSE_CAND=2 self-check (A2 stageC): sparse significant set differs from dense");
		}
	}

	// Preserve Neon's savedFineEulers reuse across getAllSquaredDifferencesFine -> storeWeightedSums
	AccPtrBundle savedFineEulers(ptrFactory.makeBundle());
	std::vector<size_t> savedFineEulerOffsets(baseMLO->mymodel.nr_classes, 0);
	bool haveSavedFineEulers = false;
	{
		const int ipass = 1;
#ifdef TIMING
		if (thread_id == 0)
			baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2_B);
#endif
		sp.current_oversampling = baseMLO->adaptive_oversampling;
		sp.nr_dir = (baseMLO->do_skip_align || baseMLO->do_skip_rotate) ? 1 : baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior);
		sp.nr_psi = (baseMLO->do_skip_align || baseMLO->do_skip_rotate) ? 1 : baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
		sp.nr_trans = (baseMLO->do_skip_align) ? 1 : baseMLO->sampling.NrTranslationalSamplings();
		sp.nr_oversampled_rot = baseMLO->sampling.oversamplingFactorOrientations(sp.current_oversampling);
		sp.nr_oversampled_trans = baseMLO->sampling.oversamplingFactorTranslations(sp.current_oversampling);
#ifdef TIMING
		if (thread_id == 0)
			baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF2_B);
#endif
		op.min_diff2 = 0.;
#ifdef TIMING
		if (thread_id == 0)
			baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2_D);
#endif
		m.FineProjectionData.orientationNumAllClasses = 0;
		size_t dataSize = 0;
		if (d10_used)
		{
			d10GenerateProjectionSetupFineSparse(d10_res.sig_pairs, op, sp, baseMLO, m.FineProjectionData);
			dataSize = d10_res.sig_pairs.size() * (size_t)sp.nr_oversampled_rot * (size_t)sp.nr_oversampled_trans;
		}
		else
		{
			for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
			{
				if (exp_iclass > 0)
					m.FineProjectionData.class_idx[exp_iclass] = m.FineProjectionData.rots.size();
				m.FineProjectionData.class_entries[exp_iclass] = 0;
				m.FineProjectionData.orientationNumAllClasses += generateProjectionSetupFine(
						op, sp, baseMLO, exp_iclass, m.FineProjectionData);
			}
			dataSize = m.FineProjectionData.orientationNumAllClasses * sp.nr_trans * sp.nr_oversampled_trans;
		}
		m.FinePassWeights.setDataSize(dataSize);
		m.FinePassWeights.dual_alloc_all();
#ifdef TIMING
		if (thread_id == 0)
			baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF2_D);
#endif
		getAllSquaredDifferencesFine<MlClass>(ipass, op, sp, baseMLO, myInstance, m.FinePassWeights, m.FinePassClassMasks, m.FineProjectionData, ptrFactory, ibody,
				&savedFineEulers, &savedFineEulerOffsets, &haveSavedFineEulers
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
				, NULL
#endif
				, d10_used ? &d10_res.sig_pairs : nullptr);
		AccPtr<XFLOAT> Mweight = ptrFactory.make<XFLOAT>();
		convertAllSquaredDifferencesToWeights<MlClass>(ipass, op, sp, baseMLO, myInstance, m.FinePassWeights, m.FinePassClassMasks, Mweight, ptrFactory, ibody);
	}
#ifdef TIMING
	if (thread_id == 0)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2_E);
#endif
	sp.current_image_size = baseMLO->mymodel.current_size;
	AccPtrBundle bundleSWS(ptrFactory.makeBundle());
	bundleSWS.setSize(2 * (m.FineProjectionData.orientationNumAllClasses) * sizeof(unsigned long));
	bundleSWS.allAlloc();
#ifdef TIMING
	if (thread_id == 0)
		baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF2_E);
#endif
	storeWeightedSums<MlClass>(op, sp, baseMLO, myInstance, m.FinePassWeights, m.FineProjectionData, m.FinePassClassMasks, ptrFactory, ibody, bundleSWS,
			haveSavedFineEulers ? &savedFineEulers : NULL, haveSavedFineEulers ? &savedFineEulerOffsets : NULL, haveSavedFineEulers);
	m.FinePassWeights.dual_free_all();
}

template <class MlClass>
inline void productionParticle(MlClass *inst, size_t ipart, int thread_id)
{
	MlOptimiser *baseMLO = inst->baseMLO;
#ifdef TIMING
	if (thread_id == 0)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2_A);
#endif
	AccPtrFactory ptrFactory(inst->allocator, cudaStreamPerThread);
	accDoExpectationOneParticle<MlClass>(inst, baseMLO->exp_my_first_part_id + ipart, thread_id, ptrFactory);
}

template <class MlClass>
inline bool globalBlockEligible(MlClass *inst)
{
	MlOptimiser *b = inst->baseMLO;
	const bool effective_global_prior =
			(b->mymodel.orientational_prior_mode == NOPRIOR) ||
			(e2::gradResilient() > 0 &&
			 b->mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI &&
			 b->mymodel.sigma2_rot <= 0. && b->mymodel.sigma2_tilt <= 0. && b->mymodel.sigma2_psi <= 0. &&
			 !b->sampling.isRelax);
	return batchSize() > 1 && (!ccIteration(b) || a9CcBatch()) && b->mymodel.nr_bodies == 1 && inst->refIs3D && !inst->dataIs3D && b->mymodel.data_dim == 2 &&
			effective_global_prior && !b->mydata.is_tomo && !b->do_helical_refine &&
			!b->do_skip_align && !b->do_skip_rotate && !b->do_only_sample_tilt &&
#ifdef RELION_PPS_EXP
			!b->shouldUseDeepJointPPS() &&
#endif
			d2c_tiled::impl() == 1 && !d2c_tiled::dbgMode() && !d2c_tiled::checkMode();
}

inline long coarsePixelsMin(const MlOptimiser *b)
{
	const std::vector<int> &sizes = (b->strict_highres_exp > 0. || b->adaptive_oversampling > 0)
			? b->image_coarse_size
			: b->image_current_size;
	long min_p = 0;
	for (size_t og = 0; og < sizes.size(); og++)
	{
		const long sz = (long)sizes[og];
		if (sz <= 0) continue;
		const long p = (sz / 2 + 1) * sz;
		if (min_p == 0 || p < min_p) min_p = p;
	}
	return min_p;
}

inline bool coarsePixelsUniform(const MlOptimiser *b, long &out_p)
{
	const std::vector<int> &sizes = (b->strict_highres_exp > 0. || b->adaptive_oversampling > 0)
			? b->image_coarse_size
			: b->image_current_size;
	long ref_p = 0;
	for (size_t og = 0; og < sizes.size(); og++)
	{
		const long sz = (long)sizes[og];
		if (sz <= 0) continue;
		const long p = (sz / 2 + 1) * sz;
		if (ref_p == 0) ref_p = p;
		else if (p != ref_p) return false;
	}
	out_p = ref_p;
	return ref_p > 0;
}

template <class MlClass>
inline bool e2LocalEligible(MlClass *inst)
{
	MlOptimiser *b = inst->baseMLO;
	return e2::mode() > 0 &&
			(e2::mode() == 2 || (coarsePixelsMin(b) <= e2::maxP() &&
			                     (relion_cuda::allowsTf32(inst->bundle->compute_capability_major) || e2::allowFp32() ||
			                      (e2::gradResilient() > 0 && b->do_grad)))) &&
			!ccIteration(b) && b->mymodel.nr_bodies == 1 && inst->refIs3D && !inst->dataIs3D && b->mymodel.data_dim == 2 &&
			b->mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI &&
			b->mymodel.sigma2_rot > 0. && b->mymodel.sigma2_tilt > 0. && b->mymodel.sigma2_psi > 0. &&
			!b->sampling.isRelax && b->sampling.healpix_order >= 3 &&
			!b->mydata.is_tomo && !b->do_helical_refine &&
			!b->do_skip_align && !b->do_skip_rotate && !b->do_only_sample_tilt &&
#ifdef RELION_PPS_EXP
			!b->shouldUseDeepJointPPS() &&
#endif
			d2c_tiled::impl() == 1 && !d2c_tiled::dbgMode() && !d2c_tiled::checkMode();
}

template <class MlClass>
inline bool blockEligible(MlClass *inst)
{
	return globalBlockEligible(inst) || e2LocalEligible(inst);
}

template <class MlClass>
void stageB_local_e2(MlClass *accMLO, std::vector<std::unique_ptr<Member>> &M, AccPtrFactory ptrFactory)
{
	MlOptimiser *baseMLO = accMLO->baseMLO;
	const int nr_classes = baseMLO->mymodel.nr_classes;
	cudaStream_t st = cudaStreamPerThread;
	ThreadState *ts = threadState(accMLO);

	// Precompute shared random_perturbation matrix R (constant across entire E-step iteration)
	Matrix2D<RFLOAT> R_mat;
	R_mat.initIdentity(3);
	bool doR = false;
	if (ABS(baseMLO->sampling.random_perturbation) > 0.)
	{
		const RFLOAT myperturb = baseMLO->sampling.random_perturbation * baseMLO->sampling.getAngularSampling();
		Euler_angles2matrix(myperturb, myperturb, myperturb, R_mat);
		doR = true;
	}

	for (int c = 0; c < nr_classes; c++)
	{
		std::vector<Member *> group, fallback;
		for (auto &mp : M)
			if (mp->gemmCapable && mp->pending[c])
				group.push_back(mp.get());
		if (group.empty()) continue;

		// Filter homogeneous sub-batch matching (L_mat anisoMag/scale, translation_num, image_size, pk geometry)
		// and exact orientation_num == pointer_dir.size() * pointer_psi.size().
		// Matching on exact L_mat (instead of strict og == og0) allows multi-optics-group AFIS datasets
		// (20-60 beam-tilt groups sharing pixel size/mag) to batch seamlessly even when shuffled.
		const int og0 = baseMLO->mydata.getOpticsGroup(group[0]->op.part_id);
		auto buildLMat = [&](int og) {
			Matrix2D<RFLOAT> lm;
			lm.initIdentity(3);
			lm = baseMLO->mydata.obsModel.applyAnisoMag(lm, og);
			lm = baseMLO->mydata.obsModel.applyScaleDifference(lm, og, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);
			return lm;
		};
		const Matrix2D<RFLOAT> L_mat0 = buildLMat(og0);
		auto sameLMat = [&](int og) {
			if (og == og0) return true;
			const Matrix2D<RFLOAT> lm = buildLMat(og);
			for (int i = 0; i < 9; i++)
				if (lm.mdata[i] != L_mat0.mdata[i])
					return false;
			return true;
		};
		const AccProjectorKernel pk0 = makeProjKernel(accMLO, *group[0], c);
		unsigned int padBits0 = 0;
		std::memcpy(&padBits0, &pk0.padding_factor, sizeof(padBits0));

		std::vector<Member *> batch;
		for (Member *m : group)
		{
			const int og = baseMLO->mydata.getOpticsGroup(m->op.part_id);
			const AccProjectorKernel pk = makeProjKernel(accMLO, *m, c);
			unsigned int padBits = 0;
			std::memcpy(&padBits, &pk.padding_factor, sizeof(padBits));
			const size_t expected_ob = m->op.pointer_dir_nonzeroprior.size() * m->op.pointer_psi_nonzeroprior.size();
			const size_t plan_ob = (size_t)m->projectorPlans[c * m->sp.nr_images + 0].orientation_num;
			if (sameLMat(og) && m->translation_num == group[0]->translation_num && m->image_size == group[0]->image_size &&
			    pk.imgX == pk0.imgX && pk.imgY == pk0.imgY && pk.maxR == pk0.maxR &&
			    pk.maxR2_padded == pk0.maxR2_padded && padBits == padBits0 &&
			    expected_ob > 0 && plan_ob == expected_ob)
			{
				batch.push_back(m);
			}
			else
			{
				stats().fb_mismatch++;
				fallback.push_back(m);
			}
		}

		const long P = (long)group[0]->image_size;
		const long T = (long)group[0]->translation_num;
		const bool e2_force = (e2::mode() == 2);
		const int grad_resilient_mode = e2::gradResilient();
		const bool grad_resilient = (grad_resilient_mode > 0);
		const bool rescore = (rescoreOn() != 0);
		const int computeMajor = accMLO->bundle->compute_capability_major;

		// Drain any pending E2 rescore count event and update per-(iter, P) adaptive circuit breaker
		if (ts->a0_pendingB > 0 && ts->e2_pending_scored > 0)
		{
			HANDLE_ERROR(cudaEventSynchronize(ts->a0_ev));
			unsigned long long sum_cnt = 0;
			int ovf = 0;
			for (int b = 0; b < ts->a0_pendingB; b++)
			{
				sum_cnt += (unsigned long long)ts->a0_hcnt[b];
				ovf += ts->a0_hcnt[b] > (unsigned int)ts->a0_pendingCap;
			}
			ts->a0_pendingB = 0;
			if (ts->e2_probe_iter == baseMLO->iter && ts->e2_probe_P == P)
			{
				ts->e2_probe_scored += ts->e2_pending_scored;
				ts->e2_probe_rescored += sum_cnt;
				ts->e2_probe_batches++;
				const double resc_frac = (ts->e2_probe_scored > 0)
						? ((double)ts->e2_probe_rescored / (double)ts->e2_probe_scored) : 0.0;
				if (ts->e2_pending_was_tf)
				{
					const bool trig_ovf = (ovf >= 2);
					const bool trig_frac = (!e2_force && ts->e2_probe_batches >= 4 && ts->e2_probe_scored > 0 &&
					                        resc_frac > (double)e2::maxRescoreFrac());
					if (trig_ovf)
						stats().a0_overflow_switches++;
					if (trig_ovf || trig_frac)
					{
						if (grad_resilient)
						{
							// Smoothly switch to FP32 batched E2 GEMM instead of killing E2 for the entire iteration
							ts->e2_iter_fp32 = true;
							ts->e2_probe_scored = 0;
							ts->e2_probe_rescored = 0;
							ts->e2_probe_batches = 0;
						}
						else if (!e2_force)
						{
							ts->e2_iter_disabled = true;
						}
					}
				}
				else
				{
					// Monitoring FP32 batched E2 probe batches: disable only if even FP32 rescore is excessive
					if (ovf >= 2 || (!e2_force && ts->e2_probe_batches >= 4 && ts->e2_probe_scored > 0 &&
					                 resc_frac > 2.0 * (double)e2::maxRescoreFrac()))
					{
						if (!e2_force) ts->e2_iter_disabled = true;
					}
				}
			}
			ts->e2_pending_scored = 0;
		}
		if (ts->e2_probe_iter != baseMLO->iter || ts->e2_probe_P != P)
		{
			ts->e2_probe_iter = baseMLO->iter;
			ts->e2_probe_P = P;
			ts->e2_probe_scored = 0;
			ts->e2_probe_rescored = 0;
			ts->e2_probe_batches = 0;
			ts->e2_iter_disabled = false;
			ts->e2_iter_fp32 = false;
			ts->e2_pending_was_tf = false;
		}

		// Resilient Global-Cache Fast Route:
		// If a sub-batch of members in this PRIOR_ROTTILT_PSI iteration searches ALL O_global orientations
		// (e.g. unseen VDAM particles or wide-sigma particles), route them to persistent getProj() cache
		// with exact prior-aware combine/rescore instead of rebuilding O_u per batch or falling back to d2c_tiled.
		if (grad_resilient && !ts->failed && !batch.empty())
		{
			const size_t O_global = (size_t)baseMLO->sampling.NrDirections() * (size_t)baseMLO->sampling.NrPsiSamplings();
			if (O_global > 0)
			{
				std::vector<Member *> full_batch, local_batch;
				for (Member *m : batch)
				{
					const size_t plan_ob = (size_t)m->projectorPlans[c * m->sp.nr_images + 0].orientation_num;
					if (plan_ob == O_global) full_batch.push_back(m);
					else                     local_batch.push_back(m);
				}
				if (full_batch.size() >= (size_t)std::max(1, minGroup()))
				{
					// Hash Euler buffers of full_batch members to verify bit-exact key match before getProj()
					const int Bf = (int)full_batch.size();
					AccPtr<unsigned long long> fhashes = ptrFactory.make<unsigned long long>((size_t)Bf);
					fhashes.allAlloc();
					HANDLE_ERROR(cudaMemsetAsync(~fhashes, 0, (size_t)Bf * sizeof(unsigned long long), st));
					for (int b = 0; b < Bf; b++)
					{
						AccProjectorPlan &pl = full_batch[(size_t)b]->projectorPlans[c * full_batch[(size_t)b]->sp.nr_images + 0];
						hash_kernel<<<64, 256, 0, st>>>(~pl.eulers, pl.orientation_num * 9, &(~fhashes)[b]);
					}
					LAUNCH_HANDLE_ERROR(cudaGetLastError());
					fhashes.cpToHost();
					fhashes.streamSync();

					ProjKey key0;
					key0.O = (long)O_global; key0.P = P;
					key0.imgX = pk0.imgX; key0.imgY = pk0.imgY; key0.maxR = pk0.maxR;
					key0.maxR2_padded = pk0.maxR2_padded; key0.padBits = padBits0;
					key0.hash = fhashes[0];

					std::vector<Member *> fb_matched;
					for (int b = 0; b < Bf; b++)
					{
						if (fhashes[b] == key0.hash) fb_matched.push_back(full_batch[(size_t)b]);
						else                         fallback.push_back(full_batch[(size_t)b]);
					}

					const int Bg = (int)fb_matched.size();
					const size_t Ng = (size_t)T * (size_t)Bg;
					bool gok = (Bg >= std::max(1, minGroup())) && geometryOk((long)O_global, P, (long)Ng);
					ProjEntry *pe = nullptr;
					if (gok)
					{
						pe = getProj(accMLO, c, nr_classes, key0,
								~fb_matched[0]->projectorPlans[c * fb_matched[0]->sp.nr_images + 0].eulers,
								pk0, ptrFactory);
						if (pe == nullptr || !geometryOk((long)O_global, pe->Pk, (long)Ng))
						{
							gok = false;
							stats().fb_no_proj += fb_matched.size();
						}
					}
					if (gok)
					{
						const int cap = rescoreCap();
						const int tf_g_avail = requestTf32(computeMajor, false, rescore, Bg, a0Tf32(), false);
						int tf_g = ts->e2_iter_fp32 ? 0 : tf_g_avail;
						if (ts->e2_iter_fp32 && tf_g_avail != 0)
							stats().a0_fp32_policy++;
						const bool monitor_g = rescore && (tf_g != 0 || (ts->e2_iter_fp32 && ts->e2_probe_batches < 4));
						if (monitor_g)
						{
							if (ts->a0_pendingB > 0)
							{
								HANDLE_ERROR(cudaEventSynchronize(ts->a0_ev));
								ts->a0_pendingB = 0;
								ts->e2_pending_scored = 0;
							}
							if (ts->a0_hcnt == nullptr)
							{
								if (cudaMallocHost((void **)&ts->a0_hcnt, kA0MaxB * sizeof(unsigned int)) != cudaSuccess)
								{
									ts->a0_hcnt = nullptr; tf_g = 0; cudaGetLastError();
								}
								else if (cudaEventCreateWithFlags(&ts->a0_ev, cudaEventDisableTiming) != cudaSuccess)
								{
									cudaFreeHost(ts->a0_hcnt); ts->a0_hcnt = nullptr; ts->a0_ev = 0; tf_g = 0; cudaGetLastError();
								}
							}
						}
						const long Pk = pe->Pk;
						const size_t sum_Ob_g = (size_t)Bg * O_global;
						auto alB = [](size_t bytes) { return ((bytes + 255) / 256) * 256; };
						const size_t b_rhs  = alB(sizeof(XFLOAT) * 2 * (size_t)Pk * Ng);
						const size_t b_w    = alB(sizeof(XFLOAT) * (size_t)Pk * (size_t)Bg);
						const size_t b_X    = alB(sizeof(XFLOAT) * Ng * O_global);
						const size_t b_R    = alB(sizeof(XFLOAT) * (size_t)Bg * O_global);
						const size_t b_I    = alB(sizeof(double) * Ng);
						const size_t b_ooff = alB(sizeof(uint32_t) * (size_t)(Bg + 1));
						const size_t b_nlo  = alB(sizeof(float) * sum_Ob_g);
						const size_t b_nlt  = alB(sizeof(float) * Ng);
						const size_t b_seed = alB(sizeof(XFLOAT) * (size_t)Bg);
						const size_t b_win  = alB(sizeof(float) * (size_t)Bg);
						const size_t b_ub   = alB(sizeof(float) * (size_t)Bg);
						const size_t b_outs = alB(sizeof(XFLOAT *) * (size_t)Bg);
						const size_t b_imgt = alB(sizeof(const float2 *) * (size_t)Bg);
						const size_t b_fps  = alB(sizeof(const XFLOAT *) * (size_t)Bg);
						const size_t b_cnt  = rescore ? alB(sizeof(unsigned int) * (size_t)Bg) : 0;
						const size_t b_list = rescore ? alB(sizeof(unsigned int) * (size_t)Bg * (size_t)cap) : 0;
						const size_t total_ws = b_rhs + b_w + b_X + b_R + b_I + b_ooff + b_nlo + b_nlt +
						                        b_seed + b_win + b_ub + b_outs + b_imgt + b_fps + b_cnt + b_list;
						Workspace ws_g;
						if (!ws_g.get(accMLO->allocator, total_ws, keepFreeBytes() / 4, st))
						{
							gok = false;
							stats().fb_workspace += fb_matched.size();
						}
						if (gok)
						{
							unsigned char *cur = ws_g.ptr<unsigned char>();
							auto take = [&](size_t bytes) -> unsigned char * { unsigned char *p = cur; cur += bytes; return p; };
							float2        *d_rhs  = reinterpret_cast<float2 *>(take(b_rhs));
							XFLOAT        *d_w    = reinterpret_cast<XFLOAT *>(take(b_w));
							XFLOAT        *d_X    = reinterpret_cast<XFLOAT *>(take(b_X));
							XFLOAT        *d_R    = reinterpret_cast<XFLOAT *>(take(b_R));
							double        *d_I    = reinterpret_cast<double *>(take(b_I));
							uint32_t      *d_ooff = reinterpret_cast<uint32_t *>(take(b_ooff));
							float         *d_nlo  = reinterpret_cast<float *>(take(b_nlo));
							float         *d_nlt  = reinterpret_cast<float *>(take(b_nlt));
							XFLOAT        *d_seed = reinterpret_cast<XFLOAT *>(take(b_seed));
							float         *d_win  = reinterpret_cast<float *>(take(b_win));
							float         *d_ub   = reinterpret_cast<float *>(take(b_ub));
							XFLOAT       **d_outs = reinterpret_cast<XFLOAT **>(take(b_outs));
							const float2 **d_imgt = reinterpret_cast<const float2 **>(take(b_imgt));
							const XFLOAT **d_fps  = reinterpret_cast<const XFLOAT **>(take(b_fps));
							unsigned int  *d_cnt  = rescore ? reinterpret_cast<unsigned int *>(take(b_cnt)) : nullptr;
							unsigned int  *d_list = rescore ? reinterpret_cast<unsigned int *>(take(b_list)) : nullptr;

							std::vector<uint32_t> h_ooff((size_t)(Bg + 1), 0u);
							std::vector<XFLOAT> h_seeds((size_t)Bg);
							std::vector<float>  h_wins((size_t)Bg, tf_g ? std::max(rescoreWindow(), a0Window()) : rescoreWindow());
							std::vector<float>  h_ubs((size_t)Bg, INFINITY);
							std::vector<float>  h_nl_ori(sum_Ob_g, 0.0f);
							std::vector<float>  h_nl_off(Ng, 0.0f);
							std::vector<XFLOAT *> h_outs((size_t)Bg);
							std::vector<const float2 *> h_imgts((size_t)Bg);
							std::vector<const XFLOAT *> h_fps((size_t)Bg);

							for (int b = 0; b < Bg; b++)
							{
								h_ooff[(size_t)b + 1] = (uint32_t)((size_t)(b + 1) * O_global);
								Member &m = *fb_matched[(size_t)b];
								XFLOAT *scr = ~m.d2c_scratch;
								d2c_tiled::prepare(scr, &(~m.trans_xyz)[0], &(~m.trans_xyz)[m.translation_num],
										&(~m.Fimg_)[0], &(~m.Fimg_)[m.image_size], ~m.corr_img, (int)T, (int)P, pk0, st, false);
								const float2 *img_t = reinterpret_cast<const float2 *>(scr);
								const XFLOAT *fp = scr + 2 * (size_t)T * (size_t)P + 2 * (size_t)P;
								build_rhs_kernel<<<(unsigned)((Pk + 127) / 128), 128, 0, st>>>(img_t, fp, pe->idx, d_rhs, d_w, (int)T, (int)Pk, b);
								image_norm_kernel<<<(unsigned)T, 256, 0, st>>>(img_t, d_I, (int)T, (int)P, b);

								const size_t off_b = (size_t)b * O_global;
								const auto &dp = m.op.directions_prior;
								const auto &pp = m.op.psi_prior;
								const size_t nd = m.op.pointer_dir_nonzeroprior.size();
								const size_t np = m.op.pointer_psi_nonzeroprior.size();
								if (dp.size() >= nd && pp.size() >= np)
								{
									for (size_t id = 0; id < nd; id++)
									{
										const double dval = dp[id];
										for (size_t ip = 0; ip < np; ip++)
										{
											const double p = dval * pp[ip];
											h_nl_ori[off_b + id * np + ip] =
													(p > 0.0 && std::isfinite(p)) ? (float)(-std::log(p)) : INFINITY;
										}
									}
								}
								{
									const double sx2 = (baseMLO->offset_range_x > 0.)
											? ((double)baseMLO->offset_range_x * (double)baseMLO->offset_range_x / 9.0)
											: (double)baseMLO->mymodel.sigma2_offset;
									const double sy2 = (baseMLO->offset_range_y > 0.)
											? ((double)baseMLO->offset_range_y * (double)baseMLO->offset_range_y / 9.0)
											: (double)baseMLO->mymodel.sigma2_offset;
									const double ps = (double)baseMLO->mydata.getImagePixelSize(m.op.part_id);
									const double ox = (double)XX(m.op.old_offset);
									const double oy = (double)YY(m.op.old_offset);
									const double px_pr = (double)XX(m.op.prior);
									const double py_pr = (double)YY(m.op.prior);
									if (sx2 >= 0.0001 && sy2 > 1e-12)
									{
										const double inv_2sx2 = 0.5 / sx2;
										const double inv_2sy2 = 0.5 / sy2;
										const double ps2 = ps * ps;
										for (long it = 0; it < T; it++)
										{
											const double dx = ox + (double)baseMLO->sampling.translations_x[it] - px_pr;
											const double dy = oy + (double)baseMLO->sampling.translations_y[it] - py_pr;
											const double nl = (dx * dx * inv_2sx2 + dy * dy * inv_2sy2) * ps2;
											h_nl_off[(size_t)b * (size_t)T + (size_t)it] = std::isfinite(nl) ? (float)nl : INFINITY;
										}
									}
								}
								h_seeds[(size_t)b] = m.seed;
								h_outs[(size_t)b]  = &(~m.allWeights)[m.classPos[c]];
								h_imgts[(size_t)b] = img_t;
								h_fps[(size_t)b]   = fp;
							}

							HANDLE_ERROR(cudaMemcpyAsync(d_ooff, h_ooff.data(),   sizeof(uint32_t) * (size_t)(Bg + 1), cudaMemcpyHostToDevice, st));
							HANDLE_ERROR(cudaMemcpyAsync(d_nlo,  h_nl_ori.data(), sizeof(float) * sum_Ob_g, cudaMemcpyHostToDevice, st));
							HANDLE_ERROR(cudaMemcpyAsync(d_nlt,  h_nl_off.data(), sizeof(float) * Ng, cudaMemcpyHostToDevice, st));
							HANDLE_ERROR(cudaMemcpyAsync(d_seed, h_seeds.data(),  sizeof(XFLOAT) * (size_t)Bg, cudaMemcpyHostToDevice, st));
							HANDLE_ERROR(cudaMemcpyAsync(d_win,  h_wins.data(),   sizeof(float) * (size_t)Bg, cudaMemcpyHostToDevice, st));
							HANDLE_ERROR(cudaMemcpyAsync(d_ub,   h_ubs.data(),    sizeof(float) * (size_t)Bg, cudaMemcpyHostToDevice, st));
							HANDLE_ERROR(cudaMemcpyAsync(d_outs, h_outs.data(),   sizeof(XFLOAT *) * (size_t)Bg, cudaMemcpyHostToDevice, st));
							HANDLE_ERROR(cudaMemcpyAsync(d_imgt, h_imgts.data(),  sizeof(const float2 *) * (size_t)Bg, cudaMemcpyHostToDevice, st));
							HANDLE_ERROR(cudaMemcpyAsync(d_fps,  h_fps.data(),    sizeof(const XFLOAT *) * (size_t)Bg, cudaMemcpyHostToDevice, st));

							const float one = 1.f, zero = 0.f;
							cublasStatus_t gs = cublasGemmEx(ts->h, CUBLAS_OP_T, CUBLAS_OP_N,
									(int)Ng, (int)O_global, (int)(2 * Pk),
									&one, d_rhs, CUDA_R_32F, (int)(2 * Pk),
									pe->proj, CUDA_R_32F, (int)(2 * Pk),
									&zero, d_X, CUDA_R_32F, (int)Ng,
									tf_g ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
							if (tf_g && gs == CUBLAS_STATUS_SUCCESS) stats().a0_tf32_gemms++;
							if (gs == CUBLAS_STATUS_SUCCESS)
								gs = cublasGemmEx(ts->h, CUBLAS_OP_T, CUBLAS_OP_N,
										Bg, (int)O_global, (int)Pk,
										&one, d_w, CUDA_R_32F, (int)Pk,
										pe->q, CUDA_R_32F, (int)Pk,
										&zero, d_R, CUDA_R_32F, Bg,
										CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
							if (gs != CUBLAS_STATUS_SUCCESS)
							{
								gok = false;
								stats().fb_cublas += fb_matched.size();
							}
							else
							{
								const size_t OT_g = O_global * (size_t)T;
								const unsigned gx = (unsigned)std::max<size_t>(1, std::min<size_t>((OT_g + 255) / 256, 256));
								e2::e2_combine_gather_kernel<<<dim3(gx, (unsigned)Bg), 256, 0, st>>>(
										d_X, d_R, d_I, nullptr, d_ooff, d_nlo, d_nlt, d_seed, d_outs,
										Bg, (int)T, (int)Pk, tf_g, rescore ? d_ub : nullptr);
								if (rescore)
								{
									HANDLE_ERROR(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned int) * (size_t)Bg, st));
									e2::e2_rescore_select_gather_kernel<<<dim3(gx, (unsigned)Bg), 256, 0, st>>>(
											d_R, d_I, nullptr, d_ooff, d_nlo, d_nlt, d_seed, d_outs, d_ub, d_win,
											Bg, (int)T, (int)Pk, tf_g, cap, d_cnt, d_list, ts->dstats);
									e2::e2_rescore_gather_kernel<<<dim3(64, (unsigned)Bg), 256, 0, st>>>(
											pe->proj, pe->kmap, (int)Pk, d_imgt, d_fps, nullptr, d_ooff, d_seed, d_outs,
											d_cnt, d_list, Bg, (int)T, (int)P, cap, ts->dstats);
									e2::e2_full_rescore_gather_kernel<<<dim3(64, (unsigned)Bg), 256, 0, st>>>(
											pe->proj, pe->kmap, (int)Pk, d_imgt, d_fps, nullptr, d_ooff, d_seed, d_outs,
											d_cnt, Bg, (int)T, (int)P, cap, ts->dstats);
								}
								if (monitor_g && ts->a0_hcnt != nullptr && ts->a0_ev != nullptr)
								{
									HANDLE_ERROR(cudaMemcpyAsync(ts->a0_hcnt, d_cnt, sizeof(unsigned int) * (size_t)Bg, cudaMemcpyDeviceToHost, st));
									HANDLE_ERROR(cudaEventRecord(ts->a0_ev, st));
									ts->a0_pendingB = Bg;
									ts->a0_pendingCap = cap;
									ts->e2_pending_scored = (unsigned long long)sum_Ob_g * (unsigned long long)T;
									ts->e2_pending_was_tf = (tf_g != 0);
								}
								LAUNCH_HANDLE_ERROR(cudaGetLastError());

								if (e2::mode() == 2 || grad_resilient_mode == 2)
								{
									static std::atomic<unsigned long long> e2_gchk_ctr{0};
									if ((e2_gchk_ctr.fetch_add(1, std::memory_order_relaxed) & 15ULL) == 0ULL)
									{
										Member &m = *fb_matched[0];
										std::vector<XFLOAT> h_e2(OT_g), h_ref(OT_g);
										XFLOAT *out = &(~m.allWeights)[m.classPos[c]];
										HANDLE_ERROR(cudaMemcpyAsync(h_e2.data(), out, OT_g * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
										HANDLE_ERROR(cudaStreamSynchronize(st));
										const bool saved_usedV3 = m.usedV3;
										const unsigned char saved_pending = m.pending[c];
										AccPtr<XFLOAT> c_slice(m.allWeights, m.classPos[c], OT_g);
										deviceInitValue<XFLOAT>(c_slice, m.seed);
										runProductionCoarse(accMLO, m, std::vector<int>(1, c));
										stats().class_slices_v3.fetch_sub(1, std::memory_order_relaxed);
										m.usedV3 = saved_usedV3;
										m.pending[c] = saved_pending;
										HANDLE_ERROR(cudaMemcpyAsync(h_ref.data(), out, OT_g * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
										HANDLE_ERROR(cudaStreamSynchronize(st));
										double min_E_ref = std::numeric_limits<double>::infinity();
										for (size_t o_b = 0; o_b < O_global; o_b++)
										{
											const float nl_o = h_nl_ori[o_b];
											if (!std::isfinite(nl_o)) continue;
											for (long t = 0; t < T; t++)
											{
												const float nl_t = h_nl_off[(size_t)t];
												if (!std::isfinite(nl_t)) continue;
												const double E = (double)h_ref[o_b * (size_t)T + (size_t)t] + (double)nl_o + (double)nl_t;
												if (E < min_E_ref) min_E_ref = E;
											}
										}
										if (std::isfinite(min_E_ref))
										{
											const double check_cut = min_E_ref + 25.0;
											for (size_t o_b = 0; o_b < O_global; o_b++)
											{
												const float nl_o = h_nl_ori[o_b];
												if (!std::isfinite(nl_o)) continue;
												for (long t = 0; t < T; t++)
												{
													const float nl_t = h_nl_off[(size_t)t];
													if (!std::isfinite(nl_t)) continue;
													const size_t i = o_b * (size_t)T + (size_t)t;
													const double E_ref = (double)h_ref[i] + (double)nl_o + (double)nl_t;
													const double E_e2  = (double)h_e2[i]  + (double)nl_o + (double)nl_t;
													if (E_ref <= check_cut || E_e2 <= check_cut)
													{
														const double diff = std::fabs((double)h_e2[i] - (double)h_ref[i]);
														const double tol = 1e-3 * std::max(1.0, std::fabs((double)h_ref[i]));
														if (diff > tol)
															REPORT_ERROR("RELION_E2_GRAD_RESILIENT=2 self-check mismatch (global-cache route) vs d2c_tiled");
													}
												}
											}
										}
										HANDLE_ERROR(cudaMemcpyAsync(out, h_e2.data(), OT_g * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
										HANDLE_ERROR(cudaStreamSynchronize(st));
									}
								}
								for (int b = 0; b < Bg; b++)
								{
									fb_matched[(size_t)b]->pending[c] = 0;
									fb_matched[(size_t)b]->usedGemm = true;
								}
								stats().groups++;
								stats().gemm_calls += 2;
								stats().class_slices_gemm += Bg;
							}
						}
					}
					if (!gok)
						for (Member *m : fb_matched) fallback.push_back(m);
					batch.swap(local_batch);
				}
			}
		}

		const int B = (int)batch.size();
		const size_t N = (size_t)T * (size_t)B;
		const int tf_avail = requestTf32(computeMajor, false, rescore, B, a0Tf32(), false);
		const int tf_target = (grad_resilient && ts->e2_iter_fp32) ? 0 : tf_avail;
		bool ok = (B >= 4) && !ts->failed &&
		          (e2_force || (!ts->e2_iter_disabled &&
		                        P <= e2::maxP() &&
		                        N >= (size_t)e2::minN() &&
		                        (tf_target != 0 || (grad_resilient && ts->e2_iter_fp32) || e2::allowFp32())));

		e2::UnionCone uc;
		if (ok)
		{
			std::vector<const std::vector<int> *> dirs_list((size_t)B), psis_list((size_t)B);
			std::vector<const std::vector<RFLOAT> *> dp_list((size_t)B), pp_list((size_t)B);
			for (int b = 0; b < B; b++)
			{
				dirs_list[(size_t)b] = &batch[b]->op.pointer_dir_nonzeroprior;
				psis_list[(size_t)b] = &batch[b]->op.pointer_psi_nonzeroprior;
				dp_list[(size_t)b]   = &batch[b]->op.directions_prior;
				pp_list[(size_t)b]   = &batch[b]->op.psi_prior;
			}
			e2::buildExactUnionCone(dirs_list, psis_list, dp_list, pp_list, uc);
			if (uc.O_u == 0 || uc.reuse < (double)e2::minReuse() || !geometryOk((long)uc.O_u, P, (long)N))
				ok = false;
			if (ok && effectiveVramTier(accMLO->allocator) >= 1)
			{
				// Pre-check upper-bound E2 workspace BEFORE allocating d_eul_u or launching
				// euler_gram_kernel + d_g.streamSync(), so tight-VRAM misses bail cleanly with 0 wasted work.
				const size_t est_Ou = (size_t)uc.O_u;
				const size_t est_Pk = (size_t)(((P + 3) / 4) * 4);
				const bool est_twoband = (e2::twoband() != 0) && (tf_target != 0) && (P >= 8) && ((long)est_Pk >= (long)e2::twobandMinPk());
				const size_t est_cap = (size_t)rescoreCap();
				auto alBEst = [](size_t bytes) { return ((bytes + 255) / 256) * 256; };
				const size_t est_X = alBEst(sizeof(XFLOAT) * N * est_Ou);
				const size_t est_R = alBEst(sizeof(XFLOAT) * (size_t)B * est_Ou);
				const size_t est_ws =
					alBEst(sizeof(float2) * est_Ou * est_Pk) +
					alBEst(sizeof(XFLOAT) * est_Ou * est_Pk) +
					alBEst(sizeof(int) * est_Pk) +
					alBEst(sizeof(int) * (size_t)P) +
					alBEst(sizeof(XFLOAT) * 2 * est_Pk * N) +
					alBEst(sizeof(XFLOAT) * est_Pk * (size_t)B) +
					est_X + (est_twoband ? est_X : 0) +
					est_R + (est_twoband ? est_R : 0) +
					alBEst(sizeof(double) * N) * (est_twoband ? 3 : 1) +
					alBEst(sizeof(uint32_t) * uc.sum_Ob) +
					alBEst(sizeof(uint32_t) * (size_t)(B + 1)) +
					alBEst(sizeof(float) * uc.sum_Ob) +
					alBEst(sizeof(float) * N) +
					alBEst(sizeof(XFLOAT) * (size_t)B) +
					alBEst(sizeof(float) * (size_t)B) * 2 +
					alBEst(sizeof(XFLOAT *) * (size_t)B) * 3 +
					(rescore ? (alBEst(sizeof(unsigned int) * (size_t)B) + alBEst(sizeof(unsigned int) * (size_t)B * est_cap)) : 0);
				if (!accMLO->allocator->canServe(est_ws, 1, keepFreeBytes() / 4))
				{
					ok = false;
					stats().fb_workspace += batch.size();
				}
			}
		}

		if (ok)
		{
			const long O_u = (long)uc.O_u;
			// Build union Euler matrices on GPU (bit-exact with AccProjectorPlan::setup)
			const Matrix2D<RFLOAT> &L_mat = L_mat0;
			const bool doL = !L_mat.isIdentity();

			AccPtr<XFLOAT> alphas = ptrFactory.make<XFLOAT>((size_t)O_u);
			AccPtr<XFLOAT> betas  = ptrFactory.make<XFLOAT>((size_t)O_u);
			AccPtr<XFLOAT> gammas = ptrFactory.make<XFLOAT>((size_t)O_u);
			AccPtr<XFLOAT> d_eul_u = ptrFactory.make<XFLOAT>((size_t)O_u * 9);
			alphas.allAlloc(); betas.allAlloc(); gammas.allAlloc(); d_eul_u.deviceAlloc();
			for (long u = 0; u < O_u; u++)
			{
				alphas[u] = (XFLOAT)baseMLO->sampling.rot_angles[uc.u_dir[(size_t)u]];
				betas[u]  = (XFLOAT)baseMLO->sampling.tilt_angles[uc.u_dir[(size_t)u]];
				gammas[u] = (XFLOAT)baseMLO->sampling.psi_angles[uc.u_psi[(size_t)u]];
			}
			alphas.cpToDevice(); betas.cpToDevice(); gammas.cpToDevice();

			AccPtr<XFLOAT> adjL = ptrFactory.make<XFLOAT>(9);
			AccPtr<XFLOAT> adjR = ptrFactory.make<XFLOAT>(9);
			if (doL) { adjL.allAlloc(); for (int i = 0; i < 9; i++) adjL[i] = (XFLOAT)L_mat.mdata[i]; adjL.cpToDevice(); }
			if (doR) { adjR.allAlloc(); for (int i = 0; i < 9; i++) adjR[i] = (XFLOAT)R_mat.mdata[i]; adjR.cpToDevice(); }

			const int egrid = (int)(((size_t)O_u + BLOCK_SIZE - 1) / BLOCK_SIZE);
			if (doL && doR)
				AccUtilities::acc_make_eulers_3D<true, true, true>(egrid, BLOCK_SIZE, st, ~alphas, ~betas, ~gammas, ~d_eul_u, (unsigned long)O_u, ~adjL, ~adjR);
			else if (doL)
				AccUtilities::acc_make_eulers_3D<true, true, false>(egrid, BLOCK_SIZE, st, ~alphas, ~betas, ~gammas, ~d_eul_u, (unsigned long)O_u, ~adjL, NULL);
			else if (doR)
				AccUtilities::acc_make_eulers_3D<true, false, true>(egrid, BLOCK_SIZE, st, ~alphas, ~betas, ~gammas, ~d_eul_u, (unsigned long)O_u, NULL, ~adjR);
			else
				AccUtilities::acc_make_eulers_3D<true, false, false>(egrid, BLOCK_SIZE, st, ~alphas, ~betas, ~gammas, ~d_eul_u, (unsigned long)O_u, NULL, NULL);

			// K-compaction via euler_gram_kernel (exact same as global A2)
			std::vector<int> kept;
			bool compact = false;
#ifndef PROJECTOR_NO_TEXTURES
			if (kcompactOn())
			{
				AccPtr<unsigned int> d_g = ptrFactory.make<unsigned int>((size_t)2);
				d_g.allAlloc();
				HANDLE_ERROR(cudaMemsetAsync(~d_g, 0xff, sizeof(unsigned int), st));
				HANDLE_ERROR(cudaMemsetAsync(~d_g + 1, 0, sizeof(unsigned int), st));
				euler_gram_kernel<<<64, 256, 0, st>>>(~d_eul_u, O_u, ~d_g);
				LAUNCH_HANDLE_ERROR(cudaGetLastError());
				d_g.cpToHost();
				d_g.streamSync();
				float lmin = 0.f, F = 0.f;
				unsigned int hg0 = d_g[0], hg1 = d_g[1];
				std::memcpy(&lmin, &hg0, sizeof(float));
				std::memcpy(&F, &hg1, sizeof(float));
				compact = keptPixels(pk0, P, lmin, F, kept);
			}
#endif
			// Finalize TF32 state before choosing 1-band vs exact 2-band mixed-precision layout
			const int cap = rescoreCap();
			int tf = tf_target;
			if (grad_resilient && ts->e2_iter_fp32 && tf_avail != 0)
				stats().a0_fp32_policy++;
			const bool monitor_e2 = rescore && (tf != 0 || (grad_resilient && ts->e2_iter_fp32 && ts->e2_probe_batches < 4));
			if (monitor_e2)
			{
				if (ts->a0_pendingB > 0)
				{
					HANDLE_ERROR(cudaEventSynchronize(ts->a0_ev));
					ts->a0_pendingB = 0;
					ts->e2_pending_scored = 0;
				}
				if (ts->a0_hcnt == nullptr)
				{
					if (cudaMallocHost((void **)&ts->a0_hcnt, kA0MaxB * sizeof(unsigned int)) != cudaSuccess)
					{
						ts->a0_hcnt = nullptr; tf = 0; cudaGetLastError();
					}
					else if (cudaEventCreateWithFlags(&ts->a0_ev, cudaEventDisableTiming) != cudaSuccess)
					{
						cudaFreeHost(ts->a0_hcnt); ts->a0_hcnt = nullptr; ts->a0_ev = 0; tf = 0; cudaGetLastError();
					}
				}
			}

			const long keptN = compact ? (long)kept.size() : P;
			const long Pk_1band = ((keptN + 3) / 4) * 4;
			const bool use_twoband = (e2::twoband() != 0) && (tf != 0) && (keptN >= 8) && (Pk_1band >= (long)e2::twobandMinPk());
			long Pk_L = 0, Pk_H = 0, Pk = Pk_1band;
			std::vector<int> h_idx;
			std::vector<int> h_kmap;
			if (use_twoband)
			{
				std::vector<int> kept_all;
				if (!compact)
				{
					kept_all.resize((size_t)P);
					for (int p = 0; p < P; p++) kept_all[(size_t)p] = p;
				}
				e2::buildTwoBandPixelLayout(compact ? kept : kept_all, (int)P, pk0.imgX, pk0.imgY, pk0.maxR,
				                            Pk_L, Pk_H, h_idx, h_kmap);
				Pk = Pk_L + Pk_H;
			}
			else
			{
				h_idx.assign((size_t)Pk, -1);
				h_kmap.assign((size_t)P, -1);
				if (compact)
				{
					for (long j = 0; j < keptN; j++) { h_idx[(size_t)j] = kept[(size_t)j]; h_kmap[(size_t)kept[(size_t)j]] = (int)j; }
				}
				else
				{
					for (long j = 0; j < P; j++) { h_idx[(size_t)j] = (int)j; h_kmap[(size_t)j] = (int)j; }
				}
			}

			if (!geometryOk(O_u, Pk, (long)N))
			{
				ok = false;
				stats().fb_geometry += batch.size();
			}

			auto alB = [](size_t bytes) { return ((bytes + 255) / 256) * 256; };
			const size_t b_proj = alB(sizeof(float2) * (size_t)O_u * (size_t)Pk);
			const size_t b_q    = alB(sizeof(XFLOAT) * (size_t)O_u * (size_t)Pk);
			const size_t b_idx  = alB(sizeof(int) * (size_t)Pk);
			const size_t b_kmap = alB(sizeof(int) * (size_t)P);
			const size_t b_rhs  = alB(sizeof(XFLOAT) * 2 * (size_t)Pk * N);
			const size_t b_w    = alB(sizeof(XFLOAT) * (size_t)Pk * (size_t)B);
			const size_t b_X    = alB(sizeof(XFLOAT) * N * (size_t)O_u);
			const size_t b_X_H  = use_twoband ? b_X : 0;
			const size_t b_R    = alB(sizeof(XFLOAT) * (size_t)B * (size_t)O_u);
			const size_t b_R_H  = use_twoband ? b_R : 0;
			const size_t b_I    = alB(sizeof(double) * N);
			const size_t b_I_L  = use_twoband ? alB(sizeof(double) * N) : 0;
			const size_t b_I_H  = use_twoband ? alB(sizeof(double) * N) : 0;
			const size_t b_uoo  = alB(sizeof(uint32_t) * uc.sum_Ob);
			const size_t b_ooff = alB(sizeof(uint32_t) * (size_t)(B + 1));
			const size_t b_nlo  = alB(sizeof(float) * uc.sum_Ob);
			const size_t b_nlt  = alB(sizeof(float) * N);
			const size_t b_seed = alB(sizeof(XFLOAT) * (size_t)B);
			const size_t b_win  = alB(sizeof(float) * (size_t)B);
			const size_t b_ub   = alB(sizeof(float) * (size_t)B);
			const size_t b_outs = alB(sizeof(XFLOAT *) * (size_t)B);
			const size_t b_imgt = alB(sizeof(const float2 *) * (size_t)B);
			const size_t b_fps  = alB(sizeof(const XFLOAT *) * (size_t)B);
			const size_t b_cnt  = rescore ? alB(sizeof(unsigned int) * (size_t)B) : 0;
			const size_t b_list = rescore ? alB(sizeof(unsigned int) * (size_t)B * (size_t)cap) : 0;
			const size_t total_ws = b_proj + b_q + b_idx + b_kmap + b_rhs + b_w + b_X + b_X_H + b_R + b_R_H +
			                        b_I + b_I_L + b_I_H + b_uoo + b_ooff + b_nlo + b_nlt +
			                        b_seed + b_win + b_ub + b_outs + b_imgt + b_fps + b_cnt + b_list;

			Workspace ws;
			if (ok && !ws.get(accMLO->allocator, total_ws, keepFreeBytes() / 4, st))
			{
				ok = false;
				stats().fb_workspace += batch.size();
			}
			if (ok)
			{
				unsigned char *cur = ws.ptr<unsigned char>();
				auto take = [&](size_t bytes) -> unsigned char * { unsigned char *p = cur; cur += bytes; return p; };
				float2        *d_proj  = reinterpret_cast<float2 *>(take(b_proj));
				XFLOAT        *d_q     = reinterpret_cast<XFLOAT *>(take(b_q));
				int           *d_idx   = reinterpret_cast<int *>(take(b_idx));
				int           *d_kmap  = reinterpret_cast<int *>(take(b_kmap));
				float2        *d_rhs   = reinterpret_cast<float2 *>(take(b_rhs));
				XFLOAT        *d_w     = reinterpret_cast<XFLOAT *>(take(b_w));
				XFLOAT        *d_X     = reinterpret_cast<XFLOAT *>(take(b_X));
				XFLOAT        *d_X_H   = use_twoband ? reinterpret_cast<XFLOAT *>(take(b_X_H)) : nullptr;
				XFLOAT        *d_R     = reinterpret_cast<XFLOAT *>(take(b_R));
				XFLOAT        *d_R_H   = use_twoband ? reinterpret_cast<XFLOAT *>(take(b_R_H)) : nullptr;
				double        *d_I     = reinterpret_cast<double *>(take(b_I));
				double        *d_I_L   = use_twoband ? reinterpret_cast<double *>(take(b_I_L)) : nullptr;
				double        *d_I_H   = use_twoband ? reinterpret_cast<double *>(take(b_I_H)) : nullptr;
				uint32_t      *d_uoo   = reinterpret_cast<uint32_t *>(take(b_uoo));
				uint32_t      *d_ooff  = reinterpret_cast<uint32_t *>(take(b_ooff));
				float         *d_nlo   = reinterpret_cast<float *>(take(b_nlo));
				float         *d_nlt   = reinterpret_cast<float *>(take(b_nlt));
				XFLOAT        *d_seed  = reinterpret_cast<XFLOAT *>(take(b_seed));
				float         *d_win   = reinterpret_cast<float *>(take(b_win));
				float         *d_ub    = reinterpret_cast<float *>(take(b_ub));
				XFLOAT       **d_outs  = reinterpret_cast<XFLOAT **>(take(b_outs));
				const float2 **d_imgt  = reinterpret_cast<const float2 **>(take(b_imgt));
				const XFLOAT **d_fps   = reinterpret_cast<const XFLOAT **>(take(b_fps));
				unsigned int  *d_cnt   = rescore ? reinterpret_cast<unsigned int *>(take(b_cnt)) : nullptr;
				unsigned int  *d_list  = rescore ? reinterpret_cast<unsigned int *>(take(b_list)) : nullptr;

				// Upload idx, kmap, and build union projection table
				HANDLE_ERROR(cudaMemcpyAsync(d_idx, h_idx.data(), sizeof(int) * (size_t)Pk, cudaMemcpyHostToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(d_kmap, h_kmap.data(), sizeof(int) * (size_t)P, cudaMemcpyHostToDevice, st));
				{
					const int pBlocks = (int)((Pk + 127) / 128);
					const long chunk = std::max(1L, std::min((long)projChunk(), (long)(INT_MAX / pBlocks)));
					for (long o0 = 0; o0 < O_u; o0 += chunk)
					{
						const int nO = (int)std::min(chunk, O_u - o0);
						build_proj_kernel<<<(unsigned)((long)nO * pBlocks), 128, 0, st>>>(
								pk0, ~d_eul_u, d_idx, d_proj, d_q, o0, nO, (int)Pk, pBlocks);
					}
				}

				// Prepare per-member RHS, W, FP64 I, direct negative-log priors, and gather metadata
				std::vector<XFLOAT> h_seeds((size_t)B);
				std::vector<float>  h_wins((size_t)B);
				std::vector<float>  h_ubs((size_t)B, INFINITY);
				std::vector<float>  h_nl_ori(uc.sum_Ob, 0.0f);
				std::vector<float>  h_nl_off(N, 0.0f);
				std::vector<XFLOAT *> h_outs((size_t)B);
				std::vector<const float2 *> h_imgts((size_t)B);
				std::vector<const XFLOAT *> h_fps((size_t)B);
				const float base_win = tf ? std::max(rescoreWindow(), a0Window()) : rescoreWindow();

				size_t max_OT_b = 0;
				for (int b = 0; b < B; b++)
				{
					Member &m = *batch[b];
					XFLOAT *scr = ~m.d2c_scratch;
					d2c_tiled::prepare(scr, &(~m.trans_xyz)[0], &(~m.trans_xyz)[m.translation_num],
							&(~m.Fimg_)[0], &(~m.Fimg_)[m.image_size], ~m.corr_img, (int)T, (int)P, pk0, st, false);
					const float2 *img_t = reinterpret_cast<const float2 *>(scr);
					const XFLOAT *fp = scr + 2 * (size_t)T * (size_t)P + 2 * (size_t)P;
					build_rhs_kernel<<<(unsigned)((Pk + 127) / 128), 128, 0, st>>>(img_t, fp, d_idx, d_rhs, d_w, (int)T, (int)Pk, b);
					if (use_twoband)
						e2::e2_image_norm_twoband_kernel<<<(unsigned)T, 256, 0, st>>>(img_t, d_kmap, d_I, d_I_L, d_I_H, (int)T, (int)P, (int)Pk_L, b);
					else
						image_norm_kernel<<<(unsigned)T, 256, 0, st>>>(img_t, d_I, (int)T, (int)P, b);

					// Exact per-orientation negative log prior: -log(directions_prior[idir] * psi_prior[ipsi])
					const uint32_t off_b = uc.o_off[(size_t)b];
					const auto &dp = m.op.directions_prior;
					const auto &pp = m.op.psi_prior;
					const size_t nd = m.op.pointer_dir_nonzeroprior.size();
					const size_t np = m.op.pointer_psi_nonzeroprior.size();
					if (dp.size() >= nd && pp.size() >= np)
					{
						for (size_t id = 0; id < nd; id++)
						{
							const double dval = dp[id];
							for (size_t ip = 0; ip < np; ip++)
							{
								const double p = dval * pp[ip];
								h_nl_ori[(size_t)off_b + id * np + ip] =
										(p > 0.0 && std::isfinite(p)) ? (float)(-std::log(p)) : INFINITY;
							}
						}
					}

					// Exact per-translation negative log Gaussian offset prior (matches d10BuildCoarsePriors bit-for-bit)
					{
						const double sx2 = (baseMLO->offset_range_x > 0.)
								? ((double)baseMLO->offset_range_x * (double)baseMLO->offset_range_x / 9.0)
								: (double)baseMLO->mymodel.sigma2_offset;
						const double sy2 = (baseMLO->offset_range_y > 0.)
								? ((double)baseMLO->offset_range_y * (double)baseMLO->offset_range_y / 9.0)
								: (double)baseMLO->mymodel.sigma2_offset;
						const double ps = (double)baseMLO->mydata.getImagePixelSize(m.op.part_id);
						const double ox = (double)XX(m.op.old_offset);
						const double oy = (double)YY(m.op.old_offset);
						const double px_pr = (double)XX(m.op.prior);
						const double py_pr = (double)YY(m.op.prior);
						if (sx2 >= 0.0001 && sy2 > 1e-12)
						{
							const double inv_2sx2 = 0.5 / sx2;
							const double inv_2sy2 = 0.5 / sy2;
							const double ps2 = ps * ps;
							for (long it = 0; it < T; it++)
							{
								const double dx = ox + (double)baseMLO->sampling.translations_x[it] - px_pr;
								const double dy = oy + (double)baseMLO->sampling.translations_y[it] - py_pr;
								const double nl = (dx * dx * inv_2sx2 + dy * dy * inv_2sy2) * ps2;
								h_nl_off[(size_t)b * (size_t)T + (size_t)it] = std::isfinite(nl) ? (float)nl : INFINITY;
							}
						}
					}

					h_seeds[(size_t)b] = m.seed;
					// Direct prior-aware selection: zero prior_span / off_span bloat!
					h_wins[(size_t)b]  = base_win;
					h_outs[(size_t)b]  = &(~m.allWeights)[m.classPos[c]];
					h_imgts[(size_t)b] = img_t;
					h_fps[(size_t)b]   = fp;
					const size_t otb = (size_t)(uc.o_off[(size_t)b + 1] - uc.o_off[(size_t)b]) * (size_t)T;
					if (otb > max_OT_b) max_OT_b = otb;
				}

				HANDLE_ERROR(cudaMemcpyAsync(d_uoo,  uc.u_of_o.data(), sizeof(uint32_t) * uc.sum_Ob, cudaMemcpyHostToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(d_ooff, uc.o_off.data(),  sizeof(uint32_t) * (size_t)(B + 1), cudaMemcpyHostToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(d_nlo,  h_nl_ori.data(),  sizeof(float) * uc.sum_Ob, cudaMemcpyHostToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(d_nlt,  h_nl_off.data(),  sizeof(float) * N, cudaMemcpyHostToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(d_seed, h_seeds.data(),   sizeof(XFLOAT) * (size_t)B, cudaMemcpyHostToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(d_win,  h_wins.data(),    sizeof(float) * (size_t)B, cudaMemcpyHostToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(d_ub,   h_ubs.data(),     sizeof(float) * (size_t)B, cudaMemcpyHostToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(d_outs, h_outs.data(),    sizeof(XFLOAT *) * (size_t)B, cudaMemcpyHostToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(d_imgt, h_imgts.data(),   sizeof(const float2 *) * (size_t)B, cudaMemcpyHostToDevice, st));
				HANDLE_ERROR(cudaMemcpyAsync(d_fps,  h_fps.data(),     sizeof(const XFLOAT *) * (size_t)B, cudaMemcpyHostToDevice, st));

				// Bypass a7::Registry for variable-O_u E2 GEMMs so autotuner is never thrashed
				const float one = 1.f, zero = 0.f;
				cublasStatus_t gemm_st = CUBLAS_STATUS_SUCCESS;
				if (use_twoband)
				{
					// Band L (low-res ~25%): exact FP32 GEMM (zero TF32 error!)
					gemm_st = cublasGemmEx(ts->h, CUBLAS_OP_T, CUBLAS_OP_N,
							(int)N, (int)O_u, (int)(2 * Pk_L),
							&one, d_rhs, CUDA_R_32F, (int)(2 * Pk),
							d_proj, CUDA_R_32F, (int)(2 * Pk),
							&zero, d_X, CUDA_R_32F, (int)N,
							CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
					if (gemm_st == CUBLAS_STATUS_SUCCESS)
						gemm_st = cublasGemmEx(ts->h, CUBLAS_OP_T, CUBLAS_OP_N,
								B, (int)O_u, (int)Pk_L,
								&one, d_w, CUDA_R_32F, (int)Pk,
								d_q, CUDA_R_32F, (int)Pk,
								&zero, d_R, CUDA_R_32F, B,
								CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
					// Band H (high-res ~75%): TF32 Tensor Core GEMM for X_H, FP32 for R_H
					if (gemm_st == CUBLAS_STATUS_SUCCESS && Pk_H > 0)
					{
						gemm_st = cublasGemmEx(ts->h, CUBLAS_OP_T, CUBLAS_OP_N,
								(int)N, (int)O_u, (int)(2 * Pk_H),
								&one, d_rhs + Pk_L, CUDA_R_32F, (int)(2 * Pk),
								d_proj + Pk_L, CUDA_R_32F, (int)(2 * Pk),
								&zero, d_X_H, CUDA_R_32F, (int)N,
								CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT);
						if (gemm_st == CUBLAS_STATUS_SUCCESS) stats().a0_tf32_gemms++;
					}
					if (gemm_st == CUBLAS_STATUS_SUCCESS && Pk_H > 0)
						gemm_st = cublasGemmEx(ts->h, CUBLAS_OP_T, CUBLAS_OP_N,
								B, (int)O_u, (int)Pk_H,
								&one, d_w + Pk_L, CUDA_R_32F, (int)Pk,
								d_q + Pk_L, CUDA_R_32F, (int)Pk,
								&zero, d_R_H, CUDA_R_32F, B,
								CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
					else if (gemm_st == CUBLAS_STATUS_SUCCESS && Pk_H == 0)
					{
						HANDLE_ERROR(cudaMemsetAsync(d_X_H, 0, b_X_H, st));
						HANDLE_ERROR(cudaMemsetAsync(d_R_H, 0, b_R_H, st));
					}
				}
				else
				{
					gemm_st = cublasGemmEx(ts->h, CUBLAS_OP_T, CUBLAS_OP_N,
							(int)N, (int)O_u, (int)(2 * Pk),
							&one, d_rhs, CUDA_R_32F, (int)(2 * Pk),
							d_proj, CUDA_R_32F, (int)(2 * Pk),
							&zero, d_X, CUDA_R_32F, (int)N,
							tf ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
					if (tf && gemm_st == CUBLAS_STATUS_SUCCESS) stats().a0_tf32_gemms++;
					if (gemm_st == CUBLAS_STATUS_SUCCESS)
						gemm_st = cublasGemmEx(ts->h, CUBLAS_OP_T, CUBLAS_OP_N,
								B, (int)O_u, (int)Pk,
								&one, d_w, CUDA_R_32F, (int)Pk,
								d_q, CUDA_R_32F, (int)Pk,
								&zero, d_R, CUDA_R_32F, B,
								CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
				}

				if (gemm_st != CUBLAS_STATUS_SUCCESS)
				{
					ok = false;
					stats().fb_cublas += batch.size();
				}
				else
				{
					const unsigned gx = (unsigned)std::max<size_t>(1, std::min<size_t>((max_OT_b + 255) / 256, 256));
					if (use_twoband)
						e2::e2_combine_gather_twoband_kernel<<<dim3(gx, (unsigned)B), 256, 0, st>>>(
								d_X, d_X_H, d_R, d_R_H, d_I, d_I_L, d_I_H,
								d_uoo, d_ooff, d_nlo, d_nlt, d_seed, d_outs,
								B, (int)T, (int)Pk_L, (int)Pk_H, rescore ? d_ub : nullptr);
					else
						e2::e2_combine_gather_kernel<<<dim3(gx, (unsigned)B), 256, 0, st>>>(
								d_X, d_R, d_I, d_uoo, d_ooff, d_nlo, d_nlt, d_seed, d_outs,
								B, (int)T, (int)Pk, tf, rescore ? d_ub : nullptr);
					if (rescore)
					{
						HANDLE_ERROR(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned int) * (size_t)B, st));
						if (use_twoband)
							e2::e2_rescore_select_gather_twoband_kernel<<<dim3(gx, (unsigned)B), 256, 0, st>>>(
									d_R, d_R_H, d_I, d_I_L, d_I_H, d_uoo, d_ooff, d_nlo, d_nlt,
									d_seed, d_outs, d_ub, d_win,
									B, (int)T, (int)Pk_L, (int)Pk_H, cap, d_cnt, d_list, ts->dstats);
						else
							e2::e2_rescore_select_gather_kernel<<<dim3(gx, (unsigned)B), 256, 0, st>>>(
									d_R, d_I, d_uoo, d_ooff, d_nlo, d_nlt, d_seed, d_outs, d_ub, d_win,
									B, (int)T, (int)Pk, tf, cap, d_cnt, d_list, ts->dstats);
						e2::e2_rescore_gather_kernel<<<dim3(64, (unsigned)B), 256, 0, st>>>(
								d_proj, d_kmap, (int)Pk, d_imgt, d_fps, d_uoo, d_ooff, d_seed, d_outs,
								d_cnt, d_list, B, (int)T, (int)P, cap, ts->dstats);
						e2::e2_full_rescore_gather_kernel<<<dim3(64, (unsigned)B), 256, 0, st>>>(
								d_proj, d_kmap, (int)Pk, d_imgt, d_fps, d_uoo, d_ooff, d_seed, d_outs,
								d_cnt, B, (int)T, (int)P, cap, ts->dstats);
					}
					if (monitor_e2 && ts->a0_hcnt != nullptr && ts->a0_ev != nullptr)
					{
						HANDLE_ERROR(cudaMemcpyAsync(ts->a0_hcnt, d_cnt, sizeof(unsigned int) * (size_t)B, cudaMemcpyDeviceToHost, st));
						HANDLE_ERROR(cudaEventRecord(ts->a0_ev, st));
						ts->a0_pendingB = B;
						ts->a0_pendingCap = cap;
						ts->e2_pending_scored = (unsigned long long)uc.sum_Ob * (unsigned long long)T;
						ts->e2_pending_was_tf = (tf != 0);
					}
					LAUNCH_HANDLE_ERROR(cudaGetLastError());

					// Optional E2=2 / RELION_E2_GRAD_RESILIENT=2 live self-check against production d2c_tiled on sampled subblocks (both 1-band and 2-band)
					if (e2::mode() == 2 || grad_resilient_mode == 2)
					{
						static std::atomic<unsigned long long> e2_chk_ctr{0};
						if ((e2_chk_ctr.fetch_add(1, std::memory_order_relaxed) & 15ULL) == 0ULL)
						{
							for (int b = 0; b < B; b++)
							{
								Member &m = *batch[b];
								const uint32_t off_b = uc.o_off[(size_t)b];
								const uint32_t O_b   = uc.o_off[(size_t)b + 1] - off_b;
								const size_t otb = (size_t)O_b * (size_t)T;
								std::vector<XFLOAT> h_e2(otb), h_ref(otb);
								XFLOAT *out = &(~m.allWeights)[m.classPos[c]];
								HANDLE_ERROR(cudaMemcpyAsync(h_e2.data(), out, otb * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
								HANDLE_ERROR(cudaStreamSynchronize(st));
								// Re-run production d2c_tiled on ONLY class c's slice (preserving all other classes c' != c
								// and saving/restoring m.usedV3, m.pending[c], and telemetry counters!)
								const bool saved_usedV3 = m.usedV3;
								const unsigned char saved_pending = m.pending[c];
								AccPtr<XFLOAT> c_slice(m.allWeights, m.classPos[c], otb);
								deviceInitValue<XFLOAT>(c_slice, m.seed);
								runProductionCoarse(accMLO, m, std::vector<int>(1, c));
								stats().class_slices_v3.fetch_sub(1, std::memory_order_relaxed);
								m.usedV3 = saved_usedV3;
								m.pending[c] = saved_pending;
								HANDLE_ERROR(cudaMemcpyAsync(h_ref.data(), out, otb * sizeof(XFLOAT), cudaMemcpyDeviceToHost, st));
								HANDLE_ERROR(cudaStreamSynchronize(st));
								// Two-sided exactness check over all finite-prior poses within 25.0 nats of true posterior MAP
								double min_E_ref = std::numeric_limits<double>::infinity();
								for (uint32_t o_b = 0; o_b < O_b; o_b++)
								{
									const float nl_o = h_nl_ori[(size_t)(off_b + o_b)];
									if (!std::isfinite(nl_o)) continue;
									for (long t = 0; t < T; t++)
									{
										const float nl_t = h_nl_off[(size_t)b * (size_t)T + (size_t)t];
										if (!std::isfinite(nl_t)) continue;
										const double E = (double)h_ref[(size_t)o_b * (size_t)T + (size_t)t] + (double)nl_o + (double)nl_t;
										if (E < min_E_ref) min_E_ref = E;
									}
								}
								if (std::isfinite(min_E_ref))
								{
									const double check_cut = min_E_ref + 25.0;
									for (uint32_t o_b = 0; o_b < O_b; o_b++)
									{
										const float nl_o = h_nl_ori[(size_t)(off_b + o_b)];
										if (!std::isfinite(nl_o)) continue;
										for (long t = 0; t < T; t++)
										{
											const float nl_t = h_nl_off[(size_t)b * (size_t)T + (size_t)t];
											if (!std::isfinite(nl_t)) continue;
											const size_t i = (size_t)o_b * (size_t)T + (size_t)t;
											const double E_ref = (double)h_ref[i] + (double)nl_o + (double)nl_t;
											const double E_e2  = (double)h_e2[i]  + (double)nl_o + (double)nl_t;
											if (E_ref <= check_cut || E_e2 <= check_cut)
											{
												const double diff = std::fabs((double)h_e2[i] - (double)h_ref[i]);
												const double tol = 1e-3 * std::max(1.0, std::fabs((double)h_ref[i]));
												if (diff > tol)
													REPORT_ERROR("RELION_E2_LOCAL_BATCH=2 self-check mismatch vs d2c_tiled");
											}
										}
									}
								}
								HANDLE_ERROR(cudaMemcpyAsync(out, h_e2.data(), otb * sizeof(XFLOAT), cudaMemcpyHostToDevice, st));
								HANDLE_ERROR(cudaStreamSynchronize(st));
							}
						}
					}

					for (int b = 0; b < B; b++)
					{
						batch[b]->pending[c] = 0;
						batch[b]->usedGemm = true;
					}
					stats().groups++;
					stats().gemm_calls += use_twoband ? 4 : 2;
					stats().class_slices_gemm += B;
				}
			}
		}

		if (!ok)
			for (Member *m : batch) fallback.push_back(m);
		for (Member *m : fallback)
			runProductionCoarse(accMLO, *m, std::vector<int>(1, c));
	}
}

template <class MlClass>
inline bool e1BatchEligible(MlClass *inst)
{
	MlOptimiser *b = inst->baseMLO;
	static const bool i82_check = (std::getenv("RELION_I82_FINE_JOBS") != nullptr &&
	                               std::atoi(std::getenv("RELION_I82_FINE_JOBS")) == 2);
	return e1::enabled() && d10cand::mode() == 1 && d8hist::mode() == 1 &&
			b->adaptive_oversampling > 0 && b->adaptive_fraction < 1.0 &&
			!ccIteration(b) && b->mymodel.nr_bodies == 1 && inst->refIs3D && !inst->dataIs3D && b->mymodel.data_dim == 2 &&
			!b->mydata.is_tomo && !b->do_helical_refine &&
			!b->do_skip_align && !b->do_skip_rotate && !b->do_only_sample_tilt &&
			!b->is_som_iter &&
#ifdef RELION_PPS_EXP
			!b->shouldUseDeepJointPPS() &&
#endif
			!i82_check;
}

template <class MlClass>
void stageC_batched_e1(MlClass *myInstance, std::vector<std::unique_ptr<Member>> &M, int thread_id, AccPtrFactory ptrFactory)
{
	MlOptimiser *baseMLO = myInstance->baseMLO;
	MlClass *accMLO = myInstance;
	const int B = (int)M.size();
	const int ibody = 0;

	// ---- E1 Phase A: Device-Chained Batched Coarse D10 + D8 ----
	struct CoarsePriorHold
	{
		AccPtr<XFLOAT> pdf_ori, pdf_off;
		AccPtr<bool>   pdf_ori_z, pdf_off_z;
		explicit CoarsePriorHold(AccPtrFactory &pf)
			: pdf_ori(pf.make<XFLOAT>()), pdf_off(pf.make<XFLOAT>()),
			  pdf_ori_z(pf.make<bool>()), pdf_off_z(pf.make<bool>()) {}
		CoarsePriorHold(const CoarsePriorHold &) = delete;
		CoarsePriorHold &operator=(const CoarsePriorHold &) = delete;
	};

	std::vector<std::unique_ptr<CoarsePriorHold>> prior_holds;
	prior_holds.reserve((size_t)B);
	std::vector<e1::BatchedCoarseInput> c_in((size_t)B);
	std::vector<uint8_t> member_d10_ok((size_t)B, 0u);

	for (int b = 0; b < B; b++)
	{
		Member &m = *M[(size_t)b];
		prior_holds.emplace_back(new CoarsePriorHold(ptrFactory));
		if (!d10Eligible(baseMLO, accMLO, m.op, m.sp, ibody))
			continue;
		e1::BatchedCoarseInput &in = c_in[(size_t)b];
		for (unsigned long iclass = m.sp.iclass_min; iclass <= m.sp.iclass_max; iclass++)
		{
			const size_t onum = m.projectorPlans[iclass * m.sp.nr_images + 0].orientation_num;
			if (onum > 0)
			{
				in.slices.push_back({
					~m.projectorPlans[iclass * m.sp.nr_images + 0].iorientclasses,
					&(~m.allWeights)[m.classPos[iclass]],
					onum,
					(uint32_t)iclass
				});
			}
		}
		if (in.slices.empty()) continue;
		CoarsePriorHold &ph = *prior_holds[(size_t)b];
		d10BuildCoarsePriors(m.op, m.sp, baseMLO, accMLO, ptrFactory, ph.pdf_ori, ph.pdf_ori_z, ph.pdf_off, ph.pdf_off_z);
		in.nr_dir        = (size_t)m.sp.nr_dir;
		in.nr_psi        = (size_t)m.sp.nr_psi;
		in.nr_trans      = (size_t)m.sp.nr_trans;
		in.iclass_min    = (uint32_t)m.sp.iclass_min;
		in.d_pdf_ori     = ~ph.pdf_ori;
		in.d_pdf_ori_zero = ~ph.pdf_ori_z;
		in.d_pdf_off     = ~ph.pdf_off;
		in.d_pdf_off_zero = ~ph.pdf_off_z;
	}

	std::vector<d10cand::SparseCoarseResult> d10_results;
	e1::runBatchedCoarseD10D8(c_in, d10_results, (double)baseMLO->adaptive_fraction, baseMLO->maximum_significants, ptrFactory);

	// Optional E1=2 self-check for Coarse D10+D8 vs single-particle d10cand::runCoarseSparse
	if (e1::checking())
	{
		for (int b = 0; b < B; b++)
		{
			if (!d10_results[(size_t)b].ok) continue;
			Member &m = *M[(size_t)b];
			CoarsePriorHold &ph = *prior_holds[(size_t)b];
			d10cand::SparseCoarseResult ref = d10cand::runCoarseSparse(
					c_in[(size_t)b].slices, c_in[(size_t)b].nr_dir, c_in[(size_t)b].nr_psi, c_in[(size_t)b].nr_trans,
					c_in[(size_t)b].iclass_min, ph.pdf_ori, ph.pdf_ori_z, ph.pdf_off, ph.pdf_off_z,
					(double)baseMLO->adaptive_fraction, baseMLO->maximum_significants, ptrFactory);
			const bool max_idx_mismatch = (ref.max_coarse_idx != d10_results[(size_t)b].max_coarse_idx) &&
					(std::fabs((double)ref.max_weight - (double)d10_results[(size_t)b].max_weight) >
					 1e-6 * std::max(1.0, (double)ref.max_weight));
			if (!ref.ok || ref.sig_pairs != d10_results[(size_t)b].sig_pairs ||
			    max_idx_mismatch ||
			    std::fabs(ref.sum_weight - d10_results[(size_t)b].sum_weight) > 1e-6 * std::max(1.0, ref.sum_weight))
			{
				REPORT_ERROR("RELION_E1_BATCH_FINE=2 self-check mismatch in batched coarse D10+D8");
			}
		}
	}

	// Release coarse priors immediately, record Phase A results, and free coarse allWeights!
	prior_holds.clear();
	std::vector<int> e1_idx;
	e1_idx.reserve((size_t)B);
	for (int b = 0; b < B; b++)
	{
		Member &m = *M[(size_t)b];
		if (m.usedGemm && !m.usedV3) stats().particles_batched++;
		else stats().particles_v3_in_block++;

		if (d10_results[(size_t)b].ok)
		{
			const d10cand::SparseCoarseResult &r = d10_results[(size_t)b];
			m.op.min_diff2 = (RFLOAT)r.min_diff2;
			m.op.sum_weight = (RFLOAT)r.sum_weight;
			m.op.significant_weight = (RFLOAT)r.significant_weight;
			m.op.max_weight = (XFLOAT)r.max_weight;
			m.op.max_index.coarseIdx = r.max_coarse_idx;
			DIRECT_A2D_ELEM(baseMLO->exp_metadata, m.op.metadata_offset, METADATA_NR_SIGN) = (RFLOAT)r.nr_significant;
			m.allWeights.freeIfSet();
			member_d10_ok[(size_t)b] = 1u;
			e1_idx.push_back(b);
		}
		else
		{
			// Isolated per-member dense fallback without affecting the other B-1 members
			stageC(myInstance, m, thread_id, ptrFactory);
			M[(size_t)b].reset();
		}
	}

	const int Be = (int)e1_idx.size();
	if (Be == 0) return;

	// ---- E1 Phase B: Async Fine Diff2 + Async Fine Exponentiate + Single Batched Fine D8 ----
	struct FineHold
	{
		AccPtrBundle savedFineEulers;
		std::vector<size_t> savedFineEulerOffsets;
		bool haveSavedFineEulers = false;
		E1FineConvertDeferred defer;
		float h_wmax = std::numeric_limits<float>::lowest();
		FineHold(AccPtrFactory &pf, int nr_classes)
			: savedFineEulers(pf.makeBundle()),
			  savedFineEulerOffsets((size_t)nr_classes, 0),
			  defer(pf) {}
		FineHold(const FineHold &) = delete;
		FineHold &operator=(const FineHold &) = delete;
	};

	// Micro-tile Phase B+C in chunks of <= fd2fine::Workspace::kRing (4) across ALL VRAM tiers:
	// - Eliminates blocking cudaEventSynchronize() stalls inside Step B1 for j >= kRing (4..Be-1)
	// - Cuts peak concurrent >4 MiB fine buffers (fd2_shifted_compact + i86tab_buf) by up to 3.25x-4x
	//   while preserving 4x sync amortization, full Be coarse batching, and exact math.
	const int fineTile = std::min(Be, fd2fine::Workspace::kRing);

	for (int tile_start = 0; tile_start < Be; tile_start += fineTile)
	{
		const int tile_len = std::min(fineTile, Be - tile_start);

		std::vector<std::unique_ptr<FineHold>> fholds;
		fholds.reserve((size_t)tile_len);
		std::vector<const float *> min_ptrs((size_t)tile_len, nullptr);
		std::vector<size_t> min_sizes((size_t)tile_len, 0);

		// Step B1: Enqueue all tile_len fine diff2 kernels with ZERO host sync (skip_min_diff2_sync = true!)
		for (int j = 0; j < tile_len; j++)
		{
			const int b = e1_idx[(size_t)(tile_start + j)];
			Member &m = *M[(size_t)b];
			SamplingParameters &sp = m.sp;
			OptimisationParamters &op = m.op;
			fholds.emplace_back(new FineHold(ptrFactory, baseMLO->mymodel.nr_classes));
			FineHold &fh = *fholds[(size_t)j];

			sp.current_oversampling = baseMLO->adaptive_oversampling;
			sp.nr_dir = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior);
			sp.nr_psi = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
			sp.nr_trans = baseMLO->sampling.NrTranslationalSamplings();
			sp.nr_oversampled_rot = baseMLO->sampling.oversamplingFactorOrientations(sp.current_oversampling);
			sp.nr_oversampled_trans = baseMLO->sampling.oversamplingFactorTranslations(sp.current_oversampling);
			op.min_diff2 = 0.;

			m.FineProjectionData.orientationNumAllClasses = 0;
			d10GenerateProjectionSetupFineSparse(d10_results[(size_t)b].sig_pairs, op, sp, baseMLO, m.FineProjectionData);
			const size_t dataSize = d10_results[(size_t)b].sig_pairs.size() * (size_t)sp.nr_oversampled_rot * (size_t)sp.nr_oversampled_trans;
			m.FinePassWeights.setDataSize(dataSize);
			m.FinePassWeights.dual_alloc_all();

			getAllSquaredDifferencesFine<MlClass>(1, op, sp, baseMLO, myInstance,
					m.FinePassWeights, m.FinePassClassMasks, m.FineProjectionData, ptrFactory, ibody,
					&fh.savedFineEulers, &fh.savedFineEulerOffsets, &fh.haveSavedFineEulers
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
					, NULL
#endif
					, &d10_results[(size_t)b].sig_pairs, /*skip_min_diff2_sync=*/true);

			const size_t nw = m.FinePassWeights.weights.getSize();
			if (nw > 0)
			{
				min_ptrs[(size_t)j] = ~m.FinePassWeights.weights;
				min_sizes[(size_t)j] = nw;
			}
		}

		// Single batched min_diff2 reduction across tile_len members (collapses tile_len getMinOnDevice syncs -> 1 sync!)
		std::vector<float> h_fine_mins;
		const bool bmin_ok = e1::runBatchedMin(min_ptrs, min_sizes, h_fine_mins, ptrFactory);

		// Step B2: Enqueue all tile_len fine exponentiations with ZERO host sync!
		std::vector<e1::BatchedFineD8Input> fd8_in;
		std::vector<int> fd8_map; // maps fd8 slot -> tile-local index j in 0..tile_len-1
		for (int j = 0; j < tile_len; j++)
		{
			const int b = e1_idx[(size_t)(tile_start + j)];
			Member &m = *M[(size_t)b];
			FineHold &fh = *fholds[(size_t)j];
			if (min_sizes[(size_t)j] > 0)
			{
				m.op.min_diff2 = bmin_ok
						? (RFLOAT)h_fine_mins[(size_t)j]
						: (RFLOAT)AccUtilities::getMinOnDevice<XFLOAT>(m.FinePassWeights.weights);
			}
			AccPtr<XFLOAT> dummyMweight = ptrFactory.make<XFLOAT>();
			convertAllSquaredDifferencesToWeights<MlClass>(1, m.op, m.sp, baseMLO, myInstance,
					m.FinePassWeights, m.FinePassClassMasks, dummyMweight, ptrFactory, ibody, &fh.defer);

			if (fh.defer.deferred && fh.defer.n_active_classes > 0)
			{
				e1::BatchedFineD8Input fi;
				fi.d_weights = ~m.FinePassWeights.weights;
				fi.n = m.FinePassWeights.weights.getSize();
				fi.filter_gt_zero = false;
				fi.d_weights_max = ~fh.defer.d_weights_max;
				fi.h_weights_max_out = &fh.h_wmax;
				fd8_in.push_back(fi);
				fd8_map.push_back(j);
			}
		}

		// Single batched Fine D8 across tile_len particles (1 sync + 0..2 batched subhist syncs!)
		std::vector<d8hist::D8Result> fd8_out;
		if (!fd8_in.empty())
			e1::runBatchedFineD8(fd8_in, fd8_out, (double)baseMLO->adaptive_fraction, 0, ptrFactory);

		std::vector<uint8_t> fine_ok((size_t)tile_len, 0u);
		for (size_t k = 0; k < fd8_map.size(); k++)
		{
			const int j = fd8_map[k];
			const int b = e1_idx[(size_t)(tile_start + j)];
			Member &m = *M[(size_t)b];
			FineHold &fh = *fholds[(size_t)j];
			const d8hist::D8Result &r = fd8_out[k];

			if (e1::checking() && r.ok)
			{
				d8hist::D8Result ref = d8hist::computeThresholdAndArgMax(
						m.FinePassWeights.weights, false, (double)baseMLO->adaptive_fraction, 0);
				if (!ref.ok || ref.significant_weight != r.significant_weight ||
				    ref.max_idx != r.max_idx || ref.max_val != r.max_val ||
				    std::fabs(ref.sum_weight - r.sum_weight) > 1e-6 * std::max(1.0, ref.sum_weight))
				{
					REPORT_ERROR("RELION_E1_BATCH_FINE=2 self-check mismatch in batched fine D8");
				}
			}

			if (r.ok)
			{
				m.op.min_diff2 += (RFLOAT)(50.0f - fh.h_wmax);
				m.op.sum_weight = (RFLOAT)r.sum_weight;
				if (m.op.sum_weight == 0.)
				{
					std::cerr << std::endl;
					std::cerr << " zero sum_weight! part_id= " << m.op.part_id << std::endl;
					CRITICAL(ERRSUMWEIGHTZERO);
				}
				m.op.significant_weight = (RFLOAT)r.significant_weight;
				m.op.nr_significant_fine_samples = (long int)r.nr_significant;
				m.op.max_index.fineIdx = m.FinePassWeights.ihidden_overs[r.max_idx];
				m.op.max_weight = (XFLOAT)r.max_val;
				fine_ok[(size_t)j] = 1u;
			}
			else
			{
				// Rare fallback: cleanly release savedFineEulers & reset min_diff2 before retrying single-particle fine pass
				m.op.min_diff2 = 0.;
				fh.savedFineEulers.freeIfSet();
				fh.haveSavedFineEulers = false;
				AccPtr<XFLOAT> dummyMweight = ptrFactory.make<XFLOAT>();
				getAllSquaredDifferencesFine<MlClass>(1, m.op, m.sp, baseMLO, myInstance,
						m.FinePassWeights, m.FinePassClassMasks, m.FineProjectionData, ptrFactory, ibody,
						&fh.savedFineEulers, &fh.savedFineEulerOffsets, &fh.haveSavedFineEulers
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
						, NULL
#endif
						, &d10_results[(size_t)b].sig_pairs, /*skip_min_diff2_sync=*/false);
				convertAllSquaredDifferencesToWeights<MlClass>(1, m.op, m.sp, baseMLO, myInstance,
						m.FinePassWeights, m.FinePassClassMasks, dummyMweight, ptrFactory, ibody);
				fine_ok[(size_t)j] = 1u;
			}
		}
		// Handle any member with n_active_classes == 0 cleanly
		for (int j = 0; j < tile_len; j++)
		{
			if (fine_ok[(size_t)j]) continue;
			const int b = e1_idx[(size_t)(tile_start + j)];
			Member &m = *M[(size_t)b];
			FineHold &fh = *fholds[(size_t)j];
			if (!fh.defer.deferred)
			{
				fine_ok[(size_t)j] = 1u;
				continue;
			}
			AccPtr<XFLOAT> dummyMweight = ptrFactory.make<XFLOAT>();
			convertAllSquaredDifferencesToWeights<MlClass>(1, m.op, m.sp, baseMLO, myInstance,
					m.FinePassWeights, m.FinePassClassMasks, dummyMweight, ptrFactory, ibody);
			fine_ok[(size_t)j] = 1u;
		}

		// ---- E1 Phase C: Async Collect2 + Wavg + E3 BP8 + H14-S2 -> 1 Sync + 1 Global Lock per tile ----
		std::vector<std::unique_ptr<E1StoreWSDeferred>> sws_batch;
		sws_batch.reserve((size_t)tile_len);
		for (int j = 0; j < tile_len; j++)
		{
			const int b = e1_idx[(size_t)(tile_start + j)];
			Member &m = *M[(size_t)b];
			FineHold &fh = *fholds[(size_t)j];
			m.sp.current_image_size = baseMLO->mymodel.current_size;
			AccPtrBundle bundleSWS(ptrFactory.makeBundle());
			bundleSWS.setSize(2 * (m.FineProjectionData.orientationNumAllClasses) * sizeof(unsigned long));
			bundleSWS.allAlloc();

			sws_batch.emplace_back(new E1StoreWSDeferred(ptrFactory));
			storeWeightedSums<MlClass>(m.op, m.sp, baseMLO, myInstance,
					m.FinePassWeights, m.FineProjectionData, m.FinePassClassMasks,
					ptrFactory, ibody, bundleSWS,
					fh.haveSavedFineEulers ? &fh.savedFineEulers : NULL,
					fh.haveSavedFineEulers ? &fh.savedFineEulerOffsets : NULL,
					fh.haveSavedFineEulers,
					sws_batch.back().get());

			// Immediately release large per-member fine buffers (H8-S2 stream-ordered recycle!)
			m.FinePassWeights.dual_free_all();
			fholds[(size_t)j].reset();
			M[(size_t)b].reset();
		}

		// Single sync + single OpenMP critical section for this tile's deferred particles!
		finalizeStoreWeightedSumsBatch(baseMLO, sws_batch, cudaStreamPerThread);
	}
}

template <class MlClass>
void doBlock(MlClass *inst, size_t first_ipart, size_t last_ipart, int thread_id)
{
	MlOptimiser *baseMLO = inst->baseMLO;
	if (baseMLO->adaptive_oversampling == 0 && (baseMLO->do_firstiter_cc || baseMLO->do_always_cc))
		REPORT_ERROR("ERROR-SHWS23sep2022: GPU code will not work for maxCC without oversampling...");
	stats().blocks++;
	bool is_local_e2 = e2LocalEligible(inst);
	if (is_local_e2 && e2::mode() != 2 && inst->a2thread != nullptr)
	{
		ThreadState *ts = (ThreadState *)inst->a2thread;
		long uniform_p = 0;
		if (ts->e2_iter_disabled && ts->e2_probe_iter == baseMLO->iter &&
		    coarsePixelsUniform(baseMLO, uniform_p) && ts->e2_probe_P == uniform_p)
			is_local_e2 = false;
	}
	const bool is_global_a2 = !is_local_e2 && globalBlockEligible(inst);
	const bool use_e1 = e1BatchEligible(inst);
	const bool standalone_e1 = use_e1 && (is_global_a2 || is_local_e2 || coarsePixelsMin(baseMLO) <= e1::maxStandaloneP());
	if (!is_local_e2 && !is_global_a2 && !standalone_e1)
	{
		for (size_t ipart = first_ipart; ipart <= last_ipart; ipart++)
			productionParticle(inst, ipart, thread_id);
		stats().particles_full_fallback += last_ipart - first_ipart + 1;
		return;
	}
	const bool single_d2c_slice = (is_global_a2 || is_local_e2);
	const bool is_local_or_e1 = (is_local_e2 || (!is_global_a2 && standalone_e1));
	const int baseB = is_local_or_e1 ? e2::batchSize() : batchSize();
	const int targetB = effectiveBatchSize(inst->allocator, baseB, is_local_or_e1);
	if (targetB <= 1)
	{
		for (size_t ipart = first_ipart; ipart <= last_ipart; ipart++)
			productionParticle(inst, ipart, thread_id);
		stats().particles_full_fallback += last_ipart - first_ipart + 1;
		return;
	}
	AccPtrFactory ptrFactory(inst->allocator, cudaStreamPerThread);
	std::unique_ptr<Member> carry;
	size_t ipart = first_ipart;
	while (ipart <= last_ipart || carry)
	{
		std::vector<std::unique_ptr<Member>> M;
		if (carry)
		{
			stageAAlloc(inst, *carry, thread_id);
			M.push_back(std::move(carry));
		}
		while (ipart <= last_ipart && (int)M.size() < targetB)
		{
			unsigned long part_id_sorted = baseMLO->exp_my_first_part_id + ipart;
			long int part_id = baseMLO->mydata.sorted_idx[part_id_sorted];
			const unsigned nr_images = baseMLO->mydata.numberOfImagesInParticle(part_id);
			if (nr_images != 1)
			{
				productionParticle(inst, ipart, thread_id);
				stats().particles_full_fallback++;
				ipart++;
				continue;
			}
			std::unique_ptr<Member> mp(new Member(ptrFactory, part_id_sorted, part_id, nr_images, baseMLO->mydata.is_tomo,
					baseMLO->mymodel.nr_classes, (CudaCustomAllocator *) inst->getAllocator()));
			size_t bytes = 0;
			int nallocs = 0;
			stageAPrepare(inst, *mp, thread_id, ptrFactory, bytes, nallocs, single_d2c_slice);
			ipart++;
			if (!M.empty() && !inst->allocator->canServe(bytes, nallocs, stageKeepFreeBytes()))
			{
				stats().admission_splits++;
				carry = std::move(mp);
				break;
			}
			stageAAlloc(inst, *mp, thread_id);
			M.push_back(std::move(mp));
		}
		if (M.empty())
			continue;
		stats().subblocks++;
		if (is_local_e2)
			stageB_local_e2(inst, M, ptrFactory);
		else if (is_global_a2)
			stageB(inst, M, ptrFactory);
		else
		{
			const int ncls = baseMLO->mymodel.nr_classes;
			for (auto &mp : M)
			{
				std::vector<int> pend;
				for (int c = 0; c < ncls; c++)
					if (mp->pending[c]) pend.push_back(c);
				if (!pend.empty())
					runProductionCoarse(inst, *mp, pend);
			}
		}
		for (auto &mp : M)
			mp->releaseCoarseInputs();
		if (use_e1 && M.size() > 1)
		{
			stageC_batched_e1(inst, M, thread_id, ptrFactory);
		}
		else
		{
			for (auto &mp : M)
			{
				if (mp->usedGemm && !mp->usedV3) stats().particles_batched++;
				else stats().particles_v3_in_block++;
				stageC(inst, *mp, thread_id, ptrFactory);
				mp.reset();
			}
		}
	}
}

} // namespace a2

#else

void MlDeviceBundle::a2ReleaseCache() { a2_2dReleaseCache(); }
void MlOptimiserCuda::a2ReleaseThread() {}

#endif // A2_COMPILED

#endif
