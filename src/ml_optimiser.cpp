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

//#define DEBUG_CHECKSIZES
//#define DEBUG_HELICAL_ORIENTATIONAL_SEARCH
//#define PRINT_GPU_MEM_INFO
//#define DEBUG_BODIES

#ifdef TIMING
        #define RCTIC(timer,label) (timer.tic(label))
        #define RCTOC(timer,label) (timer.toc(label))
#else
        #define RCTIC(timer,label)
        #define RCTOC(timer,label)
#endif

#include <sys/time.h>
#include <sys/statvfs.h>
#ifdef __linux__
#include <sys/vfs.h>
#endif
#include <stdio.h>
#include "src/pool_prefetch.h"
#include "src/local_cache.h"
#include <time.h>
#include <math.h>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <ctime>
#include <exception>
#include <iostream>
#include <string>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <random>
#include <unordered_map>
#include <omp.h>
#include "src/macros.h"
#include "src/error.h"
#include "src/ml_optimiser.h"
#include "src/cpu_skip_align_kernels.h"
#if defined(_CUDA_ENABLED) && defined(RELION_A2_BATCH_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
#include "src/acc/cuda/e2_local_batch.cuh"
#endif
#include "src/blush_daemon.h"
#include "src/acc/acc_ctf_cache_job.h"
#include "src/i49_writer.h"
#ifdef _CUDA_ENABLED
    #include "src/acc/cuda/cuda_ml_optimiser.h"
    #include "src/acc/cuda/cuda_settings.h"
    #include "src/acc/cuda/vdam_gpu_mstep.h"
    #ifdef CUDA_PROFILING
        #include <nvtx3/nvToolsExt.h>
        #include <cuda_profiler_api.h>
    #endif
#elif _HIP_ENABLED
    #include "src/acc/hip/hip_ml_optimiser.h"
    #include <roctracer/roctx.h>
#elif _SYCL_ENABLED
    #include <cstdlib>
    #include <cstring>
    #include <tuple>
    #include <algorithm>
    #include "src/acc/sycl/sycl_ml_optimiser.h"
#elif ALTCPU
    #include <atomic>
    #include <tbb/tbb.h>
    #include <tbb/parallel_for.h>
    #define TBB_PREVIEW_GLOBAL_CONTROL 1
    #include <tbb/global_control.h>
    #include "src/acc/cpu/cpu_ml_optimiser.h"
#endif

#define NR_CLASS_MUTEXES 5

// SPA-3: Parallel startup noise / init-blobs / initial low-pass filter toggle:
//   RELION_INIT_PAR = 1 (default): parallelize independent startup loops with OpenMP
//                   = 0          : strict serial stock path (also forced when RELION_STOCK_PARITY=1)
//                   = 2          : parallel + live bit-exact/1e-12 verification against serial path
static int getInitParMode()
{
    static const int mode = []() {
        const char *sp = std::getenv("RELION_STOCK_PARITY");
        if (sp != nullptr && sp[0] != '\0' && std::atoi(sp) != 0)
            return 0;
        const char *e = std::getenv("RELION_INIT_PAR");
        if (e == nullptr || e[0] == '\0')
            return 1;
        int v = std::atoi(e);
        if (v < 0) v = 0;
        if (v > 2) v = 2;
        return v;
    }();
    return mode;
}

//Some global threads management variables
static omp_lock_t global_mutex2[NR_CLASS_MUTEXES] = {};
static omp_lock_t global_mutex;

/** ========================== Threaded parallelization of expectation === */

void globalThreadExpectationSomeParticles(void *self, int thread_id)
{
    MlOptimiser *MLO = (MlOptimiser*)self;

    try
    {
#if defined _CUDA_ENABLED || defined _HIP_ENABLED || defined _SYCL_ENABLED
        if ((MLO->do_gpu && !MLO->do_gpu_skip_align) || MLO->do_sycl)
            ((MlOptimiserAccGPU*) MLO->gpuOptimisers[thread_id])->doThreadExpectationSomeParticles(thread_id);
        else
#endif
            MLO->doThreadExpectationSomeParticles(thread_id);
    }
    catch (RelionError XE)
    {
        RelionError *gE = new RelionError(XE.msg, XE.file, XE.line);
        gE->msg = XE.msg;
        MLO->threadException = gE;
    }
}

MlOptimiser::~MlOptimiser()
{
	persistent_async_loader.shutdown();
	mrcs_fd_cache.clear();
	teardownGpuBundles();
#ifdef _SYCL_ENABLED
	for (int i = 0; i < syclDeviceList.size(); i++)
	{
		syclDeviceList[i]->destroyMemoryPool();
		delete syclDeviceList[i];
	}

	syclDeviceList.clear();
#endif
}

namespace {
struct VdamTimingStats {
    bool enabled = false;
    int iters = 0;
    double exp_setup_s = 0.0;
    double gpu_prep_s = 0.0;
    double bpref_xfer_s = 0.0;
    double mstep_s = 0.0;
    double write_s = 0.0;
    double iter_total_s = 0.0;
    double io_wait_s = 0.0;
    double meta_s = 0.0;
    double esp_s = 0.0;
    double mon_s = 0.0;
    void reset() {
        const char *e = std::getenv("RELION_VDAM_TIMING");
        enabled = (e && *e && std::atoi(e) != 0);
        iters = 0;
        exp_setup_s = gpu_prep_s = bpref_xfer_s = mstep_s = write_s = iter_total_s = 0.0;
        io_wait_s = meta_s = esp_s = mon_s = 0.0;
    }
    void print() const {
        if (!enabled || iters <= 0) return;
        const double inter_iter = exp_setup_s + gpu_prep_s + bpref_xfer_s + write_s;
        const double estep_core = std::max(0.0, iter_total_s - mstep_s - inter_iter);
        std::cout << "[VDAM_TIMING] iters=" << iters
                  << " iter_total=" << iter_total_s << "s"
                  << " estep_core=" << estep_core << "s"
                  << " [esp=" << esp_s << "s io_wait=" << io_wait_s
                  << "s meta=" << meta_s << "s mon=" << mon_s << "s]"
                  << " mstep=" << mstep_s << "s (" << (mstep_s / iters) << "s/it)"
                  << " inter_iter=" << inter_iter << "s (" << (inter_iter / iters) << "s/it)"
                  << " [setup=" << exp_setup_s << "s prep=" << gpu_prep_s
                  << "s bpref=" << bpref_xfer_s << "s write=" << write_s << "s]"
                  << " mstep+inter=" << (mstep_s + inter_iter) << "s (" << ((mstep_s + inter_iter) / iters) << "s/it)"
                  << std::endl;
    }
};
static VdamTimingStats g_vdam_timing;
} // anonymous namespace

void MlOptimiser::trimPersistentGpuBundles()
{
#ifdef _CUDA_ENABLED
	for (size_t j = 0; j < gpuOptimisers.size(); j++)
	{
		MlOptimiserCuda *opt = (MlOptimiserCuda*)gpuOptimisers[j];
		if (opt != NULL)
			opt->releaseIterationCaches();
	}
	for (size_t i = 0; i < accDataBundles.size(); i++)
	{
		MlDeviceBundle *b = (MlDeviceBundle*)accDataBundles[i];
		if (b == NULL)
			continue;
		if (b->device_id >= 0)
			HANDLE_ERROR(accGPUSetDevice(b->device_id));
		b->clearSkipAlignCache();
		b->a2ReleaseCache();
		if (b->allocator != NULL && b->allocator->isDynamicMode())
		{
			b->allocator->syncReadyEvents();
			b->allocator->freeReadyAllocs();
			if (!do_grad || vdam_mstep::shouldTrimSlabsForVdam(b->device_id, false))
				b->allocator->trimIdleSlabs();
		}
	}
#endif
}

void MlOptimiser::teardownGpuBundles()
{
#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
#ifdef _CUDA_ENABLED
	releaseVdamGpuState(/*sync_first=*/true);
	if (vdam_gpu_state != NULL)
	{
		delete static_cast<vdam_mstep::VdamGpuState*>(vdam_gpu_state);
		vdam_gpu_state = NULL;
	}
	vdam_mstep::releasePersistentScratchCaches();
#endif
	for (size_t i = 0; i < gpuOptimisers.size(); i++)
	{
		MlOptimiserAccGPU *opt = (MlOptimiserAccGPU*)gpuOptimisers[i];
		if (opt != NULL && opt->device_id >= 0)
			HANDLE_ERROR(accGPUSetDevice(opt->device_id));
		delete opt;
	}
	gpuOptimisers.clear();

	for (size_t i = 0; i < accDataBundles.size(); i++)
	{
		MlDeviceBundle *b = (MlDeviceBundle*)accDataBundles[i];
		if (b == NULL)
			continue;
		if (b->device_id >= 0)
			HANDLE_ERROR(accGPUSetDevice(b->device_id));
#ifdef _CUDA_ENABLED
		b->clearSkipAlignCache();
		b->a2ReleaseCache();
#endif
		for (size_t j = 0; j < b->projectors.size(); j++)
			b->projectors[j].clear();
		for (size_t j = 0; j < b->backprojectors.size(); j++)
			b->backprojectors[j].clear();
		for (size_t j = 0; j < b->coarseProjectionPlans.size(); j++)
			b->coarseProjectionPlans[j].clear();
		if (b->allocator != NULL)
		{
			b->allocator->syncReadyEvents();
			b->allocator->freeReadyAllocs();
		}
		delete b;
	}
	accDataBundles.clear();
#endif
	persist_gpu_bundles = false;
	gpu_direct_ppref_uploaded.clear();
	gpu_direct_ppref_all_bundles = false;
	vdam_gpu_mstep_ingested_this_iter = false;
	vdam_host_bpref_downloaded_this_iter = false;
	vdam_gpu_mstep_ran_this_iter = false;
}

#ifdef _CUDA_ENABLED
bool MlOptimiser::mayUseVdamGpuMstep() const
{
#ifdef ACC_DOUBLE_PRECISION
	return false;
#endif
	if (vdam_mstep::vdamGpuMstepMode() <= 0)
		return false;
	if (!do_gpu || !do_grad || !grad_pseudo_halfsets || is_mpi_run || do_blush || do_external_reconstruct)
		return false;
	if (do_skip_maximization || mydata.is_tomo || asymmetric_padding)
		return false;
	if (mymodel.nr_bodies != 1 || do_som || do_helical_refine || !fn_local_symmetry_masks.empty())
		return false;
	if (do_focused_mask || do_focused_center_pivot || do_split_random_halves || !fn_multi_sym.empty())
		return false;
	if (do_write_unmasked_refs || fn_mask2 != "None" || fn_lowpass_mask != "None")
		return false;
	if ((mymodel.ref_dim != 2 && mymodel.ref_dim != 3) || mymodel.data_dim != 2)
		return false;
	if (mymodel.ori_size <= 0 || (mymodel.ori_size % 2) != 0)
		return false;
	if (sizeof(RFLOAT) != sizeof(double) || sizeof(Complex) != 2 * sizeof(double))
		return false;
	if (wsum_model.BPref.size() < (size_t)(2 * mymodel.nr_classes) || mymodel.Iref.size() < (size_t)mymodel.nr_classes ||
	    mymodel.Igrad1.size() < (size_t)(2 * mymodel.nr_classes) || mymodel.Igrad2.size() < (size_t)mymodel.nr_classes)
		return false;
	if (wsum_model.BPref[0].SL.SymsNo() != 0)
		return false;
	int padoridim_chk = ROUND(mymodel.padding_factor * mymodel.ori_size);
	padoridim_chk += padoridim_chk % 2;
	const double eff_pad_chk = (double)((float)padoridim_chk / (float)mymodel.ori_size);
	const auto &bp0_chk = wsum_model.BPref[0];
	if (std::fabs(eff_pad_chk - (double)bp0_chk.padding_factor) >= 1e-6)
		return false;
	if (bp0_chk.pad_size > 0)
	{
		const int expected_pad_size = 2 * (ROUND(bp0_chk.padding_factor * bp0_chk.r_max) + 1) + 1;
		if (bp0_chk.pad_size != expected_pad_size)
			return false;
	}
	return true;
}

bool MlOptimiser::canUseVdamGpuMstepThisIter() const
{
	if (!mayUseVdamGpuMstep())
		return false;
	if (accDataBundles.empty() || accDataBundles.size() != gpuDevices.size())
		return false;
	return true;
}

void MlOptimiser::syncVdamGpuStateToHost(bool include_grads)
{
	if (vdam_gpu_state == NULL)
		return;
	auto *st = static_cast<vdam_mstep::VdamGpuState*>(vdam_gpu_state);
	if (!st->isActive())
		return;
	const int K = mymodel.nr_classes;
	std::vector<RFLOAT*> h_iref(K, NULL);
	for (int c = 0; c < K; c++)
		h_iref[c] = MULTIDIM_ARRAY(mymodel.Iref[c]);

	if (include_grads)
	{
		std::vector<Complex*> h_ig1(2 * K, NULL), h_ig2(K, NULL);
		for (int j = 0; j < 2 * K; j++)
			h_ig1[j] = MULTIDIM_ARRAY(mymodel.Igrad1[j]);
		for (int c = 0; c < K; c++)
			h_ig2[c] = MULTIDIM_ARRAY(mymodel.Igrad2[c]);
		if (!st->syncToHost(h_iref, &h_ig1, &h_ig2))
			REPORT_ERROR("Wave F-C: Failed to sync GPU-resident VDAM state (Iref+Igrad1+Igrad2) back to host.");
	}
	else
	{
		if (!st->syncToHost(h_iref, NULL, NULL))
			REPORT_ERROR("Wave F-C: Failed to sync GPU-resident VDAM Iref back to host.");
	}
}

void MlOptimiser::releaseVdamGpuState(bool sync_first)
{
	if (vdam_gpu_state == NULL)
		return;
	auto *st = static_cast<vdam_mstep::VdamGpuState*>(vdam_gpu_state);
	if (sync_first && st->isActive() && st->isDirtyHost())
		syncVdamGpuStateToHost(/*include_grads=*/true);
	st->release();
}

bool MlOptimiser::runVdamGpuMstepPipeline(bool &out_gpu_mutated)
{
	out_gpu_mutated = false;
	if (vdam_gpu_state == NULL)
		return false;
	auto *st = static_cast<vdam_mstep::VdamGpuState*>(vdam_gpu_state);
	if (!st->isActive())
		return false;

	const int K = mymodel.nr_classes;
	const int ori_sz = mymodel.ori_size;
	const int spec_sz = ori_sz / 2 + 1;
	int padoridim = ROUND(mymodel.padding_factor * ori_sz);
	padoridim += padoridim % 2;

	// Build avgctf2 if needed
	MultidimArray<RFLOAT> avgctf2;
	const bool do_corr_avgctf2 = setAverageCTF2(avgctf2);
	std::vector<double> avgctf2_d;
	const double *avgctf2_ptr = NULL;
	if (do_corr_avgctf2)
	{
		if (sizeof(RFLOAT) == sizeof(double))
		{
			avgctf2_ptr = reinterpret_cast<const double*>(MULTIDIM_ARRAY(avgctf2));
		}
		else
		{
			const size_t n_ctf = MULTIDIM_SIZE(avgctf2);
			avgctf2_d.resize(n_ctf);
			const RFLOAT *src = MULTIDIM_ARRAY(avgctf2);
			for (size_t i = 0; i < n_ctf; i++)
				avgctf2_d[i] = static_cast<double>(src[i]);
			avgctf2_ptr = avgctf2_d.data();
		}
	}

	// Prepare optional external solvent mask if fn_mask != "None"
	std::vector<double> ext_mask_d;
	const double *ext_mask_ptr = NULL;
	uint64_t ext_mask_hash = 0;
	const bool want_solvent = (do_solvent && !has_converged);
	if (want_solvent && fn_mask != "None")
	{
		if (!solvent_mask_cache.valid || solvent_mask_cache.fn_mask != fn_mask ||
		    !mymodel.Iref[0].sameShape(solvent_mask_cache.mask1))
		{
			Image<RFLOAT> Isolvent;
			Isolvent.read(fn_mask);
			Isolvent().setXmippOrigin();
			if (Isolvent().computeMin() < 0. || Isolvent().computeMax() > 1.)
				REPORT_ERROR("MlOptimiser::solventFlatten: ERROR solvent mask should contain values between 0 and 1 only...");
			if (!mymodel.Iref[0].sameShape(Isolvent()))
				REPORT_ERROR("MlOptimiser::solventFlatten ERROR: solvent mask is of incorrect size.");
			solvent_mask_cache.mask1.moveFrom(Isolvent());
			solvent_mask_cache.fn_mask = fn_mask;
			solvent_mask_cache.xdim = XSIZE(mymodel.Iref[0]);
			solvent_mask_cache.ydim = YSIZE(mymodel.Iref[0]);
			solvent_mask_cache.zdim = ZSIZE(mymodel.Iref[0]);
			solvent_mask_cache.ref_dim = mymodel.ref_dim;
			solvent_mask_cache.valid = true;
		}
		if (sizeof(RFLOAT) == sizeof(double))
		{
			ext_mask_ptr = reinterpret_cast<const double*>(MULTIDIM_ARRAY(solvent_mask_cache.mask1));
		}
		else
		{
			const size_t n_msk = MULTIDIM_SIZE(solvent_mask_cache.mask1);
			ext_mask_d.resize(n_msk);
			const RFLOAT *src = MULTIDIM_ARRAY(solvent_mask_cache.mask1);
			for (size_t i = 0; i < n_msk; i++)
				ext_mask_d[i] = static_cast<double>(src[i]);
			ext_mask_ptr = ext_mask_d.data();
		}
		ext_mask_hash = std::hash<std::string>{}(fn_mask) ^ (uint64_t)MULTIDIM_SIZE(solvent_mask_cache.mask1);
	}

	std::vector<double> pdf_cls(K), wsum_pdf_cls(K);
	std::vector<double> tau2_flat((size_t)K * spec_sz, 0.0);
	std::vector<double> fsc_flat((size_t)K * spec_sz, 0.0);
	for (int c = 0; c < K; c++)
	{
		pdf_cls[c] = (double)mymodel.pdf_class[c];
		wsum_pdf_cls[c] = (double)wsum_model.pdf_class[c];
		for (int s = 0; s < spec_sz && s < (int)XSIZE(mymodel.tau2_class[c]); s++)
			tau2_flat[(size_t)c * spec_sz + s] = (double)DIRECT_A1D_ELEM(mymodel.tau2_class[c], s);
		for (int s = 0; s < spec_sz && s < (int)XSIZE(mymodel.fsc_halves_class[c]); s++)
			fsc_flat[(size_t)c * spec_sz + s] = (double)DIRECT_A1D_ELEM(mymodel.fsc_halves_class[c], s);
	}

	const char *parity_env = std::getenv("RELION_STOCK_PARITY");
	const bool stock_parity = (parity_env != NULL && std::string(parity_env) == "1");
	const bool want_center = (do_center_classes && (!do_grad_next_iter || iter < grad_ini_iter + grad_inbetween_iter));

	vdam_mstep::VdamStepConfig cfg;
	cfg.ref_dim = mymodel.ref_dim;
	cfg.data_dim = mymodel.data_dim;
	cfg.nr_classes = K;
	cfg.pseudo_halfsets = grad_pseudo_halfsets;
	cfg.ori_size = ori_sz;
	cfg.current_size = mymodel.current_size;
	cfg.pad_size = wsum_model.BPref[0].pad_size;
	cfg.padoridim = padoridim;
	cfg.r_max = wsum_model.BPref[0].r_max;
	cfg.max_r2 = ROUND(wsum_model.BPref[0].r_max * wsum_model.BPref[0].padding_factor) *
	             ROUND(wsum_model.BPref[0].r_max * wsum_model.BPref[0].padding_factor);
	cfg.padding_factor = (double)wsum_model.BPref[0].padding_factor;
	cfg.pixel_size = (double)mymodel.pixel_size;
	cfg.tau2_fudge = (double)mymodel.tau2_fudge_factor;
	cfg.grad_current_stepsize = (double)grad_current_stepsize;
	cfg.do_center_classes = want_center;
	cfg.do_solvent_flatten = want_solvent;
	cfg.particle_diameter = (double)particle_diameter;
	cfg.width_mask_edge = (double)width_mask_edge;
	cfg.offset_range_pix = (double)(sampling.offset_range / mymodel.pixel_size);
	cfg.stock_parity_center = stock_parity;
	cfg.do_correct_tau2_by_avgctf2 = do_corr_avgctf2;
	cfg.allow_drop_expand = (grad_ini_iter < iter && iter < grad_ini_iter + grad_inbetween_iter);
	cfg.class_inactivity_threshold = (double)class_inactivity_threshold;
	cfg.pdf_class = pdf_cls.data();
	cfg.wsum_pdf_class = wsum_pdf_cls.data();
	cfg.tau2_flat = tau2_flat.data();
	cfg.fsc_flat = fsc_flat.data();
	cfg.avgctf2 = avgctf2_ptr;
	cfg.h_ext_solvent_mask = ext_mask_ptr;
	cfg.ext_mask_hash = ext_mask_hash;
	cfg.min_free_bytes = requested_free_gpu_memory;

	const bool do_verify = (vdam_mstep::vdamGpuMstepMode() == 2 && vdam_gpu_mstep_verify_count < 3);

	vdam_mstep::VdamStepHostOutputs out;
	if (!st->runMstep(cfg, out, &out_gpu_mutated))
		return false;

	if (do_verify)
	{
		// Read GPU results into temporary host buffers before running exact stock CPU reference
		std::vector<MultidimArray<RFLOAT>> gpu_Iref(K);
		std::vector<MultidimArray<Complex>> gpu_Igrad1(2 * K), gpu_Igrad2(K);
		std::vector<RFLOAT*> p_iref(K);
		std::vector<Complex*> p_ig1(2 * K), p_ig2(K);
		for (int c = 0; c < K; c++)
		{
			gpu_Iref[c].reshape(mymodel.Iref[c]);
			p_iref[c] = MULTIDIM_ARRAY(gpu_Iref[c]);
			gpu_Igrad2[c] = mymodel.Igrad2[c];
			p_ig2[c] = MULTIDIM_ARRAY(gpu_Igrad2[c]);
		}
		for (int j = 0; j < 2 * K; j++)
		{
			gpu_Igrad1[j].reshape(mymodel.Igrad1[j]);
			p_ig1[j] = MULTIDIM_ARRAY(gpu_Igrad1[j]);
		}
		if (!st->syncToHost(p_iref, &p_ig1, &p_ig2))
			REPORT_ERROR("VDAM_GPU_MSTEP=2: Failed to read back GPU outputs for verification.");

		// Run exact stock reference path on host mymodel (which still holds pre-M-step state)
		symmetriseReconstructions();
		if (persist_gpu_bundles)
			trimPersistentGpuBundles();
		maximization();
		if (want_center)
			centerClasses();
		if (want_solvent)
			solventFlatten();

		auto relL2Real = [](const MultidimArray<RFLOAT> &a, const MultidimArray<RFLOAT> &b) -> double {
			double num = 0.0, den = 0.0;
			const size_t n = MULTIDIM_SIZE(a);
			const RFLOAT *pa = MULTIDIM_ARRAY(a), *pb = MULTIDIM_ARRAY(b);
			for (size_t i = 0; i < n; i++)
			{
				const double d = (double)pa[i] - (double)pb[i];
				num += d * d;
				den += (double)pb[i] * (double)pb[i];
			}
			return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
		};
		auto relL2Cplx = [](const MultidimArray<Complex> &a, const MultidimArray<Complex> &b, bool real_only) -> double {
			double num = 0.0, den = 0.0;
			const size_t n = MULTIDIM_SIZE(a);
			const Complex *pa = MULTIDIM_ARRAY(a), *pb = MULTIDIM_ARRAY(b);
			for (size_t i = 0; i < n; i++)
			{
				const double dr = (double)pa[i].real - (double)pb[i].real;
				const double di = real_only ? 0.0 : ((double)pa[i].imag - (double)pb[i].imag);
				num += dr * dr + di * di;
				den += (double)pb[i].real * (double)pb[i].real + (real_only ? 0.0 : ((double)pb[i].imag * (double)pb[i].imag));
			}
			return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
		};

		double max_err_ref = 0.0, max_err_g1 = 0.0, max_err_g2 = 0.0;
		for (int c = 0; c < K; c++)
		{
			max_err_ref = std::max(max_err_ref, relL2Real(gpu_Iref[c], mymodel.Iref[c]));
			max_err_g1 = std::max(max_err_g1, relL2Cplx(gpu_Igrad1[c], mymodel.Igrad1[c], false));
			max_err_g1 = std::max(max_err_g1, relL2Cplx(gpu_Igrad1[c + K], mymodel.Igrad1[c + K], false));
			max_err_g2 = std::max(max_err_g2, relL2Cplx(gpu_Igrad2[c], mymodel.Igrad2[c], true));
		}
		std::cout << "[VDAM_GPU_MSTEP=2] iter=" << iter << " dim=" << mymodel.ref_dim
		          << " K=" << K << " max_rel_err(Iref=" << max_err_ref
		          << ", Igrad1=" << max_err_g1 << ", Igrad2=" << max_err_g2 << ")"
		          << ((max_err_ref < 1e-5 && max_err_g1 < 1e-5 && max_err_g2 < 1e-5) ? " PASS" : " FAIL")
		          << std::endl;
		if (max_err_ref >= 1e-5 || max_err_g1 >= 1e-5 || max_err_g2 >= 1e-5)
			REPORT_ERROR("VDAM_GPU_MSTEP=2 verification failed: relative error >= 1e-5!");

		// Copy verified GPU state into host mymodel so both host and GPU are synchronized for next verify iter
		for (int c = 0; c < K; c++)
		{
			mymodel.Iref[c].moveFrom(gpu_Iref[c]);
			mymodel.Iref[c].setXmippOrigin();
			mymodel.Igrad2[c].moveFrom(gpu_Igrad2[c]);
			mymodel.Igrad2[c].setXmippOrigin();
			mymodel.Igrad2[c].xinit = 0;
		}
		for (int j = 0; j < 2 * K; j++)
		{
			mymodel.Igrad1[j].moveFrom(gpu_Igrad1[j]);
			mymodel.Igrad1[j].setXmippOrigin();
			mymodel.Igrad1[j].xinit = 0;
		}
		vdam_gpu_mstep_verify_count++;
		if (!do_grad_next_iter || iter == nr_iter)
		{
			releaseVdamGpuState(/*sync_first=*/false);
			vdam_mstep::releasePersistentScratchCaches();
		}
		return true;
	}

	// Normal fast path (=1): apply compact host scalar/1D updates from GPU outputs
	if (verb > 0)
	{
		std::cout << " Maximization..." << std::endl;
		init_progress_bar(K);
	}

	// Copy reset_class host fields BEFORE applying SSNR updates (matching stock maximizationGradientParameters order)
	if (out.drop_class_idx != -1 && out.expand_class_idx != -1 && out.drop_class_idx != out.expand_class_idx)
	{
		const int d = out.drop_class_idx, e = out.expand_class_idx;
		mymodel.pdf_class[d] = mymodel.pdf_class[e];
		mymodel.tau2_class[d] = mymodel.tau2_class[e];
		mymodel.data_vs_prior_class[d] = mymodel.data_vs_prior_class[e];
		mymodel.pdf_direction[d] = mymodel.pdf_direction[e];
	}

	float wsum_pdf_sum = 0.0f;
	for (int c = 0; c < K; c++)
		wsum_pdf_sum += (float)wsum_model.pdf_class[c];
	for (int c = 0; c < K; c++)
	{
		mymodel.class_age[c] += wsum_model.pdf_class[c] / wsum_pdf_sum;
		if (out.class_updated[c])
		{
			mymodel.sigma2_class[c].resize(spec_sz);
			mymodel.data_vs_prior_class[c].resize(spec_sz);
			mymodel.fourier_coverage_class[c].resize(spec_sz);
			for (int s = 0; s < spec_sz; s++)
			{
				const size_t idx = (size_t)c * spec_sz + s;
				DIRECT_A1D_ELEM(mymodel.sigma2_class[c], s) = out.sigma2_flat[idx];
				DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[c], s) = out.data_vs_prior_flat[idx];
				DIRECT_A1D_ELEM(mymodel.fourier_coverage_class[c], s) = out.fourier_coverage_flat[idx];
			}
		}
	}
	if (out.drop_class_idx != -1 && out.expand_class_idx != -1)
	{
		const int d = out.drop_class_idx, e = out.expand_class_idx;
		mymodel.class_age[d] = mymodel.class_age[e] * 0.9;
	}

	RCTIC(timer, RCT_3);
	maximizationOtherParameters();
	RCTOC(timer, RCT_3);
	RCTIC(timer, RCT_4);
	updateOverallChangesInHiddenVariables();
	RCTOC(timer, RCT_4);
	if (verb > 0)
		progress_bar(K);

	// Sync GPU-resident arrays back to host ONLY on checkpoint / final / end-of-VDAM iterations,
	// and release GPU VDAM state + persistent scratch caches immediately when leaving VDAM (--grad_em_iters / final iter)!
	const bool will_write_this_iter = !(do_grad && subset_size > 0 && (iter % write_every_grad_iter) != 0 && iter != nr_iter);
	if (!do_grad_next_iter || iter == nr_iter)
	{
		releaseVdamGpuState(/*sync_first=*/true);
		vdam_mstep::releasePersistentScratchCaches();
	}
	else if (will_write_this_iter)
	{
		syncVdamGpuStateToHost(/*include_grads=*/true);
	}

	return true;
}
#endif

/** ========================== I/O operations  =========================== */

void MlOptimiser::usage()
{
    parser.writeUsage(std::cout);
}

void MlOptimiser::read(int argc, char **argv, int rank)
{
//#define DEBUG_READ

    parser.setCommandLine(argc, argv);

#ifdef _OPENMP
    // Cap OpenMP thread pool to --j BEFORE any file I/O (e.g., --continue reading MRC
    // reference volumes) can enter an unbounded #pragma omp parallel region and spawn
    // a full-host libgomp spin-pool that livelocks libfftw3_omp on prime-factor 3D boxes.
    {
        int early_threads = 1;
        for (int i = 1; i + 1 < argc; i++)
        {
            if (strcmp(argv[i], "--j") == 0)
            {
                int val = std::atoi(argv[i + 1]);
                if (val > 0)
                    early_threads = val;
            }
        }
        omp_set_num_threads(early_threads);
    }
#endif

    if (checkParameter(argc, argv, "--continue"))
    {
        // Do this before reading in the data.star file below!
        do_preread_images   = checkParameter(argc, argv, "--preread_images");
        do_parallel_disc_io = !checkParameter(argc, argv, "--no_parallel_disc_io");

        parser.addSection("Continue options");
        FileName fn_in = parser.getOption("--continue", "_optimiser.star file of the iteration after which to continue");
        // Read in previously calculated parameters
        if (fn_in != "")
            read(fn_in, rank);

        // And look for additional command-line options...
        parseContinue(argc, argv);
    }
    else
    {
        // Start a new run from scratch
        parseInitial(argc, argv);
    }

    nr_threads = std::max(1, nr_threads);
#ifdef _OPENMP
    omp_set_num_threads(nr_threads);
#endif
}

void MlOptimiser::parseContinue(int argc, char **argv)
{
#ifdef DEBUG
    std::cerr << "Entering parseContinue" << std::endl;
#endif

    int general_section = parser.addSection("General options");
    // Not all parameters are accessible here...
    FileName fn_out_new = parser.getOption("--o", "Output rootname", "OLD_ctX");
    if (fn_out_new == "OLD_ctX" || fn_out_new == fn_out )
        fn_out += "_ct" + integerToString(iter);
    else
        fn_out = fn_out_new;

    do_force_converge =  parser.checkOption("--force_converge", "Force an auto-refinement run to converge immediately upon continuation.");

    // For multi-body refinement
    bool fn_body_masks_was_empty = (fn_body_masks == "None");
    std::string fnt;
    fnt = parser.getOption("--multibody_masks", "STAR file with masks and metadata for multi-body refinement", "OLD");
    if (fnt != "OLD")
        fn_body_masks = fnt;
    // Don't use _ctXX at start of a multibody refinement
    if (fn_body_masks_was_empty && fn_body_masks != "")
        fn_out = parser.getOption("--o", "Output rootname", "run");

    // Also allow change of padding...
    fnt = parser.getOption("--pad", "Oversampling factor for the Fourier transforms of the references", "OLD");
    if (fnt != "OLD")
    {
        if (textToInteger(fnt) != mymodel.padding_factor)
        {
            if (mymodel.nr_bodies > 1)
                REPORT_ERROR("ERROR: cannot change padding factor in a continuation of a multi-body refinement...");
            mymodel.padding_factor = textToInteger(fnt);
            // Re-initialise the model to get the right padding factors in the PPref vectors
            mymodel.initialise();
        }
    }

    // Is this a new multi-body refinement?
    if (fn_body_masks_was_empty && fn_body_masks != "None")
        do_initialise_bodies = true;
    else
        do_initialise_bodies = false;

    if (do_initialise_bodies)
    {
        ini_high = textToFloat(parser.getOption("--ini_high", "Resolution (in Angstroms) to which to limit refinement in the first iteration ", "-1"));

        mymodel.norm_body_mask_overlap = parser.checkOption("--multibody_norm_overlap", "Overlapping regions between bodies are normalized. This reduces memory requirements.");
    }
    do_reconstruct_subtracted_bodies = parser.checkOption("--reconstruct_subtracted_bodies", "Use this flag to perform reconstructions with the subtracted images in multi-body refinement");

    fnt = parser.getOption("--iter", "Maximum number of iterations to perform", "OLD");
    if (fnt != "OLD")
        nr_iter = textToInteger(fnt);

    fnt = parser.getOption("--tau2_fudge", "Regularisation parameter (values higher than 1 give more weight to the data)", "OLD");
    if (fnt != "OLD")
    {
        mymodel.tau2_fudge_factor = textToFloat(fnt);
        tau2_fudge_arg = mymodel.tau2_fudge_factor;
    }

    fnt = parser.getOption("--tau2_fudge_scheme", "Tau2 fudge factor updates scheme. Valid values are plain or <deflate>-step. Where <deflate> is the deflate factor during initial stage.", "OLD");
    if (fnt != "OLD")
        tau2_fudge_scheme = fnt;

    auto_ignore_angle_changes = parser.checkOption("--auto_ignore_angles", "In auto-refinement, update angular sampling regardless of changes in orientations for convergence. This makes convergence faster.");
    auto_resolution_based_angles= parser.checkOption("--auto_resol_angles", "In auto-refinement, update angular sampling based on resolution-based required sampling. This makes convergence faster.");
    allow_coarser_samplings = parser.checkOption("--allow_coarser_sampling", "In 2D/3D classification, allow coarser angular and translational samplings if accuracies are bad (typically in earlier iterations.");

    // Solvent flattening
    if (parser.checkOption("--flatten_solvent", "Switch on masking on the references?", "OLD"))
        do_solvent = true;

    // Check whether the mask has changed
    fnt = parser.getOption("--solvent_mask", "User-provided mask for the references", "OLD");
    const bool cli_set_solvent_mask = (fnt != "OLD");
    if (cli_set_solvent_mask)
    {
        fn_mask = fnt;
        user_supplied_solvent_mask = (fn_mask != "None" && !fn_mask.empty() && !isDynamicMaskFileName(fn_mask));
    }

    // Check whether the secondary mask has changed
    fnt = parser.getOption("--solvent_mask2", "User-provided secondary mask", "OLD");
    if (fnt != "OLD")
        fn_mask2 = fnt;

    // These are still experimental; so not in the optimiser.star yet.
    fn_lowpass_mask = parser.getOption("--lowpass_mask", "User-provided mask for low-pass filtering", "None");
    lowpass = textToFloat(parser.getOption("--lowpass", "User-provided cutoff for region specified above", "0"));

    // Check whether tau2-spectrum has changed
    fnt = parser.getOption("--tau", "STAR file with input tau2-spectrum (to be kept constant)", "OLD");
    if (fnt != "OLD")
        fn_tau = fnt;

    // Check whether particle diameter has changed
    fnt = parser.getOption("--particle_diameter", "Diameter of the circular mask that will be applied to the experimental images (in Angstroms)", "OLD");
    if (fnt != "OLD")
        particle_diameter = textToFloat(fnt);

    // Gradient related
    fnt = parser.getOption("--grad_em_iters", "Number of iterations at the end of a gradient refinement using Expectation-Maximization", "OLD");
    if (fnt != "OLD")
        grad_em_iters = textToInteger(fnt);

    fnt = parser.getOption("--grad_stepsize", "Step size parameter for gradient optimisation.", "OLD");
    if (fnt != "OLD")
        grad_stepsize = textToFloat(fnt);

    fnt = parser.getOption("--grad_stepsize_scheme", "Gradient step size updates scheme. Valid values are plain or <initial>-step. Where <initial> is the initial factor during initial stage.", "OLD");
    if (fnt != "OLD")
        grad_stepsize_scheme = fnt;

    fnt = parser.getOption("--grad_ini_frac", "Fraction of iterations in the initial phase of refinement", "OLD");
    if (fnt != "OLD")
        grad_ini_frac = textToFloat(fnt);

    fnt = parser.getOption("--grad_fin_frac", "Fraction of iterations in the final phase of refinement", "OLD");
    if (fnt != "OLD")
        grad_fin_frac = textToFloat(fnt);

    if (grad_ini_frac <= 0 || 1 <= grad_ini_frac)
        REPORT_ERROR("Invalid value for --grad_ini_frac.");
    if (grad_fin_frac <= 0 || 1 <= grad_fin_frac)
        REPORT_ERROR("Invalid value for --grad_fin_frac.");

    if (grad_ini_frac + grad_fin_frac > 0.9) {
        RFLOAT sum = grad_ini_frac + grad_fin_frac + 0.1;
        grad_ini_frac /= sum;
        grad_fin_frac /= sum;
    }

    grad_ini_iter = nr_iter * grad_ini_frac;
    grad_fin_iter = nr_iter * grad_fin_frac;
    grad_inbetween_iter = nr_iter - grad_ini_iter - grad_fin_iter;
    if (grad_inbetween_iter < 0)
        grad_inbetween_iter = 0;

    fnt = parser.getOption("--grad_ini_resol", "Resolution cutoff during the initial SGD iterations (A)", "OLD");
    if (fnt != "OLD")
        grad_ini_resol = textToFloat(fnt);

    fnt = parser.getOption("--grad_fin_resol", "Resolution cutoff during the final SGD iterations (A)", "OLD");
    if (fnt != "OLD")
        grad_fin_resol = textToFloat(fnt);

    fnt = parser.getOption("--grad_ini_subset", "Mini-batch size during the initial SGD iterations", "OLD");
    if (fnt != "OLD")
        grad_ini_subset_size = textToInteger(fnt);

    fnt = parser.getOption("--grad_fin_subset", "Mini-batch size during the final SGD iterations", "OLD");
    if (fnt != "OLD")
        grad_fin_subset_size = textToInteger(fnt);

    fnt = parser.getOption("--mu", "Momentum parameter for SGD updates", "OLD");
    if (fnt != "OLD")
        mu = textToFloat(fnt);

    fnt = parser.getOption("--grad_write_iter", "Write out model every so many iterations in SGD", "OLD");
    if (fnt != "OLD")
        write_every_grad_iter = textToInteger(fnt);

    fnt = parser.getOption("--class_inactivity_threshold", "Replace classes with little activity during gradient based classification.", "OLD");
    if (fnt != "OLD")
        class_inactivity_threshold = textToFloat(fnt);

    fnt = parser.getOption("--maxsig", "Maximum number of poses & translations to consider", "OLD");
    if (fnt != "OLD")
        maximum_significants_arg = textToInteger(fnt);

    do_join_random_halves = parser.checkOption("--join_random_halves", "Join previously split random halves again (typically to perform a final reconstruction).");

    // ORIENTATIONS
    int orientations_section = parser.addSection("Orientations");

    fnt = parser.getOption("--oversampling", "Adaptive oversampling order to speed-up calculations (0=no oversampling, 1=2x, 2=4x, etc)", "OLD");
    if (fnt != "OLD")
        adaptive_oversampling = textToInteger(fnt);

    // Check whether angular sampling has changed
    // Do not do this for auto_refine, but make sure to do this when initialising multi-body refinement!
    if (!(do_auto_refine || do_auto_sampling) || do_initialise_bodies)
    {
        directions_have_changed = false;
        fnt = parser.getOption("--healpix_order", "Healpix order for the angular sampling rate on the sphere (before oversampling): hp2=15deg, hp3=7.5deg, etc", "OLD");
        if (fnt != "OLD")
        {
            int _order = textToInteger(fnt);
            if (_order != sampling.healpix_order)
            {
                directions_have_changed = true;
                sampling.healpix_order = _order;
            }
        }

        fnt = parser.getOption("--psi_step", "Angular sampling (before oversampling) for the in-plane angle (default=10deg for 2D, hp sampling for 3D)", "OLD");
        if (fnt != "OLD")
            sampling.psi_step = textToFloat(fnt);

        fnt = parser.getOption("--offset_range", "Search range for origin offsets (in pixels)", "OLD");
        if (fnt != "OLD")
        {
            sampling.offset_range = textToFloat(fnt);
            sampling.offset_range *= mymodel.pixel_size; // sampling.offset_range is in Angstroms, but command line in pixels!
        }

        fnt = parser.getOption("--offset_step", "Sampling rate for origin offsets (in pixels)", "OLD");
        if (fnt != "OLD")
        {
            sampling.offset_step = textToFloat(fnt);
            sampling.offset_step *= mymodel.pixel_size; // sampling.offset_step is in Angstroms, but command line in pixels!
        }
    }

    fnt = parser.getOption("--auto_local_healpix_order", "Minimum healpix order (before oversampling) from which auto-refine procedure will use local searches", "OLD");
    if (fnt != "OLD")
        autosampling_hporder_local_searches = textToInteger(fnt);

    // Check whether the prior mode changes
    RFLOAT _sigma_rot, _sigma_tilt, _sigma_psi, _sigma_off;
    int _mode;
    fnt = parser.getOption("--sigma_ang", "Stddev on all three Euler angles for local angular searches (of +/- 3 stddev)", "OLD");
    if (fnt != "OLD")
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = textToFloat(fnt) * textToFloat(fnt);
    }
    fnt = parser.getOption("--sigma_rot", "Stddev on the first Euler angle for local angular searches (of +/- 3 stddev)", "OLD");
    if (fnt != "OLD")
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        mymodel.sigma2_rot = textToFloat(fnt) * textToFloat(fnt);
    }
    fnt = parser.getOption("--sigma_tilt", "Stddev on the first Euler angle for local angular searches (of +/- 3 stddev)", "OLD");
    if (fnt != "OLD")
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        mymodel.sigma2_tilt = textToFloat(fnt) * textToFloat(fnt);
    }
    fnt = parser.getOption("--sigma_psi", "Stddev on the in-plane angle for local angular searches (of +/- 3 stddev)", "OLD");
    if (fnt != "OLD")
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        mymodel.sigma2_psi = textToFloat(fnt) * textToFloat(fnt);
    }
    fnt = parser.getOption("--offset", "Stddev. on the translations", "OLD");
    if (fnt != "OLD")
    {
        mymodel.sigma2_offset = textToFloat(fnt) * textToFloat(fnt);
    }
    fnt = parser.getOption("--helical_inner_diameter", "Inner diameter of helical tubes in Angstroms (for masks of helical references and particles)", "OLD");
    if (fnt != "OLD")
    {
        helical_tube_inner_diameter = textToFloat(fnt);
    }
    fnt = parser.getOption("--helical_outer_diameter", "Outer diameter of helical tubes in Angstroms (for masks of helical references and particles)", "OLD");
    if (fnt != "OLD")
    {
        helical_tube_outer_diameter = textToFloat(fnt);
    }
    fnt = parser.getOption("--perturb", "Perturbation factor for the angular sampling (0=no perturb; 0.5=perturb)", "OLD");
    if (fnt != "OLD")
    {
        sampling.perturbation_factor = textToFloat(fnt);
    }

    if (parser.checkOption("--skip_align", "Skip orientational assignment (only classify)?"))
        do_skip_align = true;
    else
        do_skip_align = false; // do_skip_align should normally be false...

    if (parser.checkOption("--skip_rotate", "Skip rotational assignment (only translate and classify)?"))
        do_skip_rotate = true;
    else
        do_skip_rotate = false; // do_skip_rotate should normally be false...

    if (parser.checkOption("--bimodal_psi", "Do bimodal searches of psi angle?")) // Oct07,2015 - Shaoda, bimodal psi
        do_bimodal_psi = true;
    else
        do_bimodal_psi = false;

    if (parser.checkOption("--center_classes", "Re-center classes based on their center-of-mass?"))
        do_center_classes = true;
    else
        do_center_classes = false;

    if (parser.checkOption("--keep_priors_fixed", "Keep priors fixed, even for local angular searches?"))
        keep_angular_priors_fixed = true;
    else
        keep_angular_priors_fixed = false;

    do_skip_maximization = parser.checkOption("--skip_maximize", "Skip maximization step (only write out data.star file)?");

    int corrections_section = parser.addSection("Corrections");

    do_ctf_padding = parser.checkOption("--pad_ctf", "Perform CTF padding to treat CTF aliaising better?");
    if (do_ctf_padding)
        REPORT_ERROR("--pad_ctf currently disabled.");

    // Can also switch the following option OFF
    if (parser.checkOption("--scale", "Switch on intensity-scale corrections on image groups", "OLD"))
        do_scale_correction = true;
    if (parser.checkOption("--no_scale", "Switch off intensity-scale corrections on image groups", "OLD"))
        do_scale_correction = false;

    // Can also switch the following option OFF
    if (parser.checkOption("--norm", "Switch on normalisation-error correction","OLD"))
        do_norm_correction = true;
    if (parser.checkOption("--no_norm", "Switch off normalisation-error correction","OLD"))
        do_norm_correction = false;

    bool explicit_no_pps_cont = false;
    if (parser.checkOption("--per_particle_scale",
        "Opt-in Empirical-Bayes per-particle intensity scaling via _rlnCtfScalefactor (helpful for tilted/noisy/mixed-quality data)", "OLD"))
        do_per_particle_scale = true;
    if (parser.checkOption("--no_per_particle_scale",
        "Switch off opt-in per-particle intensity scaling", "OLD"))
    {
        do_per_particle_scale = false;
        explicit_no_pps_cont = true;
    }
    fnt = parser.getOption("--per_particle_scale_min", "Minimum allowed per-particle scale factor", "OLD");
    if (fnt != "OLD")
        per_particle_scale_min = textToFloat(fnt);
    fnt = parser.getOption("--per_particle_scale_max", "Maximum allowed per-particle scale factor", "OLD");
    if (fnt != "OLD")
        per_particle_scale_max = textToFloat(fnt);
    fnt = parser.getOption("--per_particle_scale_prior", "Gaussian prior precision (1/sigma^2) shrinking noisy per-particle scales toward 1.0 (0 = pure ML)", "OLD");
    if (fnt != "OLD")
        per_particle_scale_prior = textToFloat(fnt);
    fnt = parser.getOption("--per_particle_scale_start_iter", "First iteration at which to update per-particle scale factors", "OLD");
    if (fnt != "OLD")
        per_particle_scale_start_iter = textToInteger(fnt);
    fnt = parser.getOption("--per_particle_scale_freeze_after_iter", "Last iteration at which to update per-particle scale factors (-1 = never freeze)", "OLD");
    if (fnt != "OLD")
        per_particle_scale_freeze_after_iter = textToInteger(fnt);
    do_per_particle_scale_consensus_init = parser.checkOption("--per_particle_scale_consensus_init",
        "Initialise per-particle scales from initial 3D consensus reference before Class3D iter 1, then freeze");
    if (do_per_particle_scale_consensus_init && !explicit_no_pps_cont)
        do_per_particle_scale = true;
    do_reset_per_particle_scale = parser.checkOption("--reset_per_particle_scale",
        "Reset all input _rlnCtfScalefactor values to 1.0 before starting refinement");
#ifdef RELION_PPS_EXP
    {
        std::string pps_coarse_arg = parser.getOption("--pps_exp_coarse",
            "Use profiled per-particle scale in coarse diff2 pass as well (1=yes, 0=fine-only)", "1");
        if (!pps_coarse_arg.empty() && pps_coarse_arg[0] == '-')
            do_pps_exp_coarse = true;
        else
            do_pps_exp_coarse = (textToInteger(pps_coarse_arg) != 0);
        if (parser.checkOption("--no_pps_exp_coarse",
            "Disable profiled per-particle scale in coarse diff2 pass (fine-only)"))
            do_pps_exp_coarse = false;
        do_pps_exp_laplace = parser.checkOption("--pps_exp_laplace",
            "Include Laplace marginalization term +0.5*log((AA+tau)/tau) in profiled pose+scale likelihood");
        if (do_pps_exp_laplace)
        {
            std::string lap_arg = parser.getOption("--pps_exp_laplace",
                "Include Laplace marginalization term +0.5*log((AA+tau)/tau) in profiled pose+scale likelihood", "1");
            if (lap_arg == "0" || lap_arg == "false" || lap_arg == "False")
                do_pps_exp_laplace = false;
        }
    }
#endif

    //Check for relax_symmetry option
    std::string sym_relax_ =  parser.getOption("--relax_sym", "Symmetry to be relaxed", "");
    sampling.fn_sym_relax = sym_relax_;

    int subtomogram_section = parser.addSection("Subtomogram averaging");
    normalised_subtomos = parser.checkOption("--normalised_subtomo", "Have subtomograms been multiplicity normalised? (Default=False)");
    do_skip_subtomo_correction = parser.checkOption("--skip_subtomo_multi", "Skip subtomo multiplicity correction");
    ctf3d_squared = !parser.checkOption("--ctf3d_not_squared", "CTF3D files contain sqrt(CTF^2) patterns");
    subtomo_multi_thr = textToFloat(parser.getOption("--subtomo_multi_thr", "Threshold to remove marginal voxels during expectation", "0.01"));

    int computation_section = parser.addSection("Computation");

    x_pool = textToInteger(parser.getOption("--pool", "Number of images to pool for each thread task", "1"));
    nr_threads = textToInteger(parser.getOption("--j", "Number of threads to run in parallel (only useful on multi-core machines)", "1"));
    do_parallel_disc_io = !parser.checkOption("--no_parallel_disc_io", "Do NOT let parallel (MPI) processes access the disc simultaneously (use this option with NFS)");
    combine_weights_thru_disc = !parser.checkOption("--dont_combine_weights_via_disc", "Send the large arrays of summed weights through the MPI network, instead of writing large files to disc");
    do_shifts_onthefly = parser.checkOption("--onthefly_shifts", "Calculate shifted images on-the-fly, do not store precalculated ones in memory");
    do_preread_images  = parser.checkOption("--preread_images", "Use this to let the leader process read all particles into memory. Be careful you have enough RAM for large data sets!");
    fn_scratch = parser.getOption("--scratch_dir", "If provided, particle stacks will be copied to this local scratch disk prior to refinement.", "");
    do_auto_scratch = parser.checkOption("--auto_scratch", "Opt-in: automatically stage particle stacks to local NVMe scratch ($RELION_AUTO_SCRATCH_ROOT / $TMPDIR / /tmp) when free space exceeds 2x stack size.");
    keep_free_scratch_Gb = textToFloat(parser.getOption("--keep_free_scratch", "Space available for copying particle stacks (in Gb)", "10"));
    do_reuse_scratch = parser.checkOption("--reuse_scratch", "Re-use data on scratchdir, instead of wiping it and re-copying all data. This works only when ALL particles have already been cached.");
    keep_scratch = parser.checkOption("--keep_scratch", "Don't remove scratch after convergence. Following jobs that use EXACTLY the same particles should use --reuse_scratch.");

#ifdef ALTCPU
	do_cpu = parser.checkOption("--cpu", "Use intel vectorisation implementation for CPU");
#else
	do_cpu = false;
#endif

    failsafe_threshold = textToInteger(parser.getOption("--failsafe_threshold", "Maximum number of particles permitted to be drop, due to zero sum of weights, before exiting with an error (GPU only).", "40"));

#ifdef _SYCL_ENABLED
	char* pEnvSyclCuda = std::getenv("relionSyclUseCuda");
	std::string strSyclCuda = (pEnvSyclCuda == nullptr) ? "0" : pEnvSyclCuda;
	std::transform(strSyclCuda.begin(), strSyclCuda.end(), strSyclCuda.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
	const bool isSyclCuda = (strSyclCuda == "1" || strSyclCuda == "on") ? true : false;

	char* pEnvSyclHip = std::getenv("relionSyclUseHip");
	std::string strSyclHip = (pEnvSyclHip == nullptr) ? "0" : pEnvSyclHip;
	std::transform(strSyclHip.begin(), strSyclHip.end(), strSyclHip.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
	const bool isSyclHip = (strSyclHip == "1" || strSyclHip == "on") ? true : false;

	do_sycl = parser.checkOption("--gpu", "Use available SYCL Level Zero GPU resources for some calculations");
	if(! do_sycl) do_sycl = parser.checkOption("--sycl", "Use available SYCL Level Zero GPU resources for some calculations");
	do_sycl_levelzero = parser.checkOption("--sycl-levelzero", "Use available SYCL Level Zero GPU resources for some calculations");
	do_sycl_cuda = parser.checkOption("--sycl-cuda", "Use available SYCL CUDA GPU resources for some calculations");
	do_sycl_hip = parser.checkOption("--sycl-hip", "Use available SYCL HIP GPU resources for some calculations");
	do_sycl_opencl = parser.checkOption("--sycl-opencl", "Use available SYCL OpenCL GPU resources for some calculations");
	do_sycl_cpu = parser.checkOption("--sycl-cpu", "Use available SYCL OpenCL CPU resources for some calculations");

	if(do_sycl_levelzero)
		gpu_ids = parser.getOption("--sycl-levelzero", "Device ids for each MPI-thread","default");
	else if(do_sycl_cuda)
		gpu_ids = parser.getOption("--sycl-cuda", "Device ids for each MPI-thread","default");
	else if(do_sycl_hip)
		gpu_ids = parser.getOption("--sycl-hip", "Device ids for each MPI-thread","default");
	else if(do_sycl_opencl)
		gpu_ids = parser.getOption("--sycl-opencl", "Device ids for each MPI-thread","default");
	else if(do_sycl_cpu)
		gpu_ids = parser.getOption("--sycl-cpu", "Device ids for each MPI-thread","default");
	else if (do_sycl)
	{
		gpu_ids = parser.getOption("--gpu", "Device ids for each MPI-thread","default");
		if (gpu_ids == "default")
			gpu_ids = parser.getOption("--sycl", "Device ids for each MPI-thread","default");
	}

	if (isSyclCuda && do_sycl)
		do_sycl_cuda = true;
	else if (isSyclHip && do_sycl)
		do_sycl_hip = true;
	else if (do_sycl)
		do_sycl_levelzero = true;
	if (do_sycl_levelzero || do_sycl_cuda || do_sycl_hip || do_sycl_opencl || do_sycl_cpu)
		do_sycl = true;
#else
	do_sycl = false;
	do_sycl_levelzero = do_sycl_cuda = do_sycl_hip = do_sycl_opencl = do_sycl_cpu = false;

    do_gpu = parser.checkOption("--gpu", "Use available gpu resources for some calculations");
    gpu_ids = parser.getOption("--gpu", "Device ids for each MPI-thread","default");
#endif
#if !defined _CUDA_ENABLED && !defined _HIP_ENABLED
    if(do_gpu)
    {
        std::cerr << "+ WARNING : Relion was compiled without CUDA >= 7.0 or HIP with ROCm >= 4.0 - you do NOT have support for GPUs" << std::endl;
        do_gpu = false;
    }
#endif
    double raw_reqSize = textToDouble(parser.getOption("--free_gpu_memory", "GPU device memory (in Mb) to leave free after allocation.", "0"));
    if (raw_reqSize < 0)
        REPORT_ERROR("Invalid free_gpu_memory value.");
    explicit_free_gpu_memory = (raw_reqSize > 0.0);
    double temp_reqSize = raw_reqSize;
    if(!do_zero_mask)
        temp_reqSize += 100;
    temp_reqSize *= 1000*1000;
    requested_free_gpu_memory = temp_reqSize;

    // only allow switching ON solvent_fsc, not off
    if (parser.checkOption("--solvent_correct_fsc", "Correct FSC curve for the effects of the solvent mask?"))
        do_phase_random_fsc = true;
    verb = textToInteger(parser.getOption("--verb", "Verbosity (1=normal, 0=silent)", "1"));

    int expert_section = parser.addSection("Expert options");

    fnt = parser.getOption("--strict_highres_exp", "Resolution limit (in Angstrom) to restrict probability calculations in the expectation step", "OLD");
    if (fnt != "OLD")
        strict_highres_exp = textToFloat(fnt);

    do_trust_ref_size = parser.checkOption("--trust_ref_size", "Trust the pixel and box size of the input reference; by default the program will die if these are different from the first optics group of the data");

    // Track B4a-1: Class3D early stopping, conservative dynamic auto-masking, and true focused refinement/classification
    class3d_early_stop_pct = textToFloat(parser.getOption("--class3d_early_stop_pct",
        "Stop Class3D early when optimal class changes <= this percentage (-1 = OFF)", "-1"));
    class3d_early_stop_min_iter = textToInteger(parser.getOption("--class3d_early_stop_min_iter",
        "Minimum iteration before Class3D early stopping can trigger", "10"));
    class3d_early_stop_patience = textToInteger(parser.getOption("--class3d_early_stop_patience",
        "Number of consecutive iterations meeting Class3D early stop criterion before stopping", "2"));
    class3d_early_stop_streak = 0;

    if (parser.checkOption("--dynamic_automask",
        "Enable conservative Gold-Standard-pure dynamic auto-masking in 3D auto-refine", "OLD"))
        do_dynamic_automask = true;
    if (parser.checkOption("--no_dynamic_automask",
        "Switch off dynamic auto-masking", "OLD"))
    {
        do_dynamic_automask = false;
        if (!cli_set_solvent_mask && !fn_dynamic_automask_envelope.empty() && fn_mask == fn_dynamic_automask_envelope)
            fn_mask = "None";
        fn_dynamic_automask_envelope = "";
        dynamic_automask_envelope_vol.clear();
    }
    fnt = parser.getOption("--dynamic_automask_min_res",
        "Minimum resolution (in Angstrom) required before dynamic auto-masking activates", "OLD");
    if (fnt != "OLD")
        dynamic_automask_min_res = textToFloat(fnt);
    fnt = parser.getOption("--dynamic_automask_min_iter",
        "Minimum iteration required before dynamic auto-masking activates", "OLD");
    if (fnt != "OLD")
        dynamic_automask_min_iter = textToInteger(fnt);
    fnt = parser.getOption("--dynamic_automask_lowpass",
        "Low-pass filter cutoff (in Angstrom) applied independently to each half-map before dynamic mask generation", "OLD");
    if (fnt != "OLD")
        dynamic_automask_lowpass = textToFloat(fnt);
    fnt = parser.getOption("--dynamic_automask_extend",
        "Binary mask extension radius (in Angstrom) for dynamic auto-masking", "OLD");
    if (fnt != "OLD")
        dynamic_automask_extend = textToFloat(fnt);
    fnt = parser.getOption("--dynamic_automask_edge",
        "Soft raised-cosine edge width (in Angstrom) for dynamic auto-masking", "OLD");
    if (fnt != "OLD")
        dynamic_automask_edge = textToFloat(fnt);
    fnt = parser.getOption("--dynamic_automask_thresh",
        "Manual density threshold for dynamic auto-masking (-1 = auto)", "OLD");
    if (fnt != "OLD")
        dynamic_automask_thresh = textToFloat(fnt);
    fnt = parser.getOption("--dynamic_automask_envelope",
        "Optional loose 3D envelope mask constraining dynamic auto-masking ('None' to clear on --continue)", "OLD");
    if (fnt != "OLD")
    {
        const FileName old_envelope = fn_dynamic_automask_envelope;
        fn_dynamic_automask_envelope = (fnt == "None") ? FileName("") : fnt;
        dynamic_automask_envelope_vol.clear();
        if (!cli_set_solvent_mask && !old_envelope.empty() && fn_mask == old_envelope)
            fn_mask = "None";
        if (!fn_dynamic_automask_envelope.empty() &&
            !parser.checkOption("--no_dynamic_automask", "Switch off dynamic auto-masking", "OLD"))
            do_dynamic_automask = true;
    }

    {
        const bool had_focused_mask = do_focused_mask;
        fnt = parser.getOption("--focused_mask",
            "Focused 3D mask for true focused refinement/classification (COM pivot + optional on-the-fly subtraction)", "OLD");
        const bool explicit_disable_focused = (fnt == "None");
        if (fnt != "OLD")
            fn_focused_mask = explicit_disable_focused ? FileName("") : FileName(fnt);
        do_focused_mask = (!fn_focused_mask.empty() && fn_focused_mask != "None");
        if (do_focused_mask && !had_focused_mask)
            do_focused_center_pivot = true;
        if (parser.checkOption("--no_focused_center_pivot",
            "Disable COM center-of-mass pivot in focused refinement/classification", "OLD"))
            do_focused_center_pivot = false;
        if (!do_focused_mask)
            do_focused_center_pivot = false;

        fnt = parser.getOption("--focused_subtract_ref",
            "Consensus 3D reference map for on-the-fly subtraction of (1 - focused_mask) * ref", "OLD");
        if (fnt != "OLD")
            fn_focused_subtract_ref = (fnt == "None") ? FileName("") : FileName(fnt);
        else if (explicit_disable_focused)
            fn_focused_subtract_ref = FileName("");
        fnt = parser.getOption("--focused_subtract_ref_half1",
            "Half-1 consensus 3D reference map for Gold-Standard-pure on-the-fly focused subtraction", "OLD");
        if (fnt != "OLD")
            fn_focused_subtract_ref_half1 = (fnt == "None") ? FileName("") : FileName(fnt);
        else if (explicit_disable_focused)
            fn_focused_subtract_ref_half1 = FileName("");
        fnt = parser.getOption("--focused_subtract_ref_half2",
            "Half-2 consensus 3D reference map for Gold-Standard-pure on-the-fly focused subtraction", "OLD");
        if (fnt != "OLD")
            fn_focused_subtract_ref_half2 = (fnt == "None") ? FileName("") : FileName(fnt);
        else if (explicit_disable_focused)
            fn_focused_subtract_ref_half2 = FileName("");
        if (explicit_disable_focused)
            fn_focused_consensus_poses = FileName("");

        do_focused_subtract = do_focused_mask &&
            ((!fn_focused_subtract_ref.empty() && fn_focused_subtract_ref != "None") ||
             (!fn_focused_subtract_ref_half1.empty() && fn_focused_subtract_ref_half1 != "None") ||
             (!fn_focused_subtract_ref_half2.empty() && fn_focused_subtract_ref_half2 != "None"));
    }

    // Debugging/analysis/hidden stuff
    do_map = !checkParameter(argc, argv, "--no_map");
    minres_map = textToInteger(getParameter(argc, argv, "--minres_map", "5"));
    abort_at_resolution = textToFloat(parser.getOption("--abort_at_resolution", "Abort when resolution reaches beyond this value", "-1", true));
    gridding_nr_iter = textToInteger(getParameter(argc, argv, "--gridding_iter", "10"));
    debug1 = textToFloat(getParameter(argc, argv, "--debug1", "0."));
    debug2 = textToFloat(getParameter(argc, argv, "--debug2", "0."));
    debug3 = textToFloat(getParameter(argc, argv, "--debug3", "0."));
    do_bfactor = checkParameter(argc, argv, "--bfactor");
    // Read in initial sigmaNoise spectrum
    fn_sigma = getParameter(argc, argv, "--sigma","");
    sigma2_fudge = textToFloat(getParameter(argc, argv, "--sigma2_fudge", "1."));
    do_acc_currentsize_despite_highres_exp = checkParameter(argc, argv, "--accuracy_current_size");
    do_sequential_halves_recons  = checkParameter(argc, argv, "--sequential_halves_recons");
    do_always_join_random_halves = checkParameter(argc, argv, "--always_join_random_halves");
    do_use_all_data = checkParameter(argc, argv, "--use_all_data");
    do_always_cc  = checkParameter(argc, argv, "--always_cc");
    do_only_sample_tilt  = checkParameter(argc, argv, "--only_sample_tilt");
    minimum_angular_sampling = textToFloat(getParameter(argc, argv, "--minimum_angular_sampling", "0"));
    maximum_angular_sampling = textToFloat(getParameter(argc, argv, "--maximum_angular_sampling", "0"));
    asymmetric_padding = parser.checkOption("--asymmetric_padding", "", "false", true);
    skip_gridding = !parser.checkOption("--dont_skip_gridding", "Perform gridding in the reconstruction step (obsolete?)");
    nr_iter_max = textToInteger(parser.getOption("--auto_iter_max", "In auto-refinement, stop at this iteration.", "999"));
    debug_split_random_half = textToInteger(getParameter(argc, argv, "--debug_split_random_half", "0"));
    skip_realspace_helical_sym = parser.checkOption("--skip_realspace_helical_sym", "", "false", true);

    do_blush = parser.checkOption("--blush", "Perform the reconstruction with the Blush algorithm.");
    blush_model = parser.getOption("--blush_model", "File location of a non-standard blush model", "");
    skip_spectral_trailing = parser.checkOption("--blush_skip_spectral_trailing", "Skip spectral trailing during Blush reconstruction (WARNING: This may inflate resolution estimates)");

	do_external_reconstruct = parser.checkOption("--external_reconstruct", "Perform the reconstruction step outside relion_refine, e.g. for learned priors?)");

	min_sigma2_offset = textToFloat(parser.getOption("--min_sigma2_offset", "Lower bound for sigma2 for offset", "2.", true));

    // We read input optimiser set to create the output one
    fn_OS = parser.getOption("--ios", "Input tomo optimiser set file. It is used to set --i, --ref or --solvent_mask if they are not provided. Updated output optimiser set is created.", "");
    if (fn_OS != "")
    {
        optimisationSet.read(fn_OS);
    }

    do_print_metadata_labels = false;
    do_print_symmetry_ops = false;
#ifdef DEBUG
    std::cerr << "Leaving parseContinue" << std::endl;
#endif

}

void MlOptimiser::parseInitial(int argc, char **argv)
{
#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::parseInitial Entering "<<std::endl;
#endif

    // Read/initialise mymodel and sampling from a STAR file
    FileName fn_model = getParameter(argc, argv, "--model", "None");
    if (fn_model != "None")
    {
        // passing the number of optics_groups is only for backwards compatibility with pre-relion-4.0 model.star files.
        // As this option isn't used anyway, just use 1 here
        mymodel.read(fn_model, 1);
    }
    // Read in the sampling information from a _sampling.star file
    FileName fn_sampling = getParameter(argc, argv, "--sampling", "None");
    if (fn_sampling != "None")
    {
        sampling.read(fn_sampling);
    }

    // General optimiser I/O stuff
    int general_section = parser.addSection("General options");
    fn_data = parser.getOption("--i", "Input particles (in a star-file)", "");
    fn_tomo = parser.getOption("--tomograms", "Star file with the tomograms, in case subtomos are handled as 2D stacks", "");
    fn_motion = parser.getOption("--trajectories", "Star file with the tomogram motion trajectories", "");
    fn_OS = parser.getOption("--ios", "Input tomo optimisation set file. It is used to set --i, --tomograms, --ref or --solvent_mask if they are not provided. Updated output optimiser set is created.", "");
    fn_out = parser.getOption("--o", "Output rootname", "");
    nr_iter = textToInteger(parser.getOption("--iter", "Maximum number of iterations to perform", "-1"));
    tau2_fudge_arg = textToFloat(parser.getOption("--tau2_fudge", "Regularisation parameter (values higher than 1 give more weight to the data)", "-1"));
    mymodel.tau2_fudge_factor = tau2_fudge_arg > 0 ? tau2_fudge_arg : 1;
    tau2_fudge_scheme = parser.getOption("--tau2_fudge_scheme", "Tau2 fudge factor updates scheme. Valid values are plain or <deflate>-step. Where <deflate> is the deflate factor during initial stage.","");
    mymodel.nr_classes = textToInteger(parser.getOption("--K", "Number of references to be refined", "1"));
    particle_diameter = textToFloat(parser.getOption("--particle_diameter", "Diameter of the circular mask that will be applied to the experimental images (in Angstroms)", "-1"));
    do_zero_mask = parser.checkOption("--zero_mask","Mask surrounding background in particles to zero (by default the solvent area is filled with random noise)");
    do_solvent = parser.checkOption("--flatten_solvent", "Perform masking on the references as well?");
    fn_mask = parser.getOption("--solvent_mask", "User-provided mask for the references (default is to use spherical mask with particle_diameter)", "None");
    user_supplied_solvent_mask = (fn_mask != "None" && !fn_mask.empty());
    fn_mask2 = parser.getOption("--solvent_mask2", "User-provided secondary mask (with its own average density)", "None");
    fn_lowpass_mask = parser.getOption("--lowpass_mask", "User-provided mask for low-pass filtering", "None");
    lowpass = textToFloat(parser.getOption("--lowpass", "User-provided cutoff for region specified above", "0"));
    fn_tau = parser.getOption("--tau", "STAR file with input tau2-spectrum (to be kept constant)", "None");
    fn_local_symmetry = parser.getOption("--local_symmetry", "Local symmetry description file containing list of masks and their operators", "None");
    do_split_random_halves = parser.checkOption("--split_random_halves", "Refine two random halves of the data completely separately");
    low_resol_join_halves = textToFloat(parser.getOption("--low_resol_join_halves", "Resolution (in Angstrom) up to which the two random half-reconstructions will not be independent to prevent diverging orientations","-1"));
    do_center_classes = parser.checkOption("--center_classes", "Re-center classes based on their center-of-mass?");

    // Initialisation
    int init_section = parser.addSection("Initialisation");
    fn_ref = parser.getOption("--ref", "Image, stack or star-file with the reference(s). (Compulsory for 3D refinement!)", "None");
    is_3d_model = parser.checkOption("--denovo_3dref", "Make an initial 3D model from randomly oriented 2D particles");
    mymodel.sigma2_offset = textToFloat(parser.getOption("--offset", "Initial estimated stddev for the origin offsets (in Angstroms)", "10"));
    mymodel.sigma2_offset *= mymodel.sigma2_offset;

    // If tomo optimiser set is passed, we use it to initialise data, reference and mask
    if (fn_OS != "")
    {
        optimisationSet.read(fn_OS);

        if (fn_data == "")
        {
            if (!optimisationSet.getValue(EMDL_TOMO_PARTICLES_FILE_NAME, fn_data))
                REPORT_ERROR("No particles filename was found from command line or in optimisation_set " + fn_OS);
        }
        if (fn_tomo == "")
        {
            if (!optimisationSet.getValue(EMDL_TOMO_TOMOGRAMS_FILE_NAME, fn_tomo))
                REPORT_ERROR("No tomograms filename was found from command line or  in optimisation_set " + fn_OS);
        }
         if (fn_motion == "")
        {
            // Motions are optional!
            if (optimisationSet.containsLabel(EMDL_TOMO_TRAJECTORIES_FILE_NAME))
                optimisationSet.getValue(EMDL_TOMO_TRAJECTORIES_FILE_NAME, fn_motion);
        }

    }

    // Perform cross-product comparison at first iteration
    do_firstiter_cc = parser.checkOption("--firstiter_cc", "Perform CC-calculation in the first iteration (use this if references are not on the absolute intensity scale)");
    ini_high = textToFloat(parser.getOption("--ini_high", "Resolution (in Angstroms) to which to limit refinement in the first iteration ", "-1"));

    // Set the orientations
    int orientations_section = parser.addSection("Orientations");
    // Move these to sampling
    adaptive_oversampling = textToInteger(parser.getOption("--oversampling", "Adaptive oversampling order to speed-up calculations (0=no oversampling, 1=2x, 2=4x, etc)", "1"));
    sampling.healpix_order = textToInteger(parser.getOption("--healpix_order", "Healpix order for the angular sampling (before oversampling) on the (3D) sphere: hp2=15deg, hp3=7.5deg, etc", "2"));
    sampling.psi_step = textToFloat(parser.getOption("--psi_step", "Sampling rate (before oversampling) for the in-plane angle (default=10deg for 2D, hp sampling for 3D)", "-1"));
    sampling.limit_tilt = textToFloat(parser.getOption("--limit_tilt", "Limited tilt angle: positive for keeping side views, negative for keeping top views", "-91"));

    std::string sym_ = parser.getOption("--sym", "Symmetry group", "c1");

    //Check if a comma separated list was provided
    if (sym_.find(",") != std::string::npos)
    {
        std::stringstream ss(sym_);
        std::string item;
        while (std::getline(ss, item, ','))
            fn_multi_sym.push_back(item);
    }
    else
        sampling.fn_sym = sym_;

    //Check for relax_symmetry option
    std::string sym_relax_ =  parser.getOption("--relax_sym", "Symmetry to be relaxed", "");
    sampling.fn_sym_relax = sym_relax_;

    sampling.offset_range = textToFloat(parser.getOption("--offset_range", "Search range for origin offsets (in pixels)", "6"));
    sampling.offset_step = textToFloat(parser.getOption("--offset_step", "Sampling rate (before oversampling) for origin offsets (in pixels)", "2"));

    // SHWS 25apr2023 for subtomogram averaging
    offset_range_x = textToFloat(parser.getOption("--offset_range_x", "Range for sampling offsets in X-direction (in Angstrom; default=auto)", "-1"));
    offset_range_y = textToFloat(parser.getOption("--offset_range_y", "Range for sampling offsets in Y-direction (in Angstrom; default=auto)", "-1"));
    offset_range_z = textToFloat(parser.getOption("--offset_range_z", "Range for sampling offsets in Z-direction (in Angstrom; default=auto)", "-1"));

    // Jun19,2015 - Shaoda, Helical refinement
    sampling.helical_offset_step = textToFloat(parser.getOption("--helical_offset_step", "Sampling rate (before oversampling) for offsets along helical axis (in Angstroms)", "-1"));
    sampling.perturbation_factor = textToFloat(parser.getOption("--perturb", "Perturbation factor for the angular sampling (0=no perturb; 0.5=perturb)", "0.5"));
    do_auto_refine = parser.checkOption("--auto_refine", "Perform 3D auto-refine procedure?");
    do_auto_sampling = parser.checkOption("--auto_sampling", "Perform auto-sampling (outside the 3D auto-refine procedure)?");
    autosampling_hporder_local_searches = textToInteger(parser.getOption("--auto_local_healpix_order", "Minimum healpix order (before oversampling) from which autosampling procedure will use local searches", "4"));
    parser.setSection(orientations_section);
    RFLOAT _sigma_ang = textToFloat(parser.getOption("--sigma_ang", "Stddev on all three Euler angles for local angular searches (of +/- 3 stddev)", "-1"));
    RFLOAT _sigma_rot = textToFloat(parser.getOption("--sigma_rot", "Stddev on the first Euler angle for local angular searches (of +/- 3 stddev)", "-1"));
    RFLOAT _sigma_tilt = textToFloat(parser.getOption("--sigma_tilt", "Stddev on the second Euler angle for local angular searches (of +/- 3 stddev)", "-1"));
    RFLOAT _sigma_psi = textToFloat(parser.getOption("--sigma_psi", "Stddev on the in-plane angle for local angular searches (of +/- 3 stddev)", "-1"));

    if (_sigma_ang > 0.)
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        // the sigma-values for the orientational prior are in model (and not in sampling) because one might like to estimate them
        // from the data by calculating weighted sums of all angular differences: therefore it needs to be in wsum_model and thus in mymodel.
        mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = _sigma_ang * _sigma_ang;
    }
    else if (_sigma_rot > 0. || _sigma_tilt > 0. || _sigma_psi > 0.)
    {
        mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
        mymodel.sigma2_rot  = (_sigma_rot > 0. ) ? _sigma_rot * _sigma_rot   : 0.;
        mymodel.sigma2_tilt = (_sigma_tilt > 0.) ? _sigma_tilt * _sigma_tilt : 0.;
        mymodel.sigma2_psi  = (_sigma_psi > 0. ) ? _sigma_psi * _sigma_psi   : 0.;
    }
    else
    {
        //default
        // Very small to force the algorithm to take the current orientation
        if (sym_relax_ != "")
        {
            mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
            _sigma_ang = 0.0033;
            mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = _sigma_ang * _sigma_ang;
        }
        else
        {
            mymodel.orientational_prior_mode = NOPRIOR;
            mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = 0.;
        }
    }
    do_skip_align = parser.checkOption("--skip_align", "Skip orientational assignment (only classify)?");
    do_skip_rotate = parser.checkOption("--skip_rotate", "Skip rotational assignment (only translate and classify)?");
    do_bimodal_psi = parser.checkOption("--bimodal_psi", "Do bimodal searches of psi angle?"); // Oct07,2015 - Shaoda, bimodal psi
    do_skip_maximization = false;
    keep_angular_priors_fixed = parser.checkOption("--keep_priors_fixed", "Keep priors fixed, even for local angular searches?");

    // Helical reconstruction
    int helical_section = parser.addSection("Helical reconstruction (in development...)");
    do_helical_refine = parser.checkOption("--helix", "Perform 3D classification or refinement for helices?");
    ignore_helical_symmetry = parser.checkOption("--ignore_helical_symmetry", "Ignore helical symmetry?");
    mymodel.helical_nr_asu = textToInteger(parser.getOption("--helical_nr_asu", "Number of new helical asymmetric units (asu) per box (1 means no helical symmetry is present)", "1"));
    helical_twist_initial = textToFloat(parser.getOption("--helical_twist_initial", "Helical twist (in degrees, positive values for right-handedness)", "0."));
    mymodel.helical_twist_min = textToFloat(parser.getOption("--helical_twist_min", "Minimum helical twist (in degrees, positive values for right-handedness)", "0."));
    mymodel.helical_twist_max = textToFloat(parser.getOption("--helical_twist_max", "Maximum helical twist (in degrees, positive values for right-handedness)", "0."));
    mymodel.helical_twist_inistep = textToFloat(parser.getOption("--helical_twist_inistep", "Initial step of helical twist search (in degrees)", "0."));
    helical_rise_initial = textToFloat(parser.getOption("--helical_rise_initial", "Helical rise (in Angstroms)", "0."));
    mymodel.helical_rise_min = textToFloat(parser.getOption("--helical_rise_min", "Minimum helical rise (in Angstroms)", "0."));
    mymodel.helical_rise_max = textToFloat(parser.getOption("--helical_rise_max", "Maximum helical rise (in Angstroms)", "0."));
    mymodel.helical_rise_inistep = textToFloat(parser.getOption("--helical_rise_inistep", "Initial step of helical rise search (in Angstroms)", "0."));
    helical_nstart = textToInteger(parser.getOption("--helical_nstart", "N-number for the N-start helix (only useful for rotational priors)", "1"));
    helical_z_percentage = textToFloat(parser.getOption("--helical_z_percentage", "This box length along the center of Z axis contains good information of the helix. Important in imposing and refining symmetry", "0.3"));
    helical_tube_inner_diameter = textToFloat(parser.getOption("--helical_inner_diameter", "Inner diameter of helical tubes in Angstroms (for masks of helical references and particles)", "-1."));
    helical_tube_outer_diameter = textToFloat(parser.getOption("--helical_outer_diameter", "Outer diameter of helical tubes in Angstroms (for masks of helical references and particles)", "-1."));
    do_helical_symmetry_local_refinement = parser.checkOption("--helical_symmetry_search", "Perform local refinement of helical symmetry?");
    helical_sigma_distance = textToFloat(parser.getOption("--helical_sigma_distance", "Sigma of distance along the helical tracks", "-1."));
    helical_keep_tilt_prior_fixed = parser.checkOption("--helical_keep_tilt_prior_fixed", "Keep helical tilt priors fixed (at 90 degrees) in global angular searches?");
    if (ignore_helical_symmetry)
    {
        mymodel.helical_nr_asu = 1; // IMPORTANT !
        do_helical_symmetry_local_refinement = false;
        helical_twist_initial = mymodel.helical_twist_min = mymodel.helical_twist_max = mymodel.helical_twist_inistep = 0.;
        helical_rise_initial = mymodel.helical_rise_min = mymodel.helical_rise_max = mymodel.helical_rise_inistep = 0.;
        helical_z_percentage = 0.;
    }
    mymodel.initialiseHelicalParametersLists(helical_twist_initial, helical_rise_initial);
    mymodel.is_helix = do_helical_refine;
    RFLOAT tmp_RFLOAT = 0.;
    if (mymodel.helical_rise_min > mymodel.helical_rise_max)
        SWAP(mymodel.helical_rise_min, mymodel.helical_rise_max, tmp_RFLOAT);
    if (mymodel.helical_twist_min > mymodel.helical_twist_max)
        SWAP(mymodel.helical_twist_min, mymodel.helical_twist_max, tmp_RFLOAT);
    helical_fourier_mask_resols = parser.getOption("--helical_exclude_resols", "Resolutions (in A) along helical axis to exclude from refinement (comma-separated pairs, e.g. 50,5)", "");
    fn_fourier_mask = parser.getOption("--fourier_mask", "Originally-sized, FFTW-centred image with Fourier mask for Projector", "None");

    // CTF, norm, scale, bfactor correction etc.
    int corrections_section = parser.addSection("Corrections");
    do_ctf_correction = parser.checkOption("--ctf", "Perform CTF correction?");
    do_ctf_padding = parser.checkOption("--pad_ctf", "Perform CTF padding to treat CTF aliaising better?");
    if (do_ctf_padding)
        REPORT_ERROR("--pad_ctf currently disabled.");
    intact_ctf_first_peak = parser.checkOption("--ctf_intact_first_peak", "Ignore CTFs until their first peak?");
    refs_are_ctf_corrected = !parser.checkOption("--ctf_uncorrected_ref", "Have the input references not been CTF-amplitude corrected?");
    if (checkParameter(argc, argv, "--ctf_corrected_ref"))
        std::cerr << "Warning: the option --ctf_corrected_ref has been removed. By default, this is assumed to be true. If the reference is not CTF corrected, use --ctf_uncorrected_ref.\n" << std::endl;

    ctf_phase_flipped = parser.checkOption("--ctf_phase_flipped", "Have the data been CTF phase-flipped?");
    only_flip_phases = parser.checkOption("--only_flip_phases", "Only perform CTF phase-flipping? (default is full amplitude-correction)");
    do_norm_correction = parser.checkOption("--norm", "Perform normalisation-error correction?");
    do_scale_correction = parser.checkOption("--scale", "Perform intensity-scale corrections on image groups?");
    // Allow switching off norm and scale (which is on by default in the GUI)
    if (parser.checkOption("--no_norm", "Switch off normalisation-error correction?"))
        do_norm_correction = false;
    if (parser.checkOption("--no_scale", "Switch off intensity-scale corrections on image groups?"))
        do_scale_correction = false;

    do_per_particle_scale = parser.checkOption("--per_particle_scale",
        "Opt-in Empirical-Bayes per-particle intensity scaling via _rlnCtfScalefactor (helpful for tilted/noisy/mixed-quality data)");
    const bool explicit_no_pps_init = parser.checkOption("--no_per_particle_scale", "Switch off opt-in per-particle intensity scaling");
    if (explicit_no_pps_init)
        do_per_particle_scale = false;
    per_particle_scale_min = textToFloat(parser.getOption("--per_particle_scale_min",
        "Minimum allowed per-particle scale factor", "0.1"));
    per_particle_scale_max = textToFloat(parser.getOption("--per_particle_scale_max",
        "Maximum allowed per-particle scale factor", "4.0"));
    per_particle_scale_prior = textToFloat(parser.getOption("--per_particle_scale_prior",
        "Gaussian prior precision (1/sigma^2) shrinking noisy per-particle scales toward 1.0 (0 = pure ML)", "4.0"));
    per_particle_scale_start_iter = textToInteger(parser.getOption("--per_particle_scale_start_iter",
        "First iteration at which to update per-particle scale factors", "2"));
    per_particle_scale_freeze_after_iter = textToInteger(parser.getOption("--per_particle_scale_freeze_after_iter",
        "Last iteration at which to update per-particle scale factors (-1 = never freeze)", "-1"));
    do_per_particle_scale_consensus_init = parser.checkOption("--per_particle_scale_consensus_init",
        "Initialise per-particle scales from initial 3D consensus reference before Class3D iter 1, then freeze");
    if (do_per_particle_scale_consensus_init && !explicit_no_pps_init)
        do_per_particle_scale = true;
    do_reset_per_particle_scale = parser.checkOption("--reset_per_particle_scale",
        "Reset all input _rlnCtfScalefactor values to 1.0 before starting refinement");
#ifdef RELION_PPS_EXP
    {
        std::string pps_coarse_arg = parser.getOption("--pps_exp_coarse",
            "Use profiled per-particle scale in coarse diff2 pass as well (1=yes, 0=fine-only)", "1");
        if (!pps_coarse_arg.empty() && pps_coarse_arg[0] == '-')
            do_pps_exp_coarse = true;
        else
            do_pps_exp_coarse = (textToInteger(pps_coarse_arg) != 0);
        if (parser.checkOption("--no_pps_exp_coarse",
            "Disable profiled per-particle scale in coarse diff2 pass (fine-only)"))
            do_pps_exp_coarse = false;
        do_pps_exp_laplace = parser.checkOption("--pps_exp_laplace",
            "Include Laplace marginalization term +0.5*log((AA+tau)/tau) in profiled pose+scale likelihood");
        if (do_pps_exp_laplace)
        {
            std::string lap_arg = parser.getOption("--pps_exp_laplace",
                "Include Laplace marginalization term +0.5*log((AA+tau)/tau) in profiled pose+scale likelihood", "1");
            if (lap_arg == "0" || lap_arg == "false" || lap_arg == "False")
                do_pps_exp_laplace = false;
        }
    }
#endif

    // SGD stuff
    int grad_section = parser.addSection("Stochastic Gradient Descent");
    gradient_refine = parser.checkOption("--grad", "Perform gradient based optimisation (instead of default expectation-maximization)");
    grad_em_iters = textToInteger(parser.getOption("--grad_em_iters", "Number of iterations at the end of a gradient refinement using Expectation-Maximization", "0"));
    // Stochastic EM is implemented as a variant of SGD, though it is really a different algorithm!

    grad_ini_frac = textToFloat(parser.getOption("--grad_ini_frac", "Fraction of iterations in the initial phase of refinement", "0.3"));
    grad_fin_frac = textToFloat(parser.getOption("--grad_fin_frac", "Fraction of iterations in the final phase of refinement", "0.2"));

    if (grad_ini_frac <= 0 || 1 <= grad_ini_frac)
        REPORT_ERROR("Invalid value for --grad_ini_frac.");
    if (grad_fin_frac <= 0 || 1 <= grad_fin_frac)
        REPORT_ERROR("Invalid value for --grad_fin_frac.");

    if (grad_ini_frac + grad_fin_frac > 0.9) {
        RFLOAT sum = grad_ini_frac + grad_fin_frac + 0.1;
        grad_ini_frac /= sum;
        grad_fin_frac /= sum;
    }
    grad_ini_iter = nr_iter * grad_ini_frac;
    grad_fin_iter = nr_iter * grad_fin_frac;
    grad_inbetween_iter = nr_iter - grad_ini_iter - grad_fin_iter;
    if (grad_inbetween_iter < 0)
        grad_inbetween_iter = 0;

    grad_min_resol = textToInteger(parser.getOption("--grad_min_resol", "Adjusting the signal under-estimation during gradient optimization to this resolution.", "20"));
    grad_ini_resol = textToInteger(parser.getOption("--grad_ini_resol", "Resolution cutoff during the initial gradient refinement iterations (A)", "-1"));
    grad_fin_resol = textToInteger(parser.getOption("--grad_fin_resol", "Resolution cutoff during the final gradient refinement iterations (A)", "-1"));
    grad_ini_subset_size = textToInteger(parser.getOption("--grad_ini_subset", "Mini-batch size during the initial gradient refinement iterations", "-1"));
    grad_fin_subset_size = textToInteger(parser.getOption("--grad_fin_subset", "Mini-batch size during the final gradient refinement iterations", "-1"));
    mu = textToFloat(parser.getOption("--mu", "Momentum parameter for gradient refinement updates", "0.9"));

    grad_stepsize = textToFloat(parser.getOption("--grad_stepsize", "Step size parameter for gradient optimisation.", "-1"));
    grad_stepsize_scheme = parser.getOption("--grad_stepsize_scheme",
            "Gradient step size updates scheme. Valid values are plain or <inflate>-step . Where <inflate> is the initial inflate.","");

    write_every_grad_iter = textToInteger(parser.getOption("--grad_write_iter", "Write out model every so many iterations in SGD (default is writing out all iters)", "10"));
    maximum_significants_arg = textToInteger(parser.getOption("--maxsig", "Maximum number of most significant poses & translations to consider", "-1"));
    do_init_blobs = !parser.checkOption("--no_init_blobs", "Use this to switch off initializing models with random Gaussians (which is new in relion-4.0).");
    do_som = parser.checkOption("--som", "Calculate self-organizing map instead of classification.");
    som_starting_nodes = textToInteger(parser.getOption("--som_ini_nodes", "Number of initial SOM nodes.", "2"));
    som_connectivity = textToFloat(parser.getOption("--som_connectivity", "Number of average active neighbour connections.", "5.0"));
    som_inactivity_threshold = textToFloat(parser.getOption("--som_inactivity_threshold", "Threshold for inactivity before node is dropped.", "0.01"));
    som_neighbour_pull = textToFloat(parser.getOption("--som_neighbour_pull", "Portion of gradient applied to connected nodes.", "0.2"));
    class_inactivity_threshold = textToFloat(parser.getOption("--class_inactivity_threshold", "Replace classes with little activity during gradient based classification.", "0"));

    if (do_som && !gradient_refine)
        REPORT_ERROR("SOM can only be calculated with a gradient optimization.");

    if (do_som && mymodel.nr_classes < 3)
        REPORT_ERROR("Too low maximum class limit for SOM calculations.");

    if (do_som && som_starting_nodes > mymodel.nr_classes)
        REPORT_ERROR("Cannot initiate more nodes than maximum number of nodes.");

    if (som_neighbour_pull < 0 || 1 <= som_neighbour_pull)
        REPORT_ERROR("--som_neighbour_pull should be more then or equal to zero and less than one.");

    // Subtomo Avg stuff
    int subtomogram_section = parser.addSection("Subtomogram averaging");
    normalised_subtomos = parser.checkOption("--normalised_subtomo", "Have subtomograms been multiplicity normalised? (Default=False)");
    do_skip_subtomo_correction = parser.checkOption("--skip_subtomo_multi", "Skip subtomo multiplicity correction");
    ctf3d_squared = !parser.checkOption("--ctf3d_not_squared", "CTF3D files contain sqrt(CTF^2) patterns");
    subtomo_multi_thr = textToFloat(parser.getOption("--subtomo_multi_thr", "Threshold to remove marginal voxels during expectation", "0.01"));

    // Computation stuff
    // The number of threads is always read from the command line
    int computation_section = parser.addSection("Computation");
    x_pool = textToInteger(parser.getOption("--pool", "Number of images to pool for each thread task", "1"));
    nr_threads = textToInteger(parser.getOption("--j", "Number of threads to run in parallel (only useful on multi-core machines)", "1"));
    combine_weights_thru_disc = !parser.checkOption("--dont_combine_weights_via_disc", "Send the large arrays of summed weights through the MPI network, instead of writing large files to disc");
    do_shifts_onthefly = parser.checkOption("--onthefly_shifts", "Calculate shifted images on-the-fly, do not store precalculated ones in memory");
    do_parallel_disc_io = !parser.checkOption("--no_parallel_disc_io", "Do NOT let parallel (MPI) processes access the disc simultaneously (use this option with NFS)");
    do_preread_images  = parser.checkOption("--preread_images", "Use this to let the leader process read all particles into memory. Be careful you have enough RAM for large data sets!");
    fn_scratch = parser.getOption("--scratch_dir", "If provided, particle stacks will be copied to this local scratch disk prior to refinement.", "");
    do_auto_scratch = parser.checkOption("--auto_scratch", "Opt-in: automatically stage particle stacks to local NVMe scratch ($RELION_AUTO_SCRATCH_ROOT / $TMPDIR / /tmp) when free space exceeds 2x stack size.");
    keep_free_scratch_Gb = textToFloat(parser.getOption("--keep_free_scratch", "Space available for copying particle stacks (in Gb)", "10"));
    do_reuse_scratch = parser.checkOption("--reuse_scratch", "Re-use data on scratchdir, instead of wiping it and re-copying all data.");
    keep_scratch = parser.checkOption("--keep_scratch", "Don't remove scratch after convergence. Following jobs that use EXACTLY the same particles should use --reuse_scratch.");
    do_fast_subsets = parser.checkOption("--fast_subsets", "Use faster optimisation by using subsets of the data in the first 15 iterations");
#ifdef ALTCPU
    do_cpu = parser.checkOption("--cpu", "Use intel vectorisation implementation for CPU");
#else
    do_cpu = false;
#endif

#ifdef _SYCL_ENABLED
	char* pEnvSyclCuda = std::getenv("relionSyclUseCuda");
	std::string strSyclCuda = (pEnvSyclCuda == nullptr) ? "0" : pEnvSyclCuda;
	std::transform(strSyclCuda.begin(), strSyclCuda.end(), strSyclCuda.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
	const bool isSyclCuda = (strSyclCuda == "1" || strSyclCuda == "on") ? true : false;

	char* pEnvSyclHip = std::getenv("relionSyclUseHip");
	std::string strSyclHip = (pEnvSyclHip == nullptr) ? "0" : pEnvSyclHip;
	std::transform(strSyclHip.begin(), strSyclHip.end(), strSyclHip.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
	const bool isSyclHip = (strSyclHip == "1" || strSyclHip == "on") ? true : false;

	do_sycl = parser.checkOption("--gpu", "Use available SYCL Level Zero GPU resources for some calculations");
	if(! do_sycl) do_sycl = parser.checkOption("--sycl", "Use available SYCL Level Zero GPU resources for some calculations");
	do_sycl_levelzero = parser.checkOption("--sycl-levelzero", "Use available SYCL Level Zero GPU resources for some calculations");
	do_sycl_cuda = parser.checkOption("--sycl-cuda", "Use available SYCL CUDA GPU resources for some calculations");
	do_sycl_hip = parser.checkOption("--sycl-hip", "Use available SYCL HIP GPU resources for some calculations");
	do_sycl_opencl = parser.checkOption("--sycl-opencl", "Use available SYCL OpenCL GPU resources for some calculations");
	do_sycl_cpu = parser.checkOption("--sycl-cpu", "Use available SYCL OpenCL CPU resources for some calculations");

	if(do_sycl_levelzero)
		gpu_ids = parser.getOption("--sycl-levelzero", "Device ids for each MPI-thread","default");
	else if(do_sycl_cuda)
		gpu_ids = parser.getOption("--sycl-cuda", "Device ids for each MPI-thread","default");
	else if(do_sycl_hip)
		gpu_ids = parser.getOption("--sycl-hip", "Device ids for each MPI-thread","default");
	else if(do_sycl_opencl)
		gpu_ids = parser.getOption("--sycl-opencl", "Device ids for each MPI-thread","default");
	else if(do_sycl_cpu)
		gpu_ids = parser.getOption("--sycl-cpu", "Device ids for each MPI-thread","default");
	else if (do_sycl)
	{
		gpu_ids = parser.getOption("--gpu", "Device ids for each MPI-thread","default");
		if (gpu_ids == "default")
			gpu_ids = parser.getOption("--sycl", "Device ids for each MPI-thread","default");
	}

	if (isSyclCuda && do_sycl)
		do_sycl_cuda = true;
	else if (isSyclHip && do_sycl)
		do_sycl_hip = true;
	else if (do_sycl)
		do_sycl_levelzero = true;
	if (do_sycl_levelzero || do_sycl_cuda || do_sycl_hip || do_sycl_opencl || do_sycl_cpu)
		do_sycl = true;
#else
	do_sycl = false;
	do_sycl_levelzero = do_sycl_cuda = do_sycl_hip = do_sycl_opencl = do_sycl_cpu = false;

    do_gpu = parser.checkOption("--gpu", "Use available gpu resources for some calculations");
    gpu_ids = parser.getOption("--gpu", "Device ids for each MPI-thread","default");
#endif
#if !defined _CUDA_ENABLED && !defined _HIP_ENABLED
    if(do_gpu)
    {
        std::cerr << "+ WARNING : Relion was compiled without CUDA >= 7.0 or HIP with ROCm >= 4.0 - you do NOT have support for GPUs" << std::endl;
        do_gpu = false;
    }
#endif
    double raw_reqSize = textToDouble(parser.getOption("--free_gpu_memory", "GPU device memory (in Mb) to leave free after allocation.", "0"));
    if (raw_reqSize < 0)
        REPORT_ERROR("Invalid free_gpu_memory value.");
    explicit_free_gpu_memory = (raw_reqSize > 0.0);
    double temp_reqSize = raw_reqSize;
    if(!do_zero_mask)
        temp_reqSize += 100;
    temp_reqSize *= 1000*1000;
    requested_free_gpu_memory = temp_reqSize;

    // Expert options
    int expert_section = parser.addSection("Expert options");
    mymodel.padding_factor = textToFloat(parser.getOption("--pad", "Oversampling factor for the Fourier transforms of the references", "2"));

    ref_angpix = textToFloat(parser.getOption("--ref_angpix", "Pixel size (in A) for the input reference (default is to read from header)", "-1."));
    mymodel.interpolator = (parser.checkOption("--NN", "Perform nearest-neighbour instead of linear Fourier-space interpolation?")) ? NEAREST_NEIGHBOUR : TRILINEAR;
    mymodel.r_min_nn = textToInteger(parser.getOption("--r_min_nn", "Minimum number of Fourier shells to perform linear Fourier-space interpolation", "10"));
    verb = textToInteger(parser.getOption("--verb", "Verbosity (1=normal, 0=silent)", "1"));
    random_seed = textToInteger(parser.getOption("--random_seed", "Number for the random seed generator", "-1"));
    max_coarse_size = textToInteger(parser.getOption("--coarse_size", "Maximum image size for the first pass of the adaptive sampling approach", "-1"));
    adaptive_fraction = textToFloat(parser.getOption("--adaptive_fraction", "Fraction of the weights to be considered in the first pass of adaptive oversampling ", "0.999"));
    width_mask_edge = textToInteger(parser.getOption("--maskedge", "Width of the soft edge of the spherical mask (in pixels). The default is 10 for helical refinement, otherwise 5.", "5"));
    // If we're doing helical, and maskedge is not given, use a default maskedge of 10
    if (helical_tube_outer_diameter > 0. && !checkParameter(argc, argv, "--maskedge")) width_mask_edge = 10.;
    fix_sigma_noise = parser.checkOption("--fix_sigma_noise", "Fix the experimental noise spectra?");
    fix_sigma_offset = parser.checkOption("--fix_sigma_offset", "Fix the stddev in the origin offsets?");
    incr_size = textToInteger(parser.getOption("--incr_size", "Number of Fourier shells beyond the current resolution to be included in refinement", "10"));
    do_print_metadata_labels = parser.checkOption("--print_metadata_labels", "Print a table with definitions of all metadata labels, and exit");
    do_print_symmetry_ops = parser.checkOption("--print_symmetry_ops", "Print all symmetry transformation matrices, and exit");
    strict_highres_exp = textToFloat(parser.getOption("--strict_highres_exp", "High resolution limit (in Angstrom) to restrict probability calculations in the expectation step", "-1"));
    strict_lowres_exp = textToFloat(parser.getOption("--strict_lowres_exp", "Low resolution limit (in Angstrom) to restrict probability calculations in the expectation step", "-1"));
    dont_raise_norm_error = parser.checkOption("--dont_check_norm", "Skip the check whether the images are normalised correctly");
    do_always_cc  = parser.checkOption("--always_cc", "Perform CC-calculation in all iterations (useful for faster denovo model generation?)");
    do_phase_random_fsc = parser.checkOption("--solvent_correct_fsc", "Correct FSC curve for the effects of the solvent mask?");
    do_skip_maximization = parser.checkOption("--skip_maximize", "Skip maximization step (only write out data.star file)?");
    failsafe_threshold = textToInteger(parser.getOption("--failsafe_threshold", "Maximum number of particles permitted to be handled by fail-safe mode, due to zero sum of weights, before exiting with an error (GPU only).", "40"));

    do_blush = parser.checkOption("--blush", "Perform the reconstruction with the Blush algorithm.");
    blush_model = parser.getOption("--blush_model", "File location of a non-standard blush model", "");
    skip_spectral_trailing = parser.checkOption("--blush_skip_spectral_trailing", "Skip spectral trailing during Blush reconstruction (WARNING: This may inflate resolution estimates)");

    do_external_reconstruct = parser.checkOption("--external_reconstruct", "Perform the reconstruction step outside relion_refine, e.g. for learned priors?)");
    nr_iter_max = textToInteger(parser.getOption("--auto_iter_max", "In auto-refinement, stop at this iteration.", "999"));
    auto_ignore_angle_changes = parser.checkOption("--auto_ignore_angles", "In auto-refinement, update angular sampling regardless of changes in orientations for convergence. This makes convergence faster.");
    auto_resolution_based_angles= parser.checkOption("--auto_resol_angles", "In auto-refinement, update angular sampling based on resolution-based required sampling. This makes convergence faster.");
    allow_coarser_samplings = parser.checkOption("--allow_coarser_sampling", "In 2D/3D classification, allow coarser angular and translational samplings if accuracies are bad (typically in earlier iterations.");
    do_trust_ref_size = parser.checkOption("--trust_ref_size", "Trust the pixel and box size of the input reference; by default the program will die if these are different from the first optics group of the data");
    minimum_nr_particles_sigma2_noise = textToInteger(parser.getOption("--nr_parts_sigma2noise", "Number of particles (per optics group) for initial noise spectra estimation (default 1000 for SPA and 100 for STA).", "-1"));
    // Track B4a-1: Class3D early stopping, conservative dynamic auto-masking, and true focused refinement/classification
    class3d_early_stop_pct = textToFloat(parser.getOption("--class3d_early_stop_pct",
        "Stop Class3D early when optimal class changes <= this percentage (-1 = OFF)", "-1"));
    class3d_early_stop_min_iter = textToInteger(parser.getOption("--class3d_early_stop_min_iter",
        "Minimum iteration before Class3D early stopping can trigger", "10"));
    class3d_early_stop_patience = textToInteger(parser.getOption("--class3d_early_stop_patience",
        "Number of consecutive iterations meeting Class3D early stop criterion before stopping", "2"));
    class3d_early_stop_streak = 0;

    do_dynamic_automask = parser.checkOption("--dynamic_automask",
        "Enable conservative Gold-Standard-pure dynamic auto-masking in 3D auto-refine");
    if (parser.checkOption("--no_dynamic_automask", "Switch off dynamic auto-masking"))
        do_dynamic_automask = false;
    dynamic_automask_min_res = textToFloat(parser.getOption("--dynamic_automask_min_res",
        "Minimum resolution (in Angstrom) required before dynamic auto-masking activates", "12.0"));
    dynamic_automask_min_iter = textToInteger(parser.getOption("--dynamic_automask_min_iter",
        "Minimum iteration required before dynamic auto-masking activates", "3"));
    dynamic_automask_lowpass = textToFloat(parser.getOption("--dynamic_automask_lowpass",
        "Low-pass filter cutoff (in Angstrom) applied independently to each half-map before dynamic mask generation", "15.0"));
    dynamic_automask_extend = textToFloat(parser.getOption("--dynamic_automask_extend",
        "Binary mask extension radius (in Angstrom) for dynamic auto-masking", "6.0"));
    dynamic_automask_edge = textToFloat(parser.getOption("--dynamic_automask_edge",
        "Soft raised-cosine edge width (in Angstrom) for dynamic auto-masking", "12.0"));
    dynamic_automask_thresh = textToFloat(parser.getOption("--dynamic_automask_thresh",
        "Manual density threshold for dynamic auto-masking (-1 = auto)", "-1"));
    fn_dynamic_automask_envelope = parser.getOption("--dynamic_automask_envelope",
        "Optional loose 3D envelope mask (values in [0,1]) used initially before dynamic auto-masking activates and as an outer soft boundary thereafter (implies --dynamic_automask unless --no_dynamic_automask)", "");
    if (fn_dynamic_automask_envelope == "None")
        fn_dynamic_automask_envelope = "";
    if (!fn_dynamic_automask_envelope.empty() &&
        !parser.checkOption("--no_dynamic_automask", "Switch off dynamic auto-masking"))
        do_dynamic_automask = true;

    fn_focused_mask = parser.getOption("--focused_mask",
        "Focused 3D mask for true focused refinement/classification (COM pivot + optional on-the-fly subtraction)", "");
    if (fn_focused_mask == "None")
        fn_focused_mask = "";
    do_focused_mask = !fn_focused_mask.empty();
    {
        const bool no_pivot = parser.checkOption("--no_focused_center_pivot",
            "Disable COM center-of-mass pivot in focused refinement/classification");
        do_focused_center_pivot = do_focused_mask && !no_pivot;
    }
    fn_focused_subtract_ref = parser.getOption("--focused_subtract_ref",
        "Consensus 3D reference map for on-the-fly subtraction of (1 - focused_mask) * ref", "");
    if (fn_focused_subtract_ref == "None")
        fn_focused_subtract_ref = "";
    fn_focused_subtract_ref_half1 = parser.getOption("--focused_subtract_ref_half1",
        "Half-1 consensus 3D reference map for Gold-Standard-pure on-the-fly focused subtraction", "");
    if (fn_focused_subtract_ref_half1 == "None")
        fn_focused_subtract_ref_half1 = "";
    fn_focused_subtract_ref_half2 = parser.getOption("--focused_subtract_ref_half2",
        "Half-2 consensus 3D reference map for Gold-Standard-pure on-the-fly focused subtraction", "");
    if (fn_focused_subtract_ref_half2 == "None")
        fn_focused_subtract_ref_half2 = "";
    fn_focused_consensus_poses = "";
    continued_was_focused = false;
    do_focused_subtract = do_focused_mask &&
        (!fn_focused_subtract_ref.empty() ||
         !fn_focused_subtract_ref_half1.empty() ||
         !fn_focused_subtract_ref_half2.empty());

    ///////////////// Special stuff for first iteration (only accessible via CL, not through readSTAR ////////////////////

    // When reading from the CL: always start at iteration 1 and subset 1
    iter = 0;
    // When starting from CL: always calculate initial sigma_noise
    do_calculate_initial_sigma_noise = true;
    // Start average norm correction at 1!
    mymodel.avg_norm_correction = 1.;
    // Always initialise the PDF of the directions
    directions_have_changed = true;

    // Only reconstruct and join random halves are only available when continuing an old run
    do_join_random_halves = false;

    // For auto-sampling and convergence check
    nr_iter_wo_resol_gain = 0;
    nr_iter_wo_large_hidden_variable_changes = 0;
    current_changes_optimal_classes = 9999999;
    current_changes_optimal_offsets = 999.;
    current_changes_optimal_orientations = 999.;
    smallest_changes_optimal_classes = 9999999;
    smallest_changes_optimal_offsets = 999.;
    smallest_changes_optimal_orientations = 999.;
    acc_rot = acc_trans = 999.;

    best_resol_thus_far = 1./999.;
    has_converged = false;
    has_high_fsc_at_limit = false;
    has_large_incr_size_iter_ago = 0;
    do_initialise_bodies = false;

    // By default, start with nr_bodies to 1
    mymodel.nr_bodies = 1;
    fn_body_masks = "None";

    // Debugging/analysis/hidden stuff
    do_map = !checkParameter(argc, argv, "--no_map");
    minres_map = textToInteger(getParameter(argc, argv, "--minres_map", "5"));
    abort_at_resolution = textToFloat(parser.getOption("--abort_at_resolution", "Abort when resolution reaches beyond this value", "-1", true));
    do_bfactor = checkParameter(argc, argv, "--bfactor");
    gridding_nr_iter = textToInteger(getParameter(argc, argv, "--gridding_iter", "10"));
    debug1 = textToFloat(getParameter(argc, argv, "--debug1", "0"));
    debug2 = textToFloat(getParameter(argc, argv, "--debug2", "0"));
    debug3 = textToFloat(getParameter(argc, argv, "--debug3", "0"));
    // Read in initial sigmaNoise spectrum
    fn_sigma = getParameter(argc, argv, "--sigma","");
    do_calculate_initial_sigma_noise = (fn_sigma == "") ? true : false;
    sigma2_fudge = textToFloat(getParameter(argc, argv, "--sigma2_fudge", "1"));
    do_acc_currentsize_despite_highres_exp = checkParameter(argc, argv, "--accuracy_current_size");
    do_sequential_halves_recons  = checkParameter(argc, argv, "--sequential_halves_recons");
    do_always_join_random_halves = checkParameter(argc, argv, "--always_join_random_halves");
    do_use_all_data = checkParameter(argc, argv, "--use_all_data");
    do_only_sample_tilt  = checkParameter(argc, argv, "--only_sample_tilt");
    minimum_angular_sampling = textToFloat(getParameter(argc, argv, "--minimum_angular_sampling", "0"));
    maximum_angular_sampling = textToFloat(getParameter(argc, argv, "--maximum_angular_sampling", "0"));
    asymmetric_padding = parser.checkOption("--asymmetric_padding", "", "false", true);
    skip_gridding = !parser.checkOption("--dont_skip_gridding", "Perform gridding in the reconstruction step (obsolete?)");
    debug_split_random_half = textToInteger(getParameter(argc, argv, "--debug_split_random_half", "0"));
    skip_realspace_helical_sym = parser.checkOption("--skip_realspace_helical_sym", "", "false", true);

	min_sigma2_offset = textToFloat(parser.getOption("--min_sigma2_offset", "Lower bound for sigma2 for offset", "2.", true));

#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::parseInitial Done"<<std::endl;
#endif
}

void MlOptimiser::read(FileName fn_in, int rank, bool do_prevent_preread)
{
//#define DEBUG_READ
#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::readStar entering ..."<<std::endl;
#endif

    if (rank == 0)
        std::cout << " Reading in optimiser.star ..." << std::endl;

    // Open input file
    std::ifstream in(fn_in.data(), std::ios_base::in);
    if (in.fail())
        REPORT_ERROR( (std::string) "MlOptimiser::readStar: File " + fn_in + " cannot be read." );

    MetaDataTable MD;

    // Read general stuff
    FileName fn_model, fn_model2, fn_sampling;
    MD.readStar(in, "optimiser_general");
    in.close();

    if (!MD.getValue(EMDL_OPTIMISER_OUTPUT_ROOTNAME, fn_out) ||
        !MD.getValue(EMDL_OPTIMISER_MODEL_STARFILE, fn_model) ||
        !MD.getValue(EMDL_OPTIMISER_DATA_STARFILE, fn_data) ||
        !MD.getValue(EMDL_OPTIMISER_SAMPLING_STARFILE, fn_sampling) ||
        !MD.getValue(EMDL_OPTIMISER_ITERATION_NO, iter) ||
        !MD.getValue(EMDL_OPTIMISER_NR_ITERATIONS, nr_iter) ||
        !MD.getValue(EMDL_OPTIMISER_DO_SPLIT_RANDOM_HALVES, do_split_random_halves) ||
        !MD.getValue(EMDL_OPTIMISER_LOWRES_JOIN_RANDOM_HALVES, low_resol_join_halves) ||
        !MD.getValue(EMDL_OPTIMISER_ADAPTIVE_OVERSAMPLING, adaptive_oversampling) ||
        !MD.getValue(EMDL_OPTIMISER_ADAPTIVE_FRACTION, adaptive_fraction) ||
        !MD.getValue(EMDL_OPTIMISER_RANDOM_SEED, random_seed) ||
        !MD.getValue(EMDL_OPTIMISER_PARTICLE_DIAMETER, particle_diameter) ||
        !MD.getValue(EMDL_OPTIMISER_WIDTH_MASK_EDGE, width_mask_edge) ||
        !MD.getValue(EMDL_OPTIMISER_DO_ZERO_MASK, do_zero_mask) ||
        !MD.getValue(EMDL_OPTIMISER_DO_SOLVENT_FLATTEN, do_solvent) ||
        !MD.getValue(EMDL_OPTIMISER_SOLVENT_MASK_NAME, fn_mask) ||
        !MD.getValue(EMDL_OPTIMISER_SOLVENT_MASK2_NAME, fn_mask2) ||
        !MD.getValue(EMDL_OPTIMISER_TAU_SPECTRUM_NAME, fn_tau) ||
        !MD.getValue(EMDL_OPTIMISER_MAX_COARSE_SIZE, max_coarse_size) ||
        !MD.getValue(EMDL_OPTIMISER_HIGHRES_LIMIT_EXP, strict_highres_exp) ||
        !MD.getValue(EMDL_OPTIMISER_INCR_SIZE, incr_size) ||
        !MD.getValue(EMDL_OPTIMISER_DO_MAP, do_map) ||
        !MD.getValue(EMDL_OPTIMISER_DO_AUTO_REFINE, do_auto_refine) ||
        !MD.getValue(EMDL_OPTIMISER_AUTO_LOCAL_HP_ORDER, autosampling_hporder_local_searches) ||
        !MD.getValue(EMDL_OPTIMISER_NR_ITER_WO_RESOL_GAIN, nr_iter_wo_resol_gain) ||
        !MD.getValue(EMDL_OPTIMISER_BEST_RESOL_THUS_FAR, best_resol_thus_far) ||
        !MD.getValue(EMDL_OPTIMISER_NR_ITER_WO_HIDDEN_VAR_CHANGES, nr_iter_wo_large_hidden_variable_changes) ||
        !MD.getValue(EMDL_OPTIMISER_DO_SKIP_ALIGN, do_skip_align) ||
        //!MD.getValue(EMDL_OPTIMISER_DO_SKIP_ROTATE, do_skip_rotate) ||
        !MD.getValue(EMDL_OPTIMISER_ACCURACY_ROT, acc_rot) ||
        !MD.getValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_ORIENTS, current_changes_optimal_orientations) ||
        !MD.getValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_OFFSETS, current_changes_optimal_offsets) ||
        !MD.getValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_CLASSES, current_changes_optimal_classes) ||
        !MD.getValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_ORIENTS, smallest_changes_optimal_orientations) ||
        !MD.getValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_OFFSETS, smallest_changes_optimal_offsets) ||
        !MD.getValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_CLASSES, smallest_changes_optimal_classes) ||
        !MD.getValue(EMDL_OPTIMISER_HAS_CONVERGED, has_converged) ||
        !MD.getValue(EMDL_OPTIMISER_HAS_HIGH_FSC_AT_LIMIT, has_high_fsc_at_limit) ||
        !MD.getValue(EMDL_OPTIMISER_HAS_LARGE_INCR_SIZE_ITER_AGO, has_large_incr_size_iter_ago) ||
        !MD.getValue(EMDL_OPTIMISER_DO_CORRECT_NORM, do_norm_correction) ||
        !MD.getValue(EMDL_OPTIMISER_DO_CORRECT_SCALE, do_scale_correction) ||
        !MD.getValue(EMDL_OPTIMISER_DO_CORRECT_CTF, do_ctf_correction) ||
        !MD.getValue(EMDL_OPTIMISER_IGNORE_CTF_UNTIL_FIRST_PEAK, intact_ctf_first_peak) ||
        !MD.getValue(EMDL_OPTIMISER_DATA_ARE_CTF_PHASE_FLIPPED, ctf_phase_flipped) ||
        !MD.getValue(EMDL_OPTIMISER_DO_ONLY_FLIP_CTF_PHASES, only_flip_phases) ||
        !MD.getValue(EMDL_OPTIMISER_REFS_ARE_CTF_CORRECTED, refs_are_ctf_corrected) ||
        !MD.getValue(EMDL_OPTIMISER_FIX_SIGMA_NOISE, fix_sigma_noise) ||
        !MD.getValue(EMDL_OPTIMISER_FIX_SIGMA_OFFSET, fix_sigma_offset) ||
        !MD.getValue(EMDL_OPTIMISER_MAX_NR_POOL, nr_pool)  )
        REPORT_ERROR("MlOptimiser::readStar: incorrect optimiser_general table");

    // Backward compatibility with RELION-1.4
    if (!MD.getValue(EMDL_OPTIMISER_LOCAL_SYMMETRY_FILENAME, fn_local_symmetry))
        fn_local_symmetry = "None";
    if (!MD.getValue(EMDL_OPTIMISER_DO_HELICAL_REFINE, do_helical_refine))
        do_helical_refine = false;
    if (!MD.getValue(EMDL_OPTIMISER_IGNORE_HELICAL_SYMMETRY, ignore_helical_symmetry))
        ignore_helical_symmetry = false;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_TWIST_INITIAL, helical_twist_initial))
        helical_twist_initial = 0.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_RISE_INITIAL, helical_rise_initial))
            helical_rise_initial = 0.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_Z_PERCENTAGE, helical_z_percentage))
        helical_z_percentage = 0.3;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_NSTART, helical_nstart))
        helical_nstart = 1;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_TUBE_INNER_DIAMETER, helical_tube_inner_diameter))
        helical_tube_inner_diameter = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_TUBE_OUTER_DIAMETER, helical_tube_outer_diameter))
        helical_tube_outer_diameter = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_SYMMETRY_LOCAL_REFINEMENT, do_helical_symmetry_local_refinement))
        do_helical_symmetry_local_refinement = false;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_SIGMA_DISTANCE, helical_sigma_distance))
        helical_sigma_distance = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_HELICAL_KEEP_TILT_PRIOR_FIXED, helical_keep_tilt_prior_fixed))
            helical_keep_tilt_prior_fixed = false;
    // New SGD (13Feb2018)
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_REFINE, gradient_refine))
        gradient_refine = false;
    if (!MD.getValue(EMDL_OPTIMISER_DO_GRAD, do_grad))
        do_grad = false;
    grad_pseudo_halfsets = do_grad;
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_EM_ITERS, grad_em_iters))
        grad_em_iters = 1;
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_HAS_CONVERGED, grad_has_converged))
        grad_has_converged = false;
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_CURRENT_STEPSIZE, grad_current_stepsize))
        grad_current_stepsize = 0.9;
    if (!MD.getValue(EMDL_OPTIMISER_AUTO_SUBSET_ORDER, auto_subset_size_order))
        auto_subset_size_order = 0;
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_SUSPEND_FINER_SAMPLING_ITER, grad_suspended_finer_sampling_iter))
        grad_suspended_finer_sampling_iter = 0;
    if (!MD.getValue(EMDL_OPTIMISER_GRAD_SUSPEND_LOCAL_SAMPLING_ITER, grad_suspended_local_searches_iter))
        grad_suspended_local_searches_iter = -1;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_STEPSIZE, grad_stepsize))
        grad_stepsize = -1;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_STEPSIZE_SCHEME, grad_stepsize_scheme))
        grad_stepsize_scheme = "";
    if (!MD.getValue(EMDL_OPTIMISER_TAU2_FUDGE_SCHEME, tau2_fudge_scheme))
        tau2_fudge_scheme = "";
    if (!MD.getValue(EMDL_OPTIMISER_TAU2_FUDGE_ARG, tau2_fudge_arg))
        tau2_fudge_arg = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_INI_FRAC, grad_ini_frac)) {
        grad_ini_frac = 0.3;
        grad_ini_iter = nr_iter * grad_ini_frac;
    }
    if (!MD.getValue(EMDL_OPTIMISER_SGD_FIN_FRAC, grad_fin_frac)) {
        grad_fin_frac = 0.2;
        grad_ini_iter = nr_iter * grad_fin_frac;
    }
    if (!MD.getValue(EMDL_OPTIMISER_SGD_MIN_RESOL, grad_min_resol))
        grad_min_resol = 20.;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_INI_RESOL, grad_ini_resol))
        grad_ini_resol = 35.;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_FIN_RESOL, grad_fin_resol))
        grad_fin_resol = 15.;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_INI_SUBSET_SIZE, grad_ini_subset_size))
        grad_ini_subset_size = -1;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_FIN_SUBSET_SIZE, grad_fin_subset_size))
        grad_fin_subset_size = -1;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_MU, mu))
        mu = 0.9;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_CLASS_INACTIVITY_THRESHOLD, class_inactivity_threshold))
        class_inactivity_threshold = 0.;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_MU, mu))
        mu = 0.9;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_SUBSET_SIZE, subset_size))
        subset_size = -1;
    if (!MD.getValue(EMDL_OPTIMISER_SGD_WRITE_EVERY_SUBSET, write_every_grad_iter))
        write_every_grad_iter = 1;
    if (!MD.getValue(EMDL_MAX_SIGNIFICANTS, maximum_significants_arg))
        maximum_significants_arg = -1;
    if (!MD.getValue(EMDL_BODY_STAR_FILE, fn_body_masks))
        fn_body_masks = "None";
    if (!MD.getValue(EMDL_OPTIMISER_DO_SOLVENT_FSC, do_phase_random_fsc))
        do_phase_random_fsc = false;
    if (!MD.getValue(EMDL_OPTIMISER_FAST_SUBSETS, do_fast_subsets))
        do_fast_subsets = false;
    if (!MD.getValue(EMDL_OPTIMISER_DO_EXTERNAL_RECONSTRUCT, do_external_reconstruct))
        do_external_reconstruct = false;

    if (!MD.getValue(EMDL_OPTIMISER_DO_BLUSH, do_blush))
        do_blush = false;
    if (!MD.getValue(EMDL_OPTIMISER_DO_BLUSH_NO_SPECTRAL_TRAILING, skip_spectral_trailing))
        skip_spectral_trailing = false;

    // backward compatibility with relion-3.0
    if (!MD.getValue(EMDL_OPTIMISER_ACCURACY_TRANS_ANGSTROM, acc_trans))
    {
        if (!MD.getValue(EMDL_OPTIMISER_ACCURACY_TRANS, acc_trans))
            REPORT_ERROR("MlOptimiser::readStar::ERROR no accuracy of translations defined!");
    }
    if (!MD.getValue(EMDL_OPTIMISER_FOURIER_MASK, fn_fourier_mask))
        fn_fourier_mask = "None";

    if (do_split_random_halves &&
        !MD.getValue(EMDL_OPTIMISER_MODEL_STARFILE2, fn_model2))
            REPORT_ERROR("MlOptimiser::readStar: splitting data into two random halves, but rlnModelStarFile2 not found in optimiser_general table");
    if (do_split_random_halves && fn_model2 == "")
        REPORT_ERROR("MlOptimiser::readStar: splitting data into two random halves, but rlnModelStarFile2 is empty. Probably you specified an optimiser STAR file generated with --force_converge. You cannot perform continuation or subtraction from this file. Please use one from the previous iteration.");
    if (!MD.getValue(EMDL_OPTIMISER_LOWRES_LIMIT_EXP, strict_lowres_exp))
        strict_lowres_exp = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_DO_CENTER_CLASSES, do_center_classes))
        do_center_classes = false;
    if (!MD.getValue(EMDL_OPTIMISER_DO_AUTO_SAMPLING, do_auto_sampling))
        do_auto_sampling = false;
    if (!MD.getValue(EMDL_TOMO_TOMOGRAMS_FILE_NAME, fn_tomo))
        fn_tomo = "";
    if (!MD.getValue(EMDL_TOMO_TRAJECTORIES_FILE_NAME, fn_motion))
        fn_motion = "";
    if (!MD.getValue(EMDL_OPTIMISER_OFFSET_RANGE_X, offset_range_x))
        offset_range_x = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_OFFSET_RANGE_Y, offset_range_y))
        offset_range_y = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_OFFSET_RANGE_Z, offset_range_z))
        offset_range_z = -1.;
    if (!MD.getValue(EMDL_OPTIMISER_DO_PER_PARTICLE_SCALE, do_per_particle_scale))
        do_per_particle_scale = false;
    if (!MD.getValue(EMDL_OPTIMISER_PER_PARTICLE_SCALE_MIN, per_particle_scale_min))
        per_particle_scale_min = 0.1;
    if (!MD.getValue(EMDL_OPTIMISER_PER_PARTICLE_SCALE_MAX, per_particle_scale_max))
        per_particle_scale_max = 4.0;
    if (!MD.getValue(EMDL_OPTIMISER_PER_PARTICLE_SCALE_PRIOR, per_particle_scale_prior))
        per_particle_scale_prior = 4.0;
    if (!MD.getValue(EMDL_OPTIMISER_PER_PARTICLE_SCALE_START_ITER, per_particle_scale_start_iter))
        per_particle_scale_start_iter = 2;
    if (!MD.getValue(EMDL_OPTIMISER_PER_PARTICLE_SCALE_FREEZE_AFTER_ITER, per_particle_scale_freeze_after_iter))
        per_particle_scale_freeze_after_iter = -1;

    if (!MD.getValue(EMDL_OPTIMISER_DO_DYNAMIC_AUTOMASK, do_dynamic_automask))
        do_dynamic_automask = false;
    if (!MD.getValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_MIN_RES, dynamic_automask_min_res))
        dynamic_automask_min_res = 12.0;
    if (!MD.getValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_MIN_ITER, dynamic_automask_min_iter))
        dynamic_automask_min_iter = 3;
    if (!MD.getValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_LOWPASS, dynamic_automask_lowpass))
        dynamic_automask_lowpass = 15.0;
    if (!MD.getValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_EXTEND, dynamic_automask_extend))
        dynamic_automask_extend = 6.0;
    if (!MD.getValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_EDGE, dynamic_automask_edge))
        dynamic_automask_edge = 12.0;
    if (!MD.getValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_THRESH, dynamic_automask_thresh))
        dynamic_automask_thresh = -1.0;
    if (!MD.getValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_ENVELOPE, fn_dynamic_automask_envelope) || fn_dynamic_automask_envelope == "None")
        fn_dynamic_automask_envelope = "";

    if (!MD.getValue(EMDL_OPTIMISER_FOCUSED_MASK, fn_focused_mask) || fn_focused_mask == "None")
        fn_focused_mask = "";
    do_focused_mask = !fn_focused_mask.empty();
    continued_was_focused = do_focused_mask;
    if (!MD.getValue(EMDL_OPTIMISER_DO_FOCUSED_CENTER_PIVOT, do_focused_center_pivot))
        do_focused_center_pivot = do_focused_mask;
    if (!MD.getValue(EMDL_OPTIMISER_FOCUSED_SUBTRACT_REF, fn_focused_subtract_ref) || fn_focused_subtract_ref == "None")
        fn_focused_subtract_ref = "";
    if (!MD.getValue(EMDL_OPTIMISER_FOCUSED_SUBTRACT_REF_HALF1, fn_focused_subtract_ref_half1) || fn_focused_subtract_ref_half1 == "None")
        fn_focused_subtract_ref_half1 = "";
    if (!MD.getValue(EMDL_OPTIMISER_FOCUSED_SUBTRACT_REF_HALF2, fn_focused_subtract_ref_half2) || fn_focused_subtract_ref_half2 == "None")
        fn_focused_subtract_ref_half2 = "";
    if (!MD.getValue(EMDL_OPTIMISER_FOCUSED_CONSENSUS_POSES, fn_focused_consensus_poses) || fn_focused_consensus_poses == "None")
        fn_focused_consensus_poses = "";
    do_focused_subtract = do_focused_mask &&
        (!fn_focused_subtract_ref.empty() ||
         !fn_focused_subtract_ref_half1.empty() ||
         !fn_focused_subtract_ref_half2.empty());
    fn_out_before_continue = fn_out;
    fn_continue_in = fn_in;
    user_supplied_solvent_mask = (fn_mask != "None" && !fn_mask.empty() && !isDynamicMaskFileName(fn_mask) &&
                                  (fn_dynamic_automask_envelope.empty() || fn_mask != fn_dynamic_automask_envelope));

    // Initialise some stuff for first-iteration only (not relevant here...)
    do_calculate_initial_sigma_noise = false;
    do_average_unaligned = false;
    do_generate_seeds = false;
    do_firstiter_cc = false;
    ini_high = 0;

    // Initialise some of the other, hidden or debugging stuff
    minres_map = 5;
    do_bfactor = false;
    gridding_nr_iter = 10;
    debug1 = debug2 = debug3 = 0.;

    // Then read in sampling, mydata and mymodel stuff
    // If do_preread_images: when not do_parallel_disc_io: only the leader reads all images into RAM; otherwise: everyone reads in images into RAM
#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::readStar before data."<<std::endl;
#endif
    // If do_preread_images: when not do_parallel_disc_io: only rank 0 reads all images into RAM;
    // when do_parallel_disc_io: MPI followers read images into RAM (leader never accesses particle pixels!)
    bool do_preread = do_preread_images && (do_parallel_disc_io ? !is_mpi_leader : (rank == 0));
    if (do_prevent_preread) do_preread = false;
    bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
    int preread_threads = is_mpi_run ? ((MrcsFastReader::getIoNfsOptMode() > 0) ? 2 : 1) : 4;
    if (const char *pe = std::getenv("RELION_PREREAD_THREADS"))
    {
        int v = std::atoi(pe);
        if (v >= 1 && v <= 16) preread_threads = v;
    }

    // Activate legacy scratch guard BEFORE mydata.read() so --preread_images / --scratch_dir
    // never double-copy remote stacks into RELION_LOCAL_CACHE_DIR during readStar().
    if (fn_scratch != "" || do_preread_images)
        relion_cache::setLegacyScratchActive(true);

    remove_offset_priors_again = mydata.read(fn_data, fn_tomo, fn_motion, false, false,
                do_preread, is_helical_segment, offset_range_x > 0., 0, preread_threads);

#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::readStar before model."<<std::endl;
#endif
    if (do_split_random_halves)
    {
        if (debug_split_random_half == 1)
        {
            mymodel.read(fn_model, mydata.obsModel.numberOfOpticsGroups());
        }
        else if (debug_split_random_half == 2)
        {
            mymodel.read(fn_model2, mydata.obsModel.numberOfOpticsGroups());
        }
        else if (rank % 2 == 1)
        {
            mymodel.read(fn_model, mydata.obsModel.numberOfOpticsGroups());
        }
        else
        {
            mymodel.read(fn_model2, mydata.obsModel.numberOfOpticsGroups());
        }
    }
    else
    {
        mymodel.read(fn_model, mydata.obsModel.numberOfOpticsGroups(), do_grad, grad_pseudo_halfsets);
    }
    // Set up the bodies in the model, if this is a continuation of a multibody refinement (otherwise this is done in initialiseGeneral)
    if (fn_body_masks != "None")
    {
        mymodel.initialiseBodies(fn_body_masks, fn_out, false, rank); // also_initialise_rest = false

        if (mymodel.nr_bodies != mydata.nr_bodies)
            REPORT_ERROR("ERROR: Unequal number of bodies in model.star and data.star files!");
    }

#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::readStar before sampling."<<std::endl;
#endif
    sampling.read(fn_sampling);

#ifdef DEBUG_READ
    std::cerr<<"MlOptimiser::readStar done."<<std::endl;
#endif
}


void MlOptimiser::write(bool do_write_sampling, bool do_write_data, bool do_write_optimiser, bool do_write_model, int random_subset)
{
    i49w::flush();   // I49-S3: previous iteration's async maps are on disk before writing
    if (do_grad && subset_size > 0 && (iter % write_every_grad_iter) != 0 && iter != nr_iter)
        return;

    FileName fn_root, fn_tmp, fn_model, fn_model2, fn_data, fn_sampling, fn_root2;
    std::ofstream  fh;
    if (iter > -1)
        fn_root.compose(fn_out+"_it", iter, "", 3);
    else
        fn_root = fn_out;
    // fn_root2 is used to write out the model and optimiser, and adds a subset number in SGD
    fn_root2 = fn_root;
    bool do_write_bild = !(do_skip_align || do_skip_rotate || do_grad);

    // First write "main" STAR file with all information from this run
    // Do this for random_subset==0 and random_subset==1
    const bool async_3d_ckpt = i49w::enabled() && (i49w::async3dMode() > 0) &&
                               (iter > 0) && (iter < nr_iter) && !has_converged && !do_join_random_halves;
    if (do_write_optimiser && random_subset < 2)
    {
        fn_tmp = fn_root2+"_optimiser.star";
        std::ostringstream opt_oss;
        std::ostream *opt_out = nullptr;
        if (async_3d_ckpt)
        {
            opt_out = &opt_oss;
        }
        else
        {
            fh.open((fn_tmp).c_str(), std::ios::out);
            if (!fh)
                REPORT_ERROR( (std::string)"MlOptimiser::write: Cannot write file: " + fn_tmp);
            opt_out = &fh;
        }

        // Write the command line as a comment in the header
        (*opt_out) << "# RELION optimiser; version " << g_RELION_VERSION <<std::endl;
        (*opt_out) << "# ";
        parser.writeCommandLine(*opt_out);

        if (do_split_random_halves && !do_join_random_halves)
        {
            fn_model  = fn_root2 + "_half1_model.star";
            fn_model2 = fn_root2 + "_half2_model.star";
        }
        else
        {
            fn_model = fn_root2 + "_model.star";
        }
        fn_data = fn_root + "_data.star";
        fn_sampling = fn_root + "_sampling.star";

        MetaDataTable MD;
        MD.setIsList(true);
        MD.setName("optimiser_general");
        MD.addObject();
        MD.setValue(EMDL_OPTIMISER_OUTPUT_ROOTNAME, fn_out);
        if (do_split_random_halves)
        {
            MD.setValue(EMDL_OPTIMISER_MODEL_STARFILE, fn_model);
            MD.setValue(EMDL_OPTIMISER_MODEL_STARFILE2, fn_model2);
        }
        else
        {
            MD.setValue(EMDL_OPTIMISER_MODEL_STARFILE, fn_model);
        }
        MD.setValue(EMDL_OPTIMISER_DATA_STARFILE, fn_data);
        MD.setValue(EMDL_TOMO_TOMOGRAMS_FILE_NAME, fn_tomo);
        MD.setValue(EMDL_TOMO_TRAJECTORIES_FILE_NAME, fn_motion);
        MD.setValue(EMDL_OPTIMISER_SAMPLING_STARFILE, fn_sampling);
        MD.setValue(EMDL_OPTIMISER_ITERATION_NO, iter);
        MD.setValue(EMDL_OPTIMISER_NR_ITERATIONS, nr_iter);
        MD.setValue(EMDL_OPTIMISER_DO_SPLIT_RANDOM_HALVES, do_split_random_halves);
        MD.setValue(EMDL_OPTIMISER_LOWRES_JOIN_RANDOM_HALVES, low_resol_join_halves);
        MD.setValue(EMDL_OPTIMISER_ADAPTIVE_OVERSAMPLING, adaptive_oversampling);
        MD.setValue(EMDL_OPTIMISER_ADAPTIVE_FRACTION, adaptive_fraction);
        MD.setValue(EMDL_OPTIMISER_RANDOM_SEED, random_seed);
        MD.setValue(EMDL_OPTIMISER_PARTICLE_DIAMETER, particle_diameter);
        MD.setValue(EMDL_OPTIMISER_WIDTH_MASK_EDGE, width_mask_edge);
        MD.setValue(EMDL_OPTIMISER_DO_ZERO_MASK, do_zero_mask);
        MD.setValue(EMDL_OPTIMISER_DO_SOLVENT_FLATTEN, do_solvent);
        MD.setValue(EMDL_OPTIMISER_DO_SOLVENT_FSC, do_phase_random_fsc);
        MD.setValue(EMDL_OPTIMISER_SOLVENT_MASK_NAME, fn_mask);
        MD.setValue(EMDL_OPTIMISER_SOLVENT_MASK2_NAME, fn_mask2);
        MD.setValue(EMDL_BODY_STAR_FILE, fn_body_masks);
        MD.setValue(EMDL_OPTIMISER_TAU_SPECTRUM_NAME, fn_tau);
        MD.setValue(EMDL_OPTIMISER_MAX_COARSE_SIZE, max_coarse_size);
        MD.setValue(EMDL_OPTIMISER_HIGHRES_LIMIT_EXP, strict_highres_exp);
        MD.setValue(EMDL_OPTIMISER_LOWRES_LIMIT_EXP, strict_lowres_exp);
        MD.setValue(EMDL_OPTIMISER_INCR_SIZE, incr_size);
        MD.setValue(EMDL_OPTIMISER_DO_MAP, do_map);
        MD.setValue(EMDL_OPTIMISER_FAST_SUBSETS, do_fast_subsets);
        MD.setValue(EMDL_OPTIMISER_DO_EXTERNAL_RECONSTRUCT, do_external_reconstruct);
        MD.setValue(EMDL_OPTIMISER_DO_BLUSH, do_blush);
        MD.setValue(EMDL_OPTIMISER_DO_BLUSH_NO_SPECTRAL_TRAILING, skip_spectral_trailing);
        MD.setValue(EMDL_OPTIMISER_GRAD_REFINE, gradient_refine);
        MD.setValue(EMDL_OPTIMISER_DO_GRAD, do_grad);
        MD.setValue(EMDL_OPTIMISER_GRAD_EM_ITERS, grad_em_iters);

        MD.setValue(EMDL_OPTIMISER_GRAD_HAS_CONVERGED, grad_has_converged);
        MD.setValue(EMDL_OPTIMISER_GRAD_CURRENT_STEPSIZE, grad_current_stepsize);
        MD.setValue(EMDL_OPTIMISER_AUTO_SUBSET_ORDER, auto_subset_size_order);
        MD.setValue(EMDL_OPTIMISER_GRAD_SUSPEND_FINER_SAMPLING_ITER, grad_suspended_finer_sampling_iter);
        MD.setValue(EMDL_OPTIMISER_GRAD_SUSPEND_LOCAL_SAMPLING_ITER, grad_suspended_local_searches_iter);

        MD.setValue(EMDL_OPTIMISER_SGD_INI_FRAC, grad_ini_frac);
        MD.setValue(EMDL_OPTIMISER_SGD_FIN_FRAC, grad_fin_frac);
        MD.setValue(EMDL_OPTIMISER_SGD_MIN_RESOL, grad_min_resol);
        MD.setValue(EMDL_OPTIMISER_SGD_INI_RESOL, grad_ini_resol);
        MD.setValue(EMDL_OPTIMISER_SGD_FIN_RESOL, grad_fin_resol);
        MD.setValue(EMDL_OPTIMISER_SGD_INI_SUBSET_SIZE, grad_ini_subset_size);
        MD.setValue(EMDL_OPTIMISER_SGD_FIN_SUBSET_SIZE, grad_fin_subset_size);
        MD.setValue(EMDL_OPTIMISER_SGD_MU, mu);
        MD.setValue(EMDL_OPTIMISER_SGD_SKIP_ANNNEAL, do_grad_skip_anneal);
        MD.setValue(EMDL_OPTIMISER_SGD_CLASS_INACTIVITY_THRESHOLD, class_inactivity_threshold);
        MD.setValue(EMDL_OPTIMISER_SGD_SUBSET_SIZE, subset_size);
        MD.setValue(EMDL_OPTIMISER_SGD_WRITE_EVERY_SUBSET, write_every_grad_iter);
        MD.setValue(EMDL_OPTIMISER_SGD_STEPSIZE, grad_stepsize);
        MD.setValue(EMDL_OPTIMISER_SGD_STEPSIZE_SCHEME, grad_stepsize_scheme);
        MD.setValue(EMDL_OPTIMISER_TAU2_FUDGE_SCHEME, tau2_fudge_scheme);
        MD.setValue(EMDL_OPTIMISER_TAU2_FUDGE_ARG, tau2_fudge_arg);
        MD.setValue(EMDL_MAX_SIGNIFICANTS, maximum_significants_arg);
        MD.setValue(EMDL_OPTIMISER_DO_AUTO_REFINE, do_auto_refine);
        MD.setValue(EMDL_OPTIMISER_DO_AUTO_SAMPLING, do_auto_sampling);
        MD.setValue(EMDL_OPTIMISER_AUTO_LOCAL_HP_ORDER, autosampling_hporder_local_searches);
        MD.setValue(EMDL_OPTIMISER_NR_ITER_WO_RESOL_GAIN, nr_iter_wo_resol_gain);
        MD.setValue(EMDL_OPTIMISER_BEST_RESOL_THUS_FAR,best_resol_thus_far);
        MD.setValue(EMDL_OPTIMISER_NR_ITER_WO_HIDDEN_VAR_CHANGES, nr_iter_wo_large_hidden_variable_changes);
        MD.setValue(EMDL_OPTIMISER_DO_SKIP_ALIGN, do_skip_align);
        MD.setValue(EMDL_OPTIMISER_DO_SKIP_ROTATE, do_skip_rotate);
        MD.setValue(EMDL_OPTIMISER_ACCURACY_ROT, acc_rot);
        MD.setValue(EMDL_OPTIMISER_ACCURACY_TRANS_ANGSTROM, acc_trans);
        MD.setValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_ORIENTS, current_changes_optimal_orientations);
        MD.setValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_OFFSETS, current_changes_optimal_offsets);
        MD.setValue(EMDL_OPTIMISER_CHANGES_OPTIMAL_CLASSES, current_changes_optimal_classes);
        MD.setValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_ORIENTS, smallest_changes_optimal_orientations);
        MD.setValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_OFFSETS, smallest_changes_optimal_offsets);
        MD.setValue(EMDL_OPTIMISER_SMALLEST_CHANGES_OPT_CLASSES, smallest_changes_optimal_classes);
        MD.setValue(EMDL_OPTIMISER_LOCAL_SYMMETRY_FILENAME, fn_local_symmetry);
        MD.setValue(EMDL_OPTIMISER_DO_HELICAL_REFINE, do_helical_refine);
        MD.setValue(EMDL_OPTIMISER_IGNORE_HELICAL_SYMMETRY, ignore_helical_symmetry);
        MD.setValue(EMDL_OPTIMISER_FOURIER_MASK, fn_fourier_mask);
        MD.setValue(EMDL_OPTIMISER_HELICAL_TWIST_INITIAL, helical_twist_initial);
        MD.setValue(EMDL_OPTIMISER_HELICAL_RISE_INITIAL, helical_rise_initial);
        MD.setValue(EMDL_OPTIMISER_HELICAL_Z_PERCENTAGE, helical_z_percentage);
        MD.setValue(EMDL_OPTIMISER_HELICAL_NSTART, helical_nstart);
        MD.setValue(EMDL_OPTIMISER_HELICAL_TUBE_INNER_DIAMETER, helical_tube_inner_diameter);
        MD.setValue(EMDL_OPTIMISER_HELICAL_TUBE_OUTER_DIAMETER, helical_tube_outer_diameter);
        MD.setValue(EMDL_OPTIMISER_HELICAL_SYMMETRY_LOCAL_REFINEMENT, do_helical_symmetry_local_refinement);
        MD.setValue(EMDL_OPTIMISER_HELICAL_SIGMA_DISTANCE, helical_sigma_distance);
        MD.setValue(EMDL_OPTIMISER_HELICAL_KEEP_TILT_PRIOR_FIXED, helical_keep_tilt_prior_fixed);
        MD.setValue(EMDL_OPTIMISER_HAS_CONVERGED, has_converged);
        MD.setValue(EMDL_OPTIMISER_HAS_HIGH_FSC_AT_LIMIT, has_high_fsc_at_limit);
        MD.setValue(EMDL_OPTIMISER_HAS_LARGE_INCR_SIZE_ITER_AGO, has_large_incr_size_iter_ago);
        MD.setValue(EMDL_OPTIMISER_DO_CORRECT_NORM, do_norm_correction);
        MD.setValue(EMDL_OPTIMISER_DO_CORRECT_SCALE, do_scale_correction);
        MD.setValue(EMDL_OPTIMISER_DO_CORRECT_CTF, do_ctf_correction);
        MD.setValue(EMDL_OPTIMISER_DO_CENTER_CLASSES, do_center_classes);
        MD.setValue(EMDL_OPTIMISER_IGNORE_CTF_UNTIL_FIRST_PEAK, intact_ctf_first_peak);
        MD.setValue(EMDL_OPTIMISER_DATA_ARE_CTF_PHASE_FLIPPED, ctf_phase_flipped);
        MD.setValue(EMDL_OPTIMISER_DO_ONLY_FLIP_CTF_PHASES, only_flip_phases);
        MD.setValue(EMDL_OPTIMISER_REFS_ARE_CTF_CORRECTED, refs_are_ctf_corrected);
        MD.setValue(EMDL_OPTIMISER_FIX_SIGMA_NOISE, fix_sigma_noise);
        MD.setValue(EMDL_OPTIMISER_FIX_SIGMA_OFFSET, fix_sigma_offset);
        MD.setValue(EMDL_OPTIMISER_MAX_NR_POOL, nr_pool);
        MD.setValue(EMDL_OPTIMISER_OFFSET_RANGE_X, offset_range_x);
        MD.setValue(EMDL_OPTIMISER_OFFSET_RANGE_Y, offset_range_y);
        MD.setValue(EMDL_OPTIMISER_OFFSET_RANGE_Z, offset_range_z);
        if (do_per_particle_scale)
        {
            MD.setValue(EMDL_OPTIMISER_DO_PER_PARTICLE_SCALE, do_per_particle_scale);
            MD.setValue(EMDL_OPTIMISER_PER_PARTICLE_SCALE_MIN, per_particle_scale_min);
            MD.setValue(EMDL_OPTIMISER_PER_PARTICLE_SCALE_MAX, per_particle_scale_max);
            MD.setValue(EMDL_OPTIMISER_PER_PARTICLE_SCALE_PRIOR, per_particle_scale_prior);
            MD.setValue(EMDL_OPTIMISER_PER_PARTICLE_SCALE_START_ITER, per_particle_scale_start_iter);
            MD.setValue(EMDL_OPTIMISER_PER_PARTICLE_SCALE_FREEZE_AFTER_ITER, per_particle_scale_freeze_after_iter);
        }
        if (do_dynamic_automask)
        {
            MD.setValue(EMDL_OPTIMISER_DO_DYNAMIC_AUTOMASK, do_dynamic_automask);
            MD.setValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_MIN_RES, dynamic_automask_min_res);
            MD.setValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_MIN_ITER, dynamic_automask_min_iter);
            MD.setValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_LOWPASS, dynamic_automask_lowpass);
            MD.setValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_EXTEND, dynamic_automask_extend);
            MD.setValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_EDGE, dynamic_automask_edge);
            MD.setValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_THRESH, dynamic_automask_thresh);
            if (!fn_dynamic_automask_envelope.empty() && fn_dynamic_automask_envelope != "None")
                MD.setValue(EMDL_OPTIMISER_DYNAMIC_AUTOMASK_ENVELOPE, fn_dynamic_automask_envelope);
        }
        if (do_focused_mask)
        {
            MD.setValue(EMDL_OPTIMISER_FOCUSED_MASK, fn_focused_mask);
            MD.setValue(EMDL_OPTIMISER_DO_FOCUSED_CENTER_PIVOT, do_focused_center_pivot);
            if (!fn_focused_subtract_ref.empty() && fn_focused_subtract_ref != "None")
                MD.setValue(EMDL_OPTIMISER_FOCUSED_SUBTRACT_REF, fn_focused_subtract_ref);
            if (!fn_focused_subtract_ref_half1.empty() && fn_focused_subtract_ref_half1 != "None")
                MD.setValue(EMDL_OPTIMISER_FOCUSED_SUBTRACT_REF_HALF1, fn_focused_subtract_ref_half1);
            if (!fn_focused_subtract_ref_half2.empty() && fn_focused_subtract_ref_half2 != "None")
                MD.setValue(EMDL_OPTIMISER_FOCUSED_SUBTRACT_REF_HALF2, fn_focused_subtract_ref_half2);
            if (!fn_focused_consensus_poses.empty() && fn_focused_consensus_poses != "None")
                MD.setValue(EMDL_OPTIMISER_FOCUSED_CONSENSUS_POSES, fn_focused_consensus_poses);
        }


        if (async_3d_ckpt)
        {
            MD.write(opt_oss);
            i49w::writer().pushBytes(opt_oss.str(), fn_tmp);
        }
        else
        {
            MD.write(fh);
            fh.close();
        }
    }

    // Then write the mymodel to file
    if (do_write_model)
    {
        if (do_split_random_halves && !do_join_random_halves)
        {
            i49w::AsyncScopeGuard i49_guard(iter > -1 && !has_converged);
            mymodel.write(fn_root2 + "_half" + integerToString(random_subset), sampling, do_write_bild);
        }
        else
        {
            const bool async_non_split = (iter > 0 && iter < nr_iter && !has_converged) &&
                ((mymodel.ref_dim == 3 && i49w::async3dMode() > 0) || (do_grad && getVdamPipeOptMode() > 0));
            i49w::AsyncScopeGuard i49_guard(async_non_split);
            mymodel.write(fn_root2, sampling, do_write_bild, false);
        }
    }

    // And write the mydata to file
    if (do_write_data)
    {
        if (async_3d_ckpt)
        {
            // Serialize synchronously into an owned buffer before next iteration mutates MDimg,
            // then offload the potentially multi-hundred-MB NFS write to the background writer thread.
            std::ostringstream data_oss;
            mydata.writeToStream(data_oss, remove_offset_priors_again);
            i49w::writer().pushBytes(data_oss.str(), fn_root + "_data.star");
        }
        else
        {
            mydata.write(fn_root + "_data.star", remove_offset_priors_again);
        }
    }

    // And write the sampling object
    if (do_write_sampling)
        sampling.write(fn_root);

    if (do_som) {
        FileName som_fn = fn_root + "_som.txt";
        mymodel.som.print_to_file(som_fn);
    }

    // Creating output tomo optimiser set, if required
    if (do_write_data && (mymodel.data_dim == 3 || mydata.is_tomo) )
    {
        if (optimisationSet.numberOfObjects() == 0)
        {
            optimisationSet.addObject();
            optimisationSet.setIsList(true);
        }
        optimisationSet.setValue(EMDL_TOMO_PARTICLES_FILE_NAME, fn_root + "_data.star");
        optimisationSet.setValue(EMDL_TOMO_TOMOGRAMS_FILE_NAME, fn_tomo);
        optimisationSet.setValue(EMDL_TOMO_TRAJECTORIES_FILE_NAME, fn_motion);

        if (async_3d_ckpt)
        {
            std::ostringstream optset_oss;
            optimisationSet.write(optset_oss);
            i49w::writer().pushBytes(optset_oss.str(), fn_root + "_optimisation_set.star");
        }
        else
        {
            optimisationSet.write(fn_root + "_optimisation_set.star");
        }
    }
}

/** ========================== Initialisation  =========================== */

void MlOptimiser::initialise()
{
#ifdef DEBUG
    std::cerr<<"MlOptimiser::initialise Entering"<<std::endl;
#endif

    if (do_gpu)
    {
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
        int devCount;
        HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
        
        accGPUDeviceProp deviceProp;
        int compatibleDevices(0);
        // Send device count seen by this follower
        HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
        for(int i=0; i<devCount; i++ )
        {
            HANDLE_ERROR(accGPUGetDeviceProperties(&deviceProp, i));
#ifdef _CUDA_ENABLED
            if(deviceProp.major>CUDA_CC_MAJOR)
                compatibleDevices+=1;
            else if(deviceProp.major==CUDA_CC_MAJOR && deviceProp.minor>=CUDA_CC_MINOR)
                compatibleDevices+=1;
#elif _HIP_ENABLED
            compatibleDevices+=1;
#endif
            //else
            //std::cout << "Found a " << deviceProp.name << " GPU with compute-capability " << deviceProp.major << "." << deviceProp.minor << std::endl;
        }
        if(compatibleDevices==0)
            REPORT_ERROR("You have no GPUs compatible with RELION (CUDA/HIP-capable for supported GPU targets");
        else if(compatibleDevices!=devCount)
            std::cerr << "WARNING : at least one of your GPUs is not compatible with RELION (CUDA/HIP-capable for supported GPU targets)" << std::endl;

        std::vector < std::vector < std::string > > allThreadIDs;
        untangleDeviceIDs(gpu_ids, allThreadIDs);

        // Sequential initialisation of GPUs on all ranks
        bool fullAutomaticMapping(true);
        bool semiAutomaticMapping(true);
        if (allThreadIDs[0].size()==0 || (!std::isdigit(*gpu_ids.begin())) )
            std::cout << "gpu-ids not specified, threads will automatically be mapped to devices (incrementally)."<< std::endl;
        else
        {
            fullAutomaticMapping=false;
            if(allThreadIDs[0].size()!=nr_threads)
            {
                std::cout << " Will distribute threads over devices ";
                for (int j = 0; j < allThreadIDs[0].size(); j++)
                    std::cout << " "  << allThreadIDs[0][j];
                std::cout  << std::endl;
            }
            else
            {
                semiAutomaticMapping = false;
                std::cout << " Using explicit indexing to assign devices ";
                for (int j = 0; j < allThreadIDs[0].size(); j++)
                    std::cout << " "  << allThreadIDs[0][j];
                std::cout  << std::endl;
            }
        }

        for (int i = 0; i < nr_threads; i ++)
        {
            int dev_id;
            if (semiAutomaticMapping)
            {
                // Sjors: hack to make use of several cards; will only work if all MPI followers are on the same node!
                // Bjorn: Better hack
                if (fullAutomaticMapping)
                    dev_id = devCount*i / nr_threads;
                else
                    dev_id = textToInteger(allThreadIDs[0][i % (allThreadIDs[0]).size()].c_str());
                    //dev_id = textToInteger(allThreadIDs[0][(allThreadIDs[0].size()*i)/nr_threads].c_str());
            }
            else // not semiAutomatic => explicit
            {
                    dev_id = textToInteger(allThreadIDs[0][i].c_str());
            }


            std::cout << " Thread " << i << " mapped to device " << dev_id << std::endl;

            //Only make a new bundle of not existing on device
            int bundleId(-1);

            for (int j = 0; j < gpuDevices.size(); j++)
                if (gpuDevices[j] == dev_id)
                    bundleId = j;

            if (bundleId == -1)
            {
                bundleId = gpuDevices.size();
                gpuDevices.push_back(dev_id);
            }

            gpuOptimiserDeviceMap.push_back(bundleId);
        }
        if (!gpuDevices.empty())
            HANDLE_ERROR(accGPUSetDevice(gpuDevices[0]));
        mymodel.do_gpu = do_gpu;
        mymodel.gpu_device_id = !gpuDevices.empty() ? gpuDevices[0] : -1;
        mymodel.free_gpu_memory_bytes = requested_free_gpu_memory;
#else
        REPORT_ERROR("GPU usage requested, but RELION was compiled without CUDA or HIP support");
#endif
    }

	if (do_sycl)
	{
#ifdef _SYCL_ENABLED
		char* pEnvSubSub = std::getenv("relionSyclUseSubSubDevice");
		char* pEnvInOrderQueue = std::getenv("relionSyclUseInOrderQueue");
		char* pEnvAsyncSubmission = std::getenv("relionSyclUseAsyncSubmission");

		std::string strSubSub = (pEnvSubSub == nullptr) ? "0" : pEnvSubSub;
		std::string strInOrderQueue = (pEnvInOrderQueue == nullptr) ? "0" : pEnvInOrderQueue;
		std::string strAsyncSubmission = (pEnvAsyncSubmission == nullptr) ? "0" : pEnvAsyncSubmission;

		std::transform(strSubSub.begin(), strSubSub.end(), strSubSub.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
		std::transform(strInOrderQueue.begin(), strInOrderQueue.end(), strInOrderQueue.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
		std::transform(strAsyncSubmission.begin(), strAsyncSubmission.end(), strAsyncSubmission.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});

		const bool isSubSub = (strSubSub == "1" || strSubSub == "on") ? true : false;
		const bool isInOrderQueue = (strInOrderQueue == "1" || strInOrderQueue == "on") ? true : false;
		const bool isAsyncSubmission = (strAsyncSubmission == "1" || strAsyncSubmission == "on") ? true : false;
		const auto syclOpt = std::make_tuple(isSubSub, isInOrderQueue, isAsyncSubmission);

		if (do_sycl_levelzero)
			syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::levelZero);
		else if (do_sycl_cuda)
			syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::CUDA);
		else if (do_sycl_hip)
			syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::HIP);
		else if (do_sycl_opencl)
			syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::gpu, syclOpt, syclBackendType::openCL);
		else
			syclDeviceList = MlOptimiserSYCL::getDevices(syclDeviceType::cpu, syclOpt, syclBackendType::openCL);

		auto devCount = syclDeviceList.size();
		if (devCount == 0)
			REPORT_ERROR("You have no SYCL device available");

		std::cout << std::string(80, '*') << std::endl;

		std::vector <std::vector<std::string>> allThreadIDs;
		untangleDeviceIDs(gpu_ids, allThreadIDs);

		bool fullAutomaticMapping;
		bool semiAutomaticMapping;
		if (allThreadIDs[0].size()==0 || ! std::isdigit(*gpu_ids.begin()) )
		{
			fullAutomaticMapping = true;
			semiAutomaticMapping = true;
			std::cout << "GPU-ids not specified, threads will automatically be mapped to devices (incrementally)."<< std::endl;
		}
		else
		{
			fullAutomaticMapping = false;
			if(allThreadIDs[0].size() != nr_threads)
			{
				semiAutomaticMapping = true;
				std::cout << " Will distribute threads over devices: ";
				for (int j = 0; j < allThreadIDs[0].size(); j++)
					std::cout << " "  << allThreadIDs[0][j];
				std::cout  << std::endl;
			}
			else
			{
				semiAutomaticMapping = false;
				std::cout << " Using explicit indexing to assign devices: ";
				for (int j = 0; j < allThreadIDs[0].size(); j++)
					std::cout << " "  << allThreadIDs[0][j];
				std::cout  << std::endl;
			}
		}

		for (int i = 0; i < nr_threads; i++)
		{
			int dev_id;
			if (semiAutomaticMapping)
			{
				if (fullAutomaticMapping)
#if 1
					dev_id = 0;	// Do not span multiple devices between threads for automatic mapping
#else
					dev_id = devCount*i / nr_threads;
#endif
				else
					dev_id = textToInteger(allThreadIDs[0][i % (allThreadIDs[0]).size()].c_str());
			}
			else // not semiAutomatic => explicit
				dev_id = textToInteger(allThreadIDs[0][i].c_str());

			if (dev_id < 0 || dev_id > devCount-1)
				REPORT_ERROR("You have specified SYCL device which is not available");

			std::cout << " Thread " << i << " mapped to device " << syclDeviceList[dev_id]->getName() << std::endl;

			int bundleId(-1);

			for (int j = 0; j < gpuDevices.size(); j++)
				if (gpuDevices[j] == dev_id)
					bundleId = j;

			if (bundleId == -1)
			{
				bundleId = gpuDevices.size();
				gpuDevices.push_back(dev_id);
			}
			gpuOptimiserDeviceMap.push_back(bundleId);
		}

		std::cout << std::string(80, '*') << std::endl;
#else
		REPORT_ERROR("SYCL usage requested, but RELION was compiled without SYCL support");
#endif
	}

    grad_pseudo_halfsets = gradient_refine && !do_split_random_halves;

    nr_threads = std::max(1, nr_threads);
    relionInitCpuThreading(nr_threads);

    initialiseGeneral();

    // Serial --continue --scale absorption into per-particle _rlnCtfScalefactor
    if (do_per_particle_scale && iter > 0 && do_scale_correction && !do_reset_per_particle_scale)
    {
        const long int n_img = mydata.MDimg.numberOfObjects();
        for (long int i = 0; i < n_img; i++)
        {
            const long int gid = mydata.getGroupId(i);
            double gscale = (gid >= 0 && gid < (long int)mymodel.scale_correction.size())
                ? (double)mymodel.scale_correction[(size_t)gid] : 1.0;
            if (!std::isfinite(gscale) || gscale <= 0.0)
                gscale = 1.0;
            RFLOAT kfac = 1.0;
            if (!mydata.MDimg.getValue(EMDL_CTF_SCALEFACTOR, kfac, i) || !std::isfinite((double)kfac) || kfac <= 0.)
                kfac = 1.0;
            mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)((double)kfac * gscale), i);
        }
        for (size_t g = 0; g < mymodel.scale_correction.size(); g++)
            mymodel.scale_correction[g] = 1.0;
        do_scale_correction = false;
        if (verb > 0)
            std::cout << " + Absorbed continued per-group scale_correction into per-particle _rlnCtfScalefactor and disabled --scale." << std::endl;
    }

    initialiseWorkLoad();

    initialiseSigma2Noise();

    initialiseReferences();

        // Initialise the data_versus_prior ratio to get the initial current_size right
        if (iter == 0 && !do_initialise_bodies)
            mymodel.initialiseDataVersusPrior(fix_tau); // fix_tau was set in initialiseGeneral

    // Write out initial mymodel
    write(DONT_WRITE_SAMPLING, DO_WRITE_DATA, DO_WRITE_OPTIMISER, DO_WRITE_MODEL, 0);

#ifdef DEBUG
    std::cerr<<"MlOptimiser::initialise Done"<<std::endl;
#endif
}

void MlOptimiser::checkMask(FileName &_fn_mask, int solvent_nr, int rank)
{
    int ref_box_size = XSIZE(mymodel.Iref[0]);

    Image<RFLOAT> Isolvent;
    RFLOAT mask_pixel_size;
    Isolvent.read(_fn_mask);
    Isolvent().setXmippOrigin();
    Isolvent.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, mask_pixel_size);

    bool need_new_mask = false;
    if (fabs(mask_pixel_size-mymodel.pixel_size) > 0.001)
    {
        need_new_mask = true;

        if (verb > 0)
        {
            std::cerr << " + WARNING: solvent mask pixel size: " << mask_pixel_size
                    << " is not the same as the reference pixel size: " << mymodel.pixel_size << std::endl;
            std::cerr << " + WARNING: re-scaling the mask... " << std::endl;
        }

        if (rank == 0) // only leader writes out the new mask
        {
            int rescale_size = ROUND(XSIZE(Isolvent()) * mask_pixel_size / mymodel.pixel_size);
            rescale_size += rescale_size % 2; //make even in case it is not already
            resizeMap(Isolvent(), rescale_size);
            Isolvent.setSamplingRateInHeader(mymodel.pixel_size);
        }
    }

    if (XSIZE(Isolvent()) != ref_box_size)
    {
        need_new_mask = true;

        if (verb > 0)
        {
            std::cerr << " + WARNING: solvent mask box size: " << XSIZE(Isolvent())
                    << " is not the same as the reference box size: " << ref_box_size << std::endl;
            std::cerr << " + WARNING: re-windowing the mask... " << std::endl;
        }

        if (rank == 0) // only leader writes out the new mask
        {
            Isolvent().setXmippOrigin();
            Isolvent().window(FIRST_XMIPP_INDEX(ref_box_size), FIRST_XMIPP_INDEX(ref_box_size), FIRST_XMIPP_INDEX(ref_box_size),
                              LAST_XMIPP_INDEX(ref_box_size), LAST_XMIPP_INDEX(ref_box_size),  LAST_XMIPP_INDEX(ref_box_size));
            Isolvent().setXmippOrigin();
        }
    }

    RFLOAT solv_min = Isolvent().computeMin();
    RFLOAT solv_max = Isolvent().computeMax();
    if (solv_min < 0. || solv_max > 1.)
    {
        need_new_mask = true;

        if (verb > 0)
        {
            std::cerr << " + WARNING: solvent mask minimum: " << solv_min
                    << " or maximum: " << solv_max << " are outside the [0,1] range."<< std::endl;
            std::cerr << " + WARNING: thresholding the mask value to [0,1] range ... " << std::endl;
        }

        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Isolvent())
        {
            if (DIRECT_MULTIDIM_ELEM(Isolvent(),n) < 0.) DIRECT_MULTIDIM_ELEM(Isolvent(), n) = 0.;
            else if (DIRECT_MULTIDIM_ELEM(Isolvent(),n) > 1.) DIRECT_MULTIDIM_ELEM(Isolvent(), n) = 1.;
        }
    }

    if (need_new_mask)
    {
        // everyone should know about the new mask
        if (solvent_nr == 1)
        {
            _fn_mask = fn_out + "_solvent_mask.mrc";
        }
        else
        {
            _fn_mask = fn_out + "_solvent" + integerToString(solvent_nr) + ".mrc";
        }
        if (rank == 0) Isolvent.write(_fn_mask);
    }

    return;
}

void MlOptimiser::initialiseGeneral(int rank)
{

#ifdef DEBUG
    std::cerr << "Entering initialiseGeneral" << std::endl;
#endif

#ifdef TIMING
    //DIFFF = timer.setNew("difff");
    TIMING_EXP =           timer.setNew("expectation");
    TIMING_EXP_1 =           timer.setNew("expectation_1");
    TIMING_EXP_1a =           timer.setNew("expectation_1a");
    TIMING_EXP_2 =           timer.setNew("expectation_2");
    TIMING_EXP_3 =           timer.setNew("expectation_3");
    TIMING_EXP_4 =           timer.setNew("expectation_4");
    TIMING_EXP_4a =           timer.setNew("expectation_4a");
    TIMING_EXP_4b =           timer.setNew("expectation_4b");
    TIMING_EXP_4c =           timer.setNew("expectation_4c");
    TIMING_EXP_4d =           timer.setNew("expectation_4d");
    TIMING_EXP_5 =           timer.setNew("expectation_5");
    TIMING_EXP_6 =           timer.setNew("expectation_6");
    TIMING_EXP_7 =           timer.setNew("expectation_7");
    TIMING_EXP_8 =           timer.setNew("expectation_8");
    TIMING_EXP_9 =           timer.setNew("expectation_9");

    TIMING_EXP_METADATA =  timer.setNew(" - EXP: metadata shuffling");
    TIMING_EXP_CHANGES =   timer.setNew(" - EXP: monitor changes hidden variables");
    TIMING_MAX =           timer.setNew("maximization");
    TIMING_SOLVFLAT =      timer.setNew("flatten solvent");
    TIMING_UPDATERES =     timer.setNew("update resolution");
    TIMING_RECONS =        timer.setNew("reconstruction");
    TIMING_ESP =           timer.setNew("expectationSomeParticles");
    TIMING_ESP_THR =       timer.setNew("doThreadExpectationSomeParticles");
    TIMING_ESP_ONEPART =   timer.setNew("expectationOneParticle (thr0)");
    TIMING_ESP_ONEPARTN =  timer.setNew("expectationOneParticle (thrN)");
    TIMING_ESP_INI=        timer.setNew(" - EOP: initialise memory");
    TIMING_ESP_FT =        timer.setNew(" - EOP: getFourierTransforms");
    TIMING_ESP_PREC1 =     timer.setNew(" - EOP: precalcShifts1");
    TIMING_ESP_PREC2 =     timer.setNew(" - EOP: precalcShifts2");
    TIMING_ESP_DIFF1 =     timer.setNew(" - EOP: getAllSquaredDifferences1");
    TIMING_ESP_DIFF2 =     timer.setNew(" - EOP: getAllSquaredDifferences2");
    TIMING_ESP_DIFF2_A =   timer.setNew(" - EOP: getD2: A");
    TIMING_ESP_DIFF2_B =   timer.setNew(" - EOP: getD2: B");
    TIMING_ESP_DIFF2_C =   timer.setNew(" - EOP: getD2: C");
    TIMING_ESP_DIFF2_D =   timer.setNew(" - EOP: getD2: D");
    TIMING_ESP_DIFF2_E =   timer.setNew(" - EOP: getD2: E");
    TIMING_DIFF_PROJ =     timer.setNew(" -  - EOPdiff2: project");
    TIMING_DIFF_SHIFT =    timer.setNew(" -  - EOPdiff2: shift");
    TIMING_DIFF2_GETSHIFT =timer.setNew(" -  - EOPdiff2: get shifted img");
    TIMING_DIFF_DIFF2 =    timer.setNew(" -  - EOPdiff2: diff2");
    TIMING_ESP_WEIGHT1 =   timer.setNew(" - EOP: convertDiff2ToWeights1");
    TIMING_ESP_WEIGHT2 =   timer.setNew(" - EOP: convertDiff2ToWeights2");
    TIMING_WEIGHT_EXP =    timer.setNew(" -  - EOPweight: exp");
    TIMING_WEIGHT_SORT =   timer.setNew(" -  - EOPweight: sort");
    TIMING_ESP_WSUM =      timer.setNew(" - EOP: storeWeightedSums");
    TIMING_ESP_PRECW =     timer.setNew(" -  - EOPwsum: precalcShiftsW");
    TIMING_WSUM_PROJ =     timer.setNew(" -  - EOPwsum: project");
    TIMING_WSUM_GETSHIFT = timer.setNew(" -  - EOPwsum: get shifted img");
    TIMING_WSUM_DIFF2 =    timer.setNew(" -  - EOPwsum: diff2");
    TIMING_WSUM_LOCALSUMS =timer.setNew(" -  - EOPwsum: localsums");
    TIMING_WSUM_SUMSHIFT = timer.setNew(" -  - EOPwsum: shiftimg");
    TIMING_WSUM_BACKPROJ = timer.setNew(" -  - EOPwsum: backproject");

    TIMING_ITER_HELICALREFINE = timer.setNew("iterate:  helicalRefinement");
    TIMING_ITER_WRITE         = timer.setNew("iterate:  writeOutput");
    TIMING_ITER_LOCALSYM      = timer.setNew("iterate:  ApplyLocalSymmetry");

    TIMING_EXTRA1= timer.setNew(" -extra1");
    TIMING_EXTRA2= timer.setNew(" -extra2");
    TIMING_EXTRA3= timer.setNew(" -extra3");

    RCT_1 = timer.setNew(" RcT1_BPrefRecon ");
    RCT_2 = timer.setNew(" RcT2_BroadCast ");
    RCT_3 = timer.setNew(" RcT3_maxiOthers ");
    RCT_4 = timer.setNew(" RcT4_monitorHidden ");
    RCT_5 = timer.setNew(" RcT5_sums ");
    RCT_6 = timer.setNew(" RcT6_updatePdf ");
    RCT_7 = timer.setNew(" RcT7_updateNoise ");
    RCT_8 = timer.setNew(" RcT8_initials ");

#endif

    if (nr_iter < 0) {
        if (gradient_refine)
            nr_iter = 200;
        else
            nr_iter = 50;
    }

    // Check for errors in the command-line option
    if (parser.checkForErrors(verb))
        REPORT_ERROR("Errors encountered on the command line (see above), exiting...");

#ifdef RELION_SINGLE_PRECISION
        if (verb > 0)
            std::cout << " Running CPU instructions in single precision. Runs might not be exactly reproducible." << std::endl;
#else
        if (verb > 0)
            std::cout << " Running CPU instructions in double precision. " << std::endl;
#endif

    // print symmetry operators or metadata labels before doing anything else...
    if (do_print_symmetry_ops)
    {
        if (verb > 0)
        {
            SymList SL;
            SL.writeDefinition(std::cout, sampling.symmetryGroup());
        }
        exit(0);
    }

    if (do_print_metadata_labels)
    {
        if (verb > 0)
            EMDL::printDefinitions(std::cout);
        exit(0);
    }

    if (fn_data == "" || fn_out == "")
    {
        REPORT_ERROR("ERROR: provide both --i and --o arguments");
    }

    // For safeguarding the gold-standard separation. Half already set in mpiversion. We only overwrite if debugging.
    // my_halfset used to read specific reference halfmap
    if (debug_split_random_half > 0)
        my_halfset = debug_split_random_half;

    // Check if output directory exists
    FileName fn_dir = fn_out.beforeLastOf("/");
    if (!exists(fn_dir))
        REPORT_ERROR("ERROR: output directory does not exist!");

    if (blush_model != "")
        blush_args += std::string(" -m " + blush_model);

    if (skip_spectral_trailing)
        blush_args += " --skip-spectral-trailing ";

    if (do_gpu)
    {
        blush_args += " --gpu ";
        for (auto &d : gpuDevices)
            blush_args += integerToString(d) + ",";
        blush_args += " ";
    }
    else
        blush_args = blush_args + " --gpu -1 ";

    // Append user RELION_BLUSH_ARGS LAST so user overrides (--precision, --batch_size, --compile, -m, --gpu) win
    char *env_blush_args = getenv("RELION_BLUSH_ARGS");
    if (env_blush_args != nullptr)
    {
        blush_args += " " + std::string(env_blush_args);
    }

    if (verb > 0 && do_blush && blush_args != "")
    {
        std::cout << " +  Passing the below additional arguments to blush: " << std::endl;
        std::cout << " +  " << blush_args << std::endl;
    }

    do_gpu_skip_align = false;
    if (do_skip_align || do_skip_rotate)
    {
#ifdef _CUDA_ENABLED
        if (do_skip_align && !do_skip_rotate && do_gpu)
        {
            // Keep CUDA GPU enabled tentatively; full eligibility is verified after mydata/mymodel load below.
            do_gpu_skip_align = true;
            do_sycl = false;
            do_cpu = false;
        }
        else
#endif
        {
            do_gpu = false;
            do_sycl = false;
            do_cpu = false;
            mymodel.do_gpu = false;

            std::cerr << "WARNING: you cannot use accelerators (like the GPU) when skipping alignments." << std::endl
                      << "Will continue without accelerators and maintain setting for external tasks (like Blush regularization)." << std::endl;
        }
    }

    if (do_always_cc)
        do_calculate_initial_sigma_noise = false;


    if (do_shifts_onthefly && (do_gpu || do_sycl || do_cpu))
    {
        std::cerr << "WARNING: --onthefly_shifts cannot be combined with --cpu, --sycl or --gpu, setting do_shifts_onthefly to false" << std::endl;
        do_shifts_onthefly = false;
    }

    // If we are not continuing an old run, now read in the data and the reference images
    if (iter == 0)
    {
        // Read in the experimental image metadata
        // If do_preread_images: in parallel disc I/O MPI mode, skip leader preread (leader never reads particle pixels)
        bool do_preread = do_preread_images && (do_parallel_disc_io ? !is_mpi_leader : (rank == 0));
        bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
        int myverb = (rank==0) ? 1 : 0;
        int preread_threads = is_mpi_run ? ((MrcsFastReader::getIoNfsOptMode() > 0) ? 2 : 1) : 4;
        if (const char *pe = std::getenv("RELION_PREREAD_THREADS"))
        {
            int v = std::atoi(pe);
            if (v >= 1 && v <= 16) preread_threads = v;
        }
        // Activate legacy scratch guard BEFORE mydata.read() / initialiseFromImages() so --preread_images /
        // --scratch_dir never double-copy remote stacks into RELION_LOCAL_CACHE_DIR.
        if (fn_scratch != "" || do_preread_images)
            relion_cache::setLegacyScratchActive(true);

        remove_offset_priors_again = mydata.read(fn_data, fn_tomo, fn_motion, true, false,
                    do_preread, is_helical_segment, offset_range_x > 0., myverb, preread_threads); // true means ignore original particle name

        // Without this check, the program crashes later.
        if (mydata.numberOfParticles() == 0)
        {
            std::cerr << "The input STAR file " << fn_data << " does not contain any particles! Exiting..." << std::endl;
            exit(RELION_EXIT_SUCCESS);
        }

        // Read in the reference(s) and initialise mymodel
        int refdim = (fn_ref == "denovo") ? 3 : 2;
        mymodel.initialiseFromImages(
                fn_ref, is_3d_model, mydata,
                do_average_unaligned, do_generate_seeds,refs_are_ctf_corrected,
                ref_angpix, gradient_refine, grad_pseudo_halfsets, do_trust_ref_size, (rank==0));

    }

    if (do_ctf_correction && mydata.hasCtfCorrected())
    {
        do_ctf_correction = false;
        if (verb > 0)
            std::cout << " + CTFs have already been corrected, switching off CTF correction ..." << std::endl;

    }

    if (mymodel.nr_classes > 1 && do_split_random_halves)
        REPORT_ERROR("ERROR: One cannot use --split_random_halves with more than 1 reference... You could first classify, and then refine each class separately using --random_halves.");

    if (do_join_random_halves && !do_split_random_halves)
        REPORT_ERROR("ERROR: cannot join random halves because they were not split in the previous run");

    // Check all images have the same image_size, otherwise disable non-parallel disc I/O
    if (!mydata.obsModel.allBoxSizesIdentical() && !do_parallel_disc_io)
        REPORT_ERROR("ERROR: non-parallel disc I/O is not implemented when multiple different box sizes are present in the data set. Sorry....");

    // Local symmetry operators
    fn_local_symmetry_masks.clear();
    fn_local_symmetry_operators.clear();
    if (fn_local_symmetry != "None")
        readRelionFormatMasksAndOperators(fn_local_symmetry, fn_local_symmetry_masks, fn_local_symmetry_operators, local_symmetry_weights, mymodel.pixel_size, false);

    // For multi-body refinement: Read in the masks in the input STAR file, add a soft-edge to them, and write them to disc with the standard name
    if (do_initialise_bodies)
    {

        if (verb > 0)
            std::cout << " + Initialising multi-body refinement ..." << std::endl;

        if (mymodel.nr_classes > 1)
            REPORT_ERROR("ERROR: One cannot use multiple classes with multi-body refinement!");
        if (gradient_refine)
            REPORT_ERROR("ERROR: One cannot use SGD with multi-body refinement!");
        if (do_helical_refine)
            REPORT_ERROR("ERROR: One cannot use helical symmetry with multi-body refinement!");
        if (!do_split_random_halves)
            REPORT_ERROR("ERROR: One has to use split random halves with multi-body refinement!");

        // This reads the masks, calculates com_bodies and orient_bodies
        mymodel.initialiseBodies(fn_body_masks, fn_out, true, rank);
        mymodel.writeBildFileBodies(fn_out + "_bodies.bild");

        // For multi-body refinement: expand the MetaDataTables with orientations for all bodies
        mydata.initialiseBodies(mymodel.nr_bodies);

        nr_iter_wo_resol_gain = 0;
        nr_iter_wo_large_hidden_variable_changes = 0;
        current_changes_optimal_classes = 9999999;
        current_changes_optimal_offsets = 999.;
        current_changes_optimal_orientations = 999.;
        smallest_changes_optimal_classes = 9999999;
        smallest_changes_optimal_offsets = 999.;
        smallest_changes_optimal_orientations = 999.;

        if (autosampling_hporder_local_searches > sampling.healpix_order)
        {
            mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = 0.;
        }

        // We're not using pdf_directions anyway (only in wsum for bild file), so reset the sizes of the vectors just in case
        directions_have_changed = true;

        // TMP?
        //do_norm_correction = false;

        // don't perturb angles anymore
        //sampling.perturbation_factor = 0.;
        // Only do a single pass through the local-search orientations
        //adaptive_oversampling = 0;

        // Start at iteration 1 again
        iter = 0;

    }
    else if (fn_body_masks == "")
    {
        mymodel.nr_bodies = 1;
    }

    if (mymodel.nr_bodies > 1)
    {
        // This creates a rotation matrix for (rot,tilt,psi) = (0,90,0)
        // It will be used to make all Abody orientation matrices relative to (0,90,0) instead of the more logical (0,0,0)
        // This is useful, as psi-priors are ill-defined around tilt=0, as rot becomes the same as -psi!!
        //SHWS 2feb2024: found bug in rotation around Y: reverse direction!
        //rotation3DMatrix(-90., 'Y', A_rot90, false);
        rotation3DMatrix(90., 'Y', A_rot90, false);
        A_rot90T = A_rot90.transpose();
    }

    if (fn_fourier_mask != "None")
    {
        // Used also for continuations...
        Image<RFLOAT> Itmp;
        Itmp.read(fn_fourier_mask);
        helical_fourier_mask = Itmp();
    }

    // Jun09, 2015 - Shaoda, Helical refinement
    if (do_helical_refine)
    {
        if (fn_fourier_mask == "None" && helical_fourier_mask_resols != "")
        {
            std::vector<std::string> resols;
            std::vector<RFLOAT> resols_end, resols_start;

            splitString(helical_fourier_mask_resols, ",", resols);
            if (resols.size()%2 == 1) REPORT_ERROR("Provide an even number of start-end resolutions for --fourier_exclude_resols");
            for (int nshell = 0; nshell < resols.size()/2; nshell++)
            {
                resols_start.push_back(textToFloat(resols[2*nshell]));
                resols_end.push_back(textToFloat(resols[2*nshell+1]));
            }

            MultidimArray<RFLOAT> tmpmsk;
            tmpmsk.resize(ZSIZE(mymodel.Iref[0]), YSIZE(mymodel.Iref[0]), XSIZE(mymodel.Iref[0])/2+1);
            generateBinaryHelicalFourierMask(tmpmsk, resols_start, resols_end, mymodel.pixel_size);
            // make a 2-pixel soft edge of fourier mask
            autoMask(tmpmsk, helical_fourier_mask, 0.5, 0.0, 2.0, false, nr_threads);

            // Save the mask to the output directory
            fn_fourier_mask = fn_out + "fourier_mask.mrc";
            if (verb > 0)
            {
                Image<RFLOAT> Itmp;
                Itmp() = helical_fourier_mask;
                // use this also for continuation
                Itmp.write(fn_fourier_mask);
            }

        }


        if (mymodel.nr_bodies != 1)
            REPORT_ERROR("ERROR: cannot do multi-body refinement for helices!");

        if ( (do_shifts_onthefly) && (!ignore_helical_symmetry) && (verb > 0) )
        {
            std::cerr << " WARNING: On-the-fly shifts slow down helical reconstructions with CPUs considerably. "
                    << "Enable this option only if limited RAM causes trouble (e.g. too large segment boxes used or in 3D sub-tomogram averaging). "
                    << std::endl;
        }

        // Set particle diameter to 90% the box size if user does not give this parameter
        if (particle_diameter < 0.)
        {
            if (verb > 0)
                std::cout << " Automatically set particle diameter to 90% the box size for 3D helical reconstruction." << std::endl;

            particle_diameter = ((RFLOAT)(mymodel.ori_size));
            if ( (((RFLOAT)(mymodel.ori_size)) * 0.05) < width_mask_edge)
                particle_diameter -= 2. * width_mask_edge;
            particle_diameter *= (0.90 * mymodel.pixel_size);
        }

        if (ignore_helical_symmetry)
            mymodel.helical_nr_asu = 1;

        if ( (!do_helical_symmetry_local_refinement) || (ignore_helical_symmetry) )
        {
            mymodel.helical_twist_min = mymodel.helical_twist_max = helical_twist_initial;
            mymodel.helical_rise_min = mymodel.helical_rise_max = helical_rise_initial;
        }

        if (mymodel.ref_dim == 3)
        {
            checkParametersFor3DHelicalReconstruction(
                ignore_helical_symmetry,
                do_helical_symmetry_local_refinement,
                mymodel.helical_nr_asu,
                helical_rise_initial,
                mymodel.helical_rise_min,
                mymodel.helical_rise_max,
                helical_twist_initial,
                mymodel.helical_twist_min,
                mymodel.helical_twist_max,
                mymodel.ori_size,
                mymodel.pixel_size,
                helical_z_percentage,
                particle_diameter,
                helical_tube_inner_diameter,
                helical_tube_outer_diameter);
        }
    }
    else
    {
        if (do_helical_symmetry_local_refinement)
            REPORT_ERROR("ERROR: cannot do local refinement of helical parameters for non-helical segments!");
    }
    if ( (mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.) && (particle_diameter < helical_tube_outer_diameter) )
        REPORT_ERROR("ERROR: 2D classification: Helical tube diameter should be smaller than particle diameter!");

    if (do_always_join_random_halves)
        std::cout << " Joining half-reconstructions at each iteration: this is a developmental option to test sub-optimal FSC usage only! " << std::endl;

    // If fn_tau is provided, read in the tau spectrum
    fix_tau = false;
    if (fn_tau != "None")
    {
        fix_tau = true;
        mymodel.readTauSpectrum(fn_tau, verb);
    }

    if (do_auto_refine)
    {
        nr_iter = nr_iter_max;
        has_fine_enough_angular_sampling = false;
        has_converged = false;
        do_auto_sampling = true;

        if (mymodel.tau2_fudge_factor > 1. && verb > 0)
        {
            std::cerr << " WARNING: Using tau2_fudge of " <<mymodel.tau2_fudge_factor << ", which will lead to inflated resolution estimates during refinement." << std::endl;
            std::cerr << " WARNING: This option will most likely lead to overfitting and therefore difficult to interpret maps: proceed with caution and know the risks!" << std::endl;
            std::cerr << " WARNING: You have to run postprocessing afterwards to get a reliable, gold-standard resolution estimate! " << std::endl;
        }

        if (iter == 0 && sampling.healpix_order >= autosampling_hporder_local_searches)
        {
            mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
            sampling.is_3D = (mymodel.ref_dim == 3);
            RFLOAT rottilt_step = sampling.getAngularSampling(adaptive_oversampling);
            //SHWS 9may2022: Briggs lab uses --sigma_ang together with sampling.healpix_order >= autosampling_hporder_local_searches...
            if (mymodel.sigma2_rot <= 0. || mymodel.sigma2_tilt <= 0. || mymodel.sigma2_psi <= 0.)
            {
                mymodel.sigma2_rot = mymodel.sigma2_tilt = mymodel.sigma2_psi = 2. * 2. * rottilt_step * rottilt_step;
            }
        }

        // Check whether we had converged already
        // Jobs often fail in the last iteration, these lines below allow restarting of only the last iteration
        if (do_auto_refine && iter > 0)
        {
            if (do_force_converge)
            {
                has_converged = true;
                do_join_random_halves = true;
                // In the last iteration, include all data until Nyquist
                do_use_all_data = true;
            }
        }

    }

    // Initialise the sampling object (sets prior mode and fills translations and rotations inside sampling object)
    // May06,2015 - Shaoda & Sjors, initialise for helical translations
    bool do_local_searches_helical = ((do_auto_refine || do_auto_sampling) && (do_helical_refine) &&
            (sampling.healpix_order >= autosampling_hporder_local_searches));

    if (iter == 0)
    {
        // Sjors 26Jul2019: the sampling.offset_step and range are in Angstroms, but inputs from command line are in pixels!
        // For continuation runs, this is done in parseContinue, but for new refinements this still needs to be done.
        // Use the pixel size from the model for this!
        sampling.offset_range *= mymodel.pixel_size;
        sampling.offset_step *= mymodel.pixel_size;
    }
    sampling.initialise(mymodel.ref_dim, (mymodel.data_dim == 3 || mydata.is_tomo), (do_gpu && !do_gpu_skip_align) || do_sycl || do_cpu, (verb>0),
            do_local_searches_helical, (do_helical_refine) && (!ignore_helical_symmetry),
            helical_rise_initial, helical_twist_initial);

    // Now that sampling is initialised, also modify sigma2_rot for the helical refinement
    if ((do_auto_refine || do_auto_sampling) && do_helical_refine && !ignore_helical_symmetry && iter == 0 && sampling.healpix_order >= autosampling_hporder_local_searches)
    {
        // Aug20,2015 - Shaoda, Helical refinement
        RFLOAT rottilt_step = sampling.getAngularSampling(adaptive_oversampling);
        mymodel.sigma2_rot = getHelicalSigma2Rot(helical_rise_initial, helical_twist_initial, sampling.helical_offset_step, rottilt_step, mymodel.sigma2_rot);
    }

    if (particle_diameter < 0.)
        particle_diameter = (mymodel.ori_size - width_mask_edge) * mymodel.pixel_size;

    // For do_average_unaligned, always use initial low_pass filter
    if (do_average_unaligned && ini_high < 0.)
    {
        // By default, use 0.07 dig.freq. low-pass filter
        // See S.H.W. Scheres (2010) Meth Enzym.
        ini_high = 1./mymodel.getResolution(ROUND(0.07 * mymodel.ori_size));
    }

    // For skipped alignments
    // Also do not perturb this orientation, nor do oversampling or priors
    // Switch off on-the-fly shifts, as that will not work when skipping alignments! (it isn't necessary anyway in that case)
    if (do_skip_align || do_skip_rotate)
    {
        mymodel.orientational_prior_mode = NOPRIOR;
        adaptive_oversampling = 0;
        sampling.perturbation_factor = 0.;
        sampling.random_perturbation = 0.;
        sampling.addOneOrientation(0.,0.,0., true);
        directions_have_changed = true;
    }
    else if (do_only_sample_tilt)
    {
        std::cout << " Only sampling tilt, keep rot and psi fixed." << std::endl;

        mymodel.orientational_prior_mode = NOPRIOR;
        adaptive_oversampling = 0;
        sampling.perturbation_factor = 0.;
        sampling.random_perturbation = 0.;

        sampling.directions_ipix.clear();
        sampling.rot_angles.clear();
        sampling.tilt_angles.clear();
        RFLOAT rot = 0., psi = 0., tilt;
        int ipix = 0;
        for (tilt = -180.; tilt < 180.; tilt+= sampling.getAngularSampling(), ipix++)
        {
            sampling.rot_angles.push_back(rot);
            sampling.tilt_angles.push_back(tilt);
            sampling.directions_ipix.push_back(ipix);
        }
        sampling.psi_angles.clear();
        sampling.cached_dir_vecs.clear();
        sampling.cached_ipix_to_idir.clear();
        sampling.dir_cache_valid = false;
        sampling.psi_angles.push_back(psi);
        directions_have_changed = true;
    }
    if (do_skip_align)
    {
        RFLOAT dummy=0.;
        sampling.addOneTranslation(dummy, dummy, dummy, true);
        do_shifts_onthefly = false; // on-the-fly shifts are incompatible with do_skip_align!
    }
    if ( (do_bimodal_psi) && (mymodel.sigma2_psi > 0.) && (verb > 0) )
        std::cout << " Using bimodal priors on the psi angle..." << std::endl;

    // Resize the pdf_direction arrays to the correct size and fill with an even distribution
    if (directions_have_changed)
        mymodel.initialisePdfDirection(sampling.NrDirections());

    // Initialise the wsum_model according to the mymodel
    wsum_model.initialise(mymodel, sampling.symmetryGroup(), asymmetric_padding, skip_gridding, grad_pseudo_halfsets);

    // Initialise sums of hidden variable changes
    // In later iterations, this will be done in updateOverallChangesInHiddenVariables
    sum_changes_optimal_orientations = 0.;
    sum_changes_optimal_offsets = 0.;
    sum_changes_optimal_classes = 0.;
    sum_changes_count = 0.;

    int check = 0;
    if (offset_range_x > 0.) check++;
    if (offset_range_y > 0.) check++;
    if (offset_range_z > 0.) check++;
    int mymincheck = (mymodel.data_dim == 3 || mydata.is_tomo) ? 3 : 2;
    if (check > 0)
    {
        if (check < mymincheck) REPORT_ERROR("ERROR: set ranges for all of X,Y (&Z) directions (for tomos)!");
        std::cout << " Using user-specified ranges on offset searches... " << std::endl;
    }

    if (mymodel.data_dim == 3 || mydata.is_tomo)
    {

        // TODO: later do norm correction?!
        // Don't do norm correction for volume averaging at this stage....
        do_norm_correction = false;

        if (!((do_helical_refine) && (!ignore_helical_symmetry)) && !(do_cpu || do_sycl || do_gpu)) // For 3D helical sub-tomogram averaging, either is OK, so let the user decide
            do_shifts_onthefly = true; // save RAM for volume data (storing all shifted versions would take a lot!)

        if (do_skip_align)
            do_shifts_onthefly = false; // on-the-fly shifts are incompatible with do_skip_align!

        // getMetaAndImageData is not made for passing multiple volumes!
        do_parallel_disc_io = true;
    }

    // Tabulated sine and cosine values (for 2D helical segments / 3D helical sub-tomogram averaging with on-the-fly shifts)
    if ( mydata.is_tomo || mydata.is_3D || ((do_shifts_onthefly) && (do_helical_refine) && (!ignore_helical_symmetry)) )
    {
        tab_sin.initialise(100000);
        tab_cos.initialise(100000);
    }

    // Skip scale correction if there are no groups
    if (mymodel.nr_groups == 1)
        do_scale_correction = false;

    // Standalone --reset_per_particle_scale: reset all input _rlnCtfScalefactor values to 1.0
    // BEFORE initialiseSigma2Noise() and on ALL ranks holding mydata.MDimg.
    if (do_reset_per_particle_scale && mydata.MDimg.numberOfObjects() > 0)
    {
        const long int n_img = mydata.MDimg.numberOfObjects();
        if (mydata.MDimg.containsLabel(EMDL_CTF_SCALEFACTOR))
        {
            for (long int i = 0; i < n_img; i++)
                mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)1.0, i);
            if (rank == 0)
                std::cout << " + Reset _rlnCtfScalefactor to 1.0 for all " << n_img
                          << " particles (--reset_per_particle_scale)." << std::endl;
        }
        else if (do_per_particle_scale)
        {
            mydata.MDimg.addLabel(EMDL_CTF_SCALEFACTOR);
            for (long int i = 0; i < n_img; i++)
                mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)1.0, i);
        }
    }

    // Validate opt-in --per_particle_scale bounds and eligibility
    if (do_per_particle_scale)
    {
        if (per_particle_scale_min <= 0. || per_particle_scale_min >= per_particle_scale_max)
            REPORT_ERROR("ERROR: invalid --per_particle_scale_min / --per_particle_scale_max range.");
        if (per_particle_scale_prior < 0.)
            per_particle_scale_prior = 0.;
        if (per_particle_scale_start_iter < 1)
            per_particle_scale_start_iter = 1;
#ifdef RELION_PPS_EXP
        if (do_pps_exp_laplace && per_particle_scale_prior <= 0.)
            REPORT_ERROR("ERROR: --pps_exp_laplace requires --per_particle_scale_prior > 0.");
#endif

        bool any_ctf_premult = false;
        for (int og = 0; og < mydata.obsModel.numberOfOpticsGroups(); og++)
        {
            if (mydata.obsModel.getCtfPremultiplied(og))
                any_ctf_premult = true;
        }

        if (!do_ctf_correction || !refs_are_ctf_corrected || mymodel.nr_bodies > 1 || mydata.is_tomo || mymodel.data_dim != 2 || any_ctf_premult)
        {
            if (rank == 0)
                std::cerr << "WARNING: --per_particle_scale requires 2D SPA images with --ctf and CTF-corrected references (not multi-body, tomo, or --ctf_premultiplied). Disabling --per_particle_scale." << std::endl;
            do_per_particle_scale = false;
        }
        else
        {
            // Pre-initialize _rlnCtfScalefactor to 1.0 before iter 1: otherwise the first
            // setMetaDataSubset() call adds the column lazily and zero-fills all remaining rows!
            if (mydata.MDimg.numberOfObjects() > 0 && !mydata.MDimg.containsLabel(EMDL_CTF_SCALEFACTOR))
            {
                mydata.MDimg.addLabel(EMDL_CTF_SCALEFACTOR);
                const long int n_img = mydata.MDimg.numberOfObjects();
                for (long int i = 0; i < n_img; i++)
                    mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)1.0, i);
            }
            // Fresh run (iter == 0) or explicit reset: disable group --scale cleanly on all ranks.
            // (--continue with iter > 0 and !do_reset_per_particle_scale absorbs per-half group scales
            //  in MlOptimiser::initialise() / MlOptimiserMpi::initialise().)
            if (iter == 0 || do_reset_per_particle_scale)
            {
                if (do_scale_correction)
                {
                    for (size_t g = 0; g < mymodel.scale_correction.size(); g++)
                        mymodel.scale_correction[g] = 1.0;
                    do_scale_correction = false;
                }
            }
            if (rank == 0)
            {
                if (mymodel.nr_classes > 1 && per_particle_scale_freeze_after_iter < 0 && !do_per_particle_scale_consensus_init)
                {
                    std::cerr << "WARNING: --per_particle_scale with K=" << mymodel.nr_classes
                              << " classes without --per_particle_scale_freeze_after_iter or --per_particle_scale_consensus_init "
                              << "can allow per-particle scales to drift across classes of different mass/occupancy. "
                              << "Consider --per_particle_scale_consensus_init or --per_particle_scale_freeze_after_iter." << std::endl;
                }
                std::cout << " + Opt-in per-particle scaling enabled (--per_particle_scale): "
                          << "range=[" << per_particle_scale_min << ", " << per_particle_scale_max
                          << "], prior_precision=" << per_particle_scale_prior
                          << ", start_iter=" << per_particle_scale_start_iter
                          << ", freeze_after_iter=" << per_particle_scale_freeze_after_iter;
                if (do_per_particle_scale_consensus_init)
                    std::cout << ", consensus_init=1";
#ifdef RELION_PPS_EXP
                std::cout << " [EXPERIMENTAL deep joint pose+scale: coarse="
                          << (do_pps_exp_coarse ? 1 : 0)
                          << ", laplace=" << (do_pps_exp_laplace ? 1 : 0) << "]";
#endif
                std::cout << " (group scale disabled)." << std::endl;
            }
        }
    }

    // Check for rlnReconstructImageName in the data.star file. If it is present, set do_use_reconstruct_images to true
    do_use_reconstruct_images = mydata.MDimg.containsLabel(EMDL_IMAGE_RECONSTRUCT_NAME);
    if (do_use_reconstruct_images && verb > 0)
        std::cout <<" Using rlnReconstructImageName from the input data.star file!" << std::endl;

    if (do_gpu_skip_align)
    {
        // Rank-consistent eligibility check for batched CUDA GPU --skip_align (2D and 3D references)
        const bool gpu_skip_align_eligible =
            do_skip_align && !do_skip_rotate &&
            (mymodel.ref_dim == 3 || mymodel.ref_dim == 2) && mymodel.data_dim == 2 &&
            !mydata.is_tomo && mymodel.nr_bodies == 1 &&
            !do_helical_refine && !gradient_refine && !do_som &&
            do_map && !do_skip_maximization &&
            mymodel.interpolator == TRILINEAR &&
            !do_always_cc && strict_highres_exp <= 0.;
        if (!gpu_skip_align_eligible)
        {
            do_gpu_skip_align = false;
            do_gpu = false;
            mymodel.do_gpu = false;
            if (rank == 0)
                std::cerr << "WARNING: GPU acceleration for --skip_align is not applicable to this configuration." << std::endl
                          << "Will continue without accelerators and maintain setting for external tasks (like Blush regularization)." << std::endl;
        }
        else if (rank == 0 && verb > 0)
        {
            std::cout << " Using batched CUDA GPU acceleration for " << mymodel.ref_dim << "D classification with --skip_align." << std::endl;
        }
    }

    // For new thread-parallelization: each thread does 1 particle, so nr_pool=nr_threads
    nr_pool = x_pool*nr_threads;

    if (gradient_refine && (do_blush || do_external_reconstruct))
        REPORT_ERROR("ERROR: --grad cannot be combined with --blush or --external_reconstruct!");

    if (do_fast_subsets)
    {
        if (nr_iter < 20)
            REPORT_ERROR("ERROR: when using --fast_subsets you have to perform at least 20 iterations!");
        if (do_auto_refine)
            REPORT_ERROR("ERROR: you cannot use --fast_subsets together with --auto_refine.");
        if (gradient_refine)
            REPORT_ERROR("ERROR: you cannot use --fast_subsets together with --grad.");
    }

    // Validate opt-in true focused Refine3D/Class3D (Track B4a-1)
    {
        const bool any_foc_sub =
            (!fn_focused_subtract_ref.empty() && fn_focused_subtract_ref != "None") ||
            (!fn_focused_subtract_ref_half1.empty() && fn_focused_subtract_ref_half1 != "None") ||
            (!fn_focused_subtract_ref_half2.empty() && fn_focused_subtract_ref_half2 != "None");
        if (any_foc_sub && !do_focused_mask)
            REPORT_ERROR("ERROR: --focused_subtract_ref* requires --focused_mask!");
    }
    if (do_focused_mask)
    {
        if (mymodel.nr_bodies > 1)
            REPORT_ERROR("ERROR: --focused_mask cannot be combined with multi-body refinement (nr_bodies > 1)!");
        if (mymodel.ref_dim != 3)
            REPORT_ERROR("ERROR: --focused_mask requires 3D references (ref_dim == 3)!");
        if (mymodel.data_dim != 2)
            REPORT_ERROR("ERROR: --focused_mask requires 2D single-particle images (data_dim == 2)!");
        if (mydata.is_tomo)
            REPORT_ERROR("ERROR: --focused_mask is not supported for tomography (is_tomo)!");
        if (do_helical_refine)
            REPORT_ERROR("ERROR: --focused_mask cannot be combined with --helix!");
        if (gradient_refine)
            REPORT_ERROR("ERROR: --focused_mask cannot be combined with --grad!");

        if (do_center_classes)
        {
            do_center_classes = false;
            if (rank == 0 && verb > 0)
                std::cout << " + Disabled --center_classes for focused refinement/classification (--focused_mask)." << std::endl;
        }
        if (do_focused_center_pivot && do_external_reconstruct)
        {
            const char *ext_exe = getenv("RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE");
            if (ext_exe != NULL)
            {
                std::string exe_lower(ext_exe);
                for (size_t ci = 0; ci < exe_lower.size(); ci++)
                    exe_lower[ci] = (char)std::tolower((unsigned char)exe_lower[ci]);
                if (exe_lower.find("spisonet") != std::string::npos)
                {
                    REPORT_ERROR("ERROR: In-loop spIsoNet (--external_reconstruct) is incompatible with COM-pivoted --focused_mask "
                                 "(its wrapper reads un-pivoted *_unfil.mrc while external_reconstruct expects the pivoted frame). "
                                 "Pass --no_focused_center_pivot or (recommended) run Post-Hoc spIsoNet after focused refinement.");
                }
            }
        }
        if (fn_mask == "None" || fn_mask.empty())
        {
            fn_mask = fn_focused_mask;
            do_solvent = true;
        }
        // Automatically enable solvent-corrected (phase-randomized) FSC for focused
        // gold-standard auto-refine (when full-dataset iterations are used), preventing
        // severe unmasked-box FSC dilution on small focused domains.
        if (do_auto_refine && do_split_random_halves && subset_size <= 0 && !do_phase_random_fsc)
        {
            do_phase_random_fsc = true;
        }
        initialiseFocusedMode(rank);
    }

    // Validate opt-in conservative dynamic auto-masking (Track B4a-1)
    if (do_dynamic_automask)
    {
        const bool dyn_eligible =
            do_auto_refine && do_split_random_halves && is_mpi_run &&
            mymodel.nr_classes == 1 && mymodel.nr_bodies == 1 &&
            mymodel.ref_dim == 3 && !do_helical_refine &&
            fn_focused_mask.empty() && !user_supplied_solvent_mask;
        if (!dyn_eligible)
        {
            if (rank == 0)
            {
                std::cerr << " + WARNING: --dynamic_automask requires MPI 3D auto-refine (--auto_refine --split_random_halves) "
                          << "with K=1, nr_bodies=1, non-helical, no --focused_mask, and no explicit user --solvent_mask. "
                          << "Disabling --dynamic_automask." << std::endl;
            }
            do_dynamic_automask = false;
            fn_dynamic_automask_envelope = "";
            dynamic_automask_envelope_vol.clear();
        }
        else
        {
            if (dynamic_automask_min_res <= (RFLOAT)0.)
                REPORT_ERROR("ERROR: --dynamic_automask_min_res must be > 0.");
            if (dynamic_automask_lowpass <= (RFLOAT)0.)
                REPORT_ERROR("ERROR: --dynamic_automask_lowpass must be > 0.");
            if (dynamic_automask_extend < (RFLOAT)0. || dynamic_automask_edge < (RFLOAT)0.)
                REPORT_ERROR("ERROR: --dynamic_automask_extend and --dynamic_automask_edge must be >= 0.");
            if (dynamic_automask_min_iter < 1)
                dynamic_automask_min_iter = 1;
            if (!fn_dynamic_automask_envelope.empty())
            {
                const bool assign_as_initial_mask = (fn_mask == "None" || fn_mask.empty());
                checkMask(fn_dynamic_automask_envelope, assign_as_initial_mask ? 1 : 3, rank);
                // Use the loose envelope mask initially before dynamic auto-masking activates
                if (assign_as_initial_mask)
                {
                    fn_mask = fn_dynamic_automask_envelope;
                    do_solvent = true;
                }
            }
            if (rank == 0 && verb > 0)
            {
                std::cout << " + Conservative Gold-Standard-pure dynamic auto-masking enabled (--dynamic_automask): "
                          << "min_res=" << dynamic_automask_min_res << " A, min_iter=" << dynamic_automask_min_iter
                          << ", lowpass=" << dynamic_automask_lowpass << " A, extend=" << dynamic_automask_extend
                          << " A, edge=" << dynamic_automask_edge << " A, thresh="
                          << ((dynamic_automask_thresh < (RFLOAT)0.) ? std::string("auto") : floatToString((float)dynamic_automask_thresh));
                if (!fn_dynamic_automask_envelope.empty())
                    std::cout << ", envelope=" << fn_dynamic_automask_envelope;
                std::cout << "." << std::endl;
            }
        }
    }

    // Check mask angpix, boxsize and [0,1] compliance right away (skip if already checked above as envelope).
    if (fn_mask != "None" && fn_mask != fn_dynamic_automask_envelope) checkMask(fn_mask, 1, rank);
    if (fn_mask2 != "None") checkMask(fn_mask2, 2, rank);

    // Write out unmasked 2D class averages
    do_write_unmasked_refs = (mymodel.ref_dim == 2 && !gradient_refine);

    if (gradient_refine)
    {
        auto_ignore_angle_changes = true;
        if (do_auto_refine)
        {
            auto_resolution_based_angles = true;
            do_auto_sampling = true;
        }
        else
        {
            // for continuation jobs (iter>0): could do some more iterations as specified by nr_iter
            nr_iter = grad_ini_iter + grad_fin_iter + grad_inbetween_iter;
        }
        updateStepSize();
        updateTau2Fudge();

        // determine default subset sizes


        if (grad_ini_subset_size == -1)
        {
            unsigned long dataset_size = mydata.numberOfParticles();
            if (mymodel.ref_dim == 2) // 2D Classification
            {
                grad_ini_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.005, 10000), 200);
            }
            else
            {
                if (is_3d_model) // 3D Initial model
                {
                    grad_ini_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.005, 5000), 200);
                }
                else // 3D Classification / Auto-refine
                {
                    grad_ini_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.1, 100000), 200);
                }
            }

            if (rank==0) std::cout << " Initial subset size set to " << grad_ini_subset_size << std::endl;
        }

        if (grad_fin_subset_size == -1)
        {
            unsigned long dataset_size = mydata.numberOfParticles();
            if (mymodel.ref_dim == 2) // 2D Classification
            {
                grad_fin_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.05, 100000), 1000);
            }
            else
            {
                if (is_3d_model) // 3D Initial model
                {
                    grad_fin_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.1, 50000), 1000);
                }
                else // 3D Classification / Auto-refine
                {
                    grad_fin_subset_size = XMIPP_MAX(XMIPP_MIN(dataset_size * 0.1, 100000), 1000);
                }
            }

            if (rank==0) std::cout << " Final subset size set to " << grad_fin_subset_size << std::endl;
        }

    }
    else
    {
        subset_size = -1;
        mu = 0.;
    }

    if (minimum_nr_particles_sigma2_noise < 0)
    {
        minimum_nr_particles_sigma2_noise = (mymodel.data_dim == 3 || mydata.is_tomo) ? 10 : 1000;
    }

#ifdef DEBUG
    std::cerr << "Leaving initialiseGeneral" << std::endl;
#endif

}

void MlOptimiser::initialiseWorkLoad()
{
    // Note, this function is overloaded in ml_optimiser_mpi (where random_seed is only set by the leader and then send to all followers!)

    // Randomise the order of the particles
    if (random_seed == -1) random_seed = random_device_seed();

    if (do_split_random_halves && debug_split_random_half > 0)
    {

        // Split the data into two random halves
        mydata.divideParticlesInRandomHalves(random_seed, do_helical_refine);
        // rank=0 will work on subset 2, because rank%2==0
        my_halfset = debug_split_random_half;

        // Set the number of particles per group
        mydata.getNumberOfParticlesPerGroup(mymodel.nr_particles_per_group, my_halfset);
    }
    else
    {
        // Set the number of particles per group
        mydata.getNumberOfParticlesPerGroup(mymodel.nr_particles_per_group);
    }

    divide_equally(mydata.numberOfParticles(), 1, 0, my_first_particle_id, my_last_particle_id);

    resolveAutoScratchDirectory(1);

    // Preserve legacy scratch / preread workflows unchanged; only use persistent
    // source-mirrored local NVMe cache when no legacy scratch/preread flag is active.
    if (fn_scratch != "" || do_preread_images)
    {
        relion_cache::setLegacyScratchActive(true);
    }
    else if (relion_cache::isEnabled())
    {
        std::cout << " Local NVMe cache active (RELION_LOCAL_CACHE=" << relion_cache::getMode()
                  << "): dir=" << relion_cache::getCacheDir()
                  << " budget=" << relion_cache::getCacheBudgetGb()
                  << " GiB (lazy copy-on-first-pass for remote mounts)." << std::endl;
    }

    // Now copy particle stacks to scratch if needed
    if (fn_scratch != "" && !do_preread_images)
    {
        mydata.setScratchDirectory(fn_scratch, do_reuse_scratch, 1);

        if (!do_reuse_scratch)
        {
            mydata.prepareScratchDirectory(fn_scratch);
            bool also_do_ctfimage = (mymodel.data_dim == 3 && do_ctf_correction);
            const char *lazy_env = std::getenv("RELION_LAZY_SCRATCH");
            const bool lazy_eligible = (!keep_scratch && !also_do_ctfimage && !mydata.is_3D && !mydata.is_tomo && mymodel.data_dim == 2);
            const bool want_lazy = lazy_eligible && (lazy_env != NULL && std::string(lazy_env) == "1");
            if (!(want_lazy && mydata.enableLazyScratch(fn_scratch, keep_free_scratch_Gb, 1)))
                mydata.copyParticlesToScratch(1, true, also_do_ctfimage, keep_free_scratch_Gb);
        }
    }

}

std::string MlOptimiser::formatExternalGpuSpec() const
{
    if (!do_gpu || gpuDevices.empty())
        return "";
    std::string spec;
    for (size_t i = 0; i < gpuDevices.size(); i++)
    {
        if (gpuDevices[i] < 0)
            continue;
        if (!spec.empty())
            spec += ":";
        spec += std::to_string(gpuDevices[i]);
    }
    return spec;
}

bool MlOptimiser::shouldCapGpuScorerThreads() const
{
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
    return do_gpu && !do_skip_align && !gpuDevices.empty() &&
           ((mymodel.ref_dim == 3 && getRefineThrOptMode() > 0) ||
            (mymodel.ref_dim == 2 && getVdamMgpuOptMode() > 0));
#else
    return false;
#endif
}

static bool isSafeScratchPath(const std::string &p)
{
    if (p.empty())
        return false;
    for (size_t i = 0; i < p.size(); i++)
    {
        const unsigned char ch = static_cast<unsigned char>(p[i]);
        if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
              (ch >= '0' && ch <= '9') || ch == '/' || ch == '_' || ch == '-' || ch == '.'))
            return false;
    }
    return true;
}

void MlOptimiser::resolveAutoScratchDirectory(int verb)
{
    if (!do_auto_scratch || fn_scratch != "" || do_preread_images)
        return;
    if (do_reuse_scratch)
    {
        if (verb > 0)
            std::cout << " WARNING: --auto_scratch cannot be combined with --reuse_scratch; streaming directly." << std::endl;
        return;
    }
    if (mydata.is_3D || mydata.is_tomo || mymodel.data_dim != 2)
    {
        if (verb > 0)
            std::cout << " WARNING: --auto_scratch is only supported for 2D single-particle stacks; streaming directly." << std::endl;
        return;
    }

    const uint64_t est_bytes = mydata.estimateScratchBytes();
    if (est_bytes == 0)
        return;

    const uint64_t keep_bytes = static_cast<uint64_t>(std::max<RFLOAT>(0.0, keep_free_scratch_Gb) * 1024.0 * 1024.0 * 1024.0);
    const uint64_t need_bytes = (est_bytes > (UINT64_MAX - keep_bytes) / 2ULL) ? UINT64_MAX : (2ULL * est_bytes + keep_bytes);

    std::vector<std::pair<std::string, bool> > candidates;
    if (const char *e = std::getenv("RELION_AUTO_SCRATCH_ROOT"))
        if (e[0] != '\0') candidates.emplace_back(e, true);
    if (const char *e = std::getenv("TMPDIR"))
        if (e[0] != '\0') candidates.emplace_back(e, false);
    candidates.emplace_back("/tmp", false);

    for (size_t c = 0; c < candidates.size(); c++)
    {
        std::string root = candidates[c].first;
        const bool is_explicit_root = candidates[c].second;
        while (root.size() > 1 && root.back() == '/')
            root.pop_back();
        if (!isSafeScratchPath(root))
            continue;
        if (::access(root.c_str(), W_OK | X_OK) != 0)
            continue;
#ifdef __linux__
        if (!is_explicit_root)
        {
            // Never silently stage tens of GiB into RAM-backed tmpfs/ramfs /tmp!
            struct statfs sfs;
            if (::statfs(root.c_str(), &sfs) == 0)
            {
                const unsigned long ft = static_cast<unsigned long>(sfs.f_type);
                if (ft == 0x01021994UL /* TMPFS_MAGIC */ || ft == 0x858458f6UL /* RAMFS_MAGIC */)
                    continue;
            }
        }
#endif
        struct statvfs vfs;
        if (::statvfs(root.c_str(), &vfs) != 0)
            continue;
        const uint64_t blk_sz = (vfs.f_frsize > 0) ? static_cast<uint64_t>(vfs.f_frsize) : static_cast<uint64_t>(vfs.f_bsize);
        const uint64_t free_bytes = static_cast<uint64_t>(vfs.f_bavail) * blk_sz;
        if (free_bytes < need_bytes)
            continue;
        std::string tmpl = root + "/relion_auto_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char *created = ::mkdtemp(buf.data());
        if (created == nullptr)
            continue;
        std::string dir(created);
        fn_scratch = dir;
        auto_scratch_parent_dir = dir;
        keep_scratch = false;
        if (verb > 0)
        {
            std::cout << " Auto-scratch enabled (--auto_scratch): staging ~"
                      << (static_cast<double>(est_bytes) / (1024.0 * 1024.0 * 1024.0))
                      << " GiB to " << dir << " ("
                      << (static_cast<double>(free_bytes) / (1024.0 * 1024.0 * 1024.0))
                      << " GiB free)." << std::endl;
        }
        return;
    }

    if (verb > 0)
    {
        std::cout << " WARNING: --auto_scratch found no writable local scratch root with >= "
                  << (static_cast<double>(need_bytes) / (1024.0 * 1024.0 * 1024.0))
                  << " GiB free; streaming particles directly." << std::endl;
    }
}

void MlOptimiser::initialiseSigma2Noise()
{

    // Get noise spectra
    if (fn_sigma != "")
    {
        // Read in sigma_noise spectrum from file DEVELOPMENTAL!!! FOR DEBUGGING ONLY....
        MetaDataTable MDsigma;
        RFLOAT val;
        int idx;
        MDsigma.read(fn_sigma);
        FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDsigma)
        {
            MDsigma.getValue(EMDL_SPECTRAL_IDX, idx);
            MDsigma.getValue(EMDL_MLMODEL_SIGMA2_NOISE, val);
            if (idx < XSIZE(mymodel.sigma2_noise[0]))
                mymodel.sigma2_noise[0](idx) = val;
        }
        if (idx < XSIZE(mymodel.sigma2_noise[0]) - 1)
        {
            if (verb > 0) std::cout<< " WARNING: provided sigma2_noise-spectrum has fewer entries ("<<idx+1<<") than needed ("<<XSIZE(mymodel.sigma2_noise[0])<<"). Set rest to zero..."<<std::endl;
        }

        // Use the same spectrum for all optics groups
        for (int igroup = 0; igroup< mymodel.nr_optics_groups; igroup++)
        {
            mymodel.sigma2_noise[igroup] =  mymodel.sigma2_noise[0];
        }
    }
    else if (do_calculate_initial_sigma_noise || do_average_unaligned)
    {
        MultidimArray<RFLOAT> Mavg;

        // Calculate initial sigma noise model from power_class spectra of the individual images
        calculateSumOfPowerSpectraAndAverageImage(Mavg);

        // Set sigma2_noise and Iref from averaged poser spectra and Mavg
        setSigmaNoiseEstimatesAndSetAverageImage(Mavg);
    }

}

void MlOptimiser::initialiseReferences()
{
    if (iter == 0)
    {
        if (do_som)
        {
            mymodel.som.set_max_node_count(mymodel.nr_classes);
            // Add the initial nodes to the graph and connect them with an edge
            for (unsigned i = 0; i < som_starting_nodes; i++)
                mymodel.som.add_node();

            std::vector<unsigned> nodes = mymodel.som.get_all_nodes();
            for (unsigned i = 0; i < nodes.size(); i++)
            {
                mymodel.pdf_class[nodes[i]] = 1. / nodes.size();
                mymodel.som.set_node_activity(nodes[i], 1);
            }

            // Clear all non-node
            for (unsigned i = 0; i < mymodel.nr_classes; i++)
            {
                bool clear = true;
                for (unsigned j = 0; j < nodes.size(); j++)
                    if (i == nodes[j])
                        clear = false;

                if (clear)
                {
                    mymodel.pdf_class[i] = 0.;
                    mymodel.Iref[i] *= 0.;
                    mymodel.Igrad1[i].initZeros();
                    mymodel.Igrad2[i].initZeros();
                }
            }
        }

        // Low-pass filter the initial references
        initialLowPassFilterReferences();

        if (do_init_blobs && fn_ref == "None" && !(mydata.is_tomo || mymodel.data_dim == 3))
        {
            const int init_par = getInitParMode();
            const bool run_par = (init_par >= 1 && mymodel.nr_classes > 1 && nr_threads > 1);
            bool is_helical_segment =
                    (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
            RFLOAT diameter = particle_diameter / mymodel.pixel_size;

            auto makeBlobsOneClass = [&](unsigned i, MultidimArray<RFLOAT> &target_ref) {
                if (mymodel.pdf_class[i] > 0. || !do_som)
                {
                    // Pure counter-based Philox4x32 stream keyed by (random_seed, RANDOM_BLOBS, i):
                    // zero global RNG state, 100% thread-safe and bit-identical to serial execution.
                    RandomStream rng(random_seed, RANDOM_BLOBS, i);
                    MultidimArray<RFLOAT> blobs_pos(target_ref), blobs_neg(target_ref);
                    if (mymodel.ref_dim == 2)
                    {
                        SomGraph::make_blobs_2d(
                                blobs_pos, target_ref, 40,
                                diameter, is_helical_segment, rng);
                        SomGraph::make_blobs_2d(
                                blobs_neg, target_ref, 40,
                                diameter, is_helical_segment, rng);
                    }
                    else
                    {
                        SomGraph::make_blobs_3d(
                                blobs_pos, target_ref, 40,
                                diameter, is_helical_segment, rng);
                        SomGraph::make_blobs_3d(
                                blobs_neg, target_ref, 40,
                                diameter, is_helical_segment, rng);
                    }
                    //Maintain standard deviation
                    RFLOAT std = SomGraph::std(target_ref);
                    target_ref = blobs_pos - blobs_neg / 2;
                    target_ref *= std / SomGraph::std(target_ref);
                }
            };

            if (run_par)
            {
                std::vector<MultidimArray<RFLOAT> > ref_blobs_chk;
                if (init_par == 2)
                    ref_blobs_chk = mymodel.Iref;

                std::exception_ptr eptr = nullptr;
                std::atomic<bool> has_exc(false);
                #pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(nr_threads, (int)mymodel.nr_classes))
                for (unsigned i = 0; i < (unsigned)mymodel.nr_classes; i++)
                {
                    if (has_exc.load(std::memory_order_acquire))
                        continue;
                    try
                    {
                        makeBlobsOneClass(i, mymodel.Iref[i]);
                    }
                    catch (...)
                    {
                        #pragma omp critical(MlOpt_initblobs_exc)
                        {
                            if (!eptr)
                                eptr = std::current_exception();
                            has_exc.store(true, std::memory_order_release);
                        }
                    }
                }
                if (eptr)
                    std::rethrow_exception(eptr);

                if (init_par == 2)
                {
                    double max_abs = 0.0;
                    for (unsigned i = 0; i < (unsigned)mymodel.nr_classes; i++)
                    {
                        makeBlobsOneClass(i, ref_blobs_chk[i]);
                        const RFLOAT *gp = MULTIDIM_ARRAY(mymodel.Iref[i]);
                        const RFLOAT *rp = MULTIDIM_ARRAY(ref_blobs_chk[i]);
                        const long int nsz = MULTIDIM_SIZE(mymodel.Iref[i]);
                        for (long int n = 0; n < nsz; n++)
                        {
                            const double gv = (double)gp[n], rv = (double)rp[n];
                            if (!std::isfinite(gv) || !std::isfinite(rv))
                                REPORT_ERROR("RELION_INIT_PAR=2 init-blobs verification failed: non-finite value");
                            max_abs = std::max(max_abs, std::fabs(gv - rv));
                        }
                    }
                    if (max_abs > 1e-12)
                        REPORT_ERROR("RELION_INIT_PAR=2 init-blobs mismatch vs serial: max_abs=" + std::to_string(max_abs));
                }
            }
            else
            {
                for (unsigned i = 0; i < (unsigned)mymodel.nr_classes; i++)
                    makeBlobsOneClass(i, mymodel.Iref[i]);
            }

            initialLowPassFilterReferences();

            if (run_par)
            {
                std::vector<MultidimArray<RFLOAT> > ref_mask_chk;
                if (init_par == 2)
                    ref_mask_chk = mymodel.Iref;

                #pragma omp parallel for schedule(static) num_threads(std::min(nr_threads, (int)mymodel.nr_classes))
                for (unsigned i = 0; i < (unsigned)mymodel.nr_classes; i++)
                    softMaskOutsideMap(mymodel.Iref[i], diameter / 2., (RFLOAT) width_mask_edge);

                if (init_par == 2)
                {
                    double max_abs = 0.0;
                    for (unsigned i = 0; i < (unsigned)mymodel.nr_classes; i++)
                    {
                        softMaskOutsideMap(ref_mask_chk[i], diameter / 2., (RFLOAT) width_mask_edge);
                        const RFLOAT *gp = MULTIDIM_ARRAY(mymodel.Iref[i]);
                        const RFLOAT *rp = MULTIDIM_ARRAY(ref_mask_chk[i]);
                        const long int nsz = MULTIDIM_SIZE(mymodel.Iref[i]);
                        for (long int n = 0; n < nsz; n++)
                        {
                            const double gv = (double)gp[n], rv = (double)rp[n];
                            if (!std::isfinite(gv) || !std::isfinite(rv))
                                REPORT_ERROR("RELION_INIT_PAR=2 init-blobs softMask verification failed: non-finite value");
                            max_abs = std::max(max_abs, std::fabs(gv - rv));
                        }
                    }
                    if (max_abs > 1e-12)
                        REPORT_ERROR("RELION_INIT_PAR=2 init-blobs softMask mismatch vs serial: max_abs=" + std::to_string(max_abs));
                }
            }
            else
            {
                for (unsigned i = 0; i < (unsigned)mymodel.nr_classes; i++)
                    softMaskOutsideMap(mymodel.Iref[i], diameter / 2., (RFLOAT) width_mask_edge);
            }
        }
    }
}

void MlOptimiser::calculateSumOfPowerSpectraAndAverageImage(MultidimArray<RFLOAT> &Mavg, bool myverb)
{

#ifdef DEBUG_INI
    std::cerr<<"MlOptimiser::calculateSumOfPowerSpectraAndAverageImage Entering"<<std::endl;
#endif

    // As pre relion-4.0, this is only done per optics group, and only for 1000 particles per optics group.
    // It is therefore no longer done in parallel over MPI
    int total_nr_particles_todo = minimum_nr_particles_sigma2_noise * mymodel.nr_optics_groups;
    int barstep;

    // Check that we always have at least 5 particles per class if no references are provided
    if (fn_ref == "None") total_nr_particles_todo = XMIPP_MAX(mymodel.nr_classes*5, total_nr_particles_todo);

    if (myverb > 0)
    {
        std::cout << " Estimating initial noise spectra from at most " << total_nr_particles_todo << " particles " << std::endl;
        init_progress_bar(total_nr_particles_todo);
        barstep = XMIPP_MAX(1, total_nr_particles_todo / 60);
    }

    // Initialise Mavg
    if (mydata.is_3D)
    {
        Mavg.initZeros(mymodel.ori_size, mymodel.ori_size, mymodel.ori_size);
    }
    else
    {
        Mavg.initZeros(mymodel.ori_size, mymodel.ori_size);
    }
    Mavg.setXmippOrigin();

    // Only open stacks once and then read multiple images
    fImageHandler hFile;
    FileName fn_open_stack="";

    long nr_particles_done = 0;
    std::vector<long> nr_particles_done_per_optics_group(mymodel.nr_optics_groups, 0);
    FileName fn_img, fn_stack;
    // For spectrum calculation: recycle the transformer (so do not call getSpectrum all the time)
    MultidimArray<Complex > Faux;
    FourierTransformer transformer;
    MetaDataTable MDimg;

    // Start reconstructions at ini_high or 0.07 digital frequencies....
    if (ini_high <= 0.)
    {
        wsum_model.current_size = 1./mymodel.getResolution(ROUND(0.07 * mymodel.ori_size));
    }
    else
    {
        wsum_model.current_size  = mymodel.getPixelFromResolution(1./ini_high);
    }
    wsum_model.initZeros();

    const int init_par_mode = getInitParMode();
    const bool is_helical_segment_global = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
    bool use_fast_spa = (init_par_mode >= 1 && !mydata.is_tomo && !mydata.is_3D && mymodel.data_dim == 2 && !is_helical_segment_global && mydata.numberOfParticles() > 0);
    bool verify_init_par_noise = false;
    MultidimArray<RFLOAT> par_Mavg_chk;
    std::vector<MultidimArray<RFLOAT> > par_sigma2_chk;
    std::vector<RFLOAT> par_sumw_chk;
    std::vector<MultidimArray<Complex> > par_bpref_data_chk;
    std::vector<MultidimArray<RFLOAT> > par_bpref_weight_chk;
    std::vector<long int> fast_part_ids;
    std::vector<long int> fast_part_sorted_ids;
    std::vector<int> fast_optics_groups;
    if (use_fast_spa)
    {
        std::vector<long> sel_per_og(mymodel.nr_optics_groups, 0);
        fast_part_ids.reserve(total_nr_particles_todo);
        fast_part_sorted_ids.reserve(total_nr_particles_todo);
        fast_optics_groups.reserve(total_nr_particles_todo);
        for (long int part_id_sorted = 0; part_id_sorted < mydata.numberOfParticles(); part_id_sorted++)
        {
            long int part_id = mydata.sorted_idx[part_id_sorted];
            int optics_group = mydata.getOpticsGroup(part_id);
            if (sel_per_og[optics_group] >= minimum_nr_particles_sigma2_noise)
                continue;
            if (mydata.numberOfImagesInParticle(part_id) != 1)
            {
                use_fast_spa = false;
                break;
            }
            fast_part_ids.push_back(part_id);
            fast_part_sorted_ids.push_back(part_id_sorted);
            fast_optics_groups.push_back(optics_group);
            sel_per_og[optics_group]++;
            if (sel_per_og[optics_group] >= minimum_nr_particles_sigma2_noise)
            {
                bool all_full = true;
                for (int og = 0; og < mymodel.nr_optics_groups; og++)
                {
                    if (sel_per_og[og] < minimum_nr_particles_sigma2_noise)
                    {
                        all_full = false;
                        break;
                    }
                }
                if (all_full)
                    break;
            }
        }
    }

    if (use_fast_spa && !fast_part_ids.empty())
    {
        const bool saved_dont_raise_norm_error = dont_raise_norm_error;
        ScopedFftwPlanThreads fftw_guard(1);

        const bool build_initial_refs = (fn_ref == "None");
        if (build_initial_refs && do_ctf_correction && mydata.obsModel.hasEvenZernike)
        {
            // Warm up obsModel symmetric aberration caches serially before OpenMP reads them
            for (int og = 0; og < mymodel.nr_optics_groups; og++)
                (void)mydata.obsModel.getGammaOffset(og, mymodel.ori_size);
        }

        const int spectral_size = (mymodel.ori_size / 2) + 1;
        const int nthreads = XMIPP_MAX(1, nr_threads);
        std::vector<MultidimArray<RFLOAT> > t_Mavg(nthreads);
        for (int t = 0; t < nthreads; t++)
        {
            t_Mavg[t].initZeros(mymodel.ori_size, mymodel.ori_size);
            t_Mavg[t].setXmippOrigin();
        }

        // Precompute exact 2D radial shell counts for (ori_size, spectral_size)
        MultidimArray<RFLOAT> shell_count(spectral_size);
        shell_count.initZeros();
        for (long int i = 0; i < mymodel.ori_size; i++)
        {
            const long int ip = (i < spectral_size) ? i : i - mymodel.ori_size;
            const long int ip2 = ip * ip;
            for (long int j = 0; j < spectral_size; j++)
            {
                const long int idx = ROUND(sqrt((RFLOAT)(ip2 + j * j)));
                if (idx < spectral_size)
                    DIRECT_A1D_ELEM(shell_count, idx) += 1.;
            }
        }

        std::atomic<bool> norm_warned(dont_raise_norm_error);
        const size_t total_sel = fast_part_ids.size();
        const size_t chunk_size = 256;
        std::vector<FileName> chunk_fns;
        std::vector<MultidimArray<RFLOAT> > chunk_imgs;
        std::vector<RFLOAT> chunk_ind_spec;
        std::vector<CTF> chunk_ctfs;
        std::vector<MultidimArray<Complex> > chunk_Fimg;
        std::vector<MultidimArray<RFLOAT> > chunk_Fctf;
        std::vector<Matrix2D<RFLOAT> > chunk_A;
        std::vector<int> chunk_iclass;
        bool aborted = false;

        for (size_t c0 = 0; c0 < total_sel; c0 += chunk_size)
        {
            const size_t c_end = std::min(total_sel, c0 + chunk_size);
            const size_t c_len = c_end - c0;

            chunk_fns.resize(c_len);
            chunk_ind_spec.assign(c_len * (size_t)spectral_size, (RFLOAT)0.);
            if (!(do_preread_images && do_parallel_disc_io))
            {
                for (size_t ci = 0; ci < c_len; ci++)
                {
                    long int part_id = fast_part_ids[c0 + ci];
                    FileName fn_i, fn_s;
                    long int dump;
                    bool on_scratch = mydata.isLazyScratchEnabled()
                        ? mydata.ensureParticleCachedOnScratch(part_id, fn_i)
                        : mydata.getImageNameOnScratch(part_id, fn_i);
                    if (!on_scratch)
                    {
                        fn_i = mydata.particles[part_id].name;
                    }
                    else if (!do_parallel_disc_io)
                    {
                        fn_i.decompose(dump, fn_s);
                        if (!exists(fn_s))
                        {
                            MetaDataTable MDtmp = mydata.getMetaDataParticle(part_id);
                            MDtmp.getValue(EMDL_IMAGE_NAME, fn_i);
                        }
                    }
                    chunk_fns[ci] = fn_i;
                }
                PoolPrefetch::loadPoolImagesFast(chunk_fns, chunk_imgs, &mrcs_fd_cache);
            }

            if (build_initial_refs)
            {
                chunk_Fimg.resize(c_len);
                chunk_Fctf.resize(c_len);
                chunk_A.resize(c_len);
                chunk_iclass.resize(c_len);
                if (do_ctf_correction)
                {
                    chunk_ctfs.resize(c_len);
                    for (size_t ci = 0; ci < c_len; ci++)
                        chunk_ctfs[ci].readByGroup(mydata.MDimg, &mydata.obsModel, fast_part_ids[c0 + ci]);
                }
            }

            #pragma omp parallel num_threads(nthreads)
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                FourierTransformer ltransformer;
                MultidimArray<Complex> lFaux;
                MultidimArray<RFLOAT> ind_spectrum(spectral_size);
                MultidimArray<RFLOAT> &lMavg = t_Mavg[tid];
                RFLOAT *lMavg_p = MULTIDIM_ARRAY(lMavg);
                const long int mavg_sz = MULTIDIM_SIZE(lMavg);

                #pragma omp for schedule(static)
                for (size_t ci = 0; ci < c_len; ci++)
                {
                    const long int part_id = fast_part_ids[c0 + ci];
                    const int optics_group = fast_optics_groups[c0 + ci];
                    const RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);

                    Image<RFLOAT> img;
                    if (do_preread_images && do_parallel_disc_io)
                    {
                        img().reshape(mydata.particles[part_id].img);
                        const float *src_p = MULTIDIM_ARRAY(mydata.particles[part_id].img);
                        RFLOAT *dst_p = MULTIDIM_ARRAY(img());
                        const long int nsz = MULTIDIM_SIZE(mydata.particles[part_id].img);
                        for (long int n = 0; n < nsz; n++)
                            dst_p[n] = (RFLOAT)src_p[n];
                    }
                    else
                    {
                        img().moveFrom(chunk_imgs[ci]);
                    }
                    img().setXmippOrigin();

                    if (!norm_warned.load(std::memory_order_relaxed) && verb > 0)
                    {
                        RFLOAT sum, sum2;
                        RFLOAT sphere_radius_pix = particle_diameter / (2. * my_pixel_size);
                        calculateBackgroundAvgStddev(img, sum, sum2, (int)(ROUND(sphere_radius_pix)), false, 0., 0., 0.);
                        if (ABS(sum/sum2) > 0.5 || sum2 < 0.5 || sum2 > 2.0)
                        {
                            if (!norm_warned.exchange(true))
                            {
                                #pragma omp critical(norm_warn_cerr)
                                {
                                    const FileName &wfn = (do_preread_images && do_parallel_disc_io) ? mydata.particles[part_id].name : chunk_fns[ci];
                                    std::cerr << " fn_img= " << wfn << " bg_avg= " << sum << " bg_stddev= " << sum2 << std::flush;
                                    std::cerr << " bg_radius= " << sphere_radius_pix << std::flush;
                                    std::cerr << std::endl;
                                    std::cerr << "WARNING: It appears that these images have not been normalised to an average background value of 0 and a stddev value of 1. \n \
                            Note that the average and stddev values for the background are calculated: \n \
                            (1) for single particles: outside a circle with the particle diameter \n \
                            (2) for helical segments: outside a cylinder (tube) with the helical tube diameter \n \
                            You can use the relion_preprocess program to normalise your images \n \
                            If you are sure you have normalised the images correctly (also see the RELION Wiki), you can switch off this warning message using the --dont_check_norm command line option" << std::endl;
                                }
                            }
                        }
                    }

                    if (do_zero_mask)
                        softMaskOutsideMap(img(), particle_diameter / (2. * my_pixel_size), width_mask_edge);

                    if (fabs(my_pixel_size - mymodel.pixel_size) > 0.0001)
                    {
                        int rescalesize = ROUND(XSIZE(img()) * (my_pixel_size / mymodel.pixel_size));
                        rescalesize += rescalesize % 2;
                        resizeMap(img(), rescalesize);
                    }
                    img().setXmippOrigin();
                    if (fabs(XSIZE(img()) - mymodel.ori_size) > 0)
                    {
                        img().window(FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size),
                                     LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size));
                    }

                    const RFLOAT *img_p = MULTIDIM_ARRAY(img());
                    for (long int n = 0; n < mavg_sz; n++)
                        lMavg_p[n] += img_p[n];

                    ind_spectrum.initZeros();
                    ltransformer.FourierTransform(img(), lFaux, false);
                    for (long int i = 0; i < YSIZE(lFaux); i++)
                    {
                        const long int ip = (i < spectral_size) ? i : i - YSIZE(lFaux);
                        const long int ip2 = ip * ip;
                        const Complex *row = &DIRECT_A2D_ELEM(lFaux, i, 0);
                        for (long int j = 0; j < spectral_size; j++)
                        {
                            const long int idx = ROUND(sqrt((RFLOAT)(ip2 + j * j)));
                            if (idx < spectral_size)
                                DIRECT_A1D_ELEM(ind_spectrum, idx) += norm(row[j]);
                        }
                    }

                    RFLOAT *dst_spec = chunk_ind_spec.data() + ci * (size_t)spectral_size;
                    for (int idx = 0; idx < spectral_size; idx++)
                        dst_spec[idx] = DIRECT_A1D_ELEM(ind_spectrum, idx) / DIRECT_A1D_ELEM(shell_count, idx);

                    if (build_initial_refs)
                    {
                        RandomStream rng(random_seed, RANDOM_ANGLES, part_id);
                        const RFLOAT rot  = (mymodel.ref_dim == 2) ? 0. : rng.unif() * 360.;
                        const RFLOAT tilt = (mymodel.ref_dim == 2) ? 0. : rng.unif() * 180.;
                        const RFLOAT psi  = rng.unif() * 360.;
                        chunk_iclass[ci] = (int)(fast_part_sorted_ids[c0 + ci] % mymodel.nr_classes);
                        Euler_angles2matrix(rot, tilt, psi, chunk_A[ci], false);

                        MultidimArray<Complex> &Fimg = chunk_Fimg[ci];
                        MultidimArray<RFLOAT> &Fctf = chunk_Fctf[ci];
                        windowFourierTransform(lFaux, Fimg, wsum_model.current_size);
                        CenterFFTbySign(Fimg);
                        Fctf.resize(Fimg);
                        Fctf.initConstant(1.);

                        if (do_ctf_correction)
                        {
                            chunk_ctfs[ci].getFftwImage(Fctf, mymodel.ori_size, mymodel.ori_size, mymodel.pixel_size,
                                                        ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true, do_ctf_padding);
                            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fimg)
                            {
                                DIRECT_MULTIDIM_ELEM(Fimg, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
                                DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
                            }
                        }
                    }
                }
                ltransformer.clear();
            }

            // Deterministic ascending part_id_sorted accumulation of sigma2_noise (bit-exact with serial path)
            for (size_t ci = 0; ci < c_len; ci++)
            {
                const int og = fast_optics_groups[c0 + ci];
                RFLOAT *dst_sig = MULTIDIM_ARRAY(wsum_model.sigma2_noise[og]);
                const RFLOAT *src_sig = chunk_ind_spec.data() + ci * (size_t)spectral_size;
                for (int idx = 0; idx < spectral_size; idx++)
                    dst_sig[idx] += src_sig[idx];
                wsum_model.sumw_group[og] += 1.;
            }

            // Deterministic per-class accumulation into BPref in ascending part_id_sorted order
            if (build_initial_refs)
            {
                if (mymodel.nr_classes > 1 && nthreads > 1)
                {
                    std::vector<std::vector<size_t> > by_class((size_t)mymodel.nr_classes);
                    for (size_t ci = 0; ci < c_len; ci++)
                        by_class[(size_t)chunk_iclass[ci]].push_back(ci);
                    #pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(nthreads, mymodel.nr_classes))
                    for (int ic = 0; ic < mymodel.nr_classes; ic++)
                    {
                        const auto &idxs = by_class[(size_t)ic];
                        for (size_t k = 0; k < idxs.size(); k++)
                        {
                            const size_t ci = idxs[k];
                            wsum_model.BPref[ic].set2DFourierTransform(chunk_Fimg[ci], chunk_A[ci], &chunk_Fctf[ci]);
                        }
                    }
                }
                else
                {
                    for (size_t ci = 0; ci < c_len; ci++)
                        wsum_model.BPref[chunk_iclass[ci]].set2DFourierTransform(chunk_Fimg[ci], chunk_A[ci], &chunk_Fctf[ci]);
                }
            }

            nr_particles_done += (long)c_len;
            if (myverb > 0)
            {
                progress_bar(nr_particles_done);
                if (pipeline_control_check_abort_job())
                {
                    aborted = true;
                    break;
                }
            }
        }

        dont_raise_norm_error = norm_warned.load();

        // Deterministic reduction of Mavg across threads
        RFLOAT *Mavg_p = MULTIDIM_ARRAY(Mavg);
        const long int mavg_sz = MULTIDIM_SIZE(Mavg);
        for (int t = 0; t < nthreads; t++)
        {
            const RFLOAT *src_p = MULTIDIM_ARRAY(t_Mavg[t]);
            for (long int n = 0; n < mavg_sz; n++)
                Mavg_p[n] += src_p[n];
        }

        if (init_par_mode == 2 && !aborted)
        {
            // Snapshot parallel outputs and fall through to serial path for live parity verification
            par_Mavg_chk = Mavg;
            par_sigma2_chk = wsum_model.sigma2_noise;
            par_sumw_chk = wsum_model.sumw_group;
            if (build_initial_refs)
            {
                par_bpref_data_chk.resize(wsum_model.BPref.size());
                par_bpref_weight_chk.resize(wsum_model.BPref.size());
                for (size_t ic = 0; ic < wsum_model.BPref.size(); ic++)
                {
                    par_bpref_data_chk[ic] = wsum_model.BPref[ic].data;
                    par_bpref_weight_chk[ic] = wsum_model.BPref[ic].weight;
                }
            }
            verify_init_par_noise = true;
            Mavg.initZeros();
            wsum_model.initZeros();
            nr_particles_done = 0;
            std::fill(nr_particles_done_per_optics_group.begin(), nr_particles_done_per_optics_group.end(), 0);
            dont_raise_norm_error = saved_dont_raise_norm_error;
        }
        else
        {
            if (myverb > 0)
                progress_bar(total_nr_particles_todo);

#ifdef DEBUG_INI
            std::cerr<<"MlOptimiser::calculateSumOfPowerSpectraAndAverageImage Leaving"<<std::endl;
#endif
            return;
        }
    }

    bool is_done_all_optics_groups = false;
    for (long int part_id_sorted = 0; part_id_sorted < mydata.numberOfParticles(); part_id_sorted++)
    {

        long int part_id = mydata.sorted_idx[part_id_sorted];
        long int optics_group = mydata.getOpticsGroup(part_id);

        if (nr_particles_done_per_optics_group[optics_group] >= minimum_nr_particles_sigma2_noise)
            continue;

        // Extract the relevant MetaDataTable row from MDimg
        MDimg = mydata.getMetaDataParticle(part_id);

        // Read image from disc
        Image<RFLOAT> img;
        if (do_preread_images && do_parallel_disc_io)
        {
            img().reshape(mydata.particles[part_id].img);
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mydata.particles[part_id].img)
            {
                DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(mydata.particles[part_id].img, n);
            }
        }
        else
        {
            long int dump;
            bool on_scratch = mydata.isLazyScratchEnabled()
                ? mydata.ensureParticleCachedOnScratch(part_id, fn_img)
                : mydata.getImageNameOnScratch(part_id, fn_img);
            if (!on_scratch)
            {
                fn_img = mydata.particles[part_id].name;
            }
            else if (!do_parallel_disc_io)
            {
                // When not doing parallel disk IO,
                // only those MPI processes running on the same node as the leader have scratch.
                fn_img.decompose(dump, fn_stack);
                if (!exists(fn_stack))
                    MDimg.getValue(EMDL_IMAGE_NAME, fn_img);
            }

            fn_img.decompose(dump, fn_stack);
            if (fn_stack != fn_open_stack)
            {
                hFile.openFile(fn_stack, WRITE_READONLY);
                fn_open_stack = fn_stack;
            }
            img.readFromOpenFile(fn_img, hFile, -1, false);
            img().setXmippOrigin();
        }

        MultidimArray<RFLOAT> wholestack;
        if (mydata.is_tomo) wholestack = img();

        for (int img_id = 0; img_id < mydata.numberOfImagesInParticle(part_id); img_id++)
        {

            // For 2D stacks in subtomogram averaging:
            if (mydata.is_tomo)
            {
                MultidimArray<RFLOAT> my_img;
                wholestack.getImage(img_id, my_img);
                img() = my_img;
            }

            RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
            int my_image_size = mydata.getOpticsImageSize(optics_group);

            // May24,2015 - Shaoda & Sjors, Helical refinement
            RFLOAT psi_prior = 0., tilt_prior = 0.;
            bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
            if (is_helical_segment)
            {
                if (!MDimg.getValue(EMDL_ORIENT_PSI_PRIOR, psi_prior))
                {
                    if (!MDimg.getValue(EMDL_ORIENT_PSI, psi_prior))
                        REPORT_ERROR("ml_optimiser.cpp::calculateSumOfPowerSpectraAndAverageImage: Psi priors of helical segments are missing!");
                }
                if (!MDimg.getValue(EMDL_ORIENT_TILT_PRIOR, tilt_prior))
                {
                    if (!MDimg.getValue(EMDL_ORIENT_TILT, tilt_prior))
                        REPORT_ERROR("ml_optimiser.cpp::calculateSumOfPowerSpectraAndAverageImage: Tilt priors of helical segments are missing!");
                }
            }

            // Check that the average in the noise area is approximately zero and the stddev is one
            if (!dont_raise_norm_error && !(mymodel.data_dim == 3 || mydata.is_tomo) && verb > 0)
            {
                // NEW METHOD
                RFLOAT sum, sum2, sphere_radius_pix, cyl_radius_pix;
                cyl_radius_pix = helical_tube_outer_diameter / (2. * my_pixel_size);
                sphere_radius_pix = particle_diameter / (2. * my_pixel_size);
                calculateBackgroundAvgStddev(img, sum, sum2, (int)(ROUND(sphere_radius_pix)), is_helical_segment, cyl_radius_pix, tilt_prior, psi_prior);

                // Average should be close to zero, i.e. max +/-50% of stddev...
                // Stddev should be close to one, i.e. larger than 0.5 and smaller than 2)
                if (ABS(sum/sum2) > 0.5 || sum2 < 0.5 || sum2 > 2.0)
                {
                    std::cerr << " fn_img= " << fn_img << " bg_avg= " << sum << " bg_stddev= " << sum2 << std::flush;
                    if (is_helical_segment)
                        std::cerr << " tube_bg_radius= " << cyl_radius_pix << " psi_deg= " << psi_prior << " tilt_deg= " << tilt_prior << " (this is a particle from a helix)" << std::flush;
                    else
                        std::cerr << " bg_radius= " << sphere_radius_pix << std::flush;
                    std::cerr << std::endl;
                    std::cerr << "WARNING: It appears that these images have not been normalised to an average background value of 0 and a stddev value of 1. \n \
                            Note that the average and stddev values for the background are calculated: \n \
                            (1) for single particles: outside a circle with the particle diameter \n \
                            (2) for helical segments: outside a cylinder (tube) with the helical tube diameter \n \
                            You can use the relion_preprocess program to normalise your images \n \
                            If you are sure you have normalised the images correctly (also see the RELION Wiki), you can switch off this warning message using the --dont_check_norm command line option" <<std::endl;
                    dont_raise_norm_error = true;
                }
            }


            // Apply a similar softMask as below (assume zero translations)
            if (do_zero_mask)
            {
                // May24,2015 - Shaoda & Sjors, Helical refinement
                if (is_helical_segment)
                {
                    softMaskOutsideMapForHelix(img(), psi_prior, tilt_prior, (particle_diameter / (2. * my_pixel_size)),
                            (helical_tube_outer_diameter / (2. * my_pixel_size)), width_mask_edge);
                }
                else
                {
                    softMaskOutsideMap(img(), particle_diameter / (2. * my_pixel_size), width_mask_edge);
                }
            }

            // Keep track of the average image (only to correct power spectra, no longer for initial references!)

            // Rescale img() onto Mavg, as optics_groups may have different box sizes and pixel sizes...
            // a) rescale to same pixel size
            if (fabs(my_pixel_size - mymodel.pixel_size) > 0.0001)
            {
                int rescalesize = ROUND(XSIZE(img()) * (my_pixel_size/ mymodel.pixel_size));
                rescalesize += rescalesize%2; //make even in case it is not already
                resizeMap(img(), rescalesize);
            }
            // b) window to same box size
            img().setXmippOrigin();
            if (fabs(XSIZE(img()) - mymodel.ori_size) > 0)
            {
                if (mymodel.data_dim == 2)
                {
                    img().window(FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size),
                                                  LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size));
                }
                else if (mymodel.data_dim == 3)
                {
                    img().window(FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size),
                                                  LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size));
                }
            }
            Mavg += img();

            // Calculate the power spectrum of this particle
            MultidimArray<RFLOAT> ind_spectrum, count;
            int spectral_size = (mymodel.ori_size / 2) + 1;
            ind_spectrum.initZeros(spectral_size);
            count.initZeros(spectral_size);
            // recycle the same transformer for all images
            transformer.FourierTransform(img(), Faux, false);

            FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Faux)
            {
                long int idx = ROUND(sqrt(kp*kp + ip*ip + jp*jp));
                if (idx < spectral_size)
                {
                    ind_spectrum(idx) += norm(dAkij(Faux, k, i, j));
                    count(idx) += 1.;
                }
            }
            ind_spectrum /= count;

            // Resize the power_class spectrum to the correct size and keep sum
            wsum_model.sigma2_noise[optics_group] += ind_spectrum;
            wsum_model.sumw_group[optics_group] += 1.;

            if (fn_ref == "None")
            {

                MultidimArray<RFLOAT> Fctf, Fweight;
                MultidimArray<Complex > Fimg;

                // Make sure MPI and sequential behave exactly the same
                RandomStream rng(random_seed, RANDOM_ANGLES, part_id);
                // Randomize the initial orientations for initial reference generation at this step....
                // TODO: this is not an even angular distribution....
                RFLOAT rot, tilt, psi;
                rot  = (mymodel.ref_dim == 2) ? 0. : rng.unif() * 360.;
                if (is_helical_segment)
                {
                    tilt = (mymodel.ref_dim == 2) ? 0. : tilt_prior;
                    psi = psi_prior;
                }
                else
                {
                    tilt = (mymodel.ref_dim == 2) ? 0. : rng.unif() * 180.;
                    psi  = rng.unif() * 360.;
                }
                // SHWS 25Aug2022: make sure all classes have particles in them, their order has been randomised already
                int iclass  = part_id_sorted % mymodel.nr_classes;
                Matrix2D<RFLOAT> A;
                Euler_angles2matrix(rot, tilt, psi, A, false);

                if (mydata.is_tomo) A = mydata.getRotationMatrix(part_id, img_id) * A;

                // At this point anisotropic magnification shouldn't matter
                // Also: dont applyScaleDifference, as img() was rescaled to mymodel.ori_size and mymodel.pixel_size
                //A = mydata.obsModel.applyAnisoMag(A, optics_group);
                //A = mydata.obsModel.applyScaleDifference(A, optics_group, mymodel.ori_size, mymodel.pixel_size);
                // Construct initial references from random subsets
                windowFourierTransform(Faux, Fimg, wsum_model.current_size);
                CenterFFTbySign(Fimg);
                Fctf.resize(Fimg);
                Fctf.initConstant(1.);

                // Apply CTF if necessary (skip this for subtomograms!)
                if (do_ctf_correction && mymodel.data_dim != 3)
                {
                    CTF ctf;

                    if (mydata.is_tomo)
                    {
                        ctf.setValuesByGroup(
                                &mydata.obsModel, optics_group,
                                mydata.particles[part_id].images[img_id].defU,
                                mydata.particles[part_id].images[img_id].defV,
                                mydata.particles[part_id].images[img_id].defAngle,
                                mydata.particles[part_id].images[img_id].bfactor,
                                mydata.particles[part_id].images[img_id].scale,
                                mydata.particles[part_id].images[img_id].phase_shift,
                                mydata.particles[part_id].images[img_id].dose);
                    }
                    else
                    {
                        ctf.readByGroup(MDimg, &mydata.obsModel, 0); // This MDimg only contains one particle!
                    }

                    ctf.getFftwImage(Fctf, mymodel.ori_size, mymodel.ori_size, mymodel.pixel_size,
                                     ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true, do_ctf_padding);

                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fimg)
                    {
                        DIRECT_MULTIDIM_ELEM(Fimg, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
                        DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
                    }
                }

                wsum_model.BPref[iclass].set2DFourierTransform(Fimg, A, &Fctf);
            }

            // Keep track how many particles have been done
            nr_particles_done++;
            nr_particles_done_per_optics_group[optics_group]++;

            // If we now reach a full optics_group, check whether all optics groups are full, and if so, exit)
            if (nr_particles_done_per_optics_group[optics_group] >= minimum_nr_particles_sigma2_noise)
            {
                is_done_all_optics_groups = true;
                for (int i = 0; i < nr_particles_done_per_optics_group.size(); i++)
                {
                    if (nr_particles_done_per_optics_group[i] < minimum_nr_particles_sigma2_noise) is_done_all_optics_groups = false;
                }
            }

        } // end loop img_id

        if (is_done_all_optics_groups)
        {
            break;
        }

        if (myverb > 0 && nr_particles_done % barstep == 0)
        {
            progress_bar(nr_particles_done);
            // Abort through the pipeline_control system
            if (pipeline_control_check_abort_job())
                break;
        }

    } // end loop part_id

    // Clear plans without calling global fftw_cleanup() (which destroys FFTW thread pool before iter 1!)
    transformer.clear();

    if (verify_init_par_noise)
    {
        const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-4;
        double max_mavg_err = 0.0, max_mavg_ref = 0.0;
        const RFLOAT *gp = MULTIDIM_ARRAY(par_Mavg_chk);
        const RFLOAT *rp = MULTIDIM_ARRAY(Mavg);
        const long int msz = MULTIDIM_SIZE(Mavg);
        for (long int n = 0; n < msz; n++)
        {
            const double gv = (double)gp[n], rv = (double)rp[n];
            if (!std::isfinite(gv) || !std::isfinite(rv))
                REPORT_ERROR("RELION_INIT_PAR=2 noise Mavg verification failed: non-finite value");
            max_mavg_err = std::max(max_mavg_err, std::fabs(gv - rv));
            max_mavg_ref = std::max(max_mavg_ref, std::fabs(rv));
        }
        if (max_mavg_err > tol * std::max(1.0, max_mavg_ref))
            REPORT_ERROR("RELION_INIT_PAR=2 noise Mavg mismatch vs serial: max_abs=" + std::to_string(max_mavg_err));

        for (int og = 0; og < mymodel.nr_optics_groups; og++)
        {
            if (std::fabs((double)par_sumw_chk[og] - (double)wsum_model.sumw_group[og]) > 1e-12)
                REPORT_ERROR("RELION_INIT_PAR=2 noise sumw_group mismatch vs serial");
            const RFLOAT *gs = MULTIDIM_ARRAY(par_sigma2_chk[og]);
            const RFLOAT *rs = MULTIDIM_ARRAY(wsum_model.sigma2_noise[og]);
            const long int ssz = MULTIDIM_SIZE(wsum_model.sigma2_noise[og]);
            double max_serr = 0.0, max_sref = 0.0;
            for (long int n = 0; n < ssz; n++)
            {
                const double gv = (double)gs[n], rv = (double)rs[n];
                if (!std::isfinite(gv) || !std::isfinite(rv))
                    REPORT_ERROR("RELION_INIT_PAR=2 noise sigma2_noise verification failed: non-finite value");
                max_serr = std::max(max_serr, std::fabs(gv - rv));
                max_sref = std::max(max_sref, std::fabs(rv));
            }
            if (max_serr > tol * std::max(1.0, max_sref))
                REPORT_ERROR("RELION_INIT_PAR=2 noise sigma2_noise mismatch vs serial: max_abs=" + std::to_string(max_serr));
        }

        if (fn_ref == "None")
        {
            for (size_t ic = 0; ic < par_bpref_data_chk.size(); ic++)
            {
                const Complex *gd = MULTIDIM_ARRAY(par_bpref_data_chk[ic]);
                const Complex *rd = MULTIDIM_ARRAY(wsum_model.BPref[ic].data);
                const RFLOAT  *gw = MULTIDIM_ARRAY(par_bpref_weight_chk[ic]);
                const RFLOAT  *rw = MULTIDIM_ARRAY(wsum_model.BPref[ic].weight);
                const long int dsz = MULTIDIM_SIZE(wsum_model.BPref[ic].data);
                double max_berr = 0.0, max_bref = 0.0;
                for (long int n = 0; n < dsz; n++)
                {
                    if (!std::isfinite((double)gd[n].real) || !std::isfinite((double)gd[n].imag) || !std::isfinite((double)gw[n]) ||
                        !std::isfinite((double)rd[n].real) || !std::isfinite((double)rd[n].imag) || !std::isfinite((double)rw[n]))
                        REPORT_ERROR("RELION_INIT_PAR=2 noise BPref verification failed: non-finite value");
                    max_berr = std::max(max_berr, std::fabs((double)gd[n].real - (double)rd[n].real));
                    max_berr = std::max(max_berr, std::fabs((double)gd[n].imag - (double)rd[n].imag));
                    max_berr = std::max(max_berr, std::fabs((double)gw[n]      - (double)rw[n]));
                    max_bref = std::max(max_bref, std::fabs((double)rd[n].real));
                    max_bref = std::max(max_bref, std::fabs((double)rd[n].imag));
                    max_bref = std::max(max_bref, std::fabs((double)rw[n]));
                }
                if (max_berr > tol * std::max(1.0, max_bref))
                    REPORT_ERROR("RELION_INIT_PAR=2 noise BPref mismatch vs serial: max_abs=" + std::to_string(max_berr));
            }
        }
        // Keep verified parallel results
        Mavg = par_Mavg_chk;
        wsum_model.sigma2_noise = par_sigma2_chk;
        wsum_model.sumw_group = par_sumw_chk;
        if (fn_ref == "None")
        {
            for (size_t ic = 0; ic < par_bpref_data_chk.size(); ic++)
            {
                wsum_model.BPref[ic].data = par_bpref_data_chk[ic];
                wsum_model.BPref[ic].weight = par_bpref_weight_chk[ic];
            }
        }
    }

    if (myverb > 0)
        progress_bar(total_nr_particles_todo);

#ifdef DEBUG_INI
    std::cerr<<"MlOptimiser::calculateSumOfPowerSpectraAndAverageImage Leaving"<<std::endl;
#endif

}

void MlOptimiser::setSigmaNoiseEstimatesAndSetAverageImage(MultidimArray<RFLOAT> &Mavg)
{

#ifdef DEBUG_INI
    std::cerr<<"MlOptimiser::setSigmaNoiseEstimatesAndSetAverageImage Entering"<<std::endl;
#endif


    // First calculate average image
    RFLOAT total_sum = 0.;
    for (int igroup = 0; igroup < mymodel.nr_optics_groups; igroup++)
        total_sum += wsum_model.sumw_group[igroup];

    Mavg /= total_sum;

    if (fn_ref == "None")
    {
        const int init_par = getInitParMode();
        const int nr_recons = mymodel.nr_classes * mymodel.nr_bodies;
        const bool use_gpu_recon = (do_gpu && !gpuDevices.empty());
        if (init_par >= 1 && mymodel.ref_dim == 2 && nr_recons > 1 && mymodel.nr_bodies == 1 && nr_threads > 1)
        {
            BackProjector bp0_chk;
            if (init_par == 2)
                bp0_chk = wsum_model.BPref[0];
            ScopedFftwPlanThreads fftw_guard(1);
            std::exception_ptr eptr = nullptr;
            #pragma omp parallel num_threads(std::min(nr_threads, nr_recons))
            {
                FourierTransformer ltransformer;
                #pragma omp for schedule(dynamic, 1)
                for (int iclass = 0; iclass < nr_recons; iclass++)
                {
                    if (eptr)
                        continue;
                    try
                    {
                        MultidimArray<RFLOAT> dummy;
                        (wsum_model.BPref[iclass]).reconstruct(
                            mymodel.Iref[iclass], gridding_nr_iter, false, dummy,
                            1., 1., -1, false, 0, false, 0, 0, &ltransformer);
                    }
                    catch (...)
                    {
                        #pragma omp critical(MlOpt_initseed_exc)
                        {
                            if (!eptr)
                                eptr = std::current_exception();
                        }
                    }
                }
            }
            if (eptr)
                std::rethrow_exception(eptr);
            if (init_par == 2)
            {
                MultidimArray<RFLOAT> ref0, dummy;
                bp0_chk.reconstruct(ref0, gridding_nr_iter, false, dummy, 1., 1., -1, false, 0, false, 0, 0);
                const RFLOAT *gp = MULTIDIM_ARRAY(mymodel.Iref[0]);
                const RFLOAT *rp = MULTIDIM_ARRAY(ref0);
                const long int nsz = MULTIDIM_SIZE(ref0);
                const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-4;
                double max_err = 0.0, max_ref = 0.0;
                for (long int n = 0; n < nsz; n++)
                {
                    const double gv = (double)gp[n], rv = (double)rp[n];
                    if (!std::isfinite(gv) || !std::isfinite(rv))
                        REPORT_ERROR("RELION_INIT_PAR=2 initial 2D reconstruct verification failed: non-finite value");
                    max_err = std::max(max_err, std::fabs(gv - rv));
                    max_ref = std::max(max_ref, std::fabs(rv));
                }
                if (max_err > tol * std::max(1.0, max_ref))
                    REPORT_ERROR("RELION_INIT_PAR=2 initial 2D reconstruct mismatch vs serial: max_abs=" + std::to_string(max_err));
            }
            refs_are_ctf_corrected = true;
        }
        else if (init_par >= 1 && mymodel.ref_dim == 3 && use_gpu_recon && nr_recons > 1 && gpuDevices.size() > 1)
        {
            const int n_gpu_threads = std::min<int>((int)gpuDevices.size(), nr_recons);
            const int threads_per_gpu = std::max(1, nr_threads / n_gpu_threads);
            ScopedFftwPlanThreads fftw_guard(threads_per_gpu);
            std::exception_ptr eptr = nullptr;
            #pragma omp parallel for schedule(static, 1) num_threads(n_gpu_threads)
            for (int iclass = 0; iclass < nr_recons; iclass++)
            {
                if (eptr)
                    continue;
                try
                {
                    MultidimArray<RFLOAT> dummy;
                    const int recon_dev = gpuDevices[(size_t)iclass % gpuDevices.size()];
                    (wsum_model.BPref[iclass]).reconstruct(
                        mymodel.Iref[iclass], gridding_nr_iter, false, dummy,
                        1., 1., -1, false, 0, true, recon_dev, requested_free_gpu_memory);
                }
                catch (...)
                {
                    #pragma omp critical(MlOpt_initseed_exc)
                    {
                        if (!eptr)
                            eptr = std::current_exception();
                    }
                }
            }
            if (eptr)
                std::rethrow_exception(eptr);
            refs_are_ctf_corrected = true;
        }
        else
        {
            for (int iclass = 0; iclass < nr_recons; iclass++)
            {
                MultidimArray<RFLOAT> dummy;
                const int recon_dev = use_gpu_recon ? gpuDevices[(size_t)iclass % gpuDevices.size()] : 0;
                (wsum_model.BPref[iclass]).reconstruct(
                    mymodel.Iref[iclass], gridding_nr_iter, false, dummy,
                    1., 1., -1, false, 0, use_gpu_recon, recon_dev, requested_free_gpu_memory);
                refs_are_ctf_corrected = true;
            }
        }
    }

    // Calculate sigma2_noise estimates as average of power class spectra, and subtract power spectrum of the average image from that
    if (do_calculate_initial_sigma_noise)
    {
        // Calculate power spectrum of the average image
        MultidimArray<RFLOAT> spect;
        getSpectrum(Mavg, spect, POWER_SPECTRUM);
        spect /= 2.; // because of 2-dimensionality of the complex plane
        spect.resize(mymodel.sigma2_noise[0]);

        // Set noise spectra, once for each group
        for (int igroup = 0; igroup < wsum_model.nr_optics_groups; igroup++)
        {
            // Factor 2 because of 2-dimensionality of the complex plane
            if (wsum_model.sumw_group[igroup] > 0.)
            {
                //std::cerr << " igroup= " << igroup << " wsum_model.sigma2_noise[igroup].sum()= " << wsum_model.sigma2_noise[igroup].sum() << " wsum_model.sumw_group[igroup]= " << wsum_model.sumw_group[igroup] << std::endl;
                mymodel.sigma2_noise[igroup] = wsum_model.sigma2_noise[igroup] / ( 2. * wsum_model.sumw_group[igroup] );

                // Now subtract power spectrum of the average image from the average power spectrum of the individual images
                mymodel.sigma2_noise[igroup] -= spect;

                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(spect)
                {
                    // Remove any negative sigma2_noise values: replace by positive neighbouring value
                    if (DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) < 0. )
                    {
                        // First try the previous value
                        if (n - 1 >= 0 && DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n - 1) > 0.)
                        {
                            DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) = DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n - 1);
                        }
                        else
                        {
                            bool is_positive = false;
                            int nn = n;
                            while (!is_positive)
                            {
                                nn++;
                                if (nn > XSIZE(mymodel.sigma2_noise[igroup]))
                                {
                                    std::cerr << " igroup= " << igroup << " n= " << n << " mymodel.sigma2_noise[igroup]= " << mymodel.sigma2_noise[igroup] << std::endl;
                                    REPORT_ERROR("BUG! cannot find positive values in sigma2_noise spectrum");
                                }
                                if (DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], nn) > 0.)
                                {
                                    is_positive = true;
                                    DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) = DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], nn);
                                }
                            }
                        }
                    }
                }
            }
            else // no particles in this group...
            {
                mymodel.sigma2_noise[igroup].initZeros();
            }

        }
    }

#ifdef DEBUG_INI
    std::cerr<<"MlOptimiser::setSigmaNoiseEstimatesAndSetAverageImage Leaving"<<std::endl;
#endif

}

void MlOptimiser::initialLowPassFilterReferences()
{
    if (ini_high > 0.)
    {

        // Make a soft (raised cosine) filter in Fourier space to prevent artefacts in real-space
        // The raised cosine goes through 0.5 at the filter frequency and has a width of width_mask_edge fourier pixels
        const RFLOAT radius = mymodel.ori_size * mymodel.pixel_size / ini_high - WIDTH_FMASK_EDGE / 2.;
        const RFLOAT radius_p = radius + WIDTH_FMASK_EDGE;
        const int init_par = getInitParMode();
        const bool run_par = (init_par >= 1 && mymodel.nr_classes > 1 && nr_threads > 1);

        auto filterOneClass = [&](FourierTransformer &tr, MultidimArray<Complex> &Faux, MultidimArray<RFLOAT> &ref) {
            tr.FourierTransform(ref, Faux);
            FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Faux)
            {
                RFLOAT r = sqrt((RFLOAT)(kp*kp + ip*ip + jp*jp));
                if (r < radius)
                    continue;
                else if (r > radius_p)
                    DIRECT_A3D_ELEM(Faux, k, i, j) = 0.;
                else
                {
                    DIRECT_A3D_ELEM(Faux, k, i, j) *= 0.5 - 0.5 * cos(PI * (radius_p - r) / WIDTH_FMASK_EDGE);
                }
            }
            tr.inverseFourierTransform(Faux, ref);
        };

        if (run_par)
        {
            std::vector<MultidimArray<RFLOAT> > ref_lpf_chk;
            if (init_par == 2)
                ref_lpf_chk = mymodel.Iref;

            ScopedFftwPlanThreads fftw_guard(1);
            std::exception_ptr eptr = nullptr;
            std::atomic<bool> has_exc(false);
            #pragma omp parallel num_threads(std::min(nr_threads, mymodel.nr_classes))
            {
                FourierTransformer ltransformer;
                MultidimArray<Complex> lFaux;
                #pragma omp for schedule(static)
                for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
                {
                    if (has_exc.load(std::memory_order_acquire))
                        continue;
                    try
                    {
                        filterOneClass(ltransformer, lFaux, mymodel.Iref[iclass]);
                    }
                    catch (...)
                    {
                        #pragma omp critical(MlOpt_initlpf_exc)
                        {
                            if (!eptr)
                                eptr = std::current_exception();
                            has_exc.store(true, std::memory_order_release);
                        }
                    }
                }
                ltransformer.clear();
            }
            if (eptr)
                std::rethrow_exception(eptr);

            if (init_par == 2)
            {
                FourierTransformer stransformer;
                MultidimArray<Complex> sFaux;
                const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-5;
                double max_err = 0.0, max_ref = 0.0;
                for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
                {
                    filterOneClass(stransformer, sFaux, ref_lpf_chk[iclass]);
                    const RFLOAT *gp = MULTIDIM_ARRAY(mymodel.Iref[iclass]);
                    const RFLOAT *rp = MULTIDIM_ARRAY(ref_lpf_chk[iclass]);
                    const long int nsz = MULTIDIM_SIZE(mymodel.Iref[iclass]);
                    for (long int n = 0; n < nsz; n++)
                    {
                        const double gv = (double)gp[n], rv = (double)rp[n];
                        if (!std::isfinite(gv) || !std::isfinite(rv))
                            REPORT_ERROR("RELION_INIT_PAR=2 initialLowPassFilterReferences verification failed: non-finite value");
                        max_err = std::max(max_err, std::fabs(gv - rv));
                        max_ref = std::max(max_ref, std::fabs(rv));
                    }
                }
                stransformer.clear();
                if (max_err > tol * std::max(1.0, max_ref))
                    REPORT_ERROR("RELION_INIT_PAR=2 initialLowPassFilterReferences mismatch vs serial: max_abs=" + std::to_string(max_err));
            }
        }
        else
        {
            FourierTransformer transformer;
            MultidimArray<Complex> Faux;
            for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
                filterOneClass(transformer, Faux, mymodel.Iref[iclass]);
        }

    }

}

/** ========================== EM-Iteration  ================================= */

void MlOptimiser::iterateSetup()
{
    // Set up the thread task distributors for the particles and the orientations (will be resized later on)
    exp_ipart_ThreadTaskDistributor = new ThreadTaskDistributor(nr_threads, 1);

    omp_init_lock(&global_mutex);
    for (int i = 0; i < NR_CLASS_MUTEXES; i++)
        omp_init_lock(global_mutex2 + i);

    const size_t nlocks = std::max<size_t>(1, wsum_model.BPref.size());
    class_bpref_locks.resize(nlocks);
    for (size_t i = 0; i < nlocks; i++)
        omp_init_lock(&class_bpref_locks[i]);
}
void MlOptimiser::iterateWrapUp()
{
    // Destroy per-thread FFTW plans BEFORE fftw_cleanup_threads()!
    persistent_async_loader.shutdown();
    mrcs_fd_cache.clear();
    teardownGpuBundles();
    exp_thread_transformers.clear();
    cpu_sa_exp_workspaces.clear();
    cpu_sa_wsum_accum.clear();
    cpu_sa_bpref_ctx.clear();

    // delete barrier, threads and task distributors
    delete exp_ipart_ThreadTaskDistributor;

    omp_destroy_lock(&global_mutex);
    for (int i = 0; i < NR_CLASS_MUTEXES; i++)
        omp_destroy_lock(global_mutex2 + i);
    for (size_t i = 0; i < class_bpref_locks.size(); i++)
        omp_destroy_lock(&class_bpref_locks[i]);
    class_bpref_locks.clear();

    // Delete volatile space on scratch
    if (!keep_scratch)
    {
        mydata.deleteDataOnScratch();
        if (!auto_scratch_parent_dir.empty())
            (void)::rmdir(auto_scratch_parent_dir.c_str());
    }
    else if (!auto_scratch_parent_dir.empty())
    {
        // Safe best-effort cleanup for multi-node leader whose parent dir remained empty
        (void)::rmdir(auto_scratch_parent_dir.c_str());
    }

    relion_cache::printStatsSummary();

#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
#ifdef RELION_SINGLE_PRECISION
    fftwf_cleanup_threads();
#else
    fftw_cleanup_threads();
#endif
#endif
}

void MlOptimiser::iterate()
{

    if (do_split_random_halves && debug_split_random_half == 0)
        REPORT_ERROR("ERROR: Cannot split data into random halves without using MPI! For debugging ONLY, use --debug_split_random_half 1 (or 2)");


    // launch threads etc
    iterateSetup();

    struct LocalGpuBundleGuard
    {
        MlOptimiser *self;
        explicit LocalGpuBundleGuard(MlOptimiser *s) : self(s) {}
        ~LocalGpuBundleGuard() { self->teardownGpuBundles(); }
    } gpu_bundle_guard(this);

    struct LocalBlushDaemonGuard
    {
        bool started = false;
        ~LocalBlushDaemonGuard() { if (started) BlushDaemonClient::instance().shutdown(); }
    } blush_daemon_guard;
    if (do_blush && !do_external_reconstruct && !gradient_refine)
        blush_daemon_guard.started = BlushDaemonClient::instance().startLocal(blush_args, verb);


    // Update the current resolution and image sizes, and precalculate resolution pointers
    // The rest of the time this will be done after maximization and before writing output files,
    // so that current resolution is in the output files of the current iteration
    updateCurrentResolution();

    /*
    // If we're doing a restart from subsets, then do not increment the iteration number in the restart!
    if (subset > 0)
    {

        iter--;
        std::cerr << " iter= " << iter << std::endl;
    }
    */

    if (do_per_particle_scale && do_per_particle_scale_consensus_init && iter == 0)
        runConsensusScaleInit();

    class3d_early_stop_streak = 0;
    bool has_already_reached_convergence = false;
    g_vdam_timing.reset();
    for (iter = iter + 1; iter <= nr_iter; iter++)
    {
        const auto vdam_t_iter0 = std::chrono::steady_clock::now();
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
        // May18,2015 - Shaoda & Sjors, Helical refinement (orientational searches)
        std::cerr << std::endl << std::endl;
        std::cerr << "MlOptimiser::iterate()" << std::endl;
        std::cerr << "iter = " << iter << ", do_helical_refine == " << std::flush;
        if(do_helical_refine)
            std::cerr << "true" << std::flush;
        else
            std::cerr << "false" << std::flush;
        std::cerr << std::endl;
#endif


#ifdef TIMING
        timer.tic(TIMING_EXP);
#endif

        if (gradient_refine && iter < 10) {
            nr_iter_wo_resol_gain = 0;
            nr_iter_wo_large_hidden_variable_changes = 0;
        }

        if (do_auto_refine)
        {
            // Check whether we have converged by now
            // If we have, set do_join_random_halves and do_use_all_data for the next iteration
            checkConvergence();
        }

        if (gradient_refine)
        {
            updateStepSize();
            updateTau2Fudge();
            do_grad = !(has_converged || iter > nr_iter - grad_em_iters) &&
                      !(do_firstiter_cc && iter == 1) &&
                      !grad_has_converged;
            int iter_next = iter + 1;
            do_grad_next_iter = !(has_converged || iter_next > nr_iter - grad_em_iters) &&
                                !(do_firstiter_cc && iter_next == 1) &&
                                !grad_has_converged;
            grad_pseudo_halfsets = do_grad;
        }

        {
            const bool can_persist_vdam =
#ifdef _CUDA_ENABLED
                (do_gpu && gradient_refine && !is_mpi_run && !do_blush && !do_external_reconstruct &&
                 std::getenv("RELION_NO_PERSIST_GPU_BUNDLE") == NULL);
#else
                false;
#endif
            if (!can_persist_vdam || !do_grad || iter > nr_iter - grad_em_iters)
            {
                if (!accDataBundles.empty() || !gpuOptimisers.empty()
#ifdef _CUDA_ENABLED
                    || vdam_gpu_state != NULL
#endif
                )
                    teardownGpuBundles();
            }
            persist_gpu_bundles = (can_persist_vdam && do_grad && do_grad_next_iter && iter < nr_iter);
        }

        if (maximum_significants_arg != -1)
            maximum_significants = maximum_significants_arg;
        else if (do_grad)
        {
            if (mymodel.ref_dim == 2)
                maximum_significants = 5 * mymodel.nr_classes;
            else
                maximum_significants = 100 * mymodel.nr_classes;
        }

        if(do_som)
        {
            if (do_generate_seeds && !do_firstiter_cc && iter == 1)
                is_som_iter = false;
            else
                is_som_iter = true;

            for (unsigned i = 0; i < mymodel.nr_classes; i ++)
                mymodel.pdf_class[i] = 0;

            std::vector<unsigned> nodes = mymodel.som.get_all_nodes();
            for (unsigned i = 0; i < nodes.size(); i ++)
                mymodel.pdf_class[nodes[i]] = 1./nodes.size();

            mymodel.som.set_connectivity(som_connectivity);

            wsum_model.som.clone_nodes(mymodel.som);
            wsum_model.som.reset_activities();
        }

        // Update subset_size
        updateSubsetSize();

        // Randomly take different subset of the particles each time we do a new "iteration" in SGD
        if (random_seed != 0)
        {
            mydata.randomiseParticlesOrder(random_seed+iter, do_split_random_halves,  subset_size);
        }
        else if (verb > 0)
        {
            std::cerr << " WARNING: skipping randomisation of particle order because random_seed equals zero..." << std::endl;
        }
        else if (do_grad)
            REPORT_ERROR("ERROR: Random seed must be set for gradient optimisation.");

        //if (grad_pseudo_halfsets)
        //	std::cerr << "DEBUG: doing pseudo gold standard" << std::endl;

        expectation();
        acc_ctf_cache::Job::end_expectation();

        normalisePerParticleScales();

        if (did_deep_joint_pps_this_iter && !do_skip_maximization)
        {
            const int gauge_idx = (do_split_random_halves && (debug_split_random_half == 1 || debug_split_random_half == 2))
                ? debug_split_random_half : 0;
            applyDeepJointPpsGaugeLock(pps_gauge_scale[gauge_idx]);
        }


        // Sjors & Shaoda Apr 2015
        // This function does enforceHermitianSymmetry, applyHelicalSymmetry and applyPointGroupSymmetry sequentially.
        // First it enforces Hermitian symmetry to the back-projected Fourier 3D matrix.
        // Then helical symmetry is applied in Fourier space. It does rise and twist for all asymmetrical units in Fourier space.
        // Finally it applies point group symmetry (such as Cn, ...).
        // DEBUG
        if (verb > 0)
        {
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
            {
                if (mymodel.helical_nr_asu > 1)
                    std::cout << " Applying helical symmetry from the last iteration for all asymmetrical units in Fourier space..." << std::endl;
                if ( (iter > 1) && (do_helical_symmetry_local_refinement) )
                {
                    std::cout << " Refining helical symmetry in real space..." << std::endl;
                    std::cout << " Applying refined helical symmetry in real space..." << std::endl;
                }
                else
                    std::cout << " Applying helical symmetry from the last iteration in real space..." << std::endl;
            }
        }
        const auto vdam_t_mstep0 = std::chrono::steady_clock::now();
#ifdef _CUDA_ENABLED
        vdam_gpu_mstep_ran_this_iter = false;
        if (vdam_gpu_mstep_ingested_this_iter)
        {
            bool vdam_gpu_mutated = false;
            if (!do_skip_maximization && !did_deep_joint_pps_this_iter)
            {
#ifdef TIMING
                timer.toc(TIMING_EXP);
                timer.tic(TIMING_MAX);
#endif
                if (runVdamGpuMstepPipeline(vdam_gpu_mutated))
                {
                    vdam_gpu_mstep_ran_this_iter = true;
                }
#ifdef TIMING
                timer.toc(TIMING_MAX);
#endif
            }
            if (!vdam_gpu_mstep_ran_this_iter)
            {
                if (vdam_gpu_mutated && !vdam_host_bpref_downloaded_this_iter)
                {
                    REPORT_ERROR("Wave F-C: GPU-resident VDAM M-step failed after mutating GPU state (host BPref was skipped).");
                }
                if (!vdam_host_bpref_downloaded_this_iter && vdam_gpu_state != NULL)
                {
                    auto *st = static_cast<vdam_mstep::VdamGpuState*>(vdam_gpu_state);
                    const size_t n_bp = wsum_model.BPref.size();
                    std::vector<Complex*> h_bp_d(n_bp, NULL);
                    std::vector<RFLOAT*> h_bp_w(n_bp, NULL);
                    for (size_t j = 0; j < n_bp; j++)
                    {
                        h_bp_d[j] = wsum_model.BPref[j].data.data;
                        h_bp_w[j] = wsum_model.BPref[j].weight.data;
                    }
                    if (!st->downloadIngestedBPrefToHost(h_bp_d, h_bp_w))
                        REPORT_ERROR("Wave F-C: Failed to recover GPU BPref back to host for safe VDAM M-step fallback.");
                    vdam_host_bpref_downloaded_this_iter = true;
                }
                releaseVdamGpuState(/*sync_first=*/true);
            }
        }
        if (!vdam_gpu_mstep_ran_this_iter)
#endif
        {
        symmetriseReconstructions();

#ifdef TIMING
        timer.toc(TIMING_EXP);
        timer.tic(TIMING_MAX);
#endif

        if (do_skip_maximization)
        {
            if (do_grad)
                write(DO_WRITE_SAMPLING, DO_WRITE_DATA, DO_WRITE_OPTIMISER, DO_WRITE_MODEL, 0);
            else // Only write data.star file and break from the iteration loop
                write(DONT_WRITE_SAMPLING, DO_WRITE_DATA, DONT_WRITE_OPTIMISER, DONT_WRITE_MODEL, 0);
            break;
        }

        if (persist_gpu_bundles)
            trimPersistentGpuBundles();

        maximization();

#ifdef TIMING
        timer.toc(TIMING_MAX);
        timer.tic(TIMING_ITER_LOCALSYM);
#endif

        // Apply local symmetry according to a list of masks and their operators
        applyLocalSymmetryForEachRef();

#ifdef TIMING
        timer.toc(TIMING_ITER_LOCALSYM);
        timer.tic(TIMING_ITER_HELICALREFINE);
#endif
        // Shaoda Jul26,2015
        // Helical symmetry refinement and imposition of real space helical symmetry.
        if (do_helical_refine && mymodel.ref_dim == 3)
        {
            if (!ignore_helical_symmetry && !skip_realspace_helical_sym)
            {
                makeGoodHelixForEachRef();
            }

            if ( (!do_skip_align) && (!do_skip_rotate) )
            {
                updatePriorsForHelicalReconstruction(
                        mydata.MDimg,
                        helical_sigma_distance * ((RFLOAT)(mymodel.ori_size)),
                        mymodel.helical_rise,
                        mymodel.helical_twist,
                        helical_nstart,
                        (mymodel.data_dim == 3 || mydata.is_tomo),
                        (do_auto_refine || do_auto_sampling),
                        mymodel.sigma2_rot,
                        mymodel.sigma2_tilt,
                        mymodel.sigma2_psi,
                        mymodel.sigma2_offset,
                        helical_keep_tilt_prior_fixed,
                        verb);
            }
        }

        // Skip center classes in the final stages of gradient descent steps
        if (do_center_classes && (!do_grad_next_iter || iter < grad_ini_iter + grad_inbetween_iter))
            centerClasses();

        // Directly use fn_out, without "_it" specifier, so unmasked refs will be overwritten at every iteration
        if (do_write_unmasked_refs)
            mymodel.write(fn_out+"_unmasked", sampling, false, true);

#ifdef TIMING
        timer.toc(TIMING_ITER_HELICALREFINE);
        timer.tic(TIMING_SOLVFLAT);
#endif
        // Apply masks to the reference images
        // At the last iteration, do not mask the map for validation purposes
        if (do_solvent && !has_converged)
            solventFlatten();

#ifdef TIMING
        timer.toc(TIMING_SOLVFLAT);
#endif
        } // end !vdam_gpu_mstep_ran_this_iter
        if (g_vdam_timing.enabled)
            g_vdam_timing.mstep_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vdam_t_mstep0).count();
#ifdef TIMING
        timer.tic(TIMING_UPDATERES);
#endif
        // Re-calculate the current resolution, do this before writing to get the correct values in the output files
        updateCurrentResolution();

#ifdef TIMING
        timer.toc(TIMING_UPDATERES);
        timer.tic(TIMING_ITER_WRITE);
#endif
        // Write output files
        {
            const auto vdam_t_w0 = std::chrono::steady_clock::now();
            write(DO_WRITE_SAMPLING, DO_WRITE_DATA, DO_WRITE_OPTIMISER, DO_WRITE_MODEL, 0);
            if (g_vdam_timing.enabled)
                g_vdam_timing.write_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vdam_t_w0).count();
        }

#ifdef TIMING
        timer.toc(TIMING_ITER_WRITE);
#endif

#ifdef TIMING
        if (verb > 0)
            timer.printTimes(false);
#endif

        if (1. / mymodel.current_resolution < abort_at_resolution)
        {
            std::cout << "Current resolution " << 1. / mymodel.current_resolution << " exceeds --abort_at_resolution " << abort_at_resolution << std::endl;
            break;
        }

        // Opt-in Class3D early stopping (Track B4a-1)
        if (!do_auto_refine && !do_split_random_halves && !do_grad && subset_size <= 0 &&
            mymodel.nr_classes > 1 && class3d_early_stop_pct > (RFLOAT)0.0 &&
            iter >= std::max(2, class3d_early_stop_min_iter))
        {
            const RFLOAT class_change_pct = (RFLOAT)100.0 * current_changes_optimal_classes;
            if (class_change_pct <= class3d_early_stop_pct)
                class3d_early_stop_streak++;
            else
                class3d_early_stop_streak = 0;

            const int req_patience = std::max(1, class3d_early_stop_patience);
            if (class3d_early_stop_streak >= req_patience)
            {
                std::cout << " Class3D early stopping at iteration " << iter
                          << ": optimal class changes " << class_change_pct
                          << "% <= " << class3d_early_stop_pct
                          << "% for " << class3d_early_stop_streak << " consecutive iteration(s)." << std::endl;
                break;
            }
        }
        else
        {
            class3d_early_stop_streak = 0;
        }

        if (g_vdam_timing.enabled)
        {
            g_vdam_timing.iters++;
            g_vdam_timing.iter_total_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vdam_t_iter0).count();
        }
    } // end loop iters

    g_vdam_timing.print();
    i49w::flush();
    // delete threads etc
    iterateWrapUp();

}

void MlOptimiser::expectation()
{

//#define DEBUG_EXP
#ifdef DEBUG_EXP
    std::cerr << "Entering expectation" << std::endl;
#endif

    did_deep_joint_pps_this_iter = shouldUseDeepJointPPS();

#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
    // Allow parallel FFTW execution
    FourierTransformer::setFftwPlanThreads(nr_threads);
#endif

    // Initialise some stuff
    // A. Update current size (may have been changed to ori_size in autoAdjustAngularSampling) and resolution pointers
    updateImageSizeAndResolutionPointers();

    // B. Initialise Fouriertransform, set weights in wsum_model to zero, initialise AB-matrices for FFT-phase shifts, etc
    {
        const auto vdam_t_es0 = std::chrono::steady_clock::now();
        expectationSetup();
        if (g_vdam_timing.enabled)
            g_vdam_timing.exp_setup_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vdam_t_es0).count();
    }

#ifdef DEBUG_EXP
    std::cerr << "Expectation: done setup" << std::endl;
#endif

    // C. Calculate expected angular errors
    // Skip for maxCC
    // Skip if not doing alignment
    // During gradient refinement only do this every 10 iterations
    if (!((iter==1 && do_firstiter_cc) || do_always_cc) && !(do_skip_align && do_skip_rotate || do_only_sample_tilt) &&
        (do_auto_refine || !do_grad || iter % 10 == 0 || iter == nr_iter || iter <= 1))
    {
        // Set the exp_metadata (but not the exp_imagedata which is not needed for calculateExpectedAngularErrors)
        int n_trials_acc = (mymodel.ref_dim==3 && (mymodel.data_dim != 3 || mydata.is_tomo)) ? 100 : 10;
        n_trials_acc = XMIPP_MIN(n_trials_acc, mydata.numberOfParticles());
        getMetaAndImageDataSubset(0, n_trials_acc-1, false);
        calculateExpectedAngularErrors(0, n_trials_acc-1);
    }

    // D. Update the angular sampling (all nodes except leader)
    if ( ( (do_auto_refine || do_auto_sampling) && iter > 1) ||
         ( mymodel.nr_classes > 1 && allow_coarser_samplings) )
    {

        // Only do this once every 10 iterations for gradient refinement
        if (!(do_grad && iter % 10 != 0))
        {
            updateAngularSampling();
        }
    }

    // RELION-5 Neon Version E (E2): Gold-Standard-pure local prior-bucket sorting
    // Save & RAII-restore mydata.sorted_idx at end of expectation() so calculateExpectedAngularErrors(0..99)
    // always sees the unbiased random particle order on subsequent iterations.
    struct E2SortedIdxRestoreGuard
    {
        std::vector<long int> &target;
        std::vector<long int> saved;
        bool active = false;
        explicit E2SortedIdxRestoreGuard(std::vector<long int> &t) : target(t) {}
        ~E2SortedIdxRestoreGuard() { if (active) target.swap(saved); }
    } e2_sorted_idx_guard(mydata.sorted_idx);
    {
        e2_sorted_idx_guard.saved = mydata.sorted_idx;
        if (sortParticlesByPriorBucket())
            e2_sorted_idx_guard.active = true;
        else
            e2_sorted_idx_guard.saved.clear();
    }

    // E. Check whether everything fits into memory
    expectationSetupCheckMemory(verb);


#ifdef DEBUG_EXP
    std::cerr << "Expectation: done setupCheckMemory" << std::endl;
#endif

#if defined _CUDA_ENABLED || _HIP_ENABLED
    /************************************************************************/
    //GPU memory setup

    if (do_gpu)
    {
#ifdef _CUDA_ENABLED
        if (!vdam_part_prep_logged && vdam_mstep::gpuPartPrep2dMode() == 2)
        {
            vdam_part_prep_logged = true;
            std::cout << "[GPU_PART_PREP_2D=2] GPU E-step already executes 2D particle FFT/norm/mask on GPU via acc_ml_optimiser_impl.h (CudaFFT transformer1); host MlOptimiser::getFourierTransformsAndCtfs is 0.0% of GPU VDAM runtime. PASS" << std::endl;
        }
        size_t expected_gpu_opts = gpuOptimiserDeviceMap.size();
        if (shouldCapGpuScorerThreads())
        {
            std::vector<unsigned> cnt(gpuDevices.size(), 0);
            expected_gpu_opts = 0;
            for (size_t i = 0; i < gpuOptimiserDeviceMap.size(); i++)
            {
                const int bidx = gpuOptimiserDeviceMap[i];
                if (bidx >= 0 && (size_t)bidx < cnt.size())
                {
                    const unsigned max_sc = (mymodel.ref_dim == 2)
                        ? (unsigned)getMaxGpuScorers2D(gpuDevices[bidx], 1, (int)gpuDevices.size())
                        : (unsigned)getMaxGpuScorers(gpuDevices[bidx], 1);
                    if (cnt[bidx] < max_sc)
                    {
                        cnt[bidx]++;
                        expected_gpu_opts++;
                    }
                }
            }
        }
        if (!accDataBundles.empty() && accDataBundles.size() == gpuDevices.size() &&
            gpuOptimisers.size() == expected_gpu_opts)
        {
            const auto vdam_t_gp0 = std::chrono::steady_clock::now();
            if (accDataBundles.size() > 1 && getVdamPipeOptMode() > 0)
            {
                std::exception_ptr prep_exc = nullptr;
                #pragma omp parallel for schedule(static, 1) num_threads((int)accDataBundles.size())
                for (int i = 0; i < (int)accDataBundles.size(); i++)
                {
                    try
                    {
                        MlDeviceBundle *bundle = (MlDeviceBundle*)accDataBundles[i];
                        const std::vector<bool> *direct_vec = ((i == 0 || gpu_direct_ppref_all_bundles) && !gpu_direct_ppref_uploaded.empty())
                                                            ? &gpu_direct_ppref_uploaded : NULL;
                        bundle->prepareForNextIteration(direct_vec);
                    }
                    catch (...)
                    {
                        #pragma omp critical(prep_next_iter_exc)
                        {
                            if (!prep_exc)
                                prep_exc = std::current_exception();
                        }
                    }
                }
                if (prep_exc)
                    std::rethrow_exception(prep_exc);
            }
            else
            {
                for (size_t i = 0; i < accDataBundles.size(); i++)
                {
                    MlDeviceBundle *bundle = (MlDeviceBundle*)accDataBundles[i];
                    const std::vector<bool> *direct_vec = ((i == 0 || gpu_direct_ppref_all_bundles) && !gpu_direct_ppref_uploaded.empty())
                                                        ? &gpu_direct_ppref_uploaded : NULL;
                    bundle->prepareForNextIteration(direct_vec);
                }
            }
            // I103: compact overlap projectors for the I72-G1 other-body sum (after every bundle is prepared)
            for (size_t i = 0; i < accDataBundles.size(); i++)
            {
                int nthr_dev = 0;
                for (size_t t = 0; t < gpuOptimiserDeviceMap.size(); t++)
                    if (gpuOptimiserDeviceMap[t] == (int)i)
                        nthr_dev++;
                ((MlDeviceBundle*)accDataBundles[i])->i103UploadOverlap(std::max(1, nthr_dev));
            }
            for (size_t i = 0; i < gpuOptimisers.size(); i++)
            {
                MlOptimiserAccGPU *opt = (MlOptimiserAccGPU*)gpuOptimisers[i];
                opt->refreshForNextIteration();
            }
            if (g_vdam_timing.enabled)
                g_vdam_timing.gpu_prep_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vdam_t_gp0).count();
        }
        else
#endif
        {
            if (!accDataBundles.empty() || !gpuOptimisers.empty())
                teardownGpuBundles();

            for (int i = 0; i < gpuDevices.size(); i ++)
            {
                MlDeviceBundle *b = new MlDeviceBundle(this);
                b->setDevice(gpuDevices[i]);
                b->setupFixedSizedObjects();
                accDataBundles.push_back((void*)b);
            }

            std::vector<unsigned> threadcountOnDevice(accDataBundles.size(),0);
            const bool cap_gpu_thr = shouldCapGpuScorerThreads();

            for (int i = 0; i < gpuOptimiserDeviceMap.size(); i ++)
            {
                const int bidx = gpuOptimiserDeviceMap[i];
                const unsigned max_sc = (mymodel.ref_dim == 2)
                    ? (unsigned)getMaxGpuScorers2D(gpuDevices[bidx], 1, (int)gpuDevices.size())
                    : (unsigned)getMaxGpuScorers(gpuDevices[bidx], 1);
                if (cap_gpu_thr && threadcountOnDevice[bidx] >= max_sc)
                    continue;
                std::stringstream didSs;
                didSs << "RRt" << gpuOptimisers.size();
                MlOptimiserAccGPU *b = new MlOptimiserAccGPU(this, (MlDeviceBundle*) accDataBundles[bidx], didSs.str().c_str());
                b->resetData();
                gpuOptimisers.push_back((void*)b);
                threadcountOnDevice[bidx] ++;
            }
            if (cap_gpu_thr && gpuOptimisers.size() < gpuOptimiserDeviceMap.size())
            {
                static std::atomic<bool> logged_cap(false);
                if (!logged_cap.exchange(true, std::memory_order_acq_rel))
                {
                    std::cout << " Note: capping concurrent GPU " << (mymodel.ref_dim == 2 ? "2D" : "3D")
                              << " E-step workers to " << gpuOptimisers.size()
                              << " (hardware-adaptive per GPU; full --j " << nr_threads
                              << " retained for CPU/FFTW/M-step; override with RELION_MAX_GPU_SCORERS or "
                              << (mymodel.ref_dim == 2 ? "RELION_VDAM_MGPU_OPT=0" : "RELION_REFINE_THR_OPT=0") << ")."
                              << std::endl;
                }
            }

            int devCount;
            HANDLE_ERROR(accGPUGetDeviceCount(&devCount));
            for (int i = 0; i < accDataBundles.size(); i ++)
            {
                int did = ((MlDeviceBundle*)accDataBundles[i])->device_id;
                if (did >= devCount || did < 0)
                    CRITICAL(ERR_GPUID);
                HANDLE_ERROR(accGPUSetDevice(did));
                HANDLE_ERROR(accGPUDeviceSynchronize());
            }
#ifdef _CUDA_ENABLED
            // I103: compact overlap projectors for the I72-G1 other-body sum, before the pool is sized
            for (int i = 0; i < accDataBundles.size(); i ++)
                ((MlDeviceBundle*)accDataBundles[i])->i103UploadOverlap(std::max(1u, threadcountOnDevice[i]));
#endif
            for (int i = 0; i < accDataBundles.size(); i ++)
            {
                MlDeviceBundle *bundle = (MlDeviceBundle*)accDataBundles[i];
                HANDLE_ERROR(accGPUSetDevice(bundle->device_id));

                size_t free, total, allocationSize;
                HANDLE_ERROR(accGPUMemGetInfo( &free, &total ));

#if defined(_CUDA_ENABLED) && !defined(CUDA_NO_CUSTOM_ALLOCATION)
                const bool use_dynamic_pool = !CudaCustomAllocator::useStaticAllocatorEnv();
                if (use_dynamic_pool)
                {
                    const size_t thr_pad = std::max<size_t>((size_t)256 << 20, (size_t)threadcountOnDevice[i] * ((size_t)64 << 20));
                    const size_t reserveBytes = requested_free_gpu_memory + thr_pad;
                    allocationSize = (free > reserveBytes) ? (free - reserveBytes) : (size_t)((double)free * 0.85);
                    if (free < 200000000)
                        printf("WARNING: The available space on the GPU after initialization (%zu MB) might be insufficient for the expectation step.\n", free/1000000);
                    bundle->allocator->enableDynamicMode(bundle->device_id, allocationSize, reserveBytes, 1, explicit_free_gpu_memory, requested_free_gpu_memory, (int)std::max<unsigned>(1u, threadcountOnDevice[i]));
                }
                else
#endif
                {
                    size_t required_free = requested_free_gpu_memory + GPU_THREAD_MEMORY_OVERHEAD_MB*1000*1000*threadcountOnDevice[i];

                    if (free < required_free)
                    {
                        printf("WARNING: Ignoring required free GPU memory amount of %zu MB, due to space insufficiency.\n", required_free/1000000);
                        allocationSize = (double)free *0.7;
                    }
                    else
                        allocationSize = free - required_free;

                    if (allocationSize < 200000000)
                        printf("WARNING: The available space on the GPU after initialization (%zu MB) might be insufficient for the expectation step.\n", allocationSize/1000000);
                }

#ifdef PRINT_GPU_MEM_INFO
                printf("INFO: Projector model size %dx%dx%d\n", (int)mymodel.PPref[0].data.xdim, (int)mymodel.PPref[0].data.ydim, (int)mymodel.PPref[0].data.zdim );
                printf("INFO: Free memory for Custom Allocator of device bundle %d is %d MB\n", i, (int) ( ((float)allocationSize)/1000000.0 ) );
#endif

                bundle->setupTunableSizedObjects(allocationSize);
#if defined(_CUDA_ENABLED) && !defined(CUDA_NO_CUSTOM_ALLOCATION)
                if (bundle->allocator != NULL && bundle->allocator->isDynamicMode())
                    bundle->allocator->refreshFreeMemoryHint();
#endif
            }
        }
    }
#endif
#ifdef _SYCL_ENABLED
	if (do_sycl)
	{
		char* pEnvStream = std::getenv("relionSyclUseStream");
		std::string strStream = (pEnvStream == nullptr) ? "0" : pEnvStream;
		std::transform(strStream.begin(), strStream.end(), strStream.begin(), [](unsigned char c){return static_cast<char>(std::tolower(c));});
		const bool isStream = (strStream == "1" || strStream == "on") ? true : false;

		for (int i = 0; i < gpuDevices.size(); i++)
		{
			accDataBundles.push_back((void*)(new MlSyclDataBundle(syclDeviceList[gpuDevices[i]])));
			((MlSyclDataBundle*)accDataBundles[i])->setup(this);
		}

		for (int i = 0; i < gpuOptimiserDeviceMap.size(); i++)
		{
			MlOptimiserSYCL *b = new MlOptimiserSYCL(this, (MlSyclDataBundle*)(accDataBundles[gpuOptimiserDeviceMap[i]]), isStream, "sycl_optimiser");
			b->resetData();
			b->threadID = i;
			gpuOptimisers.push_back((void*)b);
		}
	}
#endif
#ifdef ALTCPU
    if (do_cpu)
    {
        unsigned nr_classes = mymodel.PPref.size();
        // Allocate Array of complex arrays for this class
        if (posix_memalign((void **)&mdlClassComplex, MEM_ALIGN, nr_classes * sizeof (std::complex<XFLOAT> *)))
            CRITICAL(RAMERR);

        // Set up XFLOAT complex array shared by all threads for each class
        for (int iclass = 0; iclass < nr_classes; iclass++)
        {
            int mdlX = mymodel.PPref[iclass].data.xdim;
            int mdlY = mymodel.PPref[iclass].data.ydim;
            int mdlZ = mymodel.PPref[iclass].data.zdim;
            size_t mdlXYZ;
            if(mdlZ == 0)
                mdlXYZ = (size_t)mdlX*(size_t)mdlY;
            else
                mdlXYZ = (size_t)mdlX*(size_t)mdlY*(size_t)mdlZ;

            try
            {
                mdlClassComplex[iclass] = new std::complex<XFLOAT>[mdlXYZ];
            }
            catch (std::bad_alloc& ba)
            {
                CRITICAL(RAMERR);
            }

            std::complex<XFLOAT> *pData = mdlClassComplex[iclass];

            // Copy results into complex number array
            for (size_t i = 0; i < mdlXYZ; i ++)
            {
                std::complex<XFLOAT> arrayval(
                    (XFLOAT) mymodel.PPref[iclass].data.data[i].real,
                    (XFLOAT) mymodel.PPref[iclass].data.data[i].imag
                );
                pData[i] = arrayval;
            }
        }

        MlDataBundle *b = new MlDataBundle();
        b->setup(this);
        accDataBundles.push_back((void*)b);
    }  // do_cpu
#endif // ALTCPU
    /************************************************************************/

#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
    // Single-threaded FFTW execution for code inside parallel processing loop
    FourierTransformer::setFftwPlanThreads(1);
#endif

    // Now perform real expectation over all particles
    // Use local parameters here, as also done in the same overloaded function in MlOptimiserMpi

    long int my_nr_particles = (subset_size > 0) ? subset_size : mydata.numberOfParticles();
    int barstep = XMIPP_MAX(1, my_nr_particles / 60);
    long int prev_barstep = 0;
    long int my_first_part_id = 0.;
    long int my_last_part_id = my_nr_particles - 1;
    long int nr_particles_done = 0;
    if (verb > 0)
    {
        if (do_grad)
        {
            std::cout << " Gradient optimisation iteration " << iter;
            if (!do_auto_refine)
                std::cout << " of " << nr_iter;
            if (my_nr_particles < mydata.numberOfParticles())
                std::cout << " with " << my_nr_particles << " particles";
            std::cout << " (Step size " << (float) ( (int) (grad_current_stepsize * 100 + .5) ) / 100 << ")";
        }
        else
        {
            std::cout << " Expectation iteration " << iter;
            if (!do_auto_refine)
                std::cout << " of " << nr_iter;
            if (my_nr_particles < mydata.numberOfParticles())
                std::cout << " (with " << my_nr_particles << " particles)";
        }
        std::cout << std::endl;
        init_progress_bar(my_nr_particles);
    }

    // Async double-buffered pool prefetching for non-MPI 2D parallel-disc-IO runs
    // RELION_VDAM_PREFETCH=0|1|2 (default 1): removes my_nr_particles > nr_pool barrier for do_grad
    // and overlaps iter+1's first pool disk I/O with iter's M-step when subset ordering is deterministic.
    static const int vdam_prefetch_mode = []() {
        const char *e = std::getenv("RELION_VDAM_PREFETCH");
        if (!e || !*e) return 1;
        int v = std::atoi(e);
        return (v < 0) ? 0 : ((v > 2) ? 2 : v);
    }();
    struct VdamLookaheadState
    {
        const MlOptimiser *owner = nullptr;
        int target_iter = -1;
        std::vector<long int> pids;
        std::vector<FileName> fns;
        bool armed = false;
    };
    static VdamLookaheadState vdam_la;

    const bool tomo_io_opt = (relion_cache::tomoIoOptMode() > 0);
    size_t max_box_sz = (size_t)std::max(1, mymodel.ori_size);
    for (size_t og = 0; og < image_full_size.size(); og++)
        max_box_sz = std::max(max_box_sz, (size_t)std::max(1, image_full_size[og]));
    const size_t single_slice_bytes = max_box_sz * max_box_sz * sizeof(RFLOAT);
    bool pool_ram_ok = false;
    if (mydata.is_tomo)
    {
        if (tomo_io_opt)
        {
            double avg_nr_images = 1.0;
            const long int n_total_p = mydata.numberOfParticles();
            if (n_total_p > 0)
            {
                const long int n_sample = std::min<long int>(n_total_p, 1024L);
                const long int step = std::max<long int>(1L, n_total_p / n_sample);
                uint64_t sum_imgs = 0;
                uint64_t cnt_imgs = 0;
                for (long int p = 0; p < n_total_p && cnt_imgs < (uint64_t)n_sample; p += step)
                {
                    sum_imgs += static_cast<uint64_t>(std::max<long int>(1L, mydata.numberOfImagesInParticle(p)));
                    cnt_imgs++;
                }
                if (cnt_imgs > 0)
                    avg_nr_images = static_cast<double>(sum_imgs) / static_cast<double>(cnt_imgs);
            }
            const double est_double_buf_d = 2.0 * static_cast<double>(nr_pool) * avg_nr_images * static_cast<double>(single_slice_bytes);
            const uint64_t avail_ram = PoolPrefetch::queryAvailableRamBytes();
            const uint64_t safe_cap = (avail_ram > 0)
                ? std::min<uint64_t>(4ULL << 30, avail_ram / 4ULL)
                : (1ULL << 30);
            pool_ram_ok = (est_double_buf_d > 0.0 && est_double_buf_d <= static_cast<double>(safe_cap));
        }
    }
    else
    {
        const size_t est_pool_bytes = (size_t)nr_pool * (size_t)mymodel.ori_size * (size_t)mymodel.ori_size * sizeof(RFLOAT);
        pool_ram_ok = (est_pool_bytes <= (1ULL << 30));
    }
    const bool use_async_pool = (do_parallel_disc_io && !do_preread_images && mymodel.data_dim != 3
        && (!mydata.is_tomo || tomo_io_opt)
        && std::getenv("RELION_NO_POOL_PREFETCH") == NULL
        && ((vdam_prefetch_mode > 0 && do_grad) || my_nr_particles > (long int)nr_pool)
        && pool_ram_ok);

    // Drain any stale cross-iteration look-ahead if owner switched or async pool became ineligible
    if (vdam_la.armed && vdam_la.owner == this && (!use_async_pool || vdam_la.target_iter != iter))
    {
        std::vector<MultidimArray<RFLOAT> > discard_imgs;
        persistent_async_loader.waitAndTake(discard_imgs);
        vdam_la = VdamLookaheadState();
    }

    if (use_async_pool && !(vdam_la.armed && vdam_la.owner == this))
        persistent_async_loader.setFdCache(&mrcs_fd_cache);

    auto resolvePoolFnsFromIdx = [&](const std::vector<long int> &idx_vec, long int first_p, long int last_p) -> std::vector<FileName>
    {
        const size_t cnt = (size_t)(last_p - first_p + 1);
        const bool lazy = mydata.isLazyScratchEnabled();
        if (lazy && MrcsFastReader::getIoNfsOptMode() > 0)
        {
            std::vector<long int> pids;
            pids.reserve(cnt);
            for (long int ps = first_p; ps <= last_p; ps++)
                pids.push_back(idx_vec[ps]);
            std::vector<FileName> fns;
            mydata.ensureParticlesCachedOnScratchBatch(pids, fns);
            return fns;
        }
        std::vector<FileName> fns;
        fns.reserve(cnt);
        for (long int ps = first_p; ps <= last_p; ps++)
        {
            const long int pid = idx_vec[ps];
            FileName fn;
            bool on_scratch = lazy
                ? mydata.ensureParticleCachedOnScratch(pid, fn)
                : mydata.getImageNameOnScratch(pid, fn);
            if (!on_scratch)
                fn = mydata.particles[pid].name;
            fns.push_back(std::move(fn));
        }
        return fns;
    };
    auto resolvePoolFns = [&](long int first_p, long int last_p) -> std::vector<FileName>
    {
        return resolvePoolFnsFromIdx(mydata.sorted_idx, first_p, last_p);
    };

    bool first_pool_active = false;
    bool first_pool_was_lookahead = false;
    std::vector<size_t> first_pool_perm;
    std::vector<FileName> first_pool_want_fns;

    if (use_async_pool && my_nr_particles > 0)
    {
        long int first0 = my_first_part_id;
        long int last0 = XMIPP_MIN(my_last_part_id, first0 + nr_pool - 1);
        first_pool_want_fns = resolvePoolFns(first0, last0);
        first_pool_active = true;

        bool hit_lookahead = false;
        if (vdam_prefetch_mode > 0 && vdam_la.armed && vdam_la.owner == this && vdam_la.target_iter == iter)
        {
            const size_t n0 = (size_t)(last0 - first0 + 1);
            std::vector<long int> want_pids(n0);
            for (size_t k = 0; k < n0; k++)
                want_pids[k] = mydata.sorted_idx[first0 + (long int)k];

            if (vdam_la.pids == want_pids && vdam_la.fns == first_pool_want_fns)
            {
                hit_lookahead = true;
                first_pool_was_lookahead = true;
            }
            else if (vdam_la.pids.size() == n0)
            {
                std::unordered_map<long int, size_t> pos_map;
                pos_map.reserve(n0 * 2);
                bool uniq_ok = true;
                for (size_t k = 0; k < n0; k++)
                {
                    if (!pos_map.emplace(vdam_la.pids[k], k).second)
                    {
                        uniq_ok = false;
                        break;
                    }
                }
                if (uniq_ok)
                {
                    std::vector<size_t> perm(n0);
                    bool all_match = true;
                    for (size_t k = 0; k < n0; k++)
                    {
                        auto it = pos_map.find(want_pids[k]);
                        if (it == pos_map.end() || vdam_la.fns[it->second] != first_pool_want_fns[k])
                        {
                            all_match = false;
                            break;
                        }
                        perm[k] = it->second;
                    }
                    if (all_match)
                    {
                        hit_lookahead = true;
                        first_pool_was_lookahead = true;
                        first_pool_perm.swap(perm);
                    }
                }
            }
            vdam_la = VdamLookaheadState();
            if (!hit_lookahead)
            {
                // Safe fallback: drain & discard stale look-ahead before submitting exact pool
                std::vector<MultidimArray<RFLOAT> > discard_imgs;
                persistent_async_loader.waitAndTake(discard_imgs);
            }
        }
        if (!hit_lookahead)
            persistent_async_loader.submit(first_pool_want_fns);
    }

    // SHWS10052021: reduce frequency of abort check 10-fold
    long int icheck= 0;
    while (nr_particles_done < my_nr_particles)
    {

#ifdef TIMING
        timer.tic(TIMING_EXP_METADATA);
#endif

        long int my_pool_first_part_id = my_first_part_id + nr_particles_done;
        long int my_pool_last_part_id = XMIPP_MIN(my_last_part_id, my_pool_first_part_id + nr_pool - 1);

        // Get the metadata for these particles
        const auto vdt_m0 = g_vdam_timing.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        getMetaAndImageDataSubset(my_pool_first_part_id, my_pool_last_part_id, !do_parallel_disc_io);
        if (g_vdam_timing.enabled)
            g_vdam_timing.meta_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vdt_m0).count();

#ifdef TIMING
        timer.toc(TIMING_EXP_METADATA);
#endif

        // Abort through the pipeline_control system
        if (icheck%10 == 0)
        {
            if (pipeline_control_check_abort_job()) exit(RELION_EXIT_ABORTED);
        }
        icheck++;

        if (use_async_pool)
        {
            const auto vdt_io0 = g_vdam_timing.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            persistent_async_loader.waitAndTake(exp_imgs);
            if (first_pool_active)
            {
                if (!first_pool_perm.empty() && exp_imgs.size() == first_pool_perm.size())
                {
                    std::vector<MultidimArray<RFLOAT> > reordered(first_pool_perm.size());
                    for (size_t k = 0; k < first_pool_perm.size(); k++)
                        reordered[k] = std::move(exp_imgs[first_pool_perm[k]]);
                    exp_imgs.swap(reordered);
                }
                first_pool_perm.clear();
                if (first_pool_was_lookahead && vdam_prefetch_mode == 2 && !exp_imgs.empty())
                {
                    if (exp_imgs.size() != first_pool_want_fns.size())
                        REPORT_ERROR("RELION_VDAM_PREFETCH=2 self-check mismatch: prefetched pool size differs");
                    const size_t chk_idx[2] = { 0, exp_imgs.size() - 1 };
                    for (int ci = 0; ci < 2; ci++)
                    {
                        const size_t idx = chk_idx[ci];
                        Image<RFLOAT> ref_img;
                        ref_img.read(first_pool_want_fns[idx]);
                        ref_img().setXmippOrigin();
                        if (MULTIDIM_SIZE(ref_img()) != MULTIDIM_SIZE(exp_imgs[idx]) ||
                            std::memcmp(MULTIDIM_ARRAY(ref_img()), MULTIDIM_ARRAY(exp_imgs[idx]),
                                        MULTIDIM_SIZE(ref_img()) * sizeof(RFLOAT)) != 0)
                        {
                            REPORT_ERROR("RELION_VDAM_PREFETCH=2 self-check mismatch: prefetched pixels differ from disk");
                        }
                    }
                }
                first_pool_active = false;
                first_pool_want_fns.clear();
            }
            exp_imgs_preloaded = true;
            if (my_pool_last_part_id < my_last_part_id)
            {
                long int next_first = my_pool_last_part_id + 1;
                long int next_last = XMIPP_MIN(my_last_part_id, next_first + nr_pool - 1);
                persistent_async_loader.submit(resolvePoolFns(next_first, next_last));
            }
            if (g_vdam_timing.enabled)
                g_vdam_timing.io_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vdt_io0).count();
        }

        // perform the actual expectation step on several particles
        const auto vdt_e0 = g_vdam_timing.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        expectationSomeParticles(my_pool_first_part_id, my_pool_last_part_id);
        if (g_vdam_timing.enabled)
            g_vdam_timing.esp_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vdt_e0).count();

#ifdef TIMING
        timer.tic(TIMING_EXP_CHANGES);
#endif

        // Also monitor the changes in the optimal orientations and classes
        const auto vdt_mon0 = g_vdam_timing.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        monitorHiddenVariableChanges(my_pool_first_part_id, my_pool_last_part_id);

#ifdef TIMING
        timer.toc(TIMING_EXP_CHANGES);
        timer.tic(TIMING_EXP_METADATA);
#endif

        // Set the metadata for these particles
        setMetaDataSubset(my_pool_first_part_id, my_pool_last_part_id);
        if (g_vdam_timing.enabled)
            g_vdam_timing.mon_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vdt_mon0).count();

#ifdef TIMING
        timer.toc(TIMING_EXP_METADATA);
#endif

        nr_particles_done += my_pool_last_part_id - my_pool_first_part_id + 1;
        if (verb > 0 && nr_particles_done - prev_barstep > barstep)
        {
            prev_barstep = nr_particles_done;
            progress_bar(nr_particles_done);
        }

    }

    if (verb > 0)
        progress_bar(my_nr_particles);
    i85FinishNoiseGrids(0);

    // Release multi-tilt stack pool RAM before M-step when STA async pool is active
    if (mydata.is_tomo && tomo_io_opt)
        exp_imgs.clear();

    // Deterministic cross-iteration VDAM look-ahead prefetch: submit iter+1's first pool before
    // GPU backproject sync + symmetriseReconstructions + maximization so disk I/O overlaps with M-step.
    if (vdam_prefetch_mode > 0 && use_async_pool && do_grad && !do_split_random_halves &&
        !do_auto_refine && random_seed != 0 && iter < nr_iter && !do_skip_maximization &&
        !has_converged && !grad_has_converged && grad_suspended_local_searches_iter <= 0)
    {
        const int next_iter = iter + 1;
        const bool next_is_grad_em = (nr_iter - next_iter < grad_em_iters);
        if (!next_is_grad_em)
        {
            long int next_subset = -1;
            if (next_iter < grad_ini_iter)
                next_subset = grad_ini_subset_size;
            else if (next_iter < grad_ini_iter + grad_inbetween_iter)
                next_subset = grad_ini_subset_size +
                              ROUND((RFLOAT(next_iter - grad_ini_iter) / RFLOAT(grad_inbetween_iter)) *
                                    (grad_fin_subset_size - grad_ini_subset_size));
            else
                next_subset = grad_fin_subset_size;

            const long int tot_parts = mydata.numberOfParticles();
            if ((nr_iter == next_iter && mymodel.nr_classes > 1) || next_subset >= tot_parts)
                next_subset = -1;

            const long int next_nr = (next_subset > 0) ? next_subset : tot_parts;
            const bool next_local_bucket_may_reorder =
                (next_nr > (long int)nr_pool) &&
                (mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI &&
                 mymodel.sigma2_rot > 0. && mymodel.sigma2_tilt > 0. && mymodel.sigma2_psi > 0.);
            if (next_nr > 0 && !next_local_bucket_may_reorder)
            {
                std::vector<long int> next_idx = e2_sorted_idx_guard.active ? e2_sorted_idx_guard.saved : mydata.sorted_idx;
                const bool next_doing_subset = (0 < next_subset && next_subset < tot_parts);
                if (next_doing_subset)
                {
                    std::mt19937 rng(random_seed + next_iter);
                    std::shuffle(next_idx.begin(), next_idx.end(), rng);
                    std::stable_sort(next_idx.begin(), next_idx.begin() + next_subset,
                        [&](long int a, long int b) {
                            return mydata.particles[a].optics_group < mydata.particles[b].optics_group;
                        });
                }
                const long int next_last0 = XMIPP_MIN(next_nr - 1, (long int)nr_pool - 1);
                const size_t n0 = (size_t)(next_last0 + 1);
                vdam_la.owner = this;
                vdam_la.target_iter = next_iter;
                vdam_la.pids.assign(next_idx.begin(), next_idx.begin() + (std::ptrdiff_t)n0);
                vdam_la.fns = resolvePoolFnsFromIdx(next_idx, 0, next_last0);
                vdam_la.armed = true;
                persistent_async_loader.submit(vdam_la.fns);
            }
        }
    }
    if (mydata.is_tomo && tomo_io_opt && !(vdam_la.armed && vdam_la.owner == this))
        persistent_async_loader.clearRecycle();

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
    if (do_gpu)
    {
        const auto vdam_t_bp0 = std::chrono::steady_clock::now();
        bool keep_bundles_alive = false;
#ifdef _CUDA_ENABLED
        if (persist_gpu_bundles && !accDataBundles.empty())
        {
            keep_bundles_alive = true;
            for (size_t i = 0; i < accDataBundles.size(); i++)
            {
                MlDeviceBundle *b = (MlDeviceBundle*)accDataBundles[i];
                if (b == NULL || b->allocator == NULL || !b->allocator->isDynamicMode())
                {
                    keep_bundles_alive = false;
                    break;
                }
            }
        }
#endif

        vdam_gpu_mstep_ingested_this_iter = false;
        vdam_host_bpref_downloaded_this_iter = false;
        bool need_host_bpref_download = true;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
        // Wave F-C: Ingest GPU backprojectors directly on GPU for GPU-resident VDAM M-step
        // (Works on ALL VDAM iterations including final iter == nr_iter before !keep_bundles_alive clears bundles!)
        if (!did_deep_joint_pps_this_iter && canUseVdamGpuMstepThisIter())
        {
            if (vdam_gpu_state == NULL)
                vdam_gpu_state = static_cast<void*>(new vdam_mstep::VdamGpuState());
            auto *st = static_cast<vdam_mstep::VdamGpuState*>(vdam_gpu_state);

            const int K = mymodel.nr_classes;
            const int n_bproj = 2 * K;
            std::vector<const RFLOAT*> h_iref(K);
            std::vector<const Complex*> h_ig1(n_bproj), h_ig2(K);
            for (int c = 0; c < K; c++)
            {
                h_iref[c] = MULTIDIM_ARRAY(mymodel.Iref[c]);
                h_ig2[c] = MULTIDIM_ARRAY(mymodel.Igrad2[c]);
            }
            for (int j = 0; j < n_bproj; j++)
                h_ig1[j] = MULTIDIM_ARRAY(mymodel.Igrad1[j]);

            const int ig_z = (int)ZSIZE(mymodel.Igrad1[0]);
            const int ig_y = (int)YSIZE(mymodel.Igrad1[0]);
            const int ig_x = (int)XSIZE(mymodel.Igrad1[0]);

            if (st->ensureInitializedFromHost(
                    mymodel.ref_dim, K, grad_pseudo_halfsets, mymodel.ori_size,
                    ig_z, ig_y, ig_x, gpuDevices,
                    h_iref, h_ig1, h_ig2, requested_free_gpu_memory))
            {
                std::vector<vdam_mstep::BackprojDeviceView> bp_views(accDataBundles.size());
                bool ptrs_ok = true;
                for (size_t i = 0; i < accDataBundles.size(); i++)
                {
                    MlDeviceBundle *b = (MlDeviceBundle*)accDataBundles[i];
                    if (b == NULL || (int)b->backprojectors.size() != n_bproj) { ptrs_ok = false; break; }
                    if (b->device_id >= 0)
                        HANDLE_ERROR(accGPUSetDevice(b->device_id));
                    b->syncAllBackprojects();
                    bp_views[i].device_id = b->device_id;
                    bp_views[i].d_real.resize(n_bproj);
                    bp_views[i].d_imag.resize(n_bproj);
                    bp_views[i].d_weight.resize(n_bproj);
                    for (int j = 0; j < n_bproj; j++)
                    {
                        if (b->backprojectors[j].isCompact())
                        {
                            if (mymodel.ref_dim == 3 && bpCompactMode() >= 1)
                            {
                                bp_views[i].setCompactFrom(j, b->backprojectors[j]);
                            }
                            else
                            {
                                ptrs_ok = false;
                                break;
                            }
                        }
                        b->backprojectors[j].flushInnerToMdl();
                        bp_views[i].d_real[j] = b->backprojectors[j].d_mdlReal;
                        bp_views[i].d_imag[j] = b->backprojectors[j].d_mdlImag;
                        bp_views[i].d_weight[j] = b->backprojectors[j].d_mdlWeight;
                        if (!bp_views[i].d_real[j] || !bp_views[i].d_imag[j] || !bp_views[i].d_weight[j])
                            ptrs_ok = false;
                    }
                    if (!ptrs_ok) break;
                }
                if (ptrs_ok)
                {
                    const auto &bp0 = wsum_model.BPref[0];
                    if (st->ingestBackprojectorsFromGpu(
                            bp_views, bp0.pad_size,
                            (int)ZSIZE(bp0.data), (int)YSIZE(bp0.data), (int)XSIZE(bp0.data),
                            (int)STARTINGZ(bp0.data), (int)STARTINGY(bp0.data)))
                    {
                        vdam_gpu_mstep_ingested_this_iter = true;
                        const bool need_verify = (vdam_mstep::vdamGpuMstepMode() == 2 && vdam_gpu_mstep_verify_count < 3);
                        need_host_bpref_download = need_verify;
                    }
                }
            }
        }
        // Invariant: if GPU-resident M-step will NOT run this iteration, flush any dirty GPU state to host immediately
        // so host maximization()/symmetriseReconstructions() NEVER sees stale Iref/Igrad1/Igrad2!
        if (!vdam_gpu_mstep_ingested_this_iter && vdam_gpu_state != NULL &&
            static_cast<vdam_mstep::VdamGpuState*>(vdam_gpu_state)->isDirtyHost())
        {
            releaseVdamGpuState(/*sync_first=*/true);
        }
#endif
        vdam_host_bpref_downloaded_this_iter = need_host_bpref_download;

        for (int i = 0; i < accDataBundles.size(); i ++)
        {
            MlDeviceBundle* b = ((MlDeviceBundle*)accDataBundles[i]);
            if (b != NULL && b->device_id >= 0)
                HANDLE_ERROR(accGPUSetDevice(b->device_id));
            if (!vdam_gpu_mstep_ingested_this_iter)
                b->syncAllBackprojects();

            if (!keep_bundles_alive)
            {
                for (int j = 0; j < b->projectors.size(); j++)
                    b->projectors[j].clear();
            }

            if (need_host_bpref_download)
            {
            struct PinnedStageGuard
            {
                XFLOAT *reals = NULL, *imags = NULL, *weights = NULL;
                unsigned long cap = 0;
                bool pinned = false;
                void release()
                {
                    if (pinned)
                    {
#ifdef _CUDA_ENABLED
                        if (reals)   cudaFreeHost(reals);
                        if (imags)   cudaFreeHost(imags);
                        if (weights) cudaFreeHost(weights);
#endif
                    }
                    else
                    {
                        delete [] reals;
                        delete [] imags;
                        delete [] weights;
                    }
                    reals = imags = weights = NULL;
                    cap = 0;
                    pinned = false;
                }
                void ensure(unsigned long s)
                {
                    if (s <= cap) return;
                    release();
#ifdef _CUDA_ENABLED
                    if (cudaHostAlloc((void **)&reals,   s * sizeof(XFLOAT), cudaHostAllocDefault) == cudaSuccess &&
                        cudaHostAlloc((void **)&imags,   s * sizeof(XFLOAT), cudaHostAllocDefault) == cudaSuccess &&
                        cudaHostAlloc((void **)&weights, s * sizeof(XFLOAT), cudaHostAllocDefault) == cudaSuccess)
                    {
                        pinned = true;
                    }
                    else
                    {
                        cudaGetLastError();
                        if (reals)   { cudaFreeHost(reals);   reals = NULL; }
                        if (imags)   { cudaFreeHost(imags);   imags = NULL; }
                        if (weights) { cudaFreeHost(weights); weights = NULL; }
                    }
#endif
                    if (!pinned)
                    {
                        reals   = new XFLOAT[s];
                        imags   = new XFLOAT[s];
                        weights = new XFLOAT[s];
                    }
                    cap = s;
                }
                ~PinnedStageGuard() { release(); }
            } stage;

            const bool overwrite_bpref = (i == 0 && bpref_needs_overwrite);
            for (int j = 0; j < b->backprojectors.size(); j++)
            {
                unsigned long s = wsum_model.BPref[j].data.nzyxdim;
                unsigned long dl_elems = (unsigned long)b->backprojectors[j].deviceVoxelCount();
                stage.ensure(dl_elems);

                b->backprojectors[j].getDeviceMdlData(stage.reals, stage.imags, stage.weights);

                Complex* dst_d = wsum_model.BPref[j].data.data;
                RFLOAT*  dst_w = wsum_model.BPref[j].weight.data;
                const XFLOAT *src_r = stage.reals, *src_i = stage.imags, *src_w = stage.weights;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                if (b->backprojectors[j].isCompact())
                {
                    if (bpCompactMode() == 2)
                    {
                        size_t bad_pad = 0;
                        if (!bpcompact::checkCompactPaddingZero(src_r, src_i, src_w, b->backprojectors[j].compactHostPlanes, bad_pad))
                            REPORT_ERROR("RELION_BP_COMPACT=2 Level B canary FAILED (non-MPI): non-zero compact padding voxels=" + std::to_string(bad_pad));
                    }
                    bpcompact::expandCompactToBPref(
                            src_r, src_i, src_w, dst_d, dst_w,
                            b->backprojectors[j].mdlX, b->backprojectors[j].mdlY, b->backprojectors[j].mdlZ,
                            b->backprojectors[j].compactHostPlanes, overwrite_bpref, nr_threads);
                    if (bpCompactMode() == 2)
                    {
                        size_t bad_out = 0;
                        if (!bpcompact::checkOutsideSupportZero(
                                dst_d, dst_w,
                                b->backprojectors[j].mdlX, b->backprojectors[j].mdlY, b->backprojectors[j].mdlZ,
                                b->backprojectors[j].compactHostPlanes, bad_out))
                            REPORT_ERROR("RELION_BP_COMPACT=2 Level B canary FAILED (non-MPI): non-zero outside-support voxels=" + std::to_string(bad_out));
                    }
                }
                else
#endif
                if (overwrite_bpref)
                {
                    #pragma omp parallel for schedule(static) num_threads(nr_threads) if(s > 131072)
                    for (unsigned long n = 0; n < s; n++)
                    {
                        dst_d[n].real = (RFLOAT) src_r[n];
                        dst_d[n].imag = (RFLOAT) src_i[n];
                        dst_w[n]      = (RFLOAT) src_w[n];
                    }
                }
                else
                {
                    #pragma omp parallel for schedule(static) num_threads(nr_threads) if(s > 131072)
                    for (unsigned long n = 0; n < s; n++)
                    {
                        dst_d[n].real += (RFLOAT) src_r[n];
                        dst_d[n].imag += (RFLOAT) src_i[n];
                        dst_w[n]      += (RFLOAT) src_w[n];
                    }
                }

                if (!keep_bundles_alive)
                    b->backprojectors[j].clear();
            }
            if (overwrite_bpref)
                bpref_needs_overwrite = false;
            stage.release();
            }
            else
            {
                bpref_needs_overwrite = false;
                if (!keep_bundles_alive)
                {
                    for (int j = 0; j < b->backprojectors.size(); j++)
                        b->backprojectors[j].clear();
                }
            }

            for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
                b->coarseProjectionPlans[j].clear();
        }

        if (bpref_needs_overwrite)
        {
            for (size_t j = 0; j < wsum_model.BPref.size(); j++)
            {
                wsum_model.BPref[j].data.initZeros();
                wsum_model.BPref[j].weight.initZeros();
            }
            bpref_needs_overwrite = false;
        }

        if (keep_bundles_alive)
        {
#ifdef _CUDA_ENABLED
            for (size_t j = 0; j < gpuOptimisers.size(); j++)
            {
                MlOptimiserCuda *opt = (MlOptimiserCuda*)gpuOptimisers[j];
                if (opt != NULL)
                    opt->releaseIterationCaches();
            }
            for (int i = 0; i < accDataBundles.size(); i++)
            {
                MlDeviceBundle *b = (MlDeviceBundle*)accDataBundles[i];
                if (b == NULL)
                    continue;
                if (b->device_id >= 0)
                    HANDLE_ERROR(accGPUSetDevice(b->device_id));
                b->clearSkipAlignCache();
                b->a2ReleaseCache();
                b->allocator->syncReadyEvents();
                b->allocator->freeReadyAllocs();
#if defined DEBUG_CUDA
                if (b->allocator->getNumberOfAllocs() != 0)
                {
                    printf("DEBUG_ERROR: Non-zero allocation count encountered in custom allocator between iterations.\n");
                    b->allocator->printState();
                    fflush(stdout);
                    CRITICAL(ERR_CANZ);
                }
#endif
                if (!do_grad || vdam_mstep::shouldTrimSlabsForVdam(b->device_id, false))
                    b->allocator->trimIdleSlabs();
            }
#endif
            if (g_vdam_timing.enabled)
                g_vdam_timing.bpref_xfer_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - vdam_t_bp0).count();
        }
        else
        {
            for (int i = 0; i < gpuOptimisers.size(); i ++)
            {
                MlOptimiserAccGPU *opt = (MlOptimiserAccGPU*) gpuOptimisers[i];
                if (opt != NULL && opt->device_id >= 0)
                    HANDLE_ERROR(accGPUSetDevice(opt->device_id));
                delete opt;
            }

            gpuOptimisers.clear();

            for (int i = 0; i < accDataBundles.size(); i ++)
            {
                MlDeviceBundle *b = (MlDeviceBundle*) accDataBundles[i];
                if (b == NULL)
                    continue;
                if (b->device_id >= 0)
                    HANDLE_ERROR(accGPUSetDevice(b->device_id));
#ifdef _CUDA_ENABLED
                b->clearSkipAlignCache();
                b->a2ReleaseCache();
#endif
                b->allocator->syncReadyEvents();
                b->allocator->freeReadyAllocs();

#if defined DEBUG_CUDA || defined DEBUG_HIP
                if (b->allocator->getNumberOfAllocs() != 0)
                {
                    printf("DEBUG_ERROR: Non-zero allocation count encountered in custom allocator between iterations.\n");
                    b->allocator->printState();
                    fflush(stdout);
                    CRITICAL(ERR_CANZ);
                }
#endif
            }

            for (int i = 0; i < accDataBundles.size(); i ++)
            {
                MlDeviceBundle *b = (MlDeviceBundle*) accDataBundles[i];
                if (b == NULL)
                    continue;
                if (b->device_id >= 0)
                    HANDLE_ERROR(accGPUSetDevice(b->device_id));
                delete b;
            }

            accDataBundles.clear();
            persist_gpu_bundles = false;
        }
    }
#endif
#ifdef _SYCL_ENABLED
	if (do_sycl)
	{
		for (int i = 0; i < accDataBundles.size(); i++)
		{
			MlSyclDataBundle *b = (MlSyclDataBundle*)accDataBundles[i];
			b->syncAllBackprojects();

			for (int j = 0; j < b->backprojectors.size(); j++)
			{
				unsigned long s = wsum_model.BPref[j].data.nzyxdim;
				deviceStream_t stream = b->backprojectors[j].stream;
				XFLOAT *reals = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));
				XFLOAT *imags = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));
				XFLOAT *weights = (XFLOAT*)(stream->syclMalloc(s * sizeof(XFLOAT), syclMallocType::host));

				b->backprojectors[j].getMdlData(reals, imags, weights);

				for (unsigned long n = 0; n < s; n++)
				{
					wsum_model.BPref[j].data.data[n].real += (RFLOAT) reals[n];
					wsum_model.BPref[j].data.data[n].imag += (RFLOAT) imags[n];
					wsum_model.BPref[j].weight.data[n] += (RFLOAT) weights[n];
				}

				stream->syclFree(reals);
				stream->syclFree(imags);
				stream->syclFree(weights);

				b->backprojectors[j].clear();
			}

			for (int j = 0; j < b->projectors.size(); j++)
				b->projectors[j].clear();

			for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
				b->coarseProjectionPlans[j].clear();
		}

		for (int i = 0; i < gpuOptimisers.size(); i++)
			delete (MlOptimiserSYCL*)gpuOptimisers[i];

		gpuOptimisers.clear();

		for (int i = 0; i < accDataBundles.size(); i++)
			delete (MlSyclDataBundle*)accDataBundles[i];

		accDataBundles.clear();
	}
#endif
#ifdef ALTCPU
    if (do_cpu)
    {
        MlDataBundle* b = (MlDataBundle*) accDataBundles[0];

        for (int j = 0; j < b->backprojectors.size(); j++)
        {
            unsigned long s = wsum_model.BPref[j].data.nzyxdim;
            XFLOAT *reals = NULL;
            XFLOAT *imags = NULL;
            XFLOAT *weights = NULL;

            b->backprojectors[j].getMdlDataPtrs(reals, imags, weights);

            for (unsigned long n = 0; n < s; n++)
            {
                wsum_model.BPref[j].data.data[n].real += (RFLOAT) reals[n];
                wsum_model.BPref[j].data.data[n].imag += (RFLOAT) imags[n];
                wsum_model.BPref[j].weight.data[n] += (RFLOAT) weights[n];
            }

            b->backprojectors[j].clear();
        }

        for (int j = 0; j < b->projectors.size(); j++)
            b->projectors[j].clear();

        for (int j = 0; j < b->coarseProjectionPlans.size(); j++)
            b->coarseProjectionPlans[j].clear();

        delete b;
        accDataBundles.clear();

        // Now clean up
        unsigned nr_classes = mymodel.nr_classes;
        for (int iclass = 0; iclass < nr_classes; iclass++)
        {
            delete [] mdlClassComplex[iclass];
        }
        free(mdlClassComplex);

        tbbCpuOptimiser.clear();
    }
#endif  // ALTCPU
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
    // Allow parallel FFTW execution to continue now that we are outside the parallel
    // portion of expectation
    FourierTransformer::setFftwPlanThreads(nr_threads);
#endif

    // Clean up some memory (including all body/overlap projectors for multi-body refinement)
    for (size_t iclass = 0; iclass < mymodel.PPref.size(); iclass++)
        mymodel.PPref[iclass].data.clear();

#ifdef DEBUG_EXP
    std::cerr << "Expectation: done " << std::endl;
#endif

}


void MlOptimiser::expectationSetup()
{
#ifdef DEBUG
    std::cerr << "Entering expectationSetup" << std::endl;
#endif

    // Reset the random perturbation for this sampling
    RandomStream rng(random_seed, RANDOM_SAMPLING, iter);
    sampling.resetRandomlyPerturbedSampling(rng);

    // Initialise Projectors and fill vector with power_spectra for all classes
    MultidimArray<RFLOAT> *my_fourier_mask = (XSIZE(helical_fourier_mask) > 0) ? &helical_fourier_mask : NULL;
    const MultidimArray<RFLOAT> *my_focused_mask = do_focused_mask ? &focused_mask : NULL;
    const Matrix1D<RFLOAT> *my_focused_com = (do_focused_mask && do_focused_center_pivot) ? &focused_com : NULL;
    gpu_direct_ppref_uploaded.clear();
    gpu_direct_ppref_all_bundles = false;
#if defined(_CUDA_ENABLED) && defined(RELION_CUDA_FLOAT2_TEX)
    const bool needs_host_ppref_this_iter =
        do_auto_refine || !do_grad || iter <= 1 || (iter % 10 == 0) || iter == nr_iter ||
        (iter == 1 && do_firstiter_cc) || do_always_cc ||
        (do_skip_align && do_skip_rotate) || do_only_sample_tilt;

    bool handled_direct_ppref = false;

    // Path 1 (Wave F-C): Direct projector compute + multi-GPU texture upload straight from GPU-resident VDAM d_Iref!
    if (vdam_gpu_state != NULL &&
        static_cast<vdam_mstep::VdamGpuState*>(vdam_gpu_state)->isActive() &&
        !needs_host_ppref_this_iter &&
        canUseVdamGpuMstepThisIter() &&
        my_fourier_mask == NULL &&
        std::getenv("RELION_NO_GPU_DIRECT_PPREF") == NULL)
    {
        auto *st = static_cast<vdam_mstep::VdamGpuState*>(vdam_gpu_state);
        const int K = mymodel.nr_classes;
        const int ori_sz = mymodel.ori_size;
        const int spec_sz = ori_sz / 2 + 1;
        const float pf_in = mymodel.PPref[0].padding_factor;
        int padoridim = ROUND(pf_in * ori_sz);
        padoridim += padoridim % 2;
        const double eff_pf = (double)((float)padoridim / (float)ori_sz);
        int r_max = (mymodel.current_size < 0) ? (ori_sz / 2) : (mymodel.current_size / 2);
        r_max = XMIPP_MIN(r_max, ori_sz / 2);
        const int pad_size = 2 * (ROUND(eff_pf * r_max) + 1) + 1;
        const int max_r2 = ROUND(r_max * eff_pf) * ROUND(r_max * eff_pf);
        const int min_ires = (strict_lowres_exp > 0) ? ROUND(mymodel.pixel_size * ori_sz / strict_lowres_exp) : -1;
        const int min_r2 = (min_ires > 0) ? (ROUND(min_ires * eff_pf) * ROUND(min_ires * eff_pf)) : -1;

        if (mymodel.ref_dim == 2 && (gpuDevices.size() == 1 || vdam_mstep::directPPrefMgpuMode() > 0))
        {
            std::vector<vdam_mstep::Projector2DDeviceView> dst_views(accDataBundles.size());
            bool prep_ok = true;
            for (size_t b = 0; b < accDataBundles.size(); b++)
            {
                MlDeviceBundle *bundle = (MlDeviceBundle*)accDataBundles[b];
                dst_views[b].device_id = bundle->device_id;
                if (!bundle->prepareProjectorTexturesForDirectUpload2D(
                        mymodel.current_size,
                        dst_views[b].tex2d_ptrs, dst_views[b].tex2d_pitches,
                        dst_views[b].layered_array, dst_views[b].xdim, dst_views[b].ydim))
                {
                    prep_ok = false;
                    break;
                }
            }
            if (prep_ok)
            {
                const double normfft = (mymodel.data_dim == 2) ? (eff_pf * eff_pf) : (eff_pf * eff_pf * ori_sz);
                std::vector<double> tau2_flat;
                if (st->computeAndUploadProjectors2D(
                        mymodel.current_size, padoridim, pad_size, eff_pf, normfft,
                        max_r2, min_r2, mymodel.PPref[0].interpolator, mymodel.PPref[0].r_min_nn,
                        !fix_tau, dst_views, tau2_flat, requested_free_gpu_memory))
                {
                    for (int c = 0; c < K; c++)
                    {
                        mymodel.PPref[c].padding_factor = (float)eff_pf;
                        mymodel.PPref[c].r_max = r_max;
                        mymodel.PPref[c].pad_size = pad_size;
                        mymodel.PPref[c].data.clear();
                        mymodel.PPref[c].data.setDimensions(pad_size / 2 + 1, pad_size, 1, 1);
                        mymodel.PPref[c].data.setXmippOrigin();
                        mymodel.PPref[c].data.xinit = 0;
                        if (!fix_tau)
                        {
                            mymodel.tau2_class[c].resize(spec_sz);
                            for (int s = 0; s < spec_sz; s++)
                                DIRECT_A1D_ELEM(mymodel.tau2_class[c], s) = tau2_flat[(size_t)c * spec_sz + s];
                        }
                    }
                    for (size_t b = 0; b < accDataBundles.size(); b++)
                        ((MlDeviceBundle*)accDataBundles[b])->a2ReleaseCache();
                    gpu_direct_ppref_uploaded.assign((size_t)K, true);
                    gpu_direct_ppref_all_bundles = true;
                    handled_direct_ppref = true;

                    if (vdam_mstep::directPPrefMgpuMode() == 2 && accDataBundles.size() > 1 && vdam_direct_ppref_verify_count < 3)
                    {
                        syncVdamGpuStateToHost(/*include_grads=*/false);
                        std::vector<float> rb0, rb1;
                        if (!vdam_mstep::readback2DTexturePitched(dst_views[0].device_id, dst_views[0].tex2d_ptrs[0],
                                                                  dst_views[0].tex2d_pitches[0], dst_views[0].xdim, dst_views[0].ydim, rb0) ||
                            !vdam_mstep::readback2DTexturePitched(dst_views[1].device_id, dst_views[1].tex2d_ptrs[0],
                                                                  dst_views[1].tex2d_pitches[0], dst_views[1].xdim, dst_views[1].ydim, rb1))
                            REPORT_ERROR("DIRECT_PPREF_MGPU=2 (2D): failed texture readback.");
                        size_t bit_mismatches = 0;
                        for (size_t idx = 0; idx < rb0.size(); idx++)
                        {
                            uint32_t u0, u1;
                            std::memcpy(&u0, &rb0[idx], 4);
                            std::memcpy(&u1, &rb1[idx], 4);
                            if (u0 != u1) bit_mismatches++;
                        }
                        Projector ref_proj(ori_sz, mymodel.PPref[0].interpolator, pf_in, mymodel.PPref[0].r_min_nn, mymodel.data_dim);
                        MultidimArray<RFLOAT> dummy_ps;
                        ref_proj.computeFourierTransformMap(mymodel.Iref[0], dummy_ps, mymodel.current_size, 1, true, true, min_ires, NULL, false);
                        double num = 0.0, den = 0.0;
                        const size_t n_el = MULTIDIM_SIZE(ref_proj.data);
                        const Complex *rc = MULTIDIM_ARRAY(ref_proj.data);
                        for (size_t idx = 0; idx < n_el; idx++)
                        {
                            const double dr = (double)rb1[2 * idx + 0] - (double)(float)rc[idx].real;
                            const double di = (double)rb1[2 * idx + 1] - (double)(float)rc[idx].imag;
                            num += dr * dr + di * di;
                            den += (double)(float)rc[idx].real * (double)(float)rc[idx].real +
                                   (double)(float)rc[idx].imag * (double)(float)rc[idx].imag;
                        }
                        const double rel_err = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
                        std::cout << "[DIRECT_PPREF_MGPU=2] iter=" << iter << " class=0 (2D gpu-resident) gpu1_vs_gpu0_bit_mismatches="
                                  << bit_mismatches << " gpu1_vs_host_rel_err=" << rel_err
                                  << ((bit_mismatches == 0 && rel_err < 1e-5) ? " PASS" : " FAIL") << std::endl;
                        if (bit_mismatches != 0 || rel_err >= 1e-5)
                            REPORT_ERROR("DIRECT_PPREF_MGPU=2 (2D) verification failed!");
                        vdam_direct_ppref_verify_count++;
                    }
                }
            }
        }
        else if (mymodel.ref_dim == 3 && (gpuDevices.size() == 1 || vdam_mstep::directPPrefMgpuMode() > 0))
        {
            std::vector<vdam_mstep::Projector3DDeviceView> dst_views(accDataBundles.size());
            bool prep_ok = true;
            for (size_t b = 0; b < accDataBundles.size(); b++)
            {
                MlDeviceBundle *bundle = (MlDeviceBundle*)accDataBundles[b];
                dst_views[b].device_id = bundle->device_id;
                bundle->prepareProjectorTexturesForDirectUpload(mymodel.current_size, dst_views[b].tex3d_arrays);
                dst_views[b].xdim = pad_size / 2 + 1;
                dst_views[b].ydim = pad_size;
                dst_views[b].zdim = pad_size;
                if ((int)dst_views[b].tex3d_arrays.size() != K) { prep_ok = false; break; }
                for (int c = 0; c < K; c++)
                    if (dst_views[b].tex3d_arrays[c] == NULL) prep_ok = false;
            }
            if (prep_ok)
            {
                const double normfft = (mymodel.data_dim == 3)
                    ? (eff_pf * eff_pf * eff_pf)
                    : (eff_pf * eff_pf * eff_pf * ori_sz);
                std::vector<double> tau2_flat;
                if (st->computeAndUploadProjectors3D(
                        mymodel.current_size, padoridim, pad_size, eff_pf, normfft,
                        max_r2, min_r2, mymodel.PPref[0].interpolator, mymodel.PPref[0].r_min_nn,
                        !fix_tau, dst_views, tau2_flat, requested_free_gpu_memory))
                {
                    for (int c = 0; c < K; c++)
                    {
                        mymodel.PPref[c].padding_factor = (float)eff_pf;
                        mymodel.PPref[c].r_max = r_max;
                        mymodel.PPref[c].pad_size = pad_size;
                        mymodel.PPref[c].data.clear();
                        mymodel.PPref[c].data.setDimensions(pad_size / 2 + 1, pad_size, pad_size, 1);
                        mymodel.PPref[c].data.setXmippOrigin();
                        mymodel.PPref[c].data.xinit = 0;
                        if (!fix_tau)
                        {
                            mymodel.tau2_class[c].resize(spec_sz);
                            for (int s = 0; s < spec_sz; s++)
                                DIRECT_A1D_ELEM(mymodel.tau2_class[c], s) = tau2_flat[(size_t)c * spec_sz + s];
                        }
                    }
                    for (size_t b = 0; b < accDataBundles.size(); b++)
                        ((MlDeviceBundle*)accDataBundles[b])->a2ReleaseCache();
                    gpu_direct_ppref_uploaded.assign((size_t)K, true);
                    gpu_direct_ppref_all_bundles = true;
                    handled_direct_ppref = true;

                    // RELION_DIRECT_PPREF_MGPU=2 verification on multi-GPU
                    if (vdam_mstep::directPPrefMgpuMode() == 2 && accDataBundles.size() > 1 && vdam_direct_ppref_verify_count < 3)
                    {
                        syncVdamGpuStateToHost(/*include_grads=*/false);
                        std::vector<float> rb0, rb1;
                        if (!vdam_mstep::readback3DTextureArray(dst_views[0].device_id, dst_views[0].tex3d_arrays[0],
                                                                pad_size / 2 + 1, pad_size, pad_size, rb0) ||
                            !vdam_mstep::readback3DTextureArray(dst_views[1].device_id, dst_views[1].tex3d_arrays[0],
                                                                pad_size / 2 + 1, pad_size, pad_size, rb1))
                            REPORT_ERROR("DIRECT_PPREF_MGPU=2: failed texture readback.");
                        size_t bit_mismatches = 0;
                        for (size_t idx = 0; idx < rb0.size(); idx++)
                        {
                            uint32_t u0, u1;
                            std::memcpy(&u0, &rb0[idx], 4);
                            std::memcpy(&u1, &rb1[idx], 4);
                            if (u0 != u1) bit_mismatches++;
                        }
                        Projector ref_proj(ori_sz, mymodel.PPref[0].interpolator, pf_in, mymodel.PPref[0].r_min_nn, mymodel.data_dim);
                        MultidimArray<RFLOAT> dummy_ps;
                        ref_proj.computeFourierTransformMap(mymodel.Iref[0], dummy_ps, mymodel.current_size, nr_threads, true, true, min_ires, NULL, false);
                        double num = 0.0, den = 0.0;
                        const size_t n_el = MULTIDIM_SIZE(ref_proj.data);
                        const Complex *rc = MULTIDIM_ARRAY(ref_proj.data);
                        for (size_t idx = 0; idx < n_el; idx++)
                        {
                            const double dr = (double)rb1[2 * idx + 0] - (double)(float)rc[idx].real;
                            const double di = (double)rb1[2 * idx + 1] - (double)(float)rc[idx].imag;
                            num += dr * dr + di * di;
                            den += (double)(float)rc[idx].real * (double)(float)rc[idx].real +
                                   (double)(float)rc[idx].imag * (double)(float)rc[idx].imag;
                        }
                        const double rel_err = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
                        std::cout << "[DIRECT_PPREF_MGPU=2] iter=" << iter << " class=0 (gpu-resident) gpu1_vs_gpu0_bit_mismatches="
                                  << bit_mismatches << " gpu1_vs_host_rel_err=" << rel_err
                                  << ((bit_mismatches == 0 && rel_err < 1e-5) ? " PASS" : " FAIL") << std::endl;
                        if (bit_mismatches != 0 || rel_err >= 1e-5)
                            REPORT_ERROR("DIRECT_PPREF_MGPU=2 verification failed!");
                        vdam_direct_ppref_verify_count++;
                    }
                }
            }
        }
    }

    if (!handled_direct_ppref)
    {
        // Ensure host mymodel.Iref is fresh if GPU-resident state is dirty (e.g. iter%10==0 accuracy estimation)
        if (vdam_gpu_state != NULL && static_cast<vdam_mstep::VdamGpuState*>(vdam_gpu_state)->isDirtyHost())
            syncVdamGpuStateToHost(/*include_grads=*/false);

        const bool allow_mgpu_direct = (gpuDevices.size() == 1 || vdam_mstep::directPPrefMgpuMode() > 0);
        const bool use_gpu_direct_ppref =
            (do_gpu &&
             mymodel.ref_dim == 3 &&
             !is_mpi_run &&
             mymodel.nr_bodies == 1 &&
             !gpuDevices.empty() &&
             accDataBundles.size() == gpuDevices.size() &&
             allow_mgpu_direct &&
             !needs_host_ppref_this_iter &&
             std::getenv("RELION_NO_GPU_DIRECT_PPREF") == NULL);
        if (use_gpu_direct_ppref)
        {
            const size_t n_bundles = accDataBundles.size();
            std::vector<std::vector<void*>> dst_tex_per_bundle(n_bundles);
            for (size_t b = 0; b < n_bundles; b++)
            {
                MlDeviceBundle *bundle = (MlDeviceBundle*)accDataBundles[b];
                bundle->prepareProjectorTexturesForDirectUpload(mymodel.current_size, dst_tex_per_bundle[b]);
            }
            const size_t n_ppref = dst_tex_per_bundle[0].size();
            std::vector<void*> dst_tex_owner(n_ppref, NULL);
            for (size_t c = 0; c < n_ppref; c++)
                dst_tex_owner[c] = dst_tex_per_bundle[c % n_bundles][c];

            const std::vector<int> *gdevs = (n_bundles > 1) ? &gpuDevices : NULL;
            mymodel.setFourierTransformMaps(!fix_tau, nr_threads, strict_lowres_exp, my_fourier_mask,
                                            &dst_tex_owner, &gpu_direct_ppref_uploaded, gdevs,
                                            my_focused_mask, my_focused_com);

            bool all_bcast_ok = true;
            if (n_bundles > 1)
            {
                for (size_t c = 0; c < n_ppref; c++)
                {
                    if (c >= gpu_direct_ppref_uploaded.size() || !gpu_direct_ppref_uploaded[c])
                        continue;
                    const size_t owner = c % n_bundles;
                    std::vector<int> dst_devs;
                    std::vector<void*> dst_arrs;
                    for (size_t b = 0; b < n_bundles; b++)
                    {
                        if (b == owner) continue;
                        dst_devs.push_back(gpuDevices[b]);
                        dst_arrs.push_back(dst_tex_per_bundle[b][c]);
                    }
                    if (!vdam_mstep::broadcast3DTextureArray(
                            gpuDevices[owner], dst_tex_per_bundle[owner][c],
                            dst_devs, dst_arrs,
                            (int)mymodel.PPref[c].data.xdim,
                            (int)mymodel.PPref[c].data.ydim,
                            (int)mymodel.PPref[c].data.zdim))
                    {
                        all_bcast_ok = false;
                        gpu_direct_ppref_uploaded[c] = false;
                    }
                }
            }
            for (size_t b = 0; b < n_bundles; b++)
                ((MlDeviceBundle*)accDataBundles[b])->a2ReleaseCache();
            gpu_direct_ppref_all_bundles = all_bcast_ok;

            if (!all_bcast_ok)
            {
                // Recompute any failed classes on host so uploadProjectors succeeds cleanly
                gpu_direct_ppref_uploaded.clear();
                gpu_direct_ppref_all_bundles = false;
                mymodel.setFourierTransformMaps(!fix_tau, nr_threads, strict_lowres_exp, my_fourier_mask,
                                                NULL, NULL, gdevs, my_focused_mask, my_focused_com);
            }
            else if (vdam_mstep::directPPrefMgpuMode() == 2 && n_bundles > 1 && vdam_direct_ppref_verify_count < 3 &&
                     !gpu_direct_ppref_uploaded.empty() && gpu_direct_ppref_uploaded[0])
            {
                const int xd = (int)mymodel.PPref[0].data.xdim;
                const int yd = (int)mymodel.PPref[0].data.ydim;
                const int zd = (int)mymodel.PPref[0].data.zdim;
                std::vector<float> rb0, rb1;
                if (!vdam_mstep::readback3DTextureArray(gpuDevices[0], dst_tex_per_bundle[0][0], xd, yd, zd, rb0) ||
                    !vdam_mstep::readback3DTextureArray(gpuDevices[1], dst_tex_per_bundle[1][0], xd, yd, zd, rb1))
                    REPORT_ERROR("DIRECT_PPREF_MGPU=2: failed texture readback.");
                size_t bit_mismatches = 0;
                for (size_t idx = 0; idx < rb0.size(); idx++)
                {
                    uint32_t u0, u1;
                    std::memcpy(&u0, &rb0[idx], 4);
                    std::memcpy(&u1, &rb1[idx], 4);
                    if (u0 != u1) bit_mismatches++;
                }
                if (do_focused_mask)
                {
                    std::cout << "[DIRECT_PPREF_MGPU=2] iter=" << iter << " class=0 (host->mgpu, focused_mask) gpu1_vs_gpu0_bit_mismatches="
                              << bit_mismatches << ((bit_mismatches == 0) ? " PASS" : " FAIL") << std::endl;
                    if (bit_mismatches != 0)
                        REPORT_ERROR("DIRECT_PPREF_MGPU=2 verification failed!");
                }
                else
                {
                    const int min_ires = (strict_lowres_exp > 0) ? ROUND(mymodel.pixel_size * mymodel.ori_size / strict_lowres_exp) : -1;
                    Projector ref_proj(mymodel.ori_size, mymodel.PPref[0].interpolator, mymodel.PPref[0].padding_factor, mymodel.PPref[0].r_min_nn, mymodel.data_dim);
                    MultidimArray<RFLOAT> dummy_ps;
                    ref_proj.computeFourierTransformMap(mymodel.Iref[0], dummy_ps, mymodel.current_size, nr_threads, true, true, min_ires, my_fourier_mask, false);
                    double num = 0.0, den = 0.0;
                    const size_t n_el = MULTIDIM_SIZE(ref_proj.data);
                    const Complex *rc = MULTIDIM_ARRAY(ref_proj.data);
                    for (size_t idx = 0; idx < n_el; idx++)
                    {
                        const double dr = (double)rb1[2 * idx + 0] - (double)(float)rc[idx].real;
                        const double di = (double)rb1[2 * idx + 1] - (double)(float)rc[idx].imag;
                        num += dr * dr + di * di;
                        den += (double)(float)rc[idx].real * (double)(float)rc[idx].real +
                               (double)(float)rc[idx].imag * (double)(float)rc[idx].imag;
                    }
                    const double rel_err = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
                    std::cout << "[DIRECT_PPREF_MGPU=2] iter=" << iter << " class=0 (host->mgpu) gpu1_vs_gpu0_bit_mismatches="
                              << bit_mismatches << " gpu1_vs_host_rel_err=" << rel_err
                              << ((bit_mismatches == 0 && rel_err < 1e-5) ? " PASS" : " FAIL") << std::endl;
                    if (bit_mismatches != 0 || rel_err >= 1e-5)
                        REPORT_ERROR("DIRECT_PPREF_MGPU=2 verification failed!");
                }
                vdam_direct_ppref_verify_count++;
            }
        }
        else
        {
            const std::vector<int> *gdevs = (do_gpu && !is_mpi_run && gpuDevices.size() > 1) ? &gpuDevices : NULL;
            mymodel.setFourierTransformMaps(!fix_tau, nr_threads, strict_lowres_exp, my_fourier_mask,
                                            NULL, NULL, gdevs,
                                            my_focused_mask, my_focused_com);
        }
    }
#else
    {
        const std::vector<int> *gdevs = (do_gpu && !is_mpi_run && gpuDevices.size() > 1) ? &gpuDevices : NULL;
        mymodel.setFourierTransformMaps(!fix_tau, nr_threads, strict_lowres_exp, my_fourier_mask,
                                        NULL, NULL, gdevs,
                                        my_focused_mask, my_focused_com);
    }
#endif

    // Initialise all weighted sums to zero
    // Wave 14B (D2): On pure GPU non-skip_align paths, GPU bundle 0 overwrites BPref on download,
    // so skip zeroing multi-GB host BPref arrays up front (guarded with bpref_needs_overwrite).
    static const bool d2_bpref_skip_zero = []() {
        const char *sp = std::getenv("RELION_STOCK_PARITY");
        if (sp && *sp && std::atoi(sp) != 0) return false;
        const char *e = std::getenv("RELION_BPREF_SKIP_ZERO");
        return !(e && *e && std::atoi(e) == 0);
    }();
    const bool skip_bpref_zero = d2_bpref_skip_zero && do_gpu &&
        !do_skip_align && !do_gpu_skip_align && !do_sycl && !do_cpu && !gpuDevices.empty();
    wsum_model.initZeros(skip_bpref_zero);
    bpref_needs_overwrite = skip_bpref_zero;

    // Ensure per-thread FFTW transformers are sized without copying existing plan handles
    if ((int)exp_thread_transformers.size() != nr_threads)
    {
        exp_thread_transformers.clear();
        exp_thread_transformers.resize(nr_threads);
    }

    // Reset per-iteration CPU skip-align self-check counters
    cpu_sa_bp_checked_this_iter = false;
    cpu_sa_fused_diff_checks.store(0, std::memory_order_relaxed);
    cpu_sa_fused_wsum_checks.store(0, std::memory_order_relaxed);
    cpu_sa_prep_mnoise_checks.store(0, std::memory_order_relaxed);
    cpu_sa_prep_shift_checks.store(0, std::memory_order_relaxed);

    // Precompute per-optics-group logsigma2_per_image and remapped sqrt(sigma2_fudge * sigma2_noise) ONCE per iteration
    const int n_og = mydata.numberOfOpticsGroups();
    cached_logsigma2_per_image.assign(n_og, 0.);
    cached_remapped_sigma_noise.resize(n_og);
    for (int og = 0; og < n_og; og++)
    {
        const int my_img_sz = mydata.getOpticsImageSize(og);
        const RFLOAT my_pix_sz = mydata.getOpticsPixelSize(og);
        const RFLOAT remap_fine = (mymodel.ori_size * mymodel.pixel_size) / (my_img_sz * my_pix_sz);
        RFLOAT ls2 = 0.;
        if (og < (int)Mresol_fine.size() && og < (int)mymodel.sigma2_noise.size())
        {
            const int sig_sz = XSIZE(mymodel.sigma2_noise[og]);
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[og])
            {
                const int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[og], n);
                const int ires_remapped = ROUND(remap_fine * ires);
                if (ires > 0 && ires_remapped < sig_sz)
                    ls2 += log(2. * PI * DIRECT_A1D_ELEM(mymodel.sigma2_noise[og], ires_remapped));
            }
        }
        cached_logsigma2_per_image[og] = ls2;

        if (og < (int)mymodel.sigma2_noise.size())
        {
            const int half_sz = my_img_sz / 2 + 1;
            cached_remapped_sigma_noise[og].initZeros(half_sz);
            const RFLOAT remap_img = (my_img_sz * my_pix_sz) / (mymodel.ori_size * mymodel.pixel_size);
            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.sigma2_noise[og])
            {
                const int i_remap = ROUND(remap_img * i);
                if (i_remap >= 0 && i_remap < half_sz)
                    DIRECT_A1D_ELEM(cached_remapped_sigma_noise[og], i_remap) = sqrt(sigma2_fudge * DIRECT_A1D_ELEM(mymodel.sigma2_noise[og], i));
            }
        }
    }
}

// I85 (adapted from genisvalentin/relion): cache per-optics-group inverse-noise grids for an E-step.
// RELION_I85_NOISE_GRID: 0 = off, 1 = on (default), 2 = compare against legacy at each use.
static int i85NoiseGridMode()
{
    static const int mode = [] {
        const char *env = std::getenv("RELION_I85_NOISE_GRID");
        return !env || !*env ? 1 : std::atoi(env);
    }();
    return mode;
}

void MlOptimiser::ThreadWsumAccum::reset(const MlWsumModel &wsum_model)
{
    active = false;
    has_stmulti = false;
    const size_t n_og = wsum_model.sigma2_noise.size();
    sigma2_noise.resize(n_og);
    sumw_ctf2.resize(n_og);
    sumw_stMulti.resize(n_og);
    for (size_t g = 0; g < n_og; g++)
    {
        sigma2_noise[g].initZeros(wsum_model.sigma2_noise[g]);
        sumw_ctf2[g].initZeros(wsum_model.sumw_ctf2[g]);
        sumw_stMulti[g].initZeros(wsum_model.sumw_stMulti[g]);
    }
    sumw_group.assign(wsum_model.sumw_group.size(), (RFLOAT)0.);
    wsum_signal_product.assign(wsum_model.wsum_signal_product.size(), (RFLOAT)0.);
    wsum_reference_power.assign(wsum_model.wsum_reference_power.size(), (RFLOAT)0.);
    pdf_class.assign(wsum_model.pdf_class.size(), (RFLOAT)0.);
    prior_offsetx_class.assign(wsum_model.pdf_class.size(), (RFLOAT)0.);
    prior_offsety_class.assign(wsum_model.pdf_class.size(), (RFLOAT)0.);
    sigma2_offset = (RFLOAT)0.;
    avg_norm_correction = (RFLOAT)0.;
    LL = (RFLOAT)0.;
    ave_Pmax = (RFLOAT)0.;
}

void MlOptimiser::ThreadWsumAccum::mergeInto(
        MlWsumModel &wsum_model,
        bool do_scale_correction,
        bool do_norm_correction,
        int nr_bodies,
        int ref_dim) const
{
    if (!active)
        return;
    const size_t n_og = sigma2_noise.size();
    for (size_t g = 0; g < n_og; g++)
    {
        const long int nsz = (long int)XSIZE(wsum_model.sigma2_noise[g]);
        for (long int i = 0; i < nsz; i++)
        {
            DIRECT_A1D_ELEM(wsum_model.sigma2_noise[g], i) += DIRECT_A1D_ELEM(sigma2_noise[g], i);
            DIRECT_A1D_ELEM(wsum_model.sumw_ctf2[g], i) += DIRECT_A1D_ELEM(sumw_ctf2[g], i);
            if (has_stmulti)
                DIRECT_A1D_ELEM(wsum_model.sumw_stMulti[g], i) += DIRECT_A1D_ELEM(sumw_stMulti[g], i);
        }
        wsum_model.sumw_group[g] += sumw_group[g];
    }
    if (do_scale_correction)
    {
        for (size_t g = 0; g < wsum_signal_product.size(); g++)
        {
            wsum_model.wsum_signal_product[g] += wsum_signal_product[g];
            wsum_model.wsum_reference_power[g] += wsum_reference_power[g];
        }
    }
    for (size_t c = 0; c < pdf_class.size(); c++)
    {
        wsum_model.pdf_class[c] += pdf_class[c];
        if (ref_dim == 2)
        {
            XX(wsum_model.prior_offset_class[c]) += prior_offsetx_class[c];
            YY(wsum_model.prior_offset_class[c]) += prior_offsety_class[c];
        }
    }
    wsum_model.sigma2_offset += sigma2_offset;
    if (do_norm_correction && nr_bodies == 1)
        wsum_model.avg_norm_correction += avg_norm_correction;
    wsum_model.LL += LL;
    wsum_model.ave_Pmax += ave_Pmax;
}

void MlOptimiser::ThreadExpWorkspace::clear()
{
    exp_Fimg.clear();
    exp_Fimg_nomask.clear();
    exp_local_Fimgs_shifted.clear();
    exp_local_Fimgs_shifted_nomask.clear();
    exp_Fctf.clear();
    exp_local_Fctf.clear();
    exp_power_imgs.clear();
    exp_pointer_dir_nonzeroprior.clear();
    exp_pointer_psi_nonzeroprior.clear();
    exp_directions_prior.clear();
    exp_psi_prior.clear();
    exp_local_sqrtXi2.clear();
    exp_highres_Xi2_img.clear();
    exp_Mweight.clear();
    exp_STMulti.clear();
    exp_local_Minvsigma2.clear();
    exp_Mcoarse_significant.clear();
    local_cache_valid = false;
    nomask_shifted_valid = false;
}

void MlOptimiser::i85PrepareNoiseGrids()
{
    i85_noise_grids.clear();
    i85_noise_bytes = i85_noise_count = 0;
    i85_noise_used.store(false, std::memory_order_relaxed);
    if (cpu_sa::isStockParityEnabled())
        return;
    if (i85NoiseGridMode() <= 0 || (!do_gpu && cpu_sa::prepMode() == 0) ||
        mymodel.nr_bodies != 1 || do_helical_refine || do_always_cc || (iter == 1 && do_firstiter_cc))
        return;
    // On GPU path keep existing 2D non-tomo scope; on CPU enable SPA, STA Mode A, and STA Mode B
    if (do_gpu && (mymodel.data_dim != 2 || mydata.is_tomo))
        return;

    constexpr size_t budget = 64u * 1024u * 1024u;
    const size_t groups = Mresol_coarse.size();
    try
    {
        i85_noise_grids.resize(2 * groups);
        for (size_t g = 0; g < groups; ++g)
        {
            const auto &sigma = mymodel.sigma2_noise[g];
            const RFLOAT remap = (mymodel.ori_size * mymodel.pixel_size) /
                    (mydata.getOpticsImageSize(g) * mydata.getOpticsPixelSize(g));
            for (size_t kind = 0; kind < 2; ++kind)
            {
                if (kind == 1 && image_coarse_size[g] == image_current_size[g])
                    continue;
                const auto &map = kind == 0 ? Mresol_coarse[g] : Mresol_fine[g];
                if (!map.data || NZYXSIZE(map) == 0 || NZYXSIZE(map) > (budget - i85_noise_bytes) / sizeof(RFLOAT))
                    continue;
                auto &grid = i85_noise_grids[2 * g + kind];
                grid.assign(NZYXSIZE(map), (RFLOAT)0.0);
                for (size_t n = 0; n < grid.size(); ++n)
                {
                    const int ires = map.data[n];
                    const int shell = ROUND(remap * ires);
                    if (ires > 0 && shell >= 0 && shell < XSIZE(sigma))
                        grid[n] = 1. / (sigma2_fudge * sigma.data[shell]);
                }
                i85_noise_bytes += grid.size() * sizeof(RFLOAT);
                ++i85_noise_count;
            }
        }
    }
    catch (const std::bad_alloc &)
    {
        i85_noise_grids.clear();
        i85_noise_bytes = i85_noise_count = 0;
    }
}

void MlOptimiser::i85FinishNoiseGrids(int rank)
{
    (void)rank;
    i85_noise_grids.clear();
    i85_noise_bytes = i85_noise_count = 0;
    cpu_sa_exp_workspaces.clear();
    cpu_sa_wsum_accum.clear();
    cpu_sa_bpref_ctx.clear();
}

void MlOptimiser::expectationSetupCheckMemory(int myverb)
{
    i85PrepareNoiseGrids();

    std::vector<int> pointer_dir_nonzeroprior, pointer_psi_nonzeroprior;
    std::vector<RFLOAT> directions_prior, psi_prior;
    if (mymodel.orientational_prior_mode != NOPRIOR)
    {
        // First select one random direction and psi-angle for selectOrientationsWithNonZeroPriorProbability
        // This is to get an idea how many non-zero probabilities there will be
        RFLOAT ran_rot, ran_tilt, ran_psi;
        if (mymodel.nr_bodies > 1)
        {
            ran_rot = ran_psi = 0.;
            ran_tilt = 90.;
        }
        else
        {
            RandomStream rng(random_seed, RANDOM_MEMORY, 0);
            int randir = rng.next() % sampling.NrDirections();
            int ranpsi = rng.next() % sampling.NrPsiSamplings();
            sampling.getDirection(randir, ran_rot, ran_tilt);
            sampling.getPsiAngle(ranpsi, ran_psi);
        }
        // Calculate local searches for these angles
        // Jun04,2015 - Shaoda & Sjors, bimodal psi searches for helices
        if (do_helical_refine && mymodel.ref_dim == 3)
        {
            bool do_auto_refine_local_searches = (do_auto_refine || do_auto_sampling) && (sampling.healpix_order >= autosampling_hporder_local_searches);
            bool do_classification_local_searches = (!do_auto_refine) && (mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI)
                    && (mymodel.sigma2_rot > 0.) && (mymodel.sigma2_tilt > 0.) && (mymodel.sigma2_psi > 0.);
            bool do_local_angular_searches = (do_auto_refine_local_searches) || (do_classification_local_searches);
            sampling.selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction(ran_rot, ran_tilt, ran_psi,
                                    sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                    pointer_dir_nonzeroprior, directions_prior, pointer_psi_nonzeroprior, psi_prior,
                                    do_local_angular_searches);
        }
        else if (mymodel.nr_bodies > 1)
        {
            sampling.selectOrientationsWithNonZeroPriorProbability(ran_rot, ran_tilt, ran_psi,
                                    sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                    pointer_dir_nonzeroprior, directions_prior, pointer_psi_nonzeroprior, psi_prior,
                                    false, 3., mymodel.sigma_tilt_bodies[0], mymodel.sigma_psi_bodies[0]);
        }
        else
        {
            sampling.selectOrientationsWithNonZeroPriorProbability(ran_rot, ran_tilt, ran_psi,
                                    sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                    pointer_dir_nonzeroprior, directions_prior, pointer_psi_nonzeroprior, psi_prior,
                                    ((do_bimodal_psi) && (mymodel.sigma2_psi > 0.)) );
        }
    }


    if (myverb > 0)
    {
        // Calculate number of sampled hidden variables:
        int nr_ang_steps = CEIL(PI * particle_diameter * mymodel.current_resolution);
        RFLOAT myresol_angstep = 360. / nr_ang_steps;
        std::cout << " CurrentResolution= " << 1./mymodel.current_resolution << " Angstroms, which requires orientationSampling of at least "<< myresol_angstep
                   <<" degrees for a particle of diameter "<< particle_diameter << " Angstroms"<< std::endl;
        for (int oversampling = 0; oversampling <= adaptive_oversampling; oversampling++)
        {
            std::cout << " Oversampling= " << oversampling << " NrHiddenVariableSamplingPoints= " << mymodel.nr_classes * sampling.NrSamplingPoints(oversampling, &pointer_dir_nonzeroprior, &pointer_psi_nonzeroprior) << std::endl;
            if (sampling.fn_sym_relax != "")
                std::cout<<"Relaxing symmetry to "<<sampling.fn_sym_relax<<std::endl;
            int nr_orient = (do_only_sample_tilt) ? sampling.NrDirections(oversampling, &pointer_dir_nonzeroprior) : sampling.NrDirections(oversampling, &pointer_dir_nonzeroprior) * sampling.NrPsiSamplings(oversampling, &pointer_psi_nonzeroprior);
            if (do_skip_rotate || do_skip_align)
                nr_orient = 1;
            std::cout << " OrientationalSampling= " << sampling.getAngularSampling(oversampling) << " NrOrientations= "<< nr_orient <<std::endl;
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                std::cout << " TranslationalSamplingAlongHelicalAxis= " << sampling.getHelicalTranslationalSampling(oversampling) << std::flush;
            int nr_trans = (do_skip_align) ? 1 : sampling.NrTranslationalSamplings(oversampling);
            std::cout << " TranslationalSampling= " << sampling.getTranslationalSampling(oversampling)
                    << " NrTranslations= " << nr_trans << std::endl;
            std::cout << "=============================" << std::endl;
        }
    }


    if (myverb > 1)
    {
        // Check whether things will fit into memory
        // Each RFLOAT takes 8 bytes, and their are mymodel.nr_classes references, express in Gb
        RFLOAT Gb = sizeof(RFLOAT) / (1024. * 1024. * 1024.);
        // A. Calculate approximate size of the reference maps
        // Forward projector has complex data, backprojector has complex data and real weight
        RFLOAT mem_references = Gb * mymodel.nr_classes * (2 * MULTIDIM_SIZE((mymodel.PPref[0]).data) + 3 * MULTIDIM_SIZE((wsum_model.BPref[0]).data));
        // B. Weight vectors
        RFLOAT mem_pool = Gb * mymodel.nr_classes * sampling.NrSamplingPoints(adaptive_oversampling,
                &pointer_dir_nonzeroprior, &pointer_psi_nonzeroprior);
        // C. The original image data
        int nr_pix = (mymodel.data_dim == 2) ? mymodel.current_size * mymodel.current_size : mymodel.current_size * mymodel.current_size * mymodel.current_size;
        mem_pool += Gb * nr_pix;
        if (!do_shifts_onthefly)
        {
            // D. All precalculated shifted images as well (both masked and unmasked)
            mem_pool += Gb * nr_pix * 2 * sampling.NrTranslationalSamplings(adaptive_oversampling);
        }
        // Estimate the rest of the program at 0.1 Gb?
        RFLOAT mem_rest = 0.1; // This one does NOT scale with nr_pool
        // Use tabulated sine and cosine values instead for 2D helical segments / 3D helical sub-tomogram averaging with on-the-fly shifts
        if ( (do_shifts_onthefly) && (!((do_helical_refine) && (!ignore_helical_symmetry))) )
        {
            // E. Store all AB-matrices
            mem_rest += Gb * nr_pix * sampling.NrTranslationalSamplings(adaptive_oversampling);
        }

        RFLOAT total_mem_Gb_exp = mem_references + nr_pool * mem_pool + mem_rest;
        // Each reconstruction has to store 1 extra complex array (Fconv) and 4 extra RFLOAT arrays (Fweight, Fnewweight. vol_out and Mconv in convoluteBlobRealSpace),
        // in adddition to the RFLOAT weight-array and the complex data-array of the BPref
        // That makes a total of 2*2 + 5 = 9 * a RFLOAT array of size BPref
        RFLOAT total_mem_Gb_max = Gb * 9 * MULTIDIM_SIZE((wsum_model.BPref[0]).data);

        std::cout << " Estimated memory for expectation  step > " << total_mem_Gb_exp << " Gb."<<std::endl;
        std::cout << " Estimated memory for maximization step > " << total_mem_Gb_max << " Gb."<<std::endl;
    }

#ifdef DEBUG
    std::cerr << "Leaving expectationSetup" << std::endl;
#endif

}

bool MlOptimiser::canRunGpuSkipAlignThisIter() const
{
#ifdef _CUDA_ENABLED
    return do_gpu_skip_align && do_gpu &&
           !accDataBundles.empty() && !gpuOptimisers.empty() &&
           !do_grad && !do_som &&
           !(iter == 1 && do_firstiter_cc) &&
           !(has_converged && do_use_reconstruct_images) &&
           adaptive_oversampling == 0;
#else
    return false;
#endif
}

void MlOptimiser::expectationSomeParticles(long int my_first_part_id, long int my_last_part_id)
{

#ifdef TIMING
    timer.tic(TIMING_ESP);
#endif

//#define DEBUG_EXPSOME
#ifdef DEBUG_EXPSOME
    std::cerr << "Entering expectationSomeParticles..." << std::endl;
#endif

    // Use global variables for thread visibility (before there were local ones for similar call in MPI version!)
    exp_my_first_part_id = my_first_part_id;
    exp_my_last_part_id = my_last_part_id;

    // Make sure random division is always the same with the same seed
    if (do_generate_seeds && ((do_firstiter_cc && iter == 2) || (!do_firstiter_cc && iter == 1)) )
    {
        // calculate the random class for these SomeParticles
        exp_random_class_some_particles.clear();
        if (!do_som) {
            for (long int part_id = my_first_part_id; part_id <= my_last_part_id; part_id++) {
                int random_class = RandomStream(random_seed, RANDOM_CLASS, part_id).next() % mymodel.nr_classes;
                exp_random_class_some_particles.push_back(random_class);
            }
        }
        else {
            std::vector<unsigned> nodes = mymodel.som.get_all_nodes();
            for (long int part_id = my_first_part_id; part_id <= my_last_part_id; part_id++) {
                int random_node = RandomStream(random_seed, RANDOM_CLASS, part_id).next() % nodes.size();
                exp_random_class_some_particles.push_back(nodes[random_node]);
            }
        }
    }

    // Pre-split newline-delimited filename strings once per pool (O(N) instead of O(N^2))
    const long int n_pool_parts = my_last_part_id - my_first_part_id + 1;
    auto splitLines = [n_pool_parts](const std::string &src, std::vector<FileName> &dst)
    {
        dst.clear();
        if (src.empty()) return;
        dst.reserve((size_t)n_pool_parts);
        size_t pos = 0;
        const size_t len = src.size();
        while (pos <= len)
        {
            size_t nl = src.find('\n', pos);
            if (nl == std::string::npos)
            {
                if (pos < len)
                    dst.emplace_back(src.substr(pos));
                break;
            }
            dst.emplace_back(src.substr(pos, nl - pos));
            pos = nl + 1;
        }
    };
    splitLines(exp_fn_img, exp_fn_img_vec);
    splitLines(exp_fn_ctf, exp_fn_ctf_vec);
    splitLines(exp_fn_recimg, exp_fn_recimg_vec);

    // Always consume preloaded flag immediately so exceptions cannot leave stale state
    const bool imgs_already_preloaded = exp_imgs_preloaded;
    exp_imgs_preloaded = false;
    const bool need_load_pool_imgs = (do_parallel_disc_io && !do_preread_images && mymodel.data_dim != 3)
        && !(imgs_already_preloaded && exp_imgs.size() == (size_t)n_pool_parts);

    std::vector<FileName> pool_resolved_fns;
    if (need_load_pool_imgs)
        pool_resolved_fns.reserve((size_t)n_pool_parts);
    else if (!imgs_already_preloaded)
        exp_imgs.clear();

    // Store total number of particle images in this bunch of SomeParticles, and set translations and orientations for skip_align/rotate
    int metadata_offset = 0;
    for (long int part_id_sorted = my_first_part_id; part_id_sorted <= my_last_part_id; part_id_sorted++, metadata_offset++)
    {

        long int part_id = mydata.sorted_idx[part_id_sorted];

        // If skipping alignment or rotations, then store the old translation and orientation for each particle
        // If we do local angular searches, get the previously assigned angles to center the prior
        bool do_clear = (part_id_sorted == my_first_part_id);
        if (do_skip_align || do_skip_rotate)
        {
            // Also set the rotations
            RFLOAT old_rot, old_tilt, old_psi;
            old_rot = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
            old_tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
            old_psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
            sampling.addOneOrientation(old_rot, old_tilt, old_psi, do_clear);
        }
        else if (do_only_sample_tilt)
        {
            if (do_clear) // only clear psi_angles for the first particle, as one psi-angle is stored for each particle!
                sampling.psi_angles.clear();
            RFLOAT old_psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
            sampling.psi_angles.push_back(old_psi);
        }
        if (do_skip_align)
        {
            // Rounded translations will be applied to the image upon reading,
            // set the unique translation in the sampling object to the fractional difference
            RFLOAT my_old_offset_x, my_old_offset_y, my_old_offset_z;
            RFLOAT rounded_offset_x, rounded_offset_y, rounded_offset_z;
            RFLOAT rot_deg, tilt_deg, psi_deg;
            RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);
            my_old_offset_x = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF);
            my_old_offset_y = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF);

            if (do_focused_center_pivot)
            {
                RFLOAT pcom_x = 0., pcom_y = 0.;
                computeFocusedComShift2D(
                    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT),
                    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT),
                    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI),
                    my_pixel_size, pcom_x, pcom_y);
                my_old_offset_x -= pcom_x;
                my_old_offset_y -= pcom_y;
            }

            // For for 2Dstacks in STA, there is no ROUNDING!!!
            if (mydata.is_tomo)
            {
                rounded_offset_x = rounded_offset_y = rounded_offset_z = 0.;
            }
            else
            {
                rounded_offset_x = my_old_offset_x - ROUND(my_old_offset_x);
                rounded_offset_y = my_old_offset_y - ROUND(my_old_offset_y);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                {
                    my_old_offset_z = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF);
                    rounded_offset_z = my_old_offset_z - ROUND(my_old_offset_z);
                }
            }

            if (do_helical_refine)
            {
                rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
            }

            sampling.addOneTranslation(rounded_offset_x * my_pixel_size, rounded_offset_y * my_pixel_size, rounded_offset_z * my_pixel_size,
                    do_clear, (do_helical_refine) && (!ignore_helical_symmetry), rot_deg, tilt_deg, psi_deg); // clear for first particle
        }

        if (need_load_pool_imgs)
        {
            FileName fn_img;
            bool on_scratch = mydata.isLazyScratchEnabled()
                ? mydata.ensureParticleCachedOnScratch(part_id, fn_img)
                : mydata.getImageNameOnScratch(part_id, fn_img);
            if (!on_scratch)
            {
                if (metadata_offset < (int)exp_fn_img_vec.size())
                {
                    fn_img = exp_fn_img_vec[metadata_offset];
                }
                else
                {
                    std::istringstream split(exp_fn_img);
                    for (int i = 0; i <= metadata_offset; i++)
                        getline(split, fn_img);
                }
            }
            pool_resolved_fns.push_back(std::move(fn_img));
        }

    } //end loop over part_id

    if (need_load_pool_imgs)
    {
        PoolPrefetch::loadPoolImagesFast(pool_resolved_fns, exp_imgs, &mrcs_fd_cache);
    }


#ifdef DEBUG_EXPSOME
    std::cerr << " exp_my_first_part_id= " << exp_my_first_part_id << " exp_my_last_part_id= " << exp_my_last_part_id << std::endl;
#endif
#ifdef _CUDA_ENABLED
    if (canRunGpuSkipAlignThisIter())
    {
        cudaExpectationSomeParticlesSkipAlign(this, my_first_part_id, my_last_part_id);
    }
    else
#endif
    if (!do_cpu)
    {
        const int exp_omp_thr = (do_gpu && !gpuOptimisers.empty())
            ? std::min<int>(nr_threads, (int)gpuOptimisers.size())
            : nr_threads;
        // GPU and traditional CPU case - use RELION's built-in task manager to
        // process multiple particles at once
        const size_t n_tasks = (size_t)(my_last_part_id - my_first_part_id + 1);
        size_t chunk_sz = 1;
        if (do_skip_align && (!do_gpu || do_gpu_skip_align) && exp_omp_thr > 0)
        {
            chunk_sz = std::min<size_t>(8, std::max<size_t>(1, n_tasks / (size_t)(exp_omp_thr * 4)));
        }
#if defined(_CUDA_ENABLED) && defined(RELION_A2_BATCH_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
        else if (do_gpu && !do_skip_align && !do_skip_rotate && !do_only_sample_tilt &&
                 mymodel.ref_dim == 3 && mymodel.data_dim == 2 && mymodel.nr_bodies == 1 &&
                 !mydata.is_tomo && !do_helical_refine &&
#ifdef RELION_PPS_EXP
                 !shouldUseDeepJointPPS() &&
#endif
                 exp_omp_thr > 0)
        {
            const long coarse_pixels_min = getCoarsePixelsMin();
            int target_batch = 1;
            bool is_local_or_e1 = false;
            if (mymodel.orientational_prior_mode == NOPRIOR)
            {
                static const int a2_batch_env = [] {
                    const char *e = std::getenv("RELION_A2_BATCH");
                    return (e && *e) ? std::atoi(e) : 8;
                }();
                target_batch = a2_batch_env;
                is_local_or_e1 = false;
            }
            else if (e2::mode() > 0 &&
                     (e2::mode() == 2 || coarse_pixels_min <= e2::maxP()) &&
                     mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI &&
                     mymodel.sigma2_rot > 0. && mymodel.sigma2_tilt > 0. && mymodel.sigma2_psi > 0. &&
                     !sampling.isRelax && sampling.healpix_order >= 3 &&
                     !((iter == 1 && do_firstiter_cc) || do_always_cc))
            {
                target_batch = e2::batchSize();
                is_local_or_e1 = true;
            }
            else
            {
                static const bool e1_on = [] {
                    const char *e = std::getenv("RELION_E1_BATCH_FINE");
                    return (e && *e) ? (std::atoi(e) != 0) : true;
                }();
                long e1_max_p = e2::e1MaxStandaloneP(-1);
                if (!accDataBundles.empty())
                {
                    long min_cap = std::numeric_limits<long>::max();
                    for (size_t bi = 0; bi < accDataBundles.size(); bi++)
                    {
                        MlDeviceBundle *b = (MlDeviceBundle*)accDataBundles[bi];
                        if (b != NULL)
                        {
                            const long c = e2::e1MaxStandaloneP(b->device_id);
                            if (c < min_cap) min_cap = c;
                        }
                    }
                    if (min_cap < std::numeric_limits<long>::max())
                        e1_max_p = min_cap;
                }
                if (e1_on && coarse_pixels_min <= e1_max_p &&
                    adaptive_oversampling > 0 && adaptive_fraction < 1.0 &&
                    !is_som_iter && !((iter == 1 && do_firstiter_cc) || do_always_cc))
                {
                    target_batch = e2::batchSize();
                    is_local_or_e1 = true;
                }
            }
            // Match a2::effectiveBatchSize() 3-tier runtime free-VRAM admission so block formation matches doBlock().
            if (target_batch > 1 && !accDataBundles.empty())
            {
                int min_tier = 2;
                bool found_alloc = false;
                for (size_t bi = 0; bi < accDataBundles.size(); bi++)
                {
                    MlDeviceBundle *b = (MlDeviceBundle*)accDataBundles[bi];
                    if (b != NULL && b->allocator != NULL)
                    {
                        found_alloc = true;
                        const int t = b->allocator->getVramAdmissionTier();
                        if (t < min_tier) min_tier = t;
                    }
                }
                if (found_alloc)
                {
                    if (min_tier >= 2)
                        target_batch = 1;
                    else if (min_tier == 1)
                        target_batch = std::min(target_batch, is_local_or_e1 ? 8 : 4);
                }
            }
            if (target_batch > 1)
            {
                size_t per_thr = (n_tasks + (size_t)exp_omp_thr - 1) / (size_t)exp_omp_thr;
                chunk_sz = std::min<size_t>((size_t)target_batch, std::max<size_t>(1, per_thr));
            }
        }
        else if (getVdamPipeOptMode() > 0 && do_gpu && !do_skip_align && !do_skip_rotate && !do_only_sample_tilt &&
                 mymodel.ref_dim == 2 && mymodel.data_dim == 2 && mymodel.nr_bodies == 1 &&
                 !mydata.is_tomo && !do_helical_refine && exp_omp_thr > 0)
        {
            static const int a2_2d_mode_env = [] {
                const char *e = std::getenv("RELION_A2_2D");
                return (e && *e) ? std::atoi(e) : 1;
            }();
            static const int a2_2d_batch_env = [] {
                const char *e = std::getenv("RELION_A2_2D_BATCH");
                int v = (e && *e) ? std::atoi(e) : 16;
                return (v < 2) ? 2 : ((v > 32) ? 32 : v);
            }();
            int target_2d = (a2_2d_mode_env > 0) ? a2_2d_batch_env : 1;
            if (target_2d > 1 && !accDataBundles.empty())
            {
                int max_tier = 0;
                for (size_t bi = 0; bi < accDataBundles.size(); bi++)
                {
                    MlDeviceBundle *b = (MlDeviceBundle*)accDataBundles[bi];
                    if (b != NULL && b->allocator != NULL)
                    {
                        const int t = b->allocator->getVramAdmissionTier();
                        if (t > max_tier) max_tier = t;
                    }
                }
                if (max_tier >= 2)
                    target_2d = 1;
                else if (max_tier == 1)
                    target_2d = std::min(target_2d, 8);
            }
            if (target_2d > 1)
            {
                size_t per_thr = (n_tasks + (size_t)exp_omp_thr - 1) / (size_t)exp_omp_thr;
                chunk_sz = std::min<size_t>((size_t)target_2d, std::max<size_t>(1, per_thr));
            }
        }
#endif
        exp_ipart_ThreadTaskDistributor->resize(n_tasks, chunk_sz);
        exp_ipart_ThreadTaskDistributor->reset();

        const bool use_ws_pool = (!do_gpu && !do_cpu && cpu_sa::prepMode() > 0 && exp_omp_thr > 0);
        if (use_ws_pool && (int)cpu_sa_exp_workspaces.size() != exp_omp_thr)
            cpu_sa_exp_workspaces.resize((size_t)exp_omp_thr);

        const int bp_mode = cpu_sa::bpMode();
        const bool want_hybrid_bp = (bp_mode > 0 && do_skip_align && !do_gpu && !do_cpu &&
                                     !do_skip_maximization && !do_grad && !do_helical_refine &&
                                     mymodel.nr_bodies == 1 && mymodel.ref_dim == 3 &&
                                     mymodel.interpolator == TRILINEAR && exp_omp_thr > 0);

        auto runPoolParallel = [&](bool enable_hybrid_bp, bool force_stock_bp)
        {
            cpu_sa_hybrid_bp_active = enable_hybrid_bp;
            cpu_sa_bp_force_stock = force_stock_bp;
            if (enable_hybrid_bp)
            {
                cpu_sa_bpref_ctx.prepare(exp_omp_thr, (int)wsum_model.BPref.size(), wsum_model.BPref);
                cpu_sa_wsum_accum.resize((size_t)exp_omp_thr);
                for (int t = 0; t < exp_omp_thr; t++)
                    cpu_sa_wsum_accum[t].reset(wsum_model);
            }
            exp_ipart_ThreadTaskDistributor->reset();
            #pragma omp parallel for num_threads(exp_omp_thr)
            for (int thread_id = 0; thread_id < exp_omp_thr; thread_id++)
                globalThreadExpectationSomeParticles(this, thread_id);
            if (enable_hybrid_bp)
            {
                cpu_sa_bpref_ctx.mergeAllCores(wsum_model.BPref);
                for (int t = 0; t < exp_omp_thr; t++)
                {
                    cpu_sa_wsum_accum[t].mergeInto(
                        wsum_model, do_scale_correction, do_norm_correction,
                        mymodel.nr_bodies, mymodel.ref_dim);
                }
            }
            cpu_sa_hybrid_bp_active = false;
            cpu_sa_bp_force_stock = false;
        };

        if (want_hybrid_bp && bp_mode == 2 && !cpu_sa_bp_checked_this_iter && threadException == NULL)
        {
            // Snapshot pre-pool state for live self-check vs stock locked backprojection path
            const size_t n_bp = wsum_model.BPref.size();
            std::vector<MultidimArray<Complex> > snap_data(n_bp);
            std::vector<MultidimArray<RFLOAT> > snap_weight(n_bp);
            for (size_t c = 0; c < n_bp; c++)
            {
                snap_data[c] = wsum_model.BPref[c].data;
                snap_weight[c] = wsum_model.BPref[c].weight;
            }
            const std::vector<MultidimArray<RFLOAT> > snap_s2 = wsum_model.sigma2_noise;
            const std::vector<MultidimArray<RFLOAT> > snap_ctf2 = wsum_model.sumw_ctf2;
            const std::vector<MultidimArray<RFLOAT> > snap_stm = wsum_model.sumw_stMulti;
            const std::vector<RFLOAT> snap_swg = wsum_model.sumw_group;
            const std::vector<RFLOAT> snap_sp = wsum_model.wsum_signal_product;
            const std::vector<RFLOAT> snap_rp = wsum_model.wsum_reference_power;
            const std::vector<RFLOAT> snap_pdf = wsum_model.pdf_class;
            const RFLOAT snap_s2off = wsum_model.sigma2_offset;
            const RFLOAT snap_norm = wsum_model.avg_norm_correction;
            const RFLOAT snap_ll = wsum_model.LL;
            const RFLOAT snap_pmax = wsum_model.ave_Pmax;
            const MultidimArray<RFLOAT> snap_meta = exp_metadata;

            // Run hybrid CPU-SA2 path
            runPoolParallel(true, false);

            if (threadException == NULL)
            {
                std::vector<MultidimArray<Complex> > hyb_data(n_bp);
                std::vector<MultidimArray<RFLOAT> > hyb_weight(n_bp);
                for (size_t c = 0; c < n_bp; c++)
                {
                    hyb_data[c] = wsum_model.BPref[c].data;
                    hyb_weight[c] = wsum_model.BPref[c].weight;
                    wsum_model.BPref[c].data = snap_data[c];
                    wsum_model.BPref[c].weight = snap_weight[c];
                }
                const std::vector<MultidimArray<RFLOAT> > hyb_s2 = wsum_model.sigma2_noise;
                const std::vector<MultidimArray<RFLOAT> > hyb_ctf2 = wsum_model.sumw_ctf2;
                const std::vector<MultidimArray<RFLOAT> > hyb_stm = wsum_model.sumw_stMulti;
                const std::vector<RFLOAT> hyb_swg = wsum_model.sumw_group;
                const std::vector<RFLOAT> hyb_sp = wsum_model.wsum_signal_product;
                const std::vector<RFLOAT> hyb_rp = wsum_model.wsum_reference_power;
                const std::vector<RFLOAT> hyb_pdf = wsum_model.pdf_class;
                const RFLOAT hyb_s2off = wsum_model.sigma2_offset;
                const RFLOAT hyb_norm = wsum_model.avg_norm_correction;
                const RFLOAT hyb_ll = wsum_model.LL;
                const RFLOAT hyb_pmax = wsum_model.ave_Pmax;
                const MultidimArray<RFLOAT> hyb_meta = exp_metadata;

                wsum_model.sigma2_noise = snap_s2;
                wsum_model.sumw_ctf2 = snap_ctf2;
                wsum_model.sumw_stMulti = snap_stm;
                wsum_model.sumw_group = snap_swg;
                wsum_model.wsum_signal_product = snap_sp;
                wsum_model.wsum_reference_power = snap_rp;
                wsum_model.pdf_class = snap_pdf;
                wsum_model.sigma2_offset = snap_s2off;
                wsum_model.avg_norm_correction = snap_norm;
                wsum_model.LL = snap_ll;
                wsum_model.ave_Pmax = snap_pmax;
                exp_metadata = snap_meta;

                // Run stock locked path on identical pool
                runPoolParallel(false, true);

                if (threadException == NULL)
                {
                    double max_bp_rel = 0.0;
                    for (size_t c = 0; c < n_bp; c++)
                    {
                        const long int nsz = (long int)MULTIDIM_SIZE(wsum_model.BPref[c].data);
                        const Complex *hd = MULTIDIM_ARRAY(hyb_data[c]);
                        const Complex *sd = MULTIDIM_ARRAY(wsum_model.BPref[c].data);
                        const RFLOAT *hw = MULTIDIM_ARRAY(hyb_weight[c]);
                        const RFLOAT *sw = MULTIDIM_ARRAY(wsum_model.BPref[c].weight);
                        double num_d = 0.0, den_d = 0.0, num_w = 0.0, den_w = 0.0;
                        for (long int n = 0; n < nsz; n++)
                        {
                            const double dr = (double)hd[n].real - (double)sd[n].real;
                            const double di = (double)hd[n].imag - (double)sd[n].imag;
                            const double dw = (double)hw[n] - (double)sw[n];
                            if (!std::isfinite(dr) || !std::isfinite(di) || !std::isfinite(dw))
                                REPORT_ERROR("RELION_CPU_SKIP_ALIGN_BP=2 self-check FAILED: non-finite BPref voxel");
                            num_d += dr * dr + di * di;
                            den_d += (double)sd[n].real * (double)sd[n].real + (double)sd[n].imag * (double)sd[n].imag;
                            num_w += dw * dw;
                            den_w += (double)sw[n] * (double)sw[n];
                        }
                        const double rd = std::sqrt(num_d) / std::max(std::sqrt(den_d), 1e-12);
                        const double rw = std::sqrt(num_w) / std::max(std::sqrt(den_w), 1e-12);
                        max_bp_rel = std::max(max_bp_rel, std::max(rd, rw));
                    }

                    auto relDiff = [](double a, double b) -> double {
                        if (!std::isfinite(a) || !std::isfinite(b))
                            REPORT_ERROR("RELION_CPU_SKIP_ALIGN_BP=2 self-check FAILED: non-finite wsum scalar");
                        return std::fabs(a - b) / std::max(1.0, std::fabs(b));
                    };
                    double max_ws_rel = 0.0;
                    max_ws_rel = std::max(max_ws_rel, relDiff((double)hyb_ll, (double)wsum_model.LL));
                    max_ws_rel = std::max(max_ws_rel, relDiff((double)hyb_pmax, (double)wsum_model.ave_Pmax));
                    max_ws_rel = std::max(max_ws_rel, relDiff((double)hyb_s2off, (double)wsum_model.sigma2_offset));
                    max_ws_rel = std::max(max_ws_rel, relDiff((double)hyb_norm, (double)wsum_model.avg_norm_correction));
                    for (size_t c = 0; c < hyb_pdf.size(); c++)
                        max_ws_rel = std::max(max_ws_rel, relDiff((double)hyb_pdf[c], (double)wsum_model.pdf_class[c]));
                    for (size_t g = 0; g < hyb_s2.size(); g++)
                    {
                        for (long int i = 0; i < XSIZE(hyb_s2[g]); i++)
                            max_ws_rel = std::max(max_ws_rel, relDiff((double)DIRECT_A1D_ELEM(hyb_s2[g], i), (double)DIRECT_A1D_ELEM(wsum_model.sigma2_noise[g], i)));
                    }
                    for (size_t g = 0; g < hyb_ctf2.size(); g++)
                    {
                        for (long int i = 0; i < XSIZE(hyb_ctf2[g]); i++)
                            max_ws_rel = std::max(max_ws_rel, relDiff((double)DIRECT_A1D_ELEM(hyb_ctf2[g], i), (double)DIRECT_A1D_ELEM(wsum_model.sumw_ctf2[g], i)));
                    }
                    for (size_t g = 0; g < hyb_stm.size(); g++)
                    {
                        for (long int i = 0; i < XSIZE(hyb_stm[g]); i++)
                            max_ws_rel = std::max(max_ws_rel, relDiff((double)DIRECT_A1D_ELEM(hyb_stm[g], i), (double)DIRECT_A1D_ELEM(wsum_model.sumw_stMulti[g], i)));
                    }
                    for (size_t g = 0; g < hyb_swg.size(); g++)
                        max_ws_rel = std::max(max_ws_rel, relDiff((double)hyb_swg[g], (double)wsum_model.sumw_group[g]));
                    for (size_t g = 0; g < hyb_sp.size(); g++)
                        max_ws_rel = std::max(max_ws_rel, relDiff((double)hyb_sp[g], (double)wsum_model.wsum_signal_product[g]));
                    for (size_t g = 0; g < hyb_rp.size(); g++)
                        max_ws_rel = std::max(max_ws_rel, relDiff((double)hyb_rp[g], (double)wsum_model.wsum_reference_power[g]));

#ifdef RELION_SINGLE_PRECISION
                    const double tol = 1e-4;
#else
                    const double tol = 1e-10;
#endif
                    if (max_bp_rel > tol || max_ws_rel > tol)
                    {
                        REPORT_ERROR("RELION_CPU_SKIP_ALIGN_BP=2 self-check FAILED: max_bp_rel=" +
                                     std::to_string(max_bp_rel) + " max_ws_rel=" + std::to_string(max_ws_rel));
                    }
                    std::cout << " [RELION_CPU_SKIP_ALIGN_BP=2] PASS (iter=" << iter
                              << ", max_bp_rel=" << max_bp_rel << ", max_ws_rel=" << max_ws_rel << ")" << std::endl;

                    // Restore hybrid results
                    for (size_t c = 0; c < n_bp; c++)
                    {
                        wsum_model.BPref[c].data = hyb_data[c];
                        wsum_model.BPref[c].weight = hyb_weight[c];
                    }
                    wsum_model.sigma2_noise = hyb_s2;
                    wsum_model.sumw_ctf2 = hyb_ctf2;
                    wsum_model.sumw_stMulti = hyb_stm;
                    wsum_model.sumw_group = hyb_swg;
                    wsum_model.wsum_signal_product = hyb_sp;
                    wsum_model.wsum_reference_power = hyb_rp;
                    wsum_model.pdf_class = hyb_pdf;
                    wsum_model.sigma2_offset = hyb_s2off;
                    wsum_model.avg_norm_correction = hyb_norm;
                    wsum_model.LL = hyb_ll;
                    wsum_model.ave_Pmax = hyb_pmax;
                    exp_metadata = hyb_meta;
                    cpu_sa_bp_checked_this_iter = true;
                }
            }
        }
        else
        {
            runPoolParallel(want_hybrid_bp, false);
        }
    }
#ifdef ALTCPU
    else
    {
        // "New" CPU case - use TBB's tasking system to process multiple
        // particles in parallel.  Like the GPU implementation, the lower-
        // level parallelism is implemented by compiler vectorization
        // (roughly equivalent to GPU "threads").
        std::atomic<int> tCount(0);

        // Set the size of the TBB thread pool for these particles
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, nr_threads);
        // process all passed particles in parallel
        //for(unsigned long i=my_first_part_id; i<=my_last_part_id; i++) {
        tbb::parallel_for(my_first_part_id, my_last_part_id+1, [&](long int i) {
            CpuOptimiserType::reference ref = tbbCpuOptimiser.local();
            MlOptimiserCpu *cpuOptimiser = (MlOptimiserCpu *)ref;
            if(cpuOptimiser == NULL) {
                cpuOptimiser = new MlOptimiserCpu(this, (MlDataBundle*)accDataBundles[0], "cpu_optimiser");
                cpuOptimiser->resetData();
                ref = cpuOptimiser;

                cpuOptimiser->thread_id = tCount.fetch_add(1);
            }  // cpuOptimiser == NULL

            cpuOptimiser->expectationOneParticle(i, cpuOptimiser->thread_id);
        });
        //}
    }  // do_cpu
#endif  // ifdef ALTCPU

    if (threadException != NULL)
        throw *threadException;

#ifdef _CUDA_ENABLED
    if (do_gpu)
    {
        for (size_t i = 0; i < accDataBundles.size(); i++)
        {
            MlDeviceBundle *b = (MlDeviceBundle*) accDataBundles[i];
            if (b != NULL && b->allocator != NULL)
                b->allocator->pollMemoryPressure();
        }
    }
#endif

#ifdef TIMING
    timer.toc(TIMING_ESP);
#endif


}


void MlOptimiser::doThreadExpectationSomeParticles(int thread_id)
{

#ifdef TIMING
    // Only time one thread
    if (thread_id == 0)
        timer.tic(TIMING_ESP_THR);
#endif

    size_t first_ipart = 0, last_ipart = 0;
    while (exp_ipart_ThreadTaskDistributor->getTasks(first_ipart, last_ipart))
    {
//#define DEBUG_EXPSOMETHR
#ifdef DEBUG_EXPSOMETHR
        omp_set_lock(&global_mutex);
        std::cerr << " thread_id= " << thread_id << " first_ipart= " << first_ipart << " last_ipart= " << last_ipart << std::endl;
        std::cerr << " exp_my_first_part_id= " << exp_my_first_part_id << " exp_my_last_part_id= " << exp_my_last_part_id << std::endl;
        omp_unset_lock(&global_mutex);
#endif

        for (long int ipart = first_ipart; ipart <= last_ipart; ipart++)
        {
#ifdef TIMING
            // Only time one thread
            if (thread_id == 0)
                timer.tic(TIMING_ESP_ONEPART);
            else if (thread_id == nr_threads -1)
                timer.tic(TIMING_ESP_ONEPARTN);
#endif
            expectationOneParticle(exp_my_first_part_id + ipart, thread_id);

#ifdef TIMING
            // Only time one thread
            if (thread_id == 0)
                timer.toc(TIMING_ESP_ONEPART);
            else if (thread_id == nr_threads -1)
                timer.toc(TIMING_ESP_ONEPARTN);
#endif

        }
    }

#ifdef TIMING
    // Only time one thread
    if (thread_id == 0)
        timer.toc(TIMING_ESP_THR);
#endif

}


void MlOptimiser::expectationOneParticle(long int part_id_sorted, int thread_id)
{
#ifdef TIMING
    if (part_id_sorted == exp_my_first_part_id)
        timer.tic(TIMING_ESP_INI);
#endif

    long int part_id = mydata.sorted_idx[part_id_sorted];

    // In the first iteration, multiple seeds will be generated
    // A single random class is selected for each pool of images, and one does not marginalise over the orientations
    // A single random class is selected for each pool of images, and one does not marginalise over the orientations
    // The optimal orientation is based on signal-product (rather than the signal-intensity sensitive Gaussian)
    // If do_firstiter_cc, then first perform a single iteration with K=1 and cross-correlation criteria, afterwards

    // Decide which classes to integrate over (for random class assignment in 1st iteration)
    int exp_iclass_min = 0;
    int exp_iclass_max = mymodel.nr_classes - 1;
    // low-pass filter again and generate the seeds
    if (do_generate_seeds)
    {
        if (do_firstiter_cc && iter == 1)
        {
            // In first (CC) iter, use a single reference (and CC)
            exp_iclass_min = exp_iclass_max = 0;
        }
        else if ( (do_firstiter_cc && iter == 2) || (!do_firstiter_cc && iter == 1))
        {
            // In second CC iter, or first iter without CC: generate the seeds
            // Now select a single random class
            // exp_part_id_sorted is already in randomized order (controlled by -seed)
            // WARNING: USING SAME iclass_min AND iclass_max FOR SomeParticles!!
            long int idx = part_id_sorted - exp_my_first_part_id;
            if (idx >= exp_random_class_some_particles.size())
                REPORT_ERROR("BUG: expectationOneParticle idx>random_class_some_particles.size()");
            exp_iclass_min = exp_iclass_max = exp_random_class_some_particles[idx];
        }
    }


// This debug is a good one to step through the separate steps of the expectation to see where trouble lies....
//#define DEBUG_ESP_MEM
#ifdef DEBUG_ESP_MEM


    std::cerr << "Entering MlOptimiser::expectationOneParticle" << std::endl;
    std::cerr << " part_id= " << part_id << std::endl;
    if (thread_id==0)
    {
        char c;
        std::cerr << "Before getFourierTransformsAndCtfs, press any key to continue... " << std::endl;
        std::cin >> c;
    }
    #pragma omp barrier
#endif


    // Loop over all bodies of the multi-body refinement
    // Basically, subsequently align and store weighted sums for each body
    for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
    {

        // Skip this body if keep_fixed_bodies[ibody] or if it's angular accuracy is worse than 1.5x the sampling rate
        if ( mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
            continue;

        // CPU-SA3: Reuse persistent per-thread workspace across particles to avoid per-particle mmap/munmap
        ThreadExpWorkspace local_ws;
        const bool use_persistent_ws = (!do_gpu && !do_cpu && cpu_sa::prepMode() > 0 &&
                                        thread_id >= 0 && thread_id < (int)cpu_sa_exp_workspaces.size());
        ThreadExpWorkspace &ws = use_persistent_ws ? cpu_sa_exp_workspaces[thread_id] : local_ws;
        ws.local_cache_valid = false;
        ws.nomask_shifted_valid = false;
        ws.exp_pointer_dir_nonzeroprior.clear();
        ws.exp_pointer_psi_nonzeroprior.clear();
        ws.exp_directions_prior.clear();
        ws.exp_psi_prior.clear();
        if (mymodel.data_dim != 3)
            ws.exp_STMulti.clear();

        std::vector<MultidimArray<Complex > > &exp_Fimg = ws.exp_Fimg;
        std::vector<MultidimArray<Complex > > &exp_Fimg_nomask = ws.exp_Fimg_nomask;
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted = ws.exp_local_Fimgs_shifted;
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted_nomask = ws.exp_local_Fimgs_shifted_nomask;
        std::vector<MultidimArray<RFLOAT> > &exp_Fctf = ws.exp_Fctf;
        std::vector<MultidimArray<RFLOAT> > &exp_local_Fctf = ws.exp_local_Fctf;
        std::vector<int> &exp_pointer_dir_nonzeroprior = ws.exp_pointer_dir_nonzeroprior;
        std::vector<int> &exp_pointer_psi_nonzeroprior = ws.exp_pointer_psi_nonzeroprior;
        std::vector<RFLOAT> &exp_directions_prior = ws.exp_directions_prior;
        std::vector<RFLOAT> &exp_psi_prior = ws.exp_psi_prior;
        std::vector<RFLOAT> &exp_local_sqrtXi2 = ws.exp_local_sqrtXi2;
        int exp_current_image_size, exp_current_oversampling;
        std::vector<RFLOAT> &exp_highres_Xi2_img = ws.exp_highres_Xi2_img;
        MultidimArray<RFLOAT> &exp_Mweight = ws.exp_Mweight;
        MultidimArray<RFLOAT> &exp_STMulti = ws.exp_STMulti;
        MultidimArray<RFLOAT> &exp_local_Minvsigma2 = ws.exp_local_Minvsigma2;
        MultidimArray<bool> &exp_Mcoarse_significant = ws.exp_Mcoarse_significant;
        // And from storeWeightedSums
        RFLOAT exp_min_diff2, exp_sum_weight, exp_significant_weight, exp_max_weight;
        Matrix1D<RFLOAT> exp_old_offset, exp_prior;
        std::vector<RFLOAT> exp_wsum_norm_correction;
        std::vector<MultidimArray<RFLOAT> > &exp_power_imgs = ws.exp_power_imgs;

        int my_nr_images = mydata.numberOfImagesInParticle(part_id);
        // Global exp_metadata array has metadata of all ori_particles. Direct O(1) offset.
        int metadata_offset = (int)(part_id_sorted - exp_my_first_part_id);

        // Resize vectors for all particles
        exp_power_imgs.resize(my_nr_images);
        exp_highres_Xi2_img.resize(my_nr_images);
        exp_Fimg.resize(my_nr_images);
        exp_Fimg_nomask.resize(my_nr_images);
        exp_Fctf.resize(my_nr_images);

        // Then calculate all Fourier Transform of masked and unmasked image and the CTF
#ifdef TIMING
        if (part_id_sorted == exp_my_first_part_id)
        {
            timer.toc(TIMING_ESP_INI);
            timer.tic(TIMING_ESP_FT);
        }
#endif
        getFourierTransformsAndCtfs(part_id, ibody, metadata_offset, exp_Fimg, exp_Fimg_nomask, exp_Fctf,
                exp_old_offset, exp_prior, exp_power_imgs, exp_highres_Xi2_img,
                exp_pointer_dir_nonzeroprior, exp_pointer_psi_nonzeroprior,
                exp_directions_prior, exp_psi_prior, exp_STMulti);

#ifdef TIMING
        if (part_id_sorted == exp_my_first_part_id)
            timer.toc(TIMING_ESP_FT);
#endif

#ifdef DEBUG_ESP_MEM
        if (thread_id==0)
        {
            char c;
            std::cerr << " my_nr_images= " << my_nr_images << " metadata_offset= " << metadata_offset << std::endl;
            std::cerr << "After getFourierTransformsAndCtfs, press any key to continue... " << std::endl;
            std::cin >> c;
        }
        #pragma omp barrier
#endif

        // To deal with skipped alignments/rotations
        int exp_itrans_min, exp_itrans_max, exp_idir_min, exp_idir_max, exp_ipsi_min, exp_ipsi_max;
        if (do_skip_align)
        {
            exp_itrans_min = exp_itrans_max = part_id_sorted - exp_my_first_part_id;
        }
        else
        {
            exp_itrans_min = 0;
            exp_itrans_max = sampling.NrTranslationalSamplings() - 1;
        }
        if (do_skip_align || do_skip_rotate)
        {
            exp_idir_min = exp_idir_max = exp_ipsi_min = exp_ipsi_max =
                    part_id_sorted - exp_my_first_part_id;
        }
        else if (do_only_sample_tilt)
        {
            exp_idir_min = 0;
            exp_idir_max = sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior) - 1;
            exp_ipsi_min = exp_ipsi_max = part_id_sorted - exp_my_first_part_id;
        }
        else
        {
            exp_idir_min = exp_ipsi_min = 0;
            exp_idir_max = sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior) - 1;
            exp_ipsi_max = sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior ) - 1;
        }

        // Initialise significant weight to minus one, so that all coarse sampling points will be handled in the first pass
        exp_significant_weight = -1.;

        // Only perform a second pass when using adaptive oversampling
        int nr_sampling_passes = (adaptive_oversampling > 0) ? 2 : 1;

        // Cache single-orientation projections across getAllSquaredDifferences -> storeWeightedSums in --skip_align
        // CPU-SA1: When the fused CPU skip-align path is active, disable cached_Fref to eliminate K-slice allocation/thrashing.
#ifdef RELION_PPS_EXP
        const bool use_pps_deep = shouldUseDeepJointPPS() && (my_nr_images == 1);
        std::vector<double> pps_xa_fine, pps_aa_fine;
#else
        const bool use_pps_deep = false;
#endif
        const bool is_cc_this_iter = ((iter == 1 && do_firstiter_cc) || do_always_cc);
        const bool cpu_sa1_fused_will_run = (cpu_sa::fusedMode() > 0 && do_skip_align && !do_gpu &&
            !do_shifts_onthefly && !is_cc_this_iter && !use_pps_deep && !do_grad &&
            mymodel.nr_bodies == 1 && mymodel.ref_dim == 3 && mymodel.interpolator == TRILINEAR &&
            adaptive_oversampling == 0 && !do_helical_refine);
        const bool can_cache_fref = !cpu_sa1_fused_will_run && do_skip_align && adaptive_oversampling == 0 && strict_highres_exp <= 0.
            && mymodel.data_dim == 2 && !mydata.is_tomo && my_nr_images == 1
            && mymodel.nr_bodies == 1 && !do_skip_maximization;
        std::vector<MultidimArray<Complex > > cached_Fref;
        Matrix2D<RFLOAT> cached_A;
        const bool can_pair_shift_pass0 = (cpu_sa::prepMode() > 0 && do_skip_align && !do_gpu && !do_cpu && !do_sycl &&
            !do_shifts_onthefly && adaptive_oversampling == 0 && strict_highres_exp <= 0. && !do_skip_maximization);
        bool nomask_shifted_in_pass0 = false;

        // Pass twice through the sampling of the entire space of rot, tilt and psi
        // The first pass uses a coarser angular sampling and possibly smaller FFTs than the second pass.
        // Only those sampling points that contribute to the highest x% of the weights in the first pass are oversampled in the second pass
        // Only those sampling points will contribute to the weighted sums in the third loop below
        for (int exp_ipass = 0; exp_ipass < nr_sampling_passes; exp_ipass++)
        {

            // Use coarse sampling in the first pass, oversampled one the second pass
            exp_current_oversampling = (exp_ipass == 0) ? 0 : adaptive_oversampling;
#ifdef RELION_PPS_EXP
            const bool pps_collect_this_pass = use_pps_deep && (exp_ipass == nr_sampling_passes - 1);
#endif

#ifdef DEBUG_ESP_MEM
            if (thread_id==0)
            {
                char c;
                std::cerr << " exp_current_image_size= " << exp_current_image_size << " exp_current_oversampling= " << exp_current_oversampling << " nr_sampling_passes= " << nr_sampling_passes << std::endl;
                std::cerr << "Before getAllSquaredDifferences, use top to see memory usage and then press any key to continue... " << std::endl;
                std::cin >> c;
            }
            #pragma omp barrier
#endif

            // Calculate the squared difference terms inside the Gaussian kernel for all hidden variables
            const bool force_refresh_this_pass = (exp_ipass == 0 && use_persistent_ws);
            getAllSquaredDifferences(part_id, ibody, exp_ipass, exp_current_oversampling,
                    metadata_offset, exp_idir_min, exp_idir_max, exp_ipsi_min, exp_ipsi_max,
                    exp_itrans_min, exp_itrans_max, exp_iclass_min, exp_iclass_max, exp_min_diff2, exp_highres_Xi2_img,
                    exp_Fimg, exp_Fctf, exp_old_offset, exp_Mweight, exp_Mcoarse_significant,
                    exp_pointer_dir_nonzeroprior, exp_pointer_psi_nonzeroprior, exp_directions_prior, exp_psi_prior,
                    exp_local_Fimgs_shifted, exp_local_Minvsigma2, exp_local_Fctf, exp_local_sqrtXi2, exp_STMulti,
                    can_cache_fref ? &cached_Fref : NULL, can_cache_fref ? &cached_A : NULL,
#ifdef RELION_PPS_EXP
                    pps_collect_this_pass ? &pps_xa_fine : NULL, pps_collect_this_pass ? &pps_aa_fine : NULL,
#else
                    NULL, NULL,
#endif
                    force_refresh_this_pass,
                    (can_pair_shift_pass0 && exp_ipass == 0) ? &exp_Fimg_nomask : NULL,
                    (can_pair_shift_pass0 && exp_ipass == 0) ? &exp_local_Fimgs_shifted_nomask : NULL,
                    (can_pair_shift_pass0 && exp_ipass == 0) ? &nomask_shifted_in_pass0 : NULL);


#ifdef DEBUG_ESP_MEM
            if (thread_id==0)
            {
                char c;
                std::cerr << "After getAllSquaredDifferences, use top to see memory usage and then press any key to continue... " << std::endl;
                std::cin >> c;
            }
            #pragma omp barrier
#endif

            // Now convert the squared difference terms to weights,
            // also calculate exp_sum_weight, and in case of adaptive oversampling also exp_significant_weight
            convertAllSquaredDifferencesToWeights(part_id, ibody, exp_ipass, exp_current_oversampling, metadata_offset,
                    exp_idir_min, exp_idir_max, exp_ipsi_min, exp_ipsi_max,
                    exp_itrans_min, exp_itrans_max, exp_iclass_min, exp_iclass_max,
                    exp_Mweight, exp_Mcoarse_significant, exp_significant_weight,
                    exp_sum_weight, exp_old_offset, exp_prior, exp_min_diff2,
                    exp_pointer_dir_nonzeroprior, exp_pointer_psi_nonzeroprior, exp_directions_prior, exp_psi_prior);

#ifdef RELION_PPS_EXP
            if (pps_collect_this_pass && pps_xa_fine.size() == (size_t)XSIZE(exp_Mweight) && pps_aa_fine.size() == (size_t)XSIZE(exp_Mweight))
            {
                double sum_w = 0.0, sum_w_xa = 0.0, sum_w_aa = 0.0;
                double best_w = -1.0, best_xa = 0.0, best_aa = 0.0;
                const double sig_w = (double)exp_significant_weight;
                const long int n_w = XSIZE(exp_Mweight);
                for (long int idx = 0; idx < n_w; idx++)
                {
                    const double w = (double)DIRECT_A1D_ELEM(exp_Mweight, idx);
                    if (w >= sig_w && w > 0.0)
                    {
                        sum_w += w;
                        sum_w_xa += w * pps_xa_fine[(size_t)idx];
                        sum_w_aa += w * pps_aa_fine[(size_t)idx];
                    }
                    if (w > best_w)
                    {
                        best_w = w;
                        best_xa = pps_xa_fine[(size_t)idx];
                        best_aa = pps_aa_fine[(size_t)idx];
                    }
                }
                const double xa_bar = (sum_w > 0.0 && std::isfinite(sum_w)) ? (sum_w_xa / sum_w) : best_xa;
                const double aa_bar = (sum_w > 0.0 && std::isfinite(sum_w)) ? (sum_w_aa / sum_w) : best_aa;
                const double tau = (per_particle_scale_prior > 0.) ? (double)per_particle_scale_prior : 0.0;
                const double smin = (double)per_particle_scale_min;
                const double smax = (double)per_particle_scale_max;
                double alpha_em = 1.0;
                if (std::isfinite(xa_bar) && std::isfinite(aa_bar) && (aa_bar + tau) > 1e-12)
                    alpha_em = (xa_bar + tau) / (aa_bar + tau);
                if (!std::isfinite(alpha_em))
                    alpha_em = 1.0;
                if (alpha_em < smin) alpha_em = smin;
                if (alpha_em > smax) alpha_em = smax;

                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR) = (RFLOAT)alpha_em;
                const RFLOAT a_rf = (RFLOAT)alpha_em;
                if (!exp_Fctf.empty())
                {
                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_Fctf[0])
                        DIRECT_MULTIDIM_ELEM(exp_Fctf[0], n) *= a_rf;
                }
                if (!exp_local_Fctf.empty())
                {
                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Fctf[0])
                        DIRECT_MULTIDIM_ELEM(exp_local_Fctf[0], n) *= a_rf;
                }
            }
#endif

#ifdef DEBUG_ESP_MEM
        if (thread_id==0)
        {
            char c;
            std::cerr << "After convertAllSquaredDifferencesToWeights, press any key to continue... " << std::endl;
            std::cin >> c;
        }
        #pragma omp barrier
#endif

        }// end loop over 2 exp_ipass iterations

#ifdef RELION_TESTING
        std::string mode;
        if (do_gpu)
        {
            mode="gpu";
        }
        else
        {
            mode="cpu";
        }
        std::cerr << " "<< std::endl;
        std::cerr << " finished running diffs in  " << mode << " mode."<< std::endl;
        Image<RFLOAT> tt;
        tt().resize(exp_current_image_size, exp_current_image_size);
        MultidimArray<Complex> Fimg1;
        Fimg1 = exp_local_Fimgs_shifted[0][0];
        FourierTransformer transformer;
        transformer.inverseFourierTransform(Fimg1, tt());
        CenterFFT(tt(),false);
        std::string fnm = mode + std::string("_out_shifted_image.mrc");
        tt.write(fnm);
        tt().resize(YSIZE(Mresol_coarse[optics_group]),XSIZE(Mresol_coarse[optics_group]));
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(tt())
        {
            DIRECT_MULTIDIM_ELEM(tt(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(Mresol_coarse[optics_group], n);
        }
        fnm = mode + std::string("_out_mresol_coarse.mrc");
        tt.write(fnm);
        tt().resize(YSIZE(Mresol_fine),XSIZE(Mresol_fine[optics_group]));
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(tt())
        {
            DIRECT_MULTIDIM_ELEM(tt(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
        }
        fnm = mode + std::string("_out_mresol_fine.mrc");
        tt.write(fnm);
        tt().resize(YSIZE(exp_local_Fctfs[0]),XSIZE(exp_local_Fctfs[0]));
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Fctfs[0])
        {
            DIRECT_MULTIDIM_ELEM(tt(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(exp_local_Fctfs[0], n);
        }
        fnm = mode + std::string("_out_ctf.mrc");
        tt.write(fnm);
//		exp_local_Fctfs[0]), tt());
//		CenterFFT(tt(),false);
//		fnm = mode + std::string("_out_ctf.mrc");
//		tt.write(fnm);
        fnm = mode + std::string("_out_10k_weights.txt");
        char *text = &fnm[0];
        freopen(text,"w",stdout);
        for(int n=0; n<10000; n++)
        {
            printf("%4.8f \n",DIRECT_MULTIDIM_ELEM(exp_Mweight, n)); // << std::endl;
        }
        fclose(stdout);
//      	exit(0);
#endif
        // For the reconstruction step use mymodel.current_size!
        // as of 3.1 no longer needed?? CHECK!! exp_current_image_size = mymodel.current_size;

#ifdef DEBUG_ESP_MEM
        if (thread_id==0)
        {
            char c;
            std::cerr << "Before storeWeightedSums, press any key to continue... " << std::endl;
            std::cin >> c;
        }
        #pragma omp barrier
#endif

        storeWeightedSums(part_id, ibody, exp_current_oversampling, metadata_offset,
                exp_idir_min, exp_idir_max, exp_ipsi_min, exp_ipsi_max,
                exp_itrans_min, exp_itrans_max, exp_iclass_min, exp_iclass_max,
                exp_min_diff2, exp_highres_Xi2_img, exp_Fimg, exp_Fimg_nomask, exp_Fctf,
                exp_power_imgs, exp_old_offset, exp_prior, exp_Mweight, exp_Mcoarse_significant,
                exp_significant_weight, exp_sum_weight, exp_max_weight,
                exp_pointer_dir_nonzeroprior, exp_pointer_psi_nonzeroprior, exp_directions_prior, exp_psi_prior,
                exp_local_Fimgs_shifted, exp_local_Fimgs_shifted_nomask, exp_local_Minvsigma2, exp_local_Fctf,
                exp_local_sqrtXi2, exp_STMulti,
                can_cache_fref ? &cached_Fref : NULL, can_cache_fref ? &cached_A : NULL,
                thread_id, nomask_shifted_in_pass0);

#ifdef RELION_TESTING
//		std::string mode;
        if (do_gpu)
        {
            mode="gpu";
        }
        else
        {
            mode="cpu";
        }
        std::cerr << " "<< std::endl;
        std::cerr << " finished running diffs in  " << mode << " mode."<< std::endl;
        fnm = mode + std::string("_out_10k_weights_afterstore.txt");
        text = &fnm[0];
        freopen(text,"w",stdout);
        // Write the first 10k diffs to be sure
        for(int n=0; n<10000; n++)
        {
            //std::cout << DIRECT_MULTIDIM_ELEM(exp_Mweight, n) << std::endl;
            printf("%4.8f \n",DIRECT_MULTIDIM_ELEM(exp_Mweight, n));
        }
        //For tests we want to exit now
        //if(iter == 2)
        //	exit(0);

#endif

#ifdef DEBUG_ESP_MEM
        if (thread_id==0)
        {
            char c;
            std::cerr << "After storeWeightedSums, press any key to continue... " << std::endl;
            std::cin >> c;
        }
        #pragma omp barrier
#endif

    } // end for ibody

#ifdef DEBUG_BODIES
    if (part_id_sorted == ROUND(debug1))
        exit(1);
#endif

#ifdef DEBUG_EXPSINGLE
        std::cerr << "Leaving expectationOneParticle..." << std::endl;
#endif

}

void MlOptimiser::symmetriseReconstructions()
{
    // Pre-parse any per-class/body symmetry files serially before any OpenMP region
    if (!fn_multi_sym.empty())
    {
        for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
        {
            if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
                continue;
            for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
            {
                int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;
                if (mymodel.pdf_class[iclass] > 0. && (int)fn_multi_sym.size() > ith_recons)
                {
                    wsum_model.BPref[ith_recons].SL.read_sym_file(fn_multi_sym[ith_recons]);
                    std::cerr << " Applying point symmetry " << fn_multi_sym[ith_recons] << " to body/class " << ith_recons << std::endl;
                    if (grad_pseudo_halfsets)
                        wsum_model.BPref[iclass + mymodel.nr_classes].SL.read_sym_file(fn_multi_sym[ith_recons]);
                }
            }
        }
    }

    if (canParalleliseClasses2D() && nr_threads > 1)
    {
        std::exception_ptr eptr = nullptr;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(std::min(nr_threads, mymodel.nr_classes))
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            if (eptr || mymodel.pdf_class[iclass] <= 0.)
                continue;
            try
            {
                wsum_model.BPref[iclass].enforceHermitianSymmetry(1);
                wsum_model.BPref[iclass].applyHelicalSymmetry(
                        mymodel.helical_nr_asu,
                        mymodel.helical_twist[iclass],
                        mymodel.helical_rise[iclass] / mymodel.pixel_size, 1);
                wsum_model.BPref[iclass].applyPointGroupSymmetry(1);

                if (grad_pseudo_halfsets)
                {
                    int iclass_half = iclass + mymodel.nr_classes;
                    wsum_model.BPref[iclass_half].enforceHermitianSymmetry(1);
                    wsum_model.BPref[iclass_half].applyHelicalSymmetry(
                            mymodel.helical_nr_asu,
                            mymodel.helical_twist[iclass],
                            mymodel.helical_rise[iclass] / mymodel.pixel_size, 1);
                    wsum_model.BPref[iclass_half].applyPointGroupSymmetry(1);
                }
            }
            catch (...)
            {
                #pragma omp critical(MlOpt_sym_exc)
                {
                    if (!eptr)
                        eptr = std::current_exception();
                }
            }
        }
        if (eptr)
            std::rethrow_exception(eptr);
        return;
    }

    const bool can_par_3d_c1_sym = (!canParalleliseClasses2D() && cpu_sa::par3dMode() > 0 &&
        !do_gpu && mymodel.ref_dim == 3 && mymodel.nr_classes > 1 && mymodel.nr_bodies == 1 &&
        !do_helical_refine && nr_threads > 1);
    if (can_par_3d_c1_sym)
    {
        bool all_c1 = true;
        std::vector<int> active_sym_classes;
        active_sym_classes.reserve(mymodel.nr_classes);
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            if (mymodel.pdf_class[iclass] > 0.)
            {
                if (wsum_model.BPref[iclass].SL.SymsNo() != 0)
                {
                    all_c1 = false;
                    break;
                }
                if (grad_pseudo_halfsets && wsum_model.BPref[iclass + mymodel.nr_classes].SL.SymsNo() != 0)
                {
                    all_c1 = false;
                    break;
                }
                active_sym_classes.push_back(iclass);
            }
        }
        if (all_c1 && active_sym_classes.size() > 1)
        {
            std::exception_ptr eptr = nullptr;
            const int n_omp = std::min<int>(nr_threads, (int)active_sym_classes.size());
            #pragma omp parallel for schedule(dynamic, 1) num_threads(n_omp)
            for (size_t idx = 0; idx < active_sym_classes.size(); idx++)
            {
                if (eptr)
                    continue;
                const int iclass = active_sym_classes[idx];
                try
                {
                    wsum_model.BPref[iclass].enforceHermitianSymmetry(1);
                    if (grad_pseudo_halfsets)
                        wsum_model.BPref[iclass + mymodel.nr_classes].enforceHermitianSymmetry(1);
                }
                catch (...)
                {
                    #pragma omp critical(MlOpt_sym3d_exc)
                    {
                        if (!eptr)
                            eptr = std::current_exception();
                    }
                }
            }
            if (eptr)
                std::rethrow_exception(eptr);
            return;
        }
    }

    const bool use_gpu_sym = (do_gpu && !gpuDevices.empty());
    for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
    {
        if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
            continue;

        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            // either ibody or iclass can be larger than 0, never 2 at the same time!
            int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;

            if (mymodel.pdf_class[iclass] > 0.)
            {
                const int sym_dev = use_gpu_sym ? gpuDevices[(size_t)ith_recons % gpuDevices.size()] : 0;
                // Immediately after expectation process. Do rise and twist for all asymmetrical units in Fourier space
                // Also convert helical rise to pixels for BPref object
                wsum_model.BPref[ith_recons].enforceHermitianSymmetry(nr_threads);

                // Then apply helical and point group symmetry (order irrelevant?)
                if (mymodel.nr_bodies == 1)
                    wsum_model.BPref[ith_recons].applyHelicalSymmetry(
                            mymodel.helical_nr_asu,
                            mymodel.helical_twist[ith_recons],
                            mymodel.helical_rise[ith_recons] / mymodel.pixel_size, nr_threads);

                wsum_model.BPref[ith_recons].applyPointGroupSymmetry(nr_threads, use_gpu_sym, sym_dev, requested_free_gpu_memory);

                if (grad_pseudo_halfsets)
                {
                    int iclass_half = iclass + mymodel.nr_classes;

                    wsum_model.BPref[iclass_half].enforceHermitianSymmetry(nr_threads);

                    if (mymodel.nr_bodies == 1)
                        wsum_model.BPref[iclass_half].applyHelicalSymmetry(
                                mymodel.helical_nr_asu,
                                mymodel.helical_twist[ith_recons],
                                mymodel.helical_rise[ith_recons] / mymodel.pixel_size, nr_threads);

                    wsum_model.BPref[iclass_half].applyPointGroupSymmetry(nr_threads, use_gpu_sym, sym_dev, requested_free_gpu_memory);
                }

            }
        }
    }
    return;
}

void MlOptimiser::applyLocalSymmetryForEachRef()
{

    if ( (fn_local_symmetry_masks.size() == 0) || (fn_local_symmetry_operators.size() == 0) )
        return;

    if (verb > 0)
        std::cout << " Applying local symmetry in real space..." << std::endl;

    for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
    {
        if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
            continue;

        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            // either ibody or iclass can be larger than 0, never 2 at the same time!
            int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;
            applyLocalSymmetry(mymodel.Iref[ith_recons], fn_local_symmetry_masks, fn_local_symmetry_operators, local_symmetry_weights);
        }
    }
}

void MlOptimiser::makeGoodHelixForEachRef()
{
    if ( (!do_helical_refine) || (ignore_helical_symmetry) || (mymodel.ref_dim == 2) )
        return;

    for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
    {
        if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
            continue;

        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            // either ibody or iclass can be larger than 0, never 2 at the same time!
            int ith_recons = (mymodel.nr_bodies > 1) ? ibody : iclass;
            if (mymodel.pdf_class[iclass] > 0.)
            {
                if ( (iter > 1) && (do_helical_symmetry_local_refinement) )
                {
                    localSearchHelicalSymmetry(
                            mymodel.Iref[ith_recons],
                            mymodel.pixel_size,
                            (particle_diameter / 2.),
                            (helical_tube_inner_diameter / 2.),
                            (helical_tube_outer_diameter / 2.),
                            helical_z_percentage,
                            mymodel.helical_rise_min,
                            mymodel.helical_rise_max,
                            mymodel.helical_rise_inistep,
                            mymodel.helical_rise[iclass],
                            mymodel.helical_twist_min,
                            mymodel.helical_twist_max,
                            mymodel.helical_twist_inistep,
                            mymodel.helical_twist[iclass]);
                }
                imposeHelicalSymmetryInRealSpace(
                        mymodel.Iref[ith_recons],
                        mymodel.pixel_size,
                        (particle_diameter / 2.),
                        (helical_tube_inner_diameter / 2.),
                        (helical_tube_outer_diameter / 2.),
                        helical_z_percentage,
                        mymodel.helical_rise[iclass],
                        mymodel.helical_twist[iclass],
                        width_mask_edge);
            }
        }
    }

    if (verb > 0)
    {
        outputHelicalSymmetryStatus(
                iter,
                helical_rise_initial,
                mymodel.helical_rise_min,
                mymodel.helical_rise_max,
                helical_twist_initial,
                mymodel.helical_twist_min,
                mymodel.helical_twist_max,
                do_helical_symmetry_local_refinement,
                mymodel.helical_rise,
                mymodel.helical_twist,
                0., 0., 0., 0., false,
                std::cout);
    }
    return;
}

bool MlOptimiser::setAverageCTF2(MultidimArray<RFLOAT> &avgctf2)
{
    // When doing ctf_premultiplied, correct the tau2 estimates for the average CTF^2
    bool do_correct_tau2_by_avgctf2 = false;
    if (mydata.hasCtfPremultiplied() && !mydata.hasCtfCorrected() && !fix_tau && !do_split_random_halves)
    {
        do_correct_tau2_by_avgctf2 = true;
        MultidimArray<RFLOAT> sumw;
        avgctf2.initZeros(mymodel.sigma2_noise[0]);
        sumw.initZeros(mymodel.sigma2_noise[0]);

        bool do_subtomo_correction = wsum_model.sumw_stMulti[0].sum() > 0.;
        for (int igroup = 0; igroup < mymodel.nr_optics_groups; igroup++)
        {
            if (do_subtomo_correction)
            {
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(avgctf2)
                {
                    DIRECT_MULTIDIM_ELEM(avgctf2, n) += DIRECT_MULTIDIM_ELEM(wsum_model.sumw_ctf2[igroup], n);
                    DIRECT_MULTIDIM_ELEM(sumw, n) += DIRECT_MULTIDIM_ELEM(wsum_model.sumw_stMulti[igroup], n);
                }
            }
            else
            {
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(avgctf2)
                {
                    DIRECT_MULTIDIM_ELEM(avgctf2, n) += DIRECT_MULTIDIM_ELEM(wsum_model.sumw_ctf2[igroup], n);
                    DIRECT_MULTIDIM_ELEM(sumw, n) += wsum_model.sumw_group[igroup] * DIRECT_MULTIDIM_ELEM(Npix_per_shell, n);
                }
            }
        }

        // Store the updated avgctf2 inside the wsum_model.sumw_ctf2 array of the first group
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(avgctf2)
        {
            if (DIRECT_MULTIDIM_ELEM(sumw, n) > 0.)
                DIRECT_MULTIDIM_ELEM(avgctf2, n) = DIRECT_MULTIDIM_ELEM(avgctf2, n) / DIRECT_MULTIDIM_ELEM(sumw, n);
        }

    }

    return do_correct_tau2_by_avgctf2;

}

void MlOptimiser::maximization()
{
    int skip_class(-1);
    if (do_grad)
        skip_class = maximizationGradientParameters();

    if (verb > 0)
    {
		if (!do_grad && do_blush && skip_spectral_trailing)
			std::cout << " Maximization (using Blush regularization without spectral trailing)..." << std::endl;
		else if (!do_grad && do_blush)
			std::cout << " Maximization (with Blush regularization)..." << std::endl;
		else
			std::cout << " Maximization..." << std::endl;
		init_progress_bar(mymodel.nr_classes);
    }

    // When doing ctf_premultiplied, correct the tau2 estimates for the average CTF^2
    MultidimArray<RFLOAT> avgctf2;
    bool do_correct_tau2_by_avgctf2 = setAverageCTF2(avgctf2);

    // First reconstruct the images for each class
    // multi-body refinement will never get here, as it is only 3D auto-refine and that requires MPI!
    // Parallelize multi-class Blush reconstruction across assigned GPUs only when the persistent daemon is active
    const int nr_blush_workers = (!do_grad && do_blush && !do_external_reconstruct && BlushDaemonClient::instance().isActive()
                                  && mymodel.nr_classes > 1 && mymodel.nr_bodies == 1)
        ? std::min(mymodel.nr_classes, std::max(1, (int)gpuDevices.size()))
        : 1;

    const bool use_multi_gpu_3d_recon = (nr_blush_workers == 1 && !do_external_reconstruct && !do_blush &&
                                         mymodel.ref_dim == 3 && mymodel.nr_classes > 1 && mymodel.nr_bodies == 1 &&
                                         do_gpu && gpuDevices.size() > 1);

    // CPU-SA4: RAM-aware multi-class 3D CPU maximization()
    const int par3d_mode = cpu_sa::par3dMode();
    const bool candidate_cpu_3d_par = (nr_blush_workers == 1 && !use_multi_gpu_3d_recon &&
                                       !canParalleliseClasses2D() && !do_gpu && !do_blush &&
                                       !do_external_reconstruct && mymodel.ref_dim == 3 &&
                                       mymodel.nr_classes > 1 && mymodel.nr_bodies == 1 &&
                                       nr_threads > 1 && par3d_mode > 0);
    std::vector<int> cpu_3d_active_classes;
    int cpu_3d_n_cls_par = 1;
    int cpu_3d_sub_thr = nr_threads;
    if (candidate_cpu_3d_par)
    {
        cpu_3d_active_classes.reserve(mymodel.nr_classes);
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            if (iclass == skip_class)
                continue;
            if (mymodel.pdf_class[iclass] > 0. && (wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
                cpu_3d_active_classes.push_back(iclass);
        }
        if (cpu_3d_active_classes.size() > 1)
        {
            const uint64_t pad_sz = (uint64_t)std::max(1, wsum_model.BPref[cpu_3d_active_classes[0]].pad_size);
            const uint64_t ws_bytes = std::max<uint64_t>(1ULL << 20, 5ULL * pad_sz * pad_sz * pad_sz * (uint64_t)sizeof(RFLOAT));
            const uint64_t avail_ram = PoolPrefetch::queryAvailableRamBytes();
            const int max_by_ram = (avail_ram > 0)
                ? (int)std::max<uint64_t>(1ULL, (uint64_t)((double)avail_ram * 0.70) / ws_bytes)
                : 1;
            const int cand_par = std::min<int>((int)cpu_3d_active_classes.size(), std::min<int>(nr_threads, max_by_ram));
            // Single-threaded nested FFTW only beats multi-threaded fftw3_omp when enough classes
            // run concurrently (>= 6, or saturating nr_threads). Always exercise >= 2 in self-check mode == 2.
            if (par3d_mode == 2 || cand_par >= 6 || (cand_par >= 2 && cand_par == nr_threads))
            {
                cpu_3d_n_cls_par = cand_par;
                cpu_3d_sub_thr = std::max<int>(1, nr_threads / cpu_3d_n_cls_par);
            }
        }
    }
    const bool use_cpu_3d_par_recon = (candidate_cpu_3d_par && cpu_3d_n_cls_par > 1);

    if (nr_blush_workers > 1)
    {
        std::vector<int> active_classes;
        active_classes.reserve(mymodel.nr_classes);
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            if (iclass == skip_class)
                continue;
            if (mymodel.pdf_class[iclass] > 0.)
            {
                if ((wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
                    active_classes.push_back(iclass);
            }
            else if (!do_grad)
            {
                mymodel.Iref[iclass].initZeros();
            }
        }

        int done_count = 0;
        RelionError *blush_err = NULL;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nr_blush_workers)
        for (size_t idx = 0; idx < active_classes.size(); idx++)
        {
            if (blush_err != NULL)
                continue;
            const int iclass = active_classes[idx];
            try
            {
                (wsum_model.BPref[iclass]).updateSSNRarrays(mymodel.tau2_fudge_factor,
                        mymodel.tau2_class[iclass],
                        mymodel.sigma2_class[iclass],
                        mymodel.data_vs_prior_class[iclass],
                        mymodel.fourier_coverage_class[iclass],
                        mymodel.fsc_halves_class[0],
                        avgctf2,
                        false,
                        false,
                        do_correct_tau2_by_avgctf2);

                FileName fn_ext_root;
                if (iter > -1) fn_ext_root.compose(fn_out+"_it", iter, "", 3);
                else fn_ext_root = fn_out;
                fn_ext_root.compose(fn_ext_root+"_class", iclass+1, "", 3);
                (wsum_model.BPref[iclass]).externalReconstruct(
                        mymodel.Iref[iclass],
                        fn_ext_root,
                        mymodel.fsc_halves_class[iclass],
                        mymodel.tau2_class[iclass],
                        mymodel.sigma2_class[iclass],
                        mymodel.data_vs_prior_class[iclass],
                        mymodel.pixel_size,
                        particle_diameter,
                        (do_join_random_halves || do_always_join_random_halves),
                        do_blush,
                        blush_args,
                        mymodel.tau2_fudge_factor,
                        0);

                if (do_focused_center_pivot && focusedComIsNonZero())
                {
                    mymodel.Iref[iclass].setXmippOrigin();
                    selfTranslate(mymodel.Iref[iclass], focused_com, DONT_WRAP);
                }

                #pragma omp critical(MlOpt_blush_progress)
                {
                    done_count++;
                    if (verb > 0)
                        progress_bar(done_count);
                }
            }
            catch (RelionError XE)
            {
                #pragma omp critical(MlOpt_blush_progress)
                {
                    if (blush_err == NULL)
                    {
                        blush_err = new RelionError(XE.msg, XE.file, XE.line);
                        blush_err->msg = XE.msg;
                    }
                }
            }
            catch (const std::exception &e)
            {
                #pragma omp critical(MlOpt_blush_progress)
                {
                    if (blush_err == NULL)
                        blush_err = new RelionError(std::string(e.what()), __FILE__, __LINE__);
                }
            }
        }
        if (blush_err != NULL)
        {
            RelionError err_copy = *blush_err;
            delete blush_err;
            throw err_copy;
        }
    }
    else if (canParalleliseClasses2D() && nr_threads > 1)
    {
        RCTIC(timer, RCT_1);
        ScopedFftwPlanThreads fftw_guard(1);
        int done_count = 0;
        std::exception_ptr eptr = nullptr;
        const int n_omp = std::min(nr_threads, mymodel.nr_classes);

        #pragma omp parallel num_threads(n_omp)
        {
            FourierTransformer ltransformer;
            #pragma omp for schedule(dynamic, 1)
            for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
            {
                if (eptr || iclass == skip_class)
                    continue;
                try
                {
                    if (mymodel.pdf_class[iclass] > 0.)
                    {
                        if ((wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
                        {
                            (wsum_model.BPref[iclass]).updateSSNRarrays(mymodel.tau2_fudge_factor,
                                    mymodel.tau2_class[iclass],
                                    mymodel.sigma2_class[iclass],
                                    mymodel.data_vs_prior_class[iclass],
                                    mymodel.fourier_coverage_class[iclass],
                                    mymodel.fsc_halves_class[0],
                                    avgctf2,
                                    false,
                                    false,
                                    do_correct_tau2_by_avgctf2);

                            if (do_grad)
                            {
                                (wsum_model.BPref[iclass]).reconstructGrad(
                                        mymodel.Iref[iclass],
                                        mymodel.fsc_halves_class[iclass],
                                        grad_current_stepsize * (1-std::exp(-(3*mymodel.nr_classes+10)*mymodel.pdf_class[iclass])),
                                        mymodel.tau2_fudge_factor,
                                        mymodel.getPixelFromResolution(1./grad_min_resol),
                                        do_split_random_halves,
                                        false,
                                        1,
                                        false,
                                        0,
                                        0,
                                        &ltransformer);
                            }
                            else
                            {
                                (wsum_model.BPref[iclass]).reconstruct(mymodel.Iref[iclass],
                                        gradient_refine ? 0 : gridding_nr_iter,
                                        do_map,
                                        mymodel.tau2_class[iclass],
                                        mymodel.tau2_fudge_factor,
                                        wsum_model.pdf_class[iclass],
                                        minres_map,
                                        false,
                                        0,
                                        false,
                                        0,
                                        0,
                                        &ltransformer);
                            }
                        }
                    }
                    else
                    {
                        if (!do_grad)
                            mymodel.Iref[iclass].initZeros();
                    }

                    if (verb > 0)
                    {
                        #pragma omp critical(MlOpt_max2d_prog)
                        {
                            done_count++;
                            progress_bar(done_count);
                        }
                    }
                }
                catch (...)
                {
                    #pragma omp critical(MlOpt_max2d_exc)
                    {
                        if (!eptr)
                            eptr = std::current_exception();
                    }
                }
            }
        }
        RCTOC(timer, RCT_1);
        if (eptr)
            std::rethrow_exception(eptr);
    }
    else if (use_multi_gpu_3d_recon)
    {
        RCTIC(timer, RCT_1);
        const int n_gpu_threads = std::min<int>((int)gpuDevices.size(), mymodel.nr_classes);
        const int threads_per_gpu = std::max(1, nr_threads / n_gpu_threads);
        ScopedFftwPlanThreads fftw_guard(threads_per_gpu);
        int done_count = 0;
        std::exception_ptr eptr = nullptr;

        #pragma omp parallel for schedule(static, 1) num_threads(n_gpu_threads)
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            if (eptr || iclass == skip_class)
                continue;
            try
            {
                if (mymodel.pdf_class[iclass] > 0.)
                {
                    if ((wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
                    {
                        (wsum_model.BPref[iclass]).updateSSNRarrays(mymodel.tau2_fudge_factor,
                                mymodel.tau2_class[iclass],
                                mymodel.sigma2_class[iclass],
                                mymodel.data_vs_prior_class[iclass],
                                mymodel.fourier_coverage_class[iclass],
                                mymodel.fsc_halves_class[0],
                                avgctf2,
                                false,
                                false,
                                do_correct_tau2_by_avgctf2);

                        const int recon_dev = gpuDevices[(size_t)iclass % gpuDevices.size()];
                        if (do_grad)
                        {
                            (wsum_model.BPref[iclass]).reconstructGrad(
                                    mymodel.Iref[iclass],
                                    mymodel.fsc_halves_class[iclass],
                                    grad_current_stepsize * (1-std::exp(-(3*mymodel.nr_classes+10)*mymodel.pdf_class[iclass])),
                                    mymodel.tau2_fudge_factor,
                                    mymodel.getPixelFromResolution(1./grad_min_resol),
                                    do_split_random_halves,
                                    false,
                                    threads_per_gpu,
                                    true,
                                    recon_dev,
                                    requested_free_gpu_memory);
                        }
                        else
                        {
                            (wsum_model.BPref[iclass]).reconstruct(mymodel.Iref[iclass],
                                    gradient_refine ? 0 : gridding_nr_iter,
                                    do_map,
                                    mymodel.tau2_class[iclass],
                                    mymodel.tau2_fudge_factor,
                                    wsum_model.pdf_class[iclass],
                                    minres_map,
                                    false,
                                    0,
                                    true,
                                    recon_dev,
                                    requested_free_gpu_memory);
                        }
                        if (do_focused_center_pivot && focusedComIsNonZero())
                        {
                            mymodel.Iref[iclass].setXmippOrigin();
                            selfTranslate(mymodel.Iref[iclass], focused_com, DONT_WRAP);
                        }
                    }
                }
                else
                {
                    if (!do_grad)
                        mymodel.Iref[iclass].initZeros();
                }

                if (verb > 0)
                {
                    #pragma omp critical(MlOpt_max3d_prog)
                    {
                        done_count++;
                        progress_bar(done_count);
                    }
                }
            }
            catch (...)
            {
                #pragma omp critical(MlOpt_max3d_exc)
                {
                    if (!eptr)
                        eptr = std::current_exception();
                }
            }
        }
        RCTOC(timer, RCT_1);
        if (eptr)
            std::rethrow_exception(eptr);
    }
    else if (use_cpu_3d_par_recon)
    {
        RCTIC(timer, RCT_1);
        // Zero inactive classes up front
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        {
            if (iclass == skip_class)
                continue;
            if (mymodel.pdf_class[iclass] <= 0. && !do_grad)
                mymodel.Iref[iclass].initZeros();
        }

        // Snapshot pre-reconstruct state if RELION_CPU_3D_CLASS_PAR=2 self-check is requested on first iter
        const bool do_self_check = (par3d_mode == 2 && !cpu_sa_par3d_max_checked);
        std::vector<MultidimArray<Complex> > snap_bp_data;
        std::vector<MultidimArray<RFLOAT> > snap_bp_weight, snap_tau2, snap_sig2, snap_dvp, snap_fc, snap_iref;
        if (do_self_check)
        {
            const size_t na = cpu_3d_active_classes.size();
            snap_bp_data.resize(na);
            snap_bp_weight.resize(na);
            snap_tau2.resize(na);
            snap_sig2.resize(na);
            snap_dvp.resize(na);
            snap_fc.resize(na);
            snap_iref.resize(na);
            for (size_t idx = 0; idx < na; idx++)
            {
                const int ic = cpu_3d_active_classes[idx];
                snap_bp_data[idx] = wsum_model.BPref[ic].data;
                snap_bp_weight[idx] = wsum_model.BPref[ic].weight;
                snap_tau2[idx] = mymodel.tau2_class[ic];
                snap_sig2[idx] = mymodel.sigma2_class[ic];
                snap_dvp[idx] = mymodel.data_vs_prior_class[ic];
                snap_fc[idx] = mymodel.fourier_coverage_class[ic];
                snap_iref[idx] = mymodel.Iref[ic];
            }
        }

        auto reconstructOneClassCpu = [&](int iclass, int sub_threads, FourierTransformer *ltrans)
        {
            (wsum_model.BPref[iclass]).updateSSNRarrays(mymodel.tau2_fudge_factor,
                    mymodel.tau2_class[iclass],
                    mymodel.sigma2_class[iclass],
                    mymodel.data_vs_prior_class[iclass],
                    mymodel.fourier_coverage_class[iclass],
                    mymodel.fsc_halves_class[0],
                    avgctf2,
                    false,
                    false,
                    do_correct_tau2_by_avgctf2);

            if (do_grad)
            {
                (wsum_model.BPref[iclass]).reconstructGrad(
                        mymodel.Iref[iclass],
                        mymodel.fsc_halves_class[iclass],
                        grad_current_stepsize * (1-std::exp(-(3*mymodel.nr_classes+10)*mymodel.pdf_class[iclass])),
                        mymodel.tau2_fudge_factor,
                        mymodel.getPixelFromResolution(1./grad_min_resol),
                        do_split_random_halves,
                        false,
                        sub_threads,
                        false,
                        0,
                        0,
                        ltrans);
            }
            else
            {
                (wsum_model.BPref[iclass]).reconstruct(mymodel.Iref[iclass],
                        gradient_refine ? 0 : gridding_nr_iter,
                        do_map,
                        mymodel.tau2_class[iclass],
                        mymodel.tau2_fudge_factor,
                        wsum_model.pdf_class[iclass],
                        minres_map,
                        false,
                        0,
                        false,
                        0,
                        0,
                        ltrans);
            }
            if (do_focused_center_pivot && focusedComIsNonZero())
            {
                mymodel.Iref[iclass].setXmippOrigin();
                selfTranslate(mymodel.Iref[iclass], focused_com, DONT_WRAP);
            }
        };

        {
            ScopedFftwPlanThreads fftw_guard(cpu_3d_sub_thr);
            int done_count = 0;
            std::exception_ptr eptr = nullptr;
            #pragma omp parallel num_threads(cpu_3d_n_cls_par)
            {
                FourierTransformer ltransformer;
                #pragma omp for schedule(dynamic, 1)
                for (size_t idx = 0; idx < cpu_3d_active_classes.size(); idx++)
                {
                    if (eptr)
                        continue;
                    const int iclass = cpu_3d_active_classes[idx];
                    try
                    {
                        reconstructOneClassCpu(iclass, cpu_3d_sub_thr, &ltransformer);
                        if (verb > 0)
                        {
                            #pragma omp critical(MlOpt_max3d_cpu_prog)
                            {
                                done_count++;
                                progress_bar(done_count);
                            }
                        }
                    }
                    catch (...)
                    {
                        #pragma omp critical(MlOpt_max3d_cpu_exc)
                        {
                            if (!eptr)
                                eptr = std::current_exception();
                        }
                    }
                }
            }
            if (eptr)
                std::rethrow_exception(eptr);
        }

        if (do_self_check)
        {
            const size_t na = cpu_3d_active_classes.size();
            std::vector<MultidimArray<RFLOAT> > par_iref(na);
            for (size_t idx = 0; idx < na; idx++)
            {
                const int ic = cpu_3d_active_classes[idx];
                par_iref[idx] = mymodel.Iref[ic];
                wsum_model.BPref[ic].data = snap_bp_data[idx];
                wsum_model.BPref[ic].weight = snap_bp_weight[idx];
                mymodel.tau2_class[ic] = snap_tau2[idx];
                mymodel.sigma2_class[ic] = snap_sig2[idx];
                mymodel.data_vs_prior_class[ic] = snap_dvp[idx];
                mymodel.fourier_coverage_class[ic] = snap_fc[idx];
                mymodel.Iref[ic] = snap_iref[idx];
            }
            double max_rel = 0.0;
            for (size_t idx = 0; idx < na; idx++)
            {
                const int ic = cpu_3d_active_classes[idx];
                reconstructOneClassCpu(ic, nr_threads, NULL);
                const long int nsz = (long int)MULTIDIM_SIZE(mymodel.Iref[ic]);
                if (nsz != (long int)MULTIDIM_SIZE(par_iref[idx]))
                    REPORT_ERROR("RELION_CPU_3D_CLASS_PAR=2 maximization shape mismatch");
                const RFLOAT *a = MULTIDIM_ARRAY(par_iref[idx]);
                const RFLOAT *b = MULTIDIM_ARRAY(mymodel.Iref[ic]);
                double num = 0.0, den = 0.0;
                for (long int n = 0; n < nsz; n++)
                {
                    const double d = (double)a[n] - (double)b[n];
                    if (!std::isfinite(d))
                        REPORT_ERROR("RELION_CPU_3D_CLASS_PAR=2 maximization non-finite voxel");
                    num += d * d;
                    den += (double)b[n] * (double)b[n];
                }
                const double rel = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
                if (rel > max_rel) max_rel = rel;
                mymodel.Iref[ic] = par_iref[idx];
            }
#ifdef RELION_SINGLE_PRECISION
            const double tol = 1e-4;
#else
            const double tol = 1e-10;
#endif
            if (max_rel > tol)
                REPORT_ERROR("RELION_CPU_3D_CLASS_PAR=2 maximization self-check FAILED: max_rel=" + std::to_string(max_rel));
            std::cout << " [RELION_CPU_3D_CLASS_PAR=2] maximization PASS (n_cls_par=" << cpu_3d_n_cls_par
                      << ", sub_thr=" << cpu_3d_sub_thr << ", max_rel=" << max_rel << ")" << std::endl;
            cpu_sa_par3d_max_checked = true;
        }
        RCTOC(timer, RCT_1);
    }
    else
    for (int iclass = 0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
    {
        if (iclass == skip_class)
            continue;
        RCTIC(timer,RCT_1);
        if (mymodel.pdf_class[iclass] > 0. || mymodel.nr_bodies > 1 )
        {
            if ((wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
            {
                (wsum_model.BPref[iclass]).updateSSNRarrays(mymodel.tau2_fudge_factor,
                        mymodel.tau2_class[iclass],
                        mymodel.sigma2_class[iclass],
                        mymodel.data_vs_prior_class[iclass],
                        mymodel.fourier_coverage_class[iclass],
                        mymodel.fsc_halves_class[0],
                        avgctf2,
                        false,
                        false,
                        do_correct_tau2_by_avgctf2);

                if (!do_grad && (do_external_reconstruct || do_blush))
                {
                    FileName fn_ext_root;
                    if (iter > -1) fn_ext_root.compose(fn_out+"_it", iter, "", 3);
                    else fn_ext_root = fn_out;
                    fn_ext_root.compose(fn_ext_root+"_class", iclass+1, "", 3);
                    (wsum_model.BPref[iclass]).externalReconstruct(
                            mymodel.Iref[iclass],
                            fn_ext_root,
                            mymodel.fsc_halves_class[iclass],
                            mymodel.tau2_class[iclass],
                            mymodel.sigma2_class[iclass],
                            mymodel.data_vs_prior_class[iclass],
                            mymodel.pixel_size,
                            particle_diameter,
                            (do_join_random_halves || do_always_join_random_halves),
                            do_blush,
                            blush_args,
                            mymodel.tau2_fudge_factor,
                            1,
                            do_blush ? std::string("") : formatExternalGpuSpec()
                            ); // verbose
                }
                else
                {
                    const bool use_gpu_recon = (do_gpu && !gpuDevices.empty());
                    const int recon_dev = use_gpu_recon ? gpuDevices[iclass % gpuDevices.size()] : 0;
                    if(do_grad) {
                        (wsum_model.BPref[iclass]).reconstructGrad(
                                mymodel.Iref[iclass],
                                mymodel.fsc_halves_class[iclass],
                                grad_current_stepsize * (1-std::exp(-(3*mymodel.nr_classes+10)*mymodel.pdf_class[iclass])),
                                mymodel.tau2_fudge_factor,
                                mymodel.getPixelFromResolution(1./grad_min_resol),
                                do_split_random_halves,
                                (iclass == 0),
                                nr_threads,
                                use_gpu_recon,
                                recon_dev,
                                requested_free_gpu_memory);
                    }
                    else
                    {
                        (wsum_model.BPref[iclass]).reconstruct(mymodel.Iref[iclass],
                                gradient_refine ? 0: gridding_nr_iter,
                                do_map,
                                mymodel.tau2_class[iclass],
                                mymodel.tau2_fudge_factor,
                                wsum_model.pdf_class[iclass],
                                minres_map,
                                (iclass==0),
                                0,
                                use_gpu_recon,
                                recon_dev,
                                requested_free_gpu_memory);
                    }
                }
                if (do_focused_center_pivot && focusedComIsNonZero())
                {
                    mymodel.Iref[iclass].setXmippOrigin();
                    selfTranslate(mymodel.Iref[iclass], focused_com, DONT_WRAP);
                }
            }
        }
        else
        {
            // When not doing SGD, initialise to zero, but when doing SGD just keep the previous reference
            if (!do_grad)
                mymodel.Iref[iclass].initZeros();

        }
        RCTOC(timer,RCT_1);
        if (verb > 0)
            progress_bar(iclass);
    }

    RCTIC(timer,RCT_3);
    // Then perform the update of all other model parameters
    maximizationOtherParameters();
    RCTOC(timer,RCT_3);
    RCTIC(timer,RCT_4);
    // Keep track of changes in hidden variables
    updateOverallChangesInHiddenVariables();
    RCTOC(timer,RCT_4);
    if (verb > 0)
        progress_bar(mymodel.nr_classes);

//	if (skip_class >= 0)
//		std::cerr << " Class " << skip_class << " replaced due to inactivity." << std::endl;
}

void MlOptimiser::centerClasses()
{
    // Don't do this for auto_refinement or multibody refinement
    if (mymodel.nr_bodies > 1 || do_split_random_halves)
        return;

    RFLOAT offset_range_pix = sampling.offset_range / mymodel.pixel_size;
    const char *parity_env = std::getenv("RELION_STOCK_PARITY");
    const bool stock_parity = (parity_env != NULL && std::string(parity_env) == "1");

    bool do_omp_classes = (canParalleliseClasses2D() && nr_threads > 1);
    int n_omp = do_omp_classes ? std::min(nr_threads, mymodel.nr_classes) : 1;
    if (!do_omp_classes && cpu_sa::par3dMode() > 0 && mymodel.ref_dim == 3 &&
        mymodel.nr_classes > 1 && mymodel.nr_bodies == 1 && !do_split_random_halves && nr_threads > 1)
    {
        const uint64_t vol_bytes = std::max<uint64_t>(1ULL << 16, (uint64_t)MULTIDIM_SIZE(mymodel.Iref[0]) * (uint64_t)sizeof(RFLOAT));
        const uint64_t ws_bytes = do_grad ? (4ULL * vol_bytes) : (2ULL * vol_bytes);
        const uint64_t avail_ram = PoolPrefetch::queryAvailableRamBytes();
        const char *lsize_env = std::getenv("OMPI_COMM_WORLD_LOCAL_SIZE");
        if (lsize_env == NULL || lsize_env[0] == '\0') lsize_env = std::getenv("PMI_LOCAL_SIZE");
        const uint64_t rank_div = (lsize_env && lsize_env[0]) ? (uint64_t)std::max(1, std::atoi(lsize_env)) : 1ULL;
        const int max_by_ram = (avail_ram > 0)
            ? (int)std::max<uint64_t>(1ULL, (uint64_t)((double)avail_ram * 0.70) / (ws_bytes * rank_div))
            : 1;
        n_omp = std::min<int>(mymodel.nr_classes, std::min<int>(nr_threads, max_by_ram));
        do_omp_classes = (n_omp > 1);
    }

    // Shift all classes to their center-of-mass
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_omp) if(do_omp_classes)
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        Matrix1D< RFLOAT > my_com;
        mymodel.Iref[iclass].centerOfMass(my_com);
        // Maximum number of pixels to shift center-of-mass is the current search range of translations
        if (my_com.module() > offset_range_pix)
            my_com *= offset_range_pix/my_com.module();
        my_com *= -1;

        // Prevent small "vibrations", which seem to cause mismatches between momenta and ref
        if (do_grad &&
            my_com.module() < XMIPP_MAX(0.01 * particle_diameter / mymodel.pixel_size, 2))
            continue;

        MultidimArray<RFLOAT> aux = mymodel.Iref[iclass];
        translate(aux, mymodel.Iref[iclass], my_com, DONT_WRAP, (RFLOAT)0.);

        if (do_grad)
        {
            MultidimArray<Complex > aux_grad = mymodel.Igrad1[iclass];
            RFLOAT x(XX(my_com)), y(YY(my_com)), z(0);
            if (mymodel.Iref[iclass].getDim() == 3)
                z = ZZ(my_com);
            shiftImageInContinuousFourierTransform(aux_grad, mymodel.Igrad1[iclass],
                                                   mymodel.ori_size * mymodel.padding_factor, x, y, z);

            if (mymodel.pseudo_halfsets)
            {
                // Fix upstream bug overwriting halfset 2 with shifted halfset 1 (honor RELION_STOCK_PARITY=1 for A/B)
                if (!stock_parity)
                    aux_grad = mymodel.Igrad1[iclass + mymodel.nr_classes];
                shiftImageInContinuousFourierTransform(aux_grad, mymodel.Igrad1[iclass + mymodel.nr_classes],
                                                       mymodel.ori_size * mymodel.padding_factor, x, y, z);
            }
        }
    }
}

void MlOptimiser::maximizationOtherParameters()
{
    // Note that reconstructions are done elsewhere!
#ifdef DEBUG
    std::cerr << "Entering maximizationOtherParameters" << std::endl;
#endif

    RCTIC(timer,RCT_5);
    // Calculate total sum of weights, and average CTF for each class (for SSNR estimation)
    RFLOAT sum_weight = 0.;
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
        sum_weight += wsum_model.pdf_class[iclass];

    // For multi-body refinement: it is possible we haven't done any bodies anymore, so sum_weight is zero
    // in that case we need to leave all parameters as they were
    if (sum_weight < XMIPP_EQUAL_ACCURACY)
        return;

    RFLOAT my_mu = mu;
    if (!do_grad || subset_size == -1)
        my_mu = 0.;

    // Update average norm_correction, don't update norm corrections anymore for multi-body refinements!
    if (do_norm_correction  && mymodel.nr_bodies == 1)
    {
        mymodel.avg_norm_correction *= my_mu;
        mymodel.avg_norm_correction += (1. - my_mu) * wsum_model.avg_norm_correction / sum_weight;
    }

    // Don't update group scales in maxCC, multi-body refinement, or when opt-in --per_particle_scale subsumes it
    if (do_scale_correction && !do_per_particle_scale && !( (iter==1 && do_firstiter_cc) || do_always_cc || mymodel.nr_bodies > 1 ) )
    {
        for (int igroup = 0; igroup < mymodel.nr_groups; igroup++)
        {
            mymodel.scale_correction[igroup] *= my_mu;
            if (wsum_model.wsum_reference_power[igroup] > 0.)
                mymodel.scale_correction[igroup] += (1. - my_mu) * wsum_model.wsum_signal_product[igroup] / wsum_model.wsum_reference_power[igroup];
            else
                mymodel.scale_correction[igroup] += (1. - my_mu);
        }

        // TODO! Avoid extremities in scale estimates, because they lead to catastrophic events and instabilities in refinement
        // Let's exclude anything bigger than 5x the median or smaller than 1/5 of the median...
        // Use the median instead of the mean, because it is much more robust to outliers.
        std::vector<RFLOAT> sorted = mymodel.scale_correction;
        std::sort(sorted.begin(), sorted.end());
        RFLOAT median = sorted[mymodel.nr_groups / 2];

        RFLOAT avg_scale_correction = 0., nr_part = 0.;
        for (int igroup = 0; igroup < mymodel.nr_groups; igroup++)
        {

            if (mymodel.scale_correction[igroup] > 5. * median)
                mymodel.scale_correction[igroup] = 5. * median;
            else if (mymodel.scale_correction[igroup] < median / 5.)
                mymodel.scale_correction[igroup] =  median / 5.;

            avg_scale_correction += (RFLOAT)(mymodel.nr_particles_per_group[igroup]) * mymodel.scale_correction[igroup];
            nr_part += (RFLOAT)(mymodel.nr_particles_per_group[igroup]);
        }

        // Constrain average scale_correction to one.
        avg_scale_correction /= nr_part;
        for (int igroup = 0; igroup < mymodel.nr_groups; igroup++)
        {
            mymodel.scale_correction[igroup] /= avg_scale_correction;
//#define DEBUG_UPDATE_SCALE
#ifdef DEBUG_UPDATE_SCALE
            if (verb > 0)
            {
                std::cerr<< "Group "<<igroup+1<<": scale_correction= "<<mymodel.scale_correction[igroup]<<std::endl;
                for (int i = 0; i < XSIZE(wsum_model.wsum_reference_power[igroup]); i++)
                    if (wsum_model.wsum_reference_power[igroup](i)> 0.)
                        std::cerr << " i= " << i << " XA= " << wsum_model.wsum_signal_product[igroup](i)
                                            << " A2= " << wsum_model.wsum_reference_power[igroup](i)
                                            << " XA/A2= " << wsum_model.wsum_signal_product[igroup](i)/wsum_model.wsum_reference_power[igroup](i) << std::endl;

            }
#endif
        }

    }
    RCTOC(timer,RCT_5);
    RCTIC(timer,RCT_6);
    // Update model.pdf_class vector (for each k)
    RFLOAT pdf_class_sum = 0;
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        // Update pdf_class (for SGD: update with taking mu into account! For non-SGD: mu equals zero)
        mymodel.pdf_class[iclass] *= my_mu;
        mymodel.pdf_class[iclass] += (1. - my_mu) * wsum_model.pdf_class[iclass] / sum_weight;

        // for 2D also update priors of translations for each class!
        if (mymodel.ref_dim == 2)
        {
            if (wsum_model.pdf_class[iclass] > 0.)
            {
                mymodel.prior_offset_class[iclass] *= my_mu;
                mymodel.prior_offset_class[iclass] += (1. - my_mu) * wsum_model.prior_offset_class[iclass] / sum_weight;
            }
            else
                mymodel.prior_offset_class[iclass].initZeros();
        }
        pdf_class_sum += mymodel.pdf_class[iclass];
    }
    if (pdf_class_sum > 0.)
        for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
            mymodel.pdf_class[iclass] /= pdf_class_sum;

    for (int iclass = 0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
    {
        // Use sampling.NrDirections() to include all directions (also those with zero prior probability for any given image)
        if (!(do_skip_align || do_skip_rotate))
        {
            for (int idir = 0; idir < sampling.NrDirections(); idir++)
            {
                if (do_som)
                    mymodel.pdf_direction[iclass](idir) = 1;
                else {
                    mymodel.pdf_direction[iclass](idir) *= my_mu;
                    mymodel.pdf_direction[iclass](idir) +=
                            (1. - my_mu) * wsum_model.pdf_direction[iclass](idir) / sum_weight;
                }
            }
        }
    }

    // Update sigma2_offset
    // Factor 2 because of the 2-dimensionality of the xy-plane
    if (!fix_sigma_offset && mymodel.nr_bodies == 1)
    {
        mymodel.sigma2_offset *= my_mu;
        if (mymodel.data_dim == 3 || mydata.is_tomo)
        {
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                mymodel.sigma2_offset += (1. - my_mu) * (wsum_model.sigma2_offset) / (2. * sum_weight);
            else
                mymodel.sigma2_offset += (1. - my_mu) * (wsum_model.sigma2_offset) / (3. * sum_weight);
        }
        else
        {
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                mymodel.sigma2_offset += (1. - my_mu) * (wsum_model.sigma2_offset) / (1. * sum_weight);
            else
                mymodel.sigma2_offset += (1. - my_mu) * (wsum_model.sigma2_offset) / (2. * sum_weight);
        }

        // Impose lower bound for offset sigma square
        if (mymodel.sigma2_offset < min_sigma2_offset)
            mymodel.sigma2_offset = min_sigma2_offset;
    }

    // TODO: update estimates for sigma2_rot, sigma2_tilt and sigma2_psi!
    RCTOC(timer,RCT_6);
    RCTIC(timer,RCT_7);
    // Also refrain from updating sigma_noise after the first iteration with first_iter_cc!
    if (!fix_sigma_noise && !((iter == 1 && do_firstiter_cc) || do_always_cc) )
    {
        bool do_subtomo_correction = wsum_model.sumw_stMulti[0].sum() > 0.;
        for (int igroup = 0; igroup < mymodel.nr_optics_groups; igroup++)
        {
            RFLOAT tsum = wsum_model.sigma2_noise[igroup].sum();
            if(tsum!=0)
            {
                // Factor 2 because of the 2-dimensionality of the complex-plane
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mymodel.sigma2_noise[igroup])
                {
                    DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) *= my_mu;

                    if (do_subtomo_correction && DIRECT_MULTIDIM_ELEM(wsum_model.sumw_stMulti[igroup], n) > 0.)
                    {
                        // If wsum_model.sumw_stMulti is zero, just keep the old sigma2_noise
                        DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) +=
                                (1. - my_mu) * DIRECT_MULTIDIM_ELEM(wsum_model.sigma2_noise[igroup], n) /
                                (2. * DIRECT_MULTIDIM_ELEM(wsum_model.sumw_stMulti[igroup], n) );
                    }
                    else
                    {
                        DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) +=
                                (1. - my_mu) * DIRECT_MULTIDIM_ELEM(wsum_model.sigma2_noise[igroup], n) /
                                (2. * wsum_model.sumw_group[igroup] * DIRECT_MULTIDIM_ELEM(Npix_per_shell, n));
                    }

                    // Watch out for all-zero sigma2 in case of CTF-premultiplication!
                    if (mydata.hasCtfPremultiplied())
                        DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) = XMIPP_MAX(DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n), 1e-15);

                    // With unequal box sizes and pixel sizes in optics groups, some pixels in the 1D-spectra may contain zeros:
                    // in that case, set sigma2_noise to the value in the previous pixel.
                    if (DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) < 1e-14 && n > 0)
                    {
                        DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n) = DIRECT_MULTIDIM_ELEM(mymodel.sigma2_noise[igroup], n-1);
                    }
                }
            }
        }
    }

    RCTOC(timer,RCT_7);
    RCTIC(timer,RCT_8);
    // After the first iteration the references are always CTF-corrected
    if (do_ctf_correction)
        refs_are_ctf_corrected = true;

    // Some statistics to output
    mymodel.LL = 	wsum_model.LL;
    if ((iter==1 && do_firstiter_cc) || do_always_cc)
        mymodel.LL /= sum_weight; // this now stores the average ccf
    mymodel.ave_Pmax = wsum_model.ave_Pmax / sum_weight;

    // After the first, special iteration, apply low-pass filter of -ini_high again
    if (iter == 1 && do_firstiter_cc)
    {
        initialLowPassFilterReferences();
        if (ini_high > 0.)
        {
            // Adjust the tau2_class and data_vs_prior_class, because they were calculated on the unfiltered maps
            // This is merely a matter of having correct output in the model.star file (these values are not used in the calculations)
            RFLOAT radius = mymodel.ori_size * mymodel.pixel_size / ini_high;
            radius -= WIDTH_FMASK_EDGE / 2.;
            RFLOAT radius_p = radius + WIDTH_FMASK_EDGE;

            for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
            {
                for (int rr = 0; rr < XSIZE(mymodel.tau2_class[iclass]); rr++)
                {
                    RFLOAT r = (RFLOAT)rr;
                    if (r < radius)
                        continue;
                    else if (r > radius_p)
                    {
                        DIRECT_A1D_ELEM(mymodel.tau2_class[iclass], rr) = 0.;
                        DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[iclass], rr) = 0.;
                    }
                    else
                    {
                        RFLOAT raisedcos = 0.5 - 0.5 * cos(PI * (radius_p - r) / WIDTH_FMASK_EDGE);
                        DIRECT_A1D_ELEM(mymodel.tau2_class[iclass], rr) *= raisedcos * raisedcos;
                        DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[iclass], rr) *= raisedcos * raisedcos;
                    }
                }
            }
        }

        if (do_generate_seeds && mymodel.nr_classes > 1)
        {
            // In the first CC-iteration only a single reference was used
            // Now copy this one reference to all K references, for seed generation in the second iteration
            for (int iclass = 1; iclass < mymodel.nr_classes; iclass++)
            {
                mymodel.tau2_class[iclass] =  mymodel.tau2_class[0];
                mymodel.data_vs_prior_class[iclass] = mymodel.data_vs_prior_class[0];
                mymodel.pdf_class[iclass] = mymodel.pdf_class[0] / mymodel.nr_classes;
                mymodel.pdf_direction[iclass] = mymodel.pdf_direction[0];
                mymodel.Iref[iclass] = mymodel.Iref[0];
            }
            mymodel.pdf_class[0] /= mymodel.nr_classes;
        }

    }
    RCTOC(timer,RCT_8);
#ifdef DEBUG
    std::cerr << "Leaving maximizationOtherParameters" << std::endl;
#endif
}


int MlOptimiser::maximizationGradientParameters() {

    if (do_som) {
        wsum_model.som.normalize_activity();
        mymodel.som.update_edge_activities(wsum_model.som, mu);
        mymodel.som.update_node_activities(wsum_model.som, mu);
    }

    int skip_class = -1;
    int nr_active_classes = 0;
    float wsum_mode_pdf_class_sum = 0;
    for (int i = 0; i < mymodel.nr_classes; i ++) {
        wsum_mode_pdf_class_sum += wsum_model.pdf_class[i];
        if (mymodel.pdf_class[i] > 0.)
            nr_active_classes ++;
    }

    const int nr_cb = mymodel.nr_classes * mymodel.nr_bodies;
    const bool do_omp_grad = ((canParalleliseClasses2D() || (mymodel.ref_dim == 3 && nr_cb > 1 && mymodel.nr_bodies == 1)) && nr_threads > 1);
    const int n_omp_grad = do_omp_grad ? std::min(nr_threads, nr_cb) : 1;
    const int inner_threads = do_omp_grad ? 1 : nr_threads;

    std::vector<float> avg_class_errors(nr_cb, 0);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_omp_grad) if(do_omp_grad)
    for (int iclass = 0; iclass < nr_cb; iclass++)
    {
        mymodel.class_age[iclass] += wsum_model.pdf_class[iclass]/wsum_mode_pdf_class_sum;

        if (mymodel.pdf_class[iclass] > 0. || mymodel.nr_bodies > 1)
        {
            if ((wsum_model.BPref[iclass].weight).sum() > XMIPP_EQUAL_ACCURACY)
            {
                wsum_model.BPref[iclass].reweightGrad(inner_threads);
                wsum_model.BPref[iclass].getFristMoment(
                        mymodel.Igrad1[iclass], 0.9, inner_threads);

                if (grad_pseudo_halfsets)
                {
                    int iclass_half = iclass + mymodel.nr_classes;
                    wsum_model.BPref[iclass_half].reweightGrad(inner_threads);
                    wsum_model.BPref[iclass_half].getFristMoment(
                            mymodel.Igrad1[iclass_half], 0.9, inner_threads);
                    wsum_model.BPref[iclass].getSecondMoment(
                            mymodel.Igrad2[iclass],
                            wsum_model.BPref[iclass_half].data, 0.999, inner_threads);
                    wsum_model.BPref[iclass].applyMomenta(
                            mymodel.Igrad1[iclass],
                            mymodel.Igrad1[iclass_half],
                            mymodel.Igrad2[iclass], inner_threads);
                }
                else
                {
                    MultidimArray<Complex> dummy;
                    wsum_model.BPref[iclass].getSecondMoment(
                            mymodel.Igrad2[iclass],
                            dummy, 0.999, inner_threads);
                    wsum_model.BPref[iclass].applyMomenta(
                            mymodel.Igrad1[iclass],
                            dummy,
                            mymodel.Igrad2[iclass], inner_threads);
                }

                RFLOAT avg_grad(0);
                for (unsigned i = 0; i < wsum_model.BPref[iclass].data.nzyxdim; i++)
                    avg_grad += norm(wsum_model.BPref[iclass].data.data[i]);
                avg_grad /= (RFLOAT) wsum_model.BPref[iclass].data.nzyxdim;

                avg_class_errors[iclass] = avg_grad * mymodel.pdf_class[iclass];
            }
        }
    }

    if (grad_ini_iter < iter && iter < grad_ini_iter + grad_inbetween_iter) {
        int drop_class_idx = -1, expand_class_idx = -1;

        // Determine the class with the largest average error to expand
        std::vector<unsigned> s = SomGraph::arg_sort(avg_class_errors, false);
        expand_class_idx = s[0];

        // Determine if a class should be dropped
        if (class_inactivity_threshold > 0) {
            std::vector<unsigned> idx = SomGraph::arg_sort(mymodel.pdf_class);
            int most_inactive = idx[0];
            if (mymodel.pdf_class[most_inactive] < class_inactivity_threshold/(float) nr_active_classes)
                drop_class_idx = most_inactive;
        }

        // If both drop and expand are set, replace drop with expand
        if (drop_class_idx != -1 && expand_class_idx != -1) {
            mymodel.reset_class(drop_class_idx, expand_class_idx);
            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.Igrad1[drop_class_idx]) { // Dampen momentum
                mymodel.Igrad1[drop_class_idx].data[i].real *= 0.9;
                mymodel.Igrad1[drop_class_idx].data[i].imag *= 0.9;
            }
            mymodel.class_age[drop_class_idx] = mymodel.class_age[expand_class_idx] * 0.9;
            skip_class = drop_class_idx;
        }

        // If SOM, sometimes expand without a drop
        if (do_som && expand_class_idx != -1 &&
            mymodel.som.get_node_count() < mymodel.nr_classes &&
            iter - mymodel.last_som_add_iter > 3) {
            unsigned nn = mymodel.som.add_node(expand_class_idx, 0); //TODO Should be a parameter
            mymodel.reset_class(nn, expand_class_idx);
            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.Igrad1[drop_class_idx]) { // Dampen momentum
                mymodel.Igrad1[nn].data[i].real *= 0.9;
                mymodel.Igrad1[nn].data[i].imag *= 0.9;
            }
            mymodel.class_age[nn] = mymodel.class_age[expand_class_idx] * 0.5;
            skip_class = nn;
            mymodel.last_som_add_iter = iter;
            std::cerr << "Expanding class " << expand_class_idx << std::endl;
        }
    }

    return skip_class;
}

void MlOptimiser::solventFlatten()
{
#ifdef DEBUG
    std::cerr << "Entering MlOptimiser::solventFlatten" << std::endl;
#endif

    // If we're doing multibody refinement: don't do solvent flattening anymore. This is already done per body
    if (mymodel.nr_bodies > 1)
        return;

    // First read solvent mask from disc, or pre-calculate it (cached across iterations)
    const long int ref_x = XSIZE(mymodel.Iref[0]);
    const long int ref_y = YSIZE(mymodel.Iref[0]);
    const long int ref_z = ZSIZE(mymodel.Iref[0]);
    const bool cache_hit = solvent_mask_cache.valid
        && solvent_mask_cache.fn_mask == fn_mask
        && solvent_mask_cache.fn_mask2 == fn_mask2
        && solvent_mask_cache.fn_lowpass_mask == fn_lowpass_mask
        && solvent_mask_cache.particle_diameter == particle_diameter
        && solvent_mask_cache.width_mask_edge == width_mask_edge
        && solvent_mask_cache.pixel_size == mymodel.pixel_size
        && solvent_mask_cache.xdim == ref_x
        && solvent_mask_cache.ydim == ref_y
        && solvent_mask_cache.zdim == ref_z
        && solvent_mask_cache.ref_dim == mymodel.ref_dim
        && solvent_mask_cache.do_helical_refine == do_helical_refine
        && solvent_mask_cache.ignore_helical_symmetry == ignore_helical_symmetry
        && solvent_mask_cache.helical_tube_inner_diameter == helical_tube_inner_diameter
        && solvent_mask_cache.helical_tube_outer_diameter == helical_tube_outer_diameter;

    if (!cache_hit)
    {
        Image<RFLOAT> Isolvent, Isolvent2, Ilowpass;
        Isolvent().resize(mymodel.Iref[0]);
        Isolvent().setXmippOrigin();
        Isolvent().initZeros();
        if (fn_mask == "None")
        {
            // Jun09,2015 - Shaoda, Helical refinement
            // Solvent flatten for helices has already been done in 'makeHelicalReferenceInRealSpace()'
            if (do_helical_refine && mymodel.ref_dim == 3)
            {
                if (ignore_helical_symmetry)
                {
                    createCylindricalReference(
                            Isolvent(),
                            XSIZE(mymodel.Iref[0]),
                            helical_tube_inner_diameter / mymodel.pixel_size,
                            helical_tube_outer_diameter / mymodel.pixel_size,
                            width_mask_edge);
                }
                else
                {
                    Isolvent().initConstant(1.);
                }
            }
            else
            {
                const RFLOAT radius = (particle_diameter / (2. * mymodel.pixel_size));
                const RFLOAT radius_p = radius + width_mask_edge;
                const long int k0 = STARTINGZ(Isolvent()), k1 = FINISHINGZ(Isolvent());
                const long int i0 = STARTINGY(Isolvent()), i1 = FINISHINGY(Isolvent());
                const long int j0 = STARTINGX(Isolvent()), j1 = FINISHINGX(Isolvent());
                #pragma omp parallel for schedule(static) num_threads(nr_threads) if(MULTIDIM_SIZE(Isolvent()) > 262144)
                for (long int k = k0; k <= k1; k++)
                {
                    const RFLOAT k2 = (RFLOAT)(k * k);
                    for (long int i = i0; i <= i1; i++)
                    {
                        const RFLOAT k2_i2 = k2 + (RFLOAT)(i * i);
                        for (long int j = j0; j <= j1; j++)
                        {
                            RFLOAT r = sqrt(k2_i2 + (RFLOAT)(j * j));
                            if (r < radius)
                                A3D_ELEM(Isolvent(), k, i, j) = 1.;
                            else if (r > radius_p)
                                A3D_ELEM(Isolvent(), k, i, j) = 0.;
                            else
                                A3D_ELEM(Isolvent(), k, i, j) = 0.5 - 0.5 * cos(PI * (radius_p - r) / width_mask_edge);
                        }
                    }
                }
            }
        }
        else
        {
            Isolvent.read(fn_mask);
            Isolvent().setXmippOrigin();

            if (Isolvent().computeMin() < 0. || Isolvent().computeMax() > 1.)
                REPORT_ERROR("MlOptimiser::solventFlatten: ERROR solvent mask should contain values between 0 and 1 only...");
        }

        // Also read a second solvent mask if necessary
        if (fn_mask2 != "None")
        {
            Isolvent2.read(fn_mask2);
            Isolvent2().setXmippOrigin();
            if (!Isolvent2().sameShape(Isolvent()))
                REPORT_ERROR("MlOptimiser::solventFlatten ERROR: second solvent mask is of incorrect size.");
        }

        // Also read a lowpass mask if necessary
        if (fn_lowpass_mask != "None")
        {
            Ilowpass.read(fn_lowpass_mask);
            Ilowpass().setXmippOrigin();
            if (!Ilowpass().sameShape(Isolvent()))
                REPORT_ERROR("MlOptimiser::solventFlatten ERROR: second solvent mask is of incorrect size.");
        }

        solvent_mask_cache.mask1.moveFrom(Isolvent());
        if (fn_mask2 != "None")
            solvent_mask_cache.mask2.moveFrom(Isolvent2());
        else
            solvent_mask_cache.mask2.clear();
        if (fn_lowpass_mask != "None")
            solvent_mask_cache.lowpass_mask.moveFrom(Ilowpass());
        else
            solvent_mask_cache.lowpass_mask.clear();

        solvent_mask_cache.fn_mask = fn_mask;
        solvent_mask_cache.fn_mask2 = fn_mask2;
        solvent_mask_cache.fn_lowpass_mask = fn_lowpass_mask;
        solvent_mask_cache.particle_diameter = particle_diameter;
        solvent_mask_cache.width_mask_edge = width_mask_edge;
        solvent_mask_cache.pixel_size = mymodel.pixel_size;
        solvent_mask_cache.xdim = ref_x;
        solvent_mask_cache.ydim = ref_y;
        solvent_mask_cache.zdim = ref_z;
        solvent_mask_cache.ref_dim = mymodel.ref_dim;
        solvent_mask_cache.do_helical_refine = do_helical_refine;
        solvent_mask_cache.ignore_helical_symmetry = ignore_helical_symmetry;
        solvent_mask_cache.helical_tube_inner_diameter = helical_tube_inner_diameter;
        solvent_mask_cache.helical_tube_outer_diameter = helical_tube_outer_diameter;
        solvent_mask_cache.valid = true;
    }

    const MultidimArray<RFLOAT> &Isolvent_arr = solvent_mask_cache.mask1;

    // Validate all class shapes serially BEFORE entering any OpenMP region so REPORT_ERROR never throws in parallel
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        if (!mymodel.Iref[iclass].sameShape(Isolvent_arr))
            REPORT_ERROR("MlOptimiser::solventFlatten ERROR: solvent mask is of incorrect size.");
    }

    bool do_omp_solv = (canParalleliseClasses2D() && nr_threads > 1);
    int n_omp_solv = do_omp_solv ? std::min(nr_threads, mymodel.nr_classes) : 1;
    if (!do_omp_solv && cpu_sa::par3dMode() > 0 && mymodel.ref_dim == 3 &&
        mymodel.nr_classes > 1 && mymodel.nr_bodies == 1 && nr_threads > 1)
    {
        if (fn_lowpass_mask != "None")
        {
            const uint64_t vol_bytes = std::max<uint64_t>(1ULL << 16, (uint64_t)MULTIDIM_SIZE(mymodel.Iref[0]) * (uint64_t)sizeof(RFLOAT));
            const uint64_t ws_bytes = 3ULL * vol_bytes;
            const uint64_t avail_ram = PoolPrefetch::queryAvailableRamBytes();
            const char *lsize_env = std::getenv("OMPI_COMM_WORLD_LOCAL_SIZE");
            if (lsize_env == NULL || lsize_env[0] == '\0') lsize_env = std::getenv("PMI_LOCAL_SIZE");
            const uint64_t rank_div = (lsize_env && lsize_env[0]) ? (uint64_t)std::max(1, std::atoi(lsize_env)) : 1ULL;
            const int max_by_ram = (avail_ram > 0)
                ? (int)std::max<uint64_t>(1ULL, (uint64_t)((double)avail_ram * 0.70) / (ws_bytes * rank_div))
                : 1;
            n_omp_solv = std::min<int>(mymodel.nr_classes, std::min<int>(nr_threads, max_by_ram));
        }
        else
        {
            n_omp_solv = std::min<int>(mymodel.nr_classes, nr_threads);
        }
        do_omp_solv = (n_omp_solv > 1);
    }
    std::unique_ptr<ScopedFftwPlanThreads> solv_fftw_guard;
    if (do_omp_solv && fn_lowpass_mask != "None")
        solv_fftw_guard.reset(new ScopedFftwPlanThreads(1));

    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_omp_solv) if(do_omp_solv)
    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
    {
        MultidimArray<RFLOAT> Itmp;
        if (fn_lowpass_mask != "None")
        {
            Itmp = mymodel.Iref[iclass];
            Itmp *= solvent_mask_cache.lowpass_mask;
            lowPassFilterMap(Itmp, lowpass, mymodel.pixel_size);
        }

        // Then apply the expanded solvent mask to the map
        {
            RFLOAT *ref_p = MULTIDIM_ARRAY(mymodel.Iref[iclass]);
            const RFLOAT *mask_p = MULTIDIM_ARRAY(Isolvent_arr);
            const long int nsz = MULTIDIM_SIZE(mymodel.Iref[iclass]);
            const bool use_inner_omp = (nsz > 262144)
#ifdef _OPENMP
                && !omp_in_parallel()
#endif
                ;
            #pragma omp parallel for schedule(static) num_threads(nr_threads) if(use_inner_omp)
            for (long int n = 0; n < nsz; n++)
                ref_p[n] *= mask_p[n];
        }

        if (fn_lowpass_mask != "None")
            mymodel.Iref[iclass] += Itmp;

        // Apply a second solvent mask if necessary
        // This may for example be useful to set the interior of icosahedral viruses to a constant density value that is higher than the solvent
        // Invert the solvent mask, so that an input mask can be given where 1 is the masked area and 0 is protein....
        if (fn_mask2 != "None")
            softMaskOutsideMap(mymodel.Iref[iclass], solvent_mask_cache.mask2, true);

    } // end for iclass
#ifdef DEBUG
    std::cerr << "Leaving MlOptimiser::solventFlatten" << std::endl;
#endif

}

void MlOptimiser::updateCurrentResolution()
{
#ifdef DEBUG
    std::cerr << "Entering MlOptimiser::updateCurrentResolution" << std::endl;
#endif
    {
        RFLOAT best_current_resolution = 0.;
        int nr_iter_wo_resol_gain_sum_bodies = 0;
        for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
        {

            int maxres = 0;
            if (do_map)
            {
                // Set current resolution
                if (ini_high > 0. && (iter == 0 || (iter == 1 && do_firstiter_cc)))
                {
                    maxres = ROUND(mymodel.ori_size * mymodel.pixel_size / ini_high);
                }
                else
                {
                    // Calculate at which resolution shell the data_vs_prior drops below 1
                    int ires;
                    for (int iclass = 0; iclass < mymodel.nr_classes; iclass++)
                    {
                        int iclass_body = (mymodel.nr_bodies > 1) ? ibody: iclass;
                        for (ires = 1; ires < mymodel.ori_size/2; ires++)
                        {
                            if (DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[iclass_body], ires) < 1.)
                                break;
                        }
                        // Subtract one shell to be back on the safe side
                        ires--;

                        if (do_split_random_halves && do_auto_refine)
                        {
                            // Let's also try and check from the high-res side. Sometimes phase-randomisation gives artefacts
                            int ires2;
                            for (ires2 = mymodel.ori_size/2-1; ires2 >= ires; ires2--)
                            {
                                if (DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[iclass_body], ires2) > 1.)
                                    break;
                            }
                            if (ires2 > ires + 3)
                            {
                                if (verb > 0)
                                {
                                    float higher = mymodel.getResolutionAngstrom(ires2);
                                    float lower  = mymodel.getResolutionAngstrom(ires);
                                    if (mymodel.nr_bodies > 1)
                                    {
                                        std::cerr << " WARNING: For the " << ibody+1 << "th body:" << std::endl;
                                        std::cerr << " WARNING: FSC dipped below 0.5 and rose again. Using higher resolution of "
                                                  << higher << " A, instead of " << lower << " A." << std::endl;
                                        std::cerr << "          This is not necessarily a bad thing. Often it is caused by too tight masks." << std::endl;
                                    }
                                }
                                ires = ires2;
                            }
                        }

                        if (ires > maxres)
                            maxres = ires;
                    }

                    // Never allow smaller maxres than minres_map
                    maxres = XMIPP_MAX(maxres, minres_map);
                }
            }
            else
            {
                // If we are not doing MAP-estimation, set maxres to Nyquist
                maxres = mymodel.ori_size/2;
            }
            RFLOAT newres = mymodel.getResolution(maxres);

            // best resolution over all bodies
            best_current_resolution = XMIPP_MAX(best_current_resolution, newres);

            // Check whether resolution improved, if not increase nr_iter_wo_resol_gain
            //if (newres <= best_resol_thus_far)
            if (newres <= mymodel.current_resolution+0.0001) // Add 0.0001 to avoid problems due to rounding error
                nr_iter_wo_resol_gain_sum_bodies++;
            else
                nr_iter_wo_resol_gain = 0;

            // Store best resolution thus far (but no longer do anything with it anymore...)
            if (newres > best_resol_thus_far)
                best_resol_thus_far = newres;

        } // end for ibody

        // Set the new resolution to be the highest resolution over all bodies
        mymodel.current_resolution = best_current_resolution;

        if (nr_iter_wo_resol_gain_sum_bodies == mymodel.nr_bodies)
            nr_iter_wo_resol_gain++;
    }

#ifdef DEBUG
    std::cerr << "Leaving MlOptimiser::updateCurrentResolution" << std::endl;
#endif

}

void MlOptimiser::updateImageSizeAndResolutionPointers()
{

    // Increment the current_size
    // If we are far from convergence (in the initial stages of refinement) take steps of 25% the image size
    // Do this whenever the FSC at the current_size is larger than 0.2, but NOT when this is in combination with very low Pmax values,
    // in the latter case, over-marginalisation may lead to spuriously high FSCs (2 smoothed maps may look very similar at high-res: all zero!)
    //
    int maxres = mymodel.getPixelFromResolution(mymodel.current_resolution);
    if (mymodel.ave_Pmax > 0.1 && has_high_fsc_at_limit)
    {
        maxres += ROUND(0.25 * mymodel.ori_size / 2);
    }
    else
    {
        // If we are near our resolution limit, use incr_size (by default 10 shells)
        maxres += incr_size;
    }

    // Go back from resolution shells (i.e. radius) to image size, which are BTW always even...
    mymodel.current_size = maxres * 2;

    // Go all the way because resolution increase may be substantial
    if (do_use_all_data)
        mymodel.current_size = mymodel.ori_size;

    // current_size can never be larger than ori_size:
    mymodel.current_size = XMIPP_MIN(mymodel.current_size, mymodel.ori_size);

    // The current size is also used in wsum_model (in unpacking)
    wsum_model.current_size = mymodel.current_size;

    // Calculate number of pixels per resolution shell (only depends on ori_size & data_dim; compute once without allocating aux)
    if (XSIZE(Npix_per_shell) != mymodel.ori_size / 2 + 1)
    {
        const long int zdim = (mymodel.data_dim == 3) ? mymodel.ori_size : 1;
        const long int ydim = mymodel.ori_size;
        const long int xdim = mymodel.ori_size / 2 + 1;
        Npix_per_shell.initZeros(xdim);
        for (long int k = 0; k < zdim; k++)
        {
            const long int kp = (k < xdim) ? k : k - zdim;
            const long int kp2 = kp * kp;
            for (long int i = 0; i < ydim; i++)
            {
                const long int ip = (i < xdim) ? i : i - ydim;
                const long int kp2_ip2 = kp2 + ip * ip;
                for (long int j = 0; j < xdim; j++)
                {
                    const int ires = ROUND(sqrt((RFLOAT)(kp2_ip2 + j * j)));
                    // Exclude points beyond XSIZE(Npix_per_shell), and exclude half of the x=0 column that is stored twice in FFTW
                    if (ires < xdim && !(j == 0 && ip < 0))
                        Npix_per_shell(ires) += 1;
                }
            }
        }
    }

    // Also set sizes for the images in all optics groups
    int nr_optics_groups = mydata.numberOfOpticsGroups();
    image_coarse_size.resize(nr_optics_groups);
    image_current_size.resize(nr_optics_groups);
    image_full_size.resize(nr_optics_groups);
    Mresol_fine.resize(nr_optics_groups);
    Mresol_coarse.resize(nr_optics_groups);
    if (cached_mresol_data_dim != mymodel.data_dim || (int)cached_mresol_fine_size.size() != nr_optics_groups)
    {
        cached_mresol_fine_size.assign(nr_optics_groups, -1);
        cached_mresol_coarse_size.assign(nr_optics_groups, -1);
        cached_mresol_data_dim = mymodel.data_dim;
    }
    for (int optics_group = 0; optics_group < nr_optics_groups; optics_group++)
    {

        RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
        int my_image_size = mydata.getOpticsImageSize(optics_group);
        RFLOAT remap_sizes = (my_pixel_size * my_image_size) / (mymodel.pixel_size * mymodel.ori_size);

        image_full_size[optics_group] = my_image_size;
        // Remap from model size to mysize, and keep even!
        image_current_size[optics_group] = 2 * CEIL(0.5 * remap_sizes * mymodel.current_size);
        // Current size can never become bigger than original image size for this optics_group!
        image_current_size[optics_group] = XMIPP_MIN(my_image_size, image_current_size[optics_group]);

        int my_max_coarse_size = (max_coarse_size > 0) ?  remap_sizes * max_coarse_size : image_full_size[optics_group];

        // Update coarse_size
        if (strict_highres_exp > 0.)
        {
            // Strictly limit the coarse size to the one corresponding to strict_highres_exp
            image_coarse_size[optics_group] = 2 * ROUND((RFLOAT)(remap_sizes * mymodel.ori_size * mymodel.pixel_size / strict_highres_exp));
        }
        else if (adaptive_oversampling > 0.)
        {
            // Dependency of coarse_size on the angular sampling used in the first pass
            RFLOAT rotated_distance = (sampling.getAngularSampling() / 360.) * PI * particle_diameter;
            RFLOAT keepsafe_factor = (mymodel.ref_dim == 3) ? 1.2 : 1.5;
            RFLOAT coarse_resolution = rotated_distance / keepsafe_factor;
            // Note coarse_size should be even-valued!
            image_coarse_size[optics_group] = 2 * CEIL(remap_sizes * mymodel.pixel_size * mymodel.ori_size / coarse_resolution);
            // Coarse size can never be larger than max_coarse_size
            image_coarse_size[optics_group] = XMIPP_MIN(my_max_coarse_size, image_coarse_size[optics_group]);
        }
        else
        {
            image_coarse_size[optics_group] = image_current_size[optics_group];
        }

        // Coarse_size can never become bigger than current_size
        image_coarse_size[optics_group] = XMIPP_MIN(image_current_size[optics_group], image_coarse_size[optics_group]);

        /// Also update the resolution pointers here (cached when current/coarse sizes unchanged)
        if (cached_mresol_fine_size[optics_group] != image_current_size[optics_group] ||
            MULTIDIM_SIZE(Mresol_fine[optics_group]) == 0)
        {
            if (mymodel.data_dim == 3)
                Mresol_fine[optics_group].resize(image_current_size[optics_group], image_current_size[optics_group], (image_current_size[optics_group] / 2 + 1));
            else
                Mresol_fine[optics_group].resize(image_current_size[optics_group], (image_current_size[optics_group] / 2 + 1));
            Mresol_fine[optics_group].initConstant(-1);
            FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Mresol_fine[optics_group])
            {
                int ires = ROUND(sqrt((RFLOAT)(kp*kp + ip*ip + jp*jp)));
                // Exclude points beyond ires, and exclude half (y<0) of the x=0 column that is stored twice in FFTW
                if (ires < image_current_size[optics_group] / 2 + 1  && !(jp==0 && ip < 0))
                {
                    DIRECT_A3D_ELEM(Mresol_fine[optics_group], k, i, j) = ires;
                }
            }
            cached_mresol_fine_size[optics_group] = image_current_size[optics_group];
        }

        if (cached_mresol_coarse_size[optics_group] != image_coarse_size[optics_group] ||
            MULTIDIM_SIZE(Mresol_coarse[optics_group]) == 0)
        {
            if (mymodel.data_dim == 3)
                Mresol_coarse[optics_group].resize(image_coarse_size[optics_group], image_coarse_size[optics_group], (image_coarse_size[optics_group] / 2 + 1));
            else
                Mresol_coarse[optics_group].resize(image_coarse_size[optics_group], (image_coarse_size[optics_group] / 2 + 1));

            Mresol_coarse[optics_group].initConstant(-1);
            FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Mresol_coarse[optics_group])
            {
                int ires = ROUND(sqrt((RFLOAT)(kp*kp + ip*ip + jp*jp)));
                // Exclude points beyond ires, and exclude half (y<0) of the x=0 column that is stored twice in FFTW
                if (ires < (image_coarse_size[optics_group] / 2 + 1) && !(jp==0 && ip < 0))
                {
                    DIRECT_A3D_ELEM(Mresol_coarse[optics_group], k, i, j) = ires;
                }
            }
            cached_mresol_coarse_size[optics_group] = image_coarse_size[optics_group];
        }

//#define DEBUG_MRESOL
#ifdef DEBUG_MRESOL
        Image<RFLOAT> img;
        img().resize(YSIZE(Mresol_fine[optics_group]),XSIZE(Mresol_fine[optics_group]));
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(img())
        {
            DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
        }
        img.write("Mresol_fine.mrc");
        img().resize(YSIZE(Mresol_coarse[optics_group]),XSIZE(Mresol_coarse[optics_group]));
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(img())
        {
            DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(Mresol_coarse[optics_group], n);
        }
        img.write("Mresol_coarse.mrc");
#endif

#ifdef DEBUG
        std::cerr << " current_size= " << mymodel.current_size << " optics_group= " << optics_group << " image_current_size= " << image_current_size[optics_group] << " image_coarse_size= " << image_coarse_size[optics_group] << " current_resolution= " << mymodel.current_resolution << std::endl;
#endif

    } // end loop optics_group


}


void MlOptimiser::getFourierTransformsAndCtfs(
        long int part_id, int ibody, int metadata_offset,
        std::vector<MultidimArray<Complex > > &exp_Fimg,
        std::vector<MultidimArray<Complex > > &exp_Fimg_nomask,
        std::vector<MultidimArray<RFLOAT> > &exp_Fctf,
        Matrix1D<RFLOAT> &exp_old_offset,
        Matrix1D<RFLOAT> &exp_prior,
        std::vector<MultidimArray<RFLOAT> > &exp_power_img,
        std::vector<RFLOAT> &exp_highres_Xi2_img,
        std::vector<int> &exp_pointer_dir_nonzeroprior,
        std::vector<int> &exp_pointer_psi_nonzeroprior,
        std::vector<RFLOAT> &exp_directions_prior,
        std::vector<RFLOAT> &exp_psi_prior,
        MultidimArray<RFLOAT> &exp_STMulti)
{

    Matrix2D<RFLOAT> Aori;
    int shiftdim = (mymodel.data_dim == 3 || mydata.is_tomo) ? 3 : 2 ;
    Matrix1D<RFLOAT> my_projected_com(shiftdim), my_refined_ibody_offset(shiftdim);
    int exp_nr_images = mydata.numberOfImagesInParticle(part_id);

    // Get the norm_correction (for multi-body refinement: still use the one from the consensus refinement!)
    RFLOAT normcorr = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM);

    // Safeguard against gold-standard separation
    if (do_split_random_halves)
    {
        int halfset = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NR_SIGN);
        if (halfset != my_halfset)
        {
            std::cerr << "BUG!!! halfset= " << halfset << " my_halfset= " << my_halfset << " part_id= " << part_id << std::endl;
            REPORT_ERROR("BUG! Mixing gold-standard separation!!!!");
        }
    }

    // Get the old offsets and the priors on the offsets
    // Sjors 5mar18: it is very important that my_old_offset has baseMLO->mymodel.data_dim and not just (3), as transformCartesianAndHelicalCoords will give different results!!!
    Matrix1D<RFLOAT> my_old_offset(shiftdim), my_prior(shiftdim), my_old_offset_ori;

    int icol_rot, icol_tilt, icol_psi, icol_xoff, icol_yoff, icol_zoff;
    XX(my_old_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF);
    XX(my_prior)      = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF_PRIOR);
    YY(my_old_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF);
    YY(my_prior)      = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF_PRIOR);
    if (mymodel.data_dim == 3 || mydata.is_tomo)
    {
        ZZ(my_old_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF);
        ZZ(my_prior)      = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF_PRIOR);
    }

    if (mymodel.nr_bodies > 1)
    {

        // 17May2017: Shift image to the projected COM for this body!
        // Aori is the original transformation matrix of the consensus refinement
        Euler_angles2matrix(DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT),
                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT),
                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI), Aori, false);
        my_projected_com = Aori * mymodel.com_bodies[ibody];
        // This will have made my_projected_com of size 3 again! resize to mymodel.data_dim
        int shiftdim = (mymodel.data_dim == 3 || mydata.is_tomo) ? 3 : 2 ;
        my_projected_com.resize(shiftdim);

#ifdef DEBUG_BODIES
        if (part_id == ROUND(debug1))
            {
                std::cerr << "ibody: " << ibody+1 << " projected COM: " << XX(my_projected_com) << " , " << YY(my_projected_com) << std::endl;
                std::cerr << "ibody: " << ibody+1 << " consensus offset: " << XX(my_old_offset) << " , " << YY(my_old_offset) << std::endl;
            }
#endif

        // Subtract the projected COM offset, to position this body in the center
        // Also keep the my_old_offset in my_old_offset_ori
        my_old_offset_ori = my_old_offset;
        my_old_offset -= my_projected_com;

        // Also get refined offset for this body
        icol_xoff = 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_yoff = 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_zoff = 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        XX(my_refined_ibody_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_xoff);
        YY(my_refined_ibody_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_yoff);
        if (mymodel.data_dim == 3 || mydata.is_tomo)
            ZZ(my_refined_ibody_offset) = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_zoff);

        // For multi-body refinement: set the priors of the translations to zero (i.e. everything centred around consensus offset)
        my_prior.initZeros();

#ifdef DEBUG_BODIES
        if (part_id == ROUND(debug1))
                    {
                        std::cerr << "ibody: " << ibody+1 << " refined x,y= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_xoff)
                                << "  , " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_yoff) << std::endl;
                        std::cerr << "FINAL translation ibody: " << ibody+1 << " : " << XX(my_old_offset) << " , " << YY(my_old_offset) << std::endl;
                    }
#endif


    }

    // Uninitialised priors were set to 999.
    if (XX(my_prior) > 998.99 && XX(my_prior) < 999.01)
        XX(my_prior) = 0.;
    if (YY(my_prior) > 998.99 && YY(my_prior) < 999.01)
        YY(my_prior) = 0.;
    if (mymodel.data_dim == 3 || mydata.is_tomo && ZZ(my_prior) > 998.99 && ZZ(my_prior) < 999.01)
        ZZ(my_prior) = 0.;

    // Focused COM center pivot (box -> pivot): shift BOTH my_old_offset AND my_prior by -p_com(A_old)
    if (do_focused_center_pivot)
    {
        RFLOAT pcom_x = 0., pcom_y = 0.;
        computeFocusedComShift2D(
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT),
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT),
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI),
            mydata.getImagePixelSize(part_id), pcom_x, pcom_y);
        XX(my_old_offset) -= pcom_x;
        YY(my_old_offset) -= pcom_y;
        XX(my_prior) -= pcom_x;
        YY(my_prior) -= pcom_y;
    }

    // Store the prior on translations
    exp_prior = my_prior;

    // Orientational priors
    if (mymodel.nr_bodies > 1 )
    {

        // Centre local searches around the orientation from the previous iteration, this one goes with overall sigma2_ang
        // On top of that, apply prior on the deviation from (0,0,0) with mymodel.sigma_tilt_bodies[ibody] and mymodel.sigma_psi_bodies[ibody]
        icol_rot  = 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_tilt = 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_psi  = 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        RFLOAT prior_rot  = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_rot);
        RFLOAT prior_tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_tilt);
        RFLOAT prior_psi =  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_psi);
        sampling.selectOrientationsWithNonZeroPriorProbability(prior_rot, prior_tilt, prior_psi,
                                                               sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                                               exp_pointer_dir_nonzeroprior, exp_directions_prior,
                                                               exp_pointer_psi_nonzeroprior, exp_psi_prior, false, 3.,
                                                               mymodel.sigma_tilt_bodies[ibody], mymodel.sigma_psi_bodies[ibody]);

    }
    else if (mymodel.orientational_prior_mode != NOPRIOR && !(do_skip_align || do_skip_rotate || do_only_sample_tilt))
    {
        // First try if there are some fixed prior angles
        // For multi-body refinements, ignore the original priors and get the refined residual angles from the previous iteration
        RFLOAT prior_rot =  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT_PRIOR);
        RFLOAT prior_tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT_PRIOR);
        RFLOAT prior_psi =  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR);
        RFLOAT prior_psi_flip_ratio = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR_FLIP_RATIO);
        RFLOAT prior_rot_flip_ratio = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT_PRIOR_FLIP_RATIO);  // Kthurber

        bool do_auto_refine_local_searches = (do_auto_refine || do_auto_sampling) && (sampling.healpix_order >= autosampling_hporder_local_searches);
        bool do_classification_local_searches = (!do_auto_refine) && (mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI)
                                                && (mymodel.sigma2_rot > 0.) && (mymodel.sigma2_tilt > 0.) && (mymodel.sigma2_psi > 0.);
        bool do_local_angular_searches = (do_auto_refine_local_searches) || (do_classification_local_searches);

        // If there were no defined priors (i.e. their values were 999.), then use the "normal" angles
        // Also do this for local angular searches when not doing helical refinement (e.g. for subtomograms picked on certain geometries)
        // Note that helical refinement deals with priors in a special manner... So leave that untouched...
        if ( (prior_rot > 998.99 && prior_rot < 999.01) || (!do_helical_refine && do_local_angular_searches && !keep_angular_priors_fixed) )
            prior_rot = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
        if ( (prior_tilt > 998.99 && prior_tilt < 999.01) || (!do_helical_refine && do_local_angular_searches && !keep_angular_priors_fixed) )
            prior_tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
        if ( (prior_psi > 998.99 && prior_psi < 999.01) || (!do_helical_refine && do_local_angular_searches && !keep_angular_priors_fixed) )
            prior_psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
        if (prior_psi_flip_ratio > 998.99 && prior_psi_flip_ratio < 999.01)
            prior_psi_flip_ratio = 0.5;
        if (prior_rot_flip_ratio > 998.99 && prior_rot_flip_ratio < 999.01) // Kthurber
            prior_rot_flip_ratio = 0.5; // Kthurber

        // Select only those orientations that have non-zero prior probability
        // Jun04,2015 - Shaoda & Sjors, bimodal psi searches for helices
        if (do_helical_refine && mymodel.ref_dim == 3)
        {
            sampling.selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction(prior_rot, prior_tilt, prior_psi,
                                                                                             sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                                                                             exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior,
                                                                                             do_local_angular_searches, prior_psi_flip_ratio, prior_rot_flip_ratio);
        }
        else
        {
            sampling.selectOrientationsWithNonZeroPriorProbability(prior_rot, prior_tilt, prior_psi,
                                                                   sqrt(mymodel.sigma2_rot), sqrt(mymodel.sigma2_tilt), sqrt(mymodel.sigma2_psi),
                                                                   exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior,
                                                                   ((do_bimodal_psi) && (mymodel.sigma2_psi > 0.)) );
        }

        long int nr_orients = sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior) * sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior);
        if (nr_orients == 0)
        {
            std::cerr << " sampling.NrDirections()= " << sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior)
                      << " sampling.NrPsiSamplings()= " << sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior) << std::endl;
            REPORT_ERROR("Zero orientations fall within the local angular search. Increase the sigma-value(s) on the orientations!");
        }

    }

    // Helical reconstruction: calculate old_offset in the system of coordinates of the helix, i.e. parallel & perpendicular, depending on psi-angle!
    // For helices do NOT apply old_offset along the direction of the helix!!
    Matrix1D<RFLOAT> my_old_offset_helix_coords;
    RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
    RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
    RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
    {
        // Calculate my_old_offset_helix_coords from my_old_offset and psi angle
        transformCartesianAndHelicalCoords(my_old_offset, my_old_offset_helix_coords, rot_deg, tilt_deg, psi_deg, CART_TO_HELICAL_COORDS);
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
        // May 18, 2015 - Shaoda & Sjors - Helical refinement (orientational searches)
            std::cerr << "MlOptimiser::getFourierTransformsAndCtfs()" << std::endl;
            std::cerr << " Transform old Cartesian offsets to helical ones..." << std::endl;
            if(my_old_offset.size() == 2)
            {
                std::cerr << "  psi_deg = " << psi_deg << " degrees" << std::endl;
                std::cerr << "  old_offset(x, y) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ")" << std::endl;
                std::cerr << "  old_offset_helix(r, p) = (" << XX(my_old_offset_helix_coords) << ", " << YY(my_old_offset_helix_coords) << ")" << std::endl;
            }
            else
            {
                std::cerr << "  psi_deg = " << psi_deg << " degrees, tilt_deg = " << tilt_deg << " degrees"<< std::endl;
                std::cerr << "  old_offset(x, y, z) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ", " << ZZ(my_old_offset) << ")" << std::endl;
                std::cerr << "  old_offset_helix(p1, p2, z) = (" << XX(my_old_offset_helix_coords) << ", " << YY(my_old_offset_helix_coords) << "," << ZZ(my_old_offset_helix_coords) << ")" << std::endl;
            }
#endif
        // We do NOT want to accumulate the offsets in the direction along the helix (which is X in the 2D and 3D helical coordinate system)
        // However, when doing helical local searches, we accumulate offsets
        if ( (!do_skip_align) && (!do_skip_rotate) )
        {
            // TODO: check whether the following lines make sense
            bool do_auto_refine_local_searches = (do_auto_refine || do_auto_sampling) && (sampling.healpix_order >= autosampling_hporder_local_searches);
            bool do_classification_local_searches = (!do_auto_refine) && (mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI)
                                                    && (mymodel.sigma2_rot > 0.) && (mymodel.sigma2_tilt > 0.) && (mymodel.sigma2_psi > 0.);
            bool do_local_angular_searches = (do_auto_refine_local_searches) || (do_classification_local_searches);
            if (!do_local_angular_searches)
            {
                XX(my_old_offset_helix_coords) = 0.;
            }
        }
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
        std::cerr << " Set r (translation along helical axis) to zero..." << std::endl;
            if(my_old_offset.size() == 2)
                std::cerr << "  old_offset_helix(r, p) = (" << XX(my_old_offset_helix_coords) << ", " << YY(my_old_offset_helix_coords) << ")" << std::endl;
            else
                std::cerr << "  old_offset_helix(p1, p2, z) = (" << XX(my_old_offset_helix_coords) << ", " << YY(my_old_offset_helix_coords) << "," << ZZ(my_old_offset_helix_coords) << ")" << std::endl;
#endif
        // Now re-calculate the my_old_offset in the real (or image) system of coordinate (rotate -psi angle)
        transformCartesianAndHelicalCoords(my_old_offset_helix_coords, my_old_offset, rot_deg, tilt_deg, psi_deg, HELICAL_TO_CART_COORDS);
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
        std::cerr << " Transform helical offsets back to Cartesian ones..." << std::endl;
            if(my_old_offset.size() == 2)
                std::cerr << "  old_offset(x, y) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ")" << std::endl;
            else
                std::cerr << "  old_offset(x, y, z) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ", " << ZZ(my_old_offset) << ")" << std::endl;
#endif
    }

    if (!mydata.is_tomo) my_old_offset.selfROUND(); // Below, this rounded my_old_offset will be applied to the actual images

#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
        {
            std::cerr << " Apply (rounded) old offsets (r = 0, p) & (psi, tilt) for helices..." << std::endl;
            if(my_old_offset.size() == 2)
                std::cerr << "  old_offset(x, y) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ")" << std::endl;
            else
                std::cerr << "  old_offset(x, y, z) = (" << XX(my_old_offset) << ", " << YY(my_old_offset) << ", " << ZZ(my_old_offset) << ")" << std::endl;
            Image<RFLOAT> tt;
            tt = img;
            tt.write("selftranslated_helix.spi");
            tt.clear();
            std::cerr << " written selftranslated_helix.spi; press any key to continue..." << std::endl;
            std::string str;
            std::cin >> str;
        }
#endif

    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
    {
        // Transform rounded Cartesian offsets to corresponding helical ones
        transformCartesianAndHelicalCoords(my_old_offset, my_old_offset_helix_coords, rot_deg, tilt_deg, psi_deg, CART_TO_HELICAL_COORDS);
        exp_old_offset = my_old_offset_helix_coords;
    }
    else
    {
        // For multi-bodies: store only the old refined offset, not the constant consensus offset or the projected COM of this body
        if (mymodel.nr_bodies > 1)
            if (mydata.is_tomo) // no application of my_old_offset for is_tomo!
                exp_old_offset = my_old_offset + my_refined_ibody_offset;
            else
                exp_old_offset = my_refined_ibody_offset;
        else
            exp_old_offset = my_old_offset;  // Not doing helical refinement. Rounded Cartesian offsets are stored.
    }
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
        {
            if(exp_old_offset[img_id].size() == 2)
                std::cerr << "exp_old_offset = (" << XX(exp_old_offset[img_id]) << ", " << YY(exp_old_offset[img_id][img_id]) << ")" << std::endl;
            else
                std::cerr << "exp_old_offset = (" << XX(exp_old_offset[img_id]) << ", " << YY(exp_old_offset[img_id]) << ", " << ZZ(exp_old_offset[img_id]) << ")" << std::endl;
        }
#endif


    // To which group do I belong?
    int group_id = mydata.getGroupId(part_id);
    // What is my optics group?
    int optics_group = mydata.getOpticsGroup(part_id);
    bool ctf_premultiplied = mydata.obsModel.getCtfPremultiplied(optics_group);
    RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
    int my_image_size = mydata.getOpticsImageSize(optics_group);

    Image<RFLOAT> img, rec_img;
    MultidimArray<Complex > Fimg, Faux, Faux_alias;
    MultidimArray<RFLOAT> Fctf, FstMulti; // SubtomoWeights

    const int prep_mode = cpu_sa::prepMode();
    const bool direct_tomo_stack = (prep_mode > 0 && mydata.is_tomo && do_parallel_disc_io &&
                                    !do_preread_images && mymodel.data_dim != 3 &&
                                    metadata_offset < (int)exp_imgs.size());
    const RFLOAT norm_scale = do_norm_correction ? (mymodel.avg_norm_correction / normcorr) : (RFLOAT)1.0;

    // Get the image and recimg data for this particle
    if (do_parallel_disc_io)
    {
        // If all followers had preread images into RAM: get those now
        if (do_preread_images)
        {
            img().reshape(mydata.particles[part_id].img);

            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mydata.particles[part_id].img)
            {
                DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(mydata.particles[part_id].img, n);
            }
        }
        else if (!direct_tomo_stack)
        {

            if (mymodel.data_dim == 3)
            {

                // Read sub-tomograms from disc in parallel (to save RAM in exp_imgs)
                FileName fn_img;
                if (!mydata.getImageNameOnScratch(part_id, fn_img))
                {
                    if (metadata_offset < (int)exp_fn_img_vec.size())
                    {
                        fn_img = exp_fn_img_vec[metadata_offset];
                    }
                    else
                    {
                        std::istringstream split(exp_fn_img);
                        for (int i = 0; i <= metadata_offset; i++)
                            getline(split, fn_img);
                    }
                }
                img.read(fn_img);
                img().setXmippOrigin();
            }
            else
            {
                img() = exp_imgs[metadata_offset];
            }

        }
        if (has_converged && do_use_reconstruct_images)
        {

            FileName fn_recimg;
            if (metadata_offset < (int)exp_fn_recimg_vec.size())
            {
                fn_recimg = exp_fn_recimg_vec[metadata_offset];
            }
            else
            {
                std::istringstream split2(exp_fn_recimg);
                // Get the right line in the exp_fn_img string
                for (int i = 0; i <= metadata_offset; i++)
                    getline(split2, fn_recimg);
            }
            rec_img.read(fn_recimg);
            rec_img().setXmippOrigin();
        }
    }
    else // !do_parallel_disc_io
    {

        if (mymodel.data_dim == 3 || mydata.is_tomo) REPORT_ERROR("BUG: subtomogram averaging should always use parallel disc I/O");

        // Unpack the image from the imagedata
        img().resize(image_full_size[optics_group], image_full_size[optics_group]);
        FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(img())
        {
            DIRECT_A2D_ELEM(img(), i, j) = DIRECT_A3D_ELEM(exp_imagedata, metadata_offset, i, j);
        }
        img().setXmippOrigin();
        if (has_converged && do_use_reconstruct_images)
        {

            int nr_images = 0;
            for (long int part_id_sorted = exp_my_first_part_id; part_id_sorted <= exp_my_last_part_id; part_id_sorted++)
            {
                long int part_id_p = mydata.sorted_idx[part_id_sorted];
                nr_images += mydata.numberOfImagesInParticle(part_id_p);
            }

            rec_img().resize(image_full_size[optics_group], image_full_size[optics_group]);
            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(rec_img())
            {
                DIRECT_A2D_ELEM(rec_img(), i, j) = DIRECT_A3D_ELEM(exp_imagedata, nr_images + metadata_offset, i, j);
            }
            rec_img().setXmippOrigin();
        }

    }

    // Apply the norm_correction term (for direct_tomo_stack, applied per tilt slice during extraction)
    if (do_norm_correction && !direct_tomo_stack)
    {
//#define DEBUG_NORM
#ifdef DEBUG_NORM
        if (normcorr < 0.001 || normcorr > 1000. || mymodel.avg_norm_correction < 0.001 || mymodel.avg_norm_correction > 1000.)
            {
                std::cerr << " ** normcorr= " << normcorr << std::endl;
                std::cerr << " ** mymodel.avg_norm_correction= " << mymodel.avg_norm_correction << std::endl;
                std::cerr << " ** fn_img= " << fn_img << " part_id= " << part_id << " img_id= " << img_id << std::endl;
                std::cerr << " ml_model.sigma2_noise[optics_group]= " << mymodel.sigma2_noise[optics_group] << " optics_group= " << optics_group <<std::endl;
                std::cerr << " img_id= " << img_id << std::endl;
                REPORT_ERROR("Very small or very big (avg) normcorr!");
            }
#endif
        img() *= norm_scale;
    }

    // Don't pre-shift for subtomo 2D stacks, as those are no longer integer shifts in the projections
    // Subtomos are re-centered often anyway.
    if (!mydata.is_tomo)
    {
        selfTranslate(img(), my_old_offset, DONT_WRAP);
        if (has_converged && do_use_reconstruct_images)
            selfTranslate(rec_img(), my_old_offset, DONT_WRAP);
    }

    MultidimArray<RFLOAT> wholestack;
    if (mydata.is_tomo && !direct_tomo_stack) wholestack=img();

    // Reuse per-thread FFTW transformer (avoids per-particle plan creation/destruction under fftw_mutex)
    FourierTransformer local_transformer;
    const int omp_tid = omp_get_thread_num();
    FourierTransformer &transformer = (omp_tid >= 0 && omp_tid < (int)exp_thread_transformers.size())
        ? exp_thread_transformers[omp_tid] : local_transformer;

    // CPU-SA3: Hoist Mnoise across tilt images in STA Mode A (bit-exact reuse since seed=part_id & optics_group are identical)
    MultidimArray<RFLOAT> Mnoise;
    bool mnoise_ready = false;

    for (int img_id = 0; img_id < exp_nr_images; img_id++)
    {

        // For 2D stacks in subtomogram averaging:
        if (mydata.is_tomo)
        {
            if (direct_tomo_stack)
            {
                const MultidimArray<RFLOAT> &src_stack = exp_imgs[metadata_offset];
                const long int sy = YSIZE(src_stack);
                const long int sx = XSIZE(src_stack);
                const long int sz = ZSIZE(src_stack);
                img().reshape(1, sz, sy, sx);
                STARTINGX(img()) = STARTINGX(src_stack);
                STARTINGY(img()) = STARTINGY(src_stack);
                STARTINGZ(img()) = STARTINGZ(src_stack);
                const long int slice_sz = sz * sy * sx;
                const RFLOAT *src_p = MULTIDIM_ARRAY(src_stack) + (size_t)img_id * (size_t)slice_sz;
                RFLOAT *dst_p = MULTIDIM_ARRAY(img());
                if (do_norm_correction)
                {
                    for (long int n = 0; n < slice_sz; n++)
                        dst_p[n] = src_p[n] * norm_scale;
                }
                else
                {
                    std::memcpy(dst_p, src_p, (size_t)slice_sz * sizeof(RFLOAT));
                }
            }
            else
            {
                MultidimArray<RFLOAT> my_img;
                wholestack.getImage(img_id, my_img);
                img() = std::move(my_img);
            }
        }

//#define DEBUG_SOFTMASK
#ifdef DEBUG_SOFTMASK
        Image<RFLOAT> tt;
        tt()=img();
        tt.write("Fimg_unmasked.spi");
        std::cerr << "written Fimg_unmasked.spi; press any key to continue..." << std::endl;
        char c;
//		std::cin >> c;
#endif

        // Always store FT of image without mask (to be used for the reconstruction)
        MultidimArray<RFLOAT> &img_aux = (has_converged && do_use_reconstruct_images) ? rec_img() : img();
        transformer.FourierTransform(img_aux, Faux_alias, false);
        windowFourierTransform(Faux_alias, exp_Fimg_nomask[img_id], image_current_size[optics_group]);
        CenterFFTbySign(exp_Fimg_nomask[img_id]);

        // Here apply the aberration corrections if necessary
        mydata.obsModel.demodulatePhase(optics_group, exp_Fimg_nomask[img_id]);
        mydata.obsModel.divideByMtf(optics_group, exp_Fimg_nomask[img_id]);

        bool is_helical_segment = (do_helical_refine) || ((mymodel.ref_dim == 2) && (helical_tube_outer_diameter > 0.));
        // For multibodies: have the mask radius equal to maximum radius within body mask plus the translational offset search range
        // For focused COM pivot: tighten circular mask radius around the pivoted focused region
        RFLOAT my_mask_radius = (mymodel.nr_bodies > 1 )
            ? (mymodel.max_radius_mask_bodies[ibody] + sampling.offset_range) / my_pixel_size
            : (do_focused_center_pivot
                ? std::min((focused_radius + sampling.offset_range) / my_pixel_size, (RFLOAT)0.5 * (RFLOAT)my_image_size)
                : (particle_diameter / (2. * my_pixel_size)));
        if (!do_zero_mask)
        {
            auto generateMnoise = [&](MultidimArray<RFLOAT> &dst_noise)
            {
                RandomStream noise(random_seed, RANDOM_NOISE, part_id);
                MultidimArray<Complex > Fnoise;
                dst_noise.reshape(img());
                transformer.setReal(dst_noise);
                transformer.getFourierAlias(Fnoise);

                const int half_sz = XSIZE(dst_noise) / 2 + 1;
                MultidimArray<RFLOAT> local_sigma_noise;
                const MultidimArray<RFLOAT> *sigma_noise_ptr = NULL;
                if (optics_group < (int)cached_remapped_sigma_noise.size() && XSIZE(cached_remapped_sigma_noise[optics_group]) == half_sz)
                {
                    sigma_noise_ptr = &cached_remapped_sigma_noise[optics_group];
                }
                else
                {
                    local_sigma_noise.initZeros(half_sz);
                    RFLOAT remap_image_sizes = (my_image_size * my_pixel_size) / (mymodel.ori_size * mymodel.pixel_size);
                    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(mymodel.sigma2_noise[optics_group])
                    {
                        int i_remap = ROUND(remap_image_sizes * i);
                        if (i_remap >= 0 && i_remap < half_sz)
                            DIRECT_A1D_ELEM(local_sigma_noise, i_remap) = sqrt(sigma2_fudge * DIRECT_A1D_ELEM(mymodel.sigma2_noise[optics_group], i));
                    }
                    sigma_noise_ptr = &local_sigma_noise;
                }
                const RFLOAT *sigma_arr = sigma_noise_ptr->data;

                FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fnoise)
                {
                    int ires = ROUND( sqrt( (RFLOAT)(kp * kp + ip * ip + jp * jp) ) );
                    if (ires >= 0 && ires < half_sz)
                    {
                        RFLOAT sigma = sigma_arr[ires];
                        DIRECT_A3D_ELEM(Fnoise, k, i, j).real = noise.gaus(0., sigma);
                        DIRECT_A3D_ELEM(Fnoise, k, i, j).imag = noise.gaus(0., sigma);
                    }
                    else
                    {
                        DIRECT_A3D_ELEM(Fnoise, k, i, j) = 0.;
                    }
                }
                transformer.inverseFourierTransform();
                dst_noise.setXmippOrigin();
            };

            const bool reuse_tomo_mnoise = (prep_mode > 0 && mydata.is_tomo && mnoise_ready && Mnoise.sameShape(img()));
            if (!reuse_tomo_mnoise)
            {
                generateMnoise(Mnoise);
                mnoise_ready = true;
            }
            else if (prep_mode == 2 && img_id == 1 && cpu_sa_prep_mnoise_checks.fetch_add(1, std::memory_order_relaxed) < 2)
            {
                MultidimArray<RFLOAT> Mnoise_ref;
                generateMnoise(Mnoise_ref);
                if (!Mnoise_ref.sameShape(Mnoise) ||
                    std::memcmp(MULTIDIM_ARRAY(Mnoise_ref), MULTIDIM_ARRAY(Mnoise), MULTIDIM_SIZE(Mnoise) * sizeof(RFLOAT)) != 0)
                {
                    REPORT_ERROR("RELION_CPU_SKIP_ALIGN_PREP=2 self-check FAILED: STA Mode A Mnoise reuse is not bit-exact");
                }
            }

            // May24,2014 - Shaoda & Sjors, Helical refinement
            if (is_helical_segment)
            {
                RFLOAT myrot_deg, mytilt_deg, mypsi_deg;
                if (mydata.is_tomo)
                {
                    Matrix2D<RFLOAT> A;
                    Euler_angles2matrix(0, tilt_deg, psi_deg, A, false);
                    A = mydata.getRotationMatrix(part_id, img_id) * A;
                    Euler_matrix2angles(A, myrot_deg, mytilt_deg, mypsi_deg);
                }
                else
                {
                    mypsi_deg = psi_deg;
                    mytilt_deg = tilt_deg;
                }
                softMaskOutsideMapForHelix(img(), mypsi_deg, mytilt_deg, my_mask_radius,
                    (helical_tube_outer_diameter / (2. * my_pixel_size)), width_mask_edge, &Mnoise);
            }
            else
                softMaskOutsideMap(img(), my_mask_radius, (RFLOAT)width_mask_edge, &Mnoise);
        }
        else
        {
            // May24,2014 - Shaoda & Sjors, Helical refinement
            if (is_helical_segment)
            {
                softMaskOutsideMapForHelix(img(), psi_deg, tilt_deg, my_mask_radius,
                        (helical_tube_outer_diameter / (2. * my_pixel_size)), width_mask_edge);
            }
            else
                softMaskOutsideMap(img(), my_mask_radius, (RFLOAT)width_mask_edge);
        }
#ifdef DEBUG_SOFTMASK
        tt()=img();
        tt.write("Fimg_masked.spi");
        std::cerr << "written Fimg_masked.spi; dying now..." << std::endl;
//		exit(0);
#endif

        // Store the Fourier Transform of the image Fimg
        transformer.FourierTransform(img(), Faux_alias, false);

        // Store the power_class spectrum of the whole image (to fill sigma2_noise between current_size and ori_size)
        if (image_current_size[optics_group] < image_full_size[optics_group])
        {
            const int full_half = image_full_size[optics_group] / 2 + 1;
            const int cur_half = image_current_size[optics_group] / 2 + 1;
            exp_power_img[img_id].initZeros(full_half);
            RFLOAT *spec_p = MULTIDIM_ARRAY(exp_power_img[img_id]);
            RFLOAT highres_Xi2 = 0.;

            if (prep_mode > 0)
            {
                // CPU-SA3: Thread-local 1D integer-r^2 radial LUT (zero sqrt calls, bit-exact)
                thread_local int tl_pow_max_ires = -1;
                thread_local int tl_pow_r2_cut = -1;
                thread_local std::vector<int> tl_pow_ires_lut;
                const int max_ires = full_half - 1;
                if (tl_pow_max_ires != max_ires)
                {
                    tl_pow_max_ires = max_ires;
                    // ROUND(sqrt(r2)) <= max_ires iff sqrt(r2) < max_ires + 0.5
                    tl_pow_r2_cut = (int)std::floor(((double)max_ires + 0.5) * ((double)max_ires + 0.5));
                    tl_pow_ires_lut.resize((size_t)tl_pow_r2_cut + 1);
                    for (int r2 = 0; r2 <= tl_pow_r2_cut; r2++)
                        tl_pow_ires_lut[(size_t)r2] = ROUND(sqrt((RFLOAT)r2));
                }
                const int r2_cut = tl_pow_r2_cut;
                const int *ires_lut = tl_pow_ires_lut.data();
                const long int fz = ZSIZE(Faux_alias), fy = YSIZE(Faux_alias), fx = XSIZE(Faux_alias);
                for (long int k = 0; k < fz; k++)
                {
                    const long int kp = (k < fx) ? k : (k - fz);
                    const long int kp2 = kp * kp;
                    if (kp2 > r2_cut) continue;
                    for (long int i = 0; i < fy; i++)
                    {
                        const long int ip = (i < fx) ? i : (i - fy);
                        const long int ki2 = kp2 + ip * ip;
                        if (ki2 > r2_cut) continue;
                        const Complex *row = &DIRECT_A3D_ELEM(Faux_alias, k, i, 0);
                        const long int j_start = (ip < 0) ? 1 : 0;
                        for (long int j = j_start; j < fx; j++)
                        {
                            const long int r2 = ki2 + j * j;
                            if (r2 > r2_cut) break;
                            const int ires = ires_lut[r2];
                            if (ires > 0 && ires < full_half)
                            {
                                const RFLOAT normFaux = norm(row[j]);
                                spec_p[ires] += normFaux;
                                if (ires >= cur_half)
                                    highres_Xi2 += normFaux;
                            }
                        }
                    }
                }
            }
            else
            {
                FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Faux_alias)
                {
                    int ires = ROUND( sqrt( (RFLOAT)(kp*kp + ip*ip + jp*jp) ) );
                    // Skip Hermitian pairs in the x==0 column
                    if (ires > 0 && ires < full_half && !(jp==0 && ip < 0) )
                    {
                        RFLOAT normFaux = norm(DIRECT_A3D_ELEM(Faux_alias, k, i, j));
                        spec_p[ires] += normFaux;
                        // Store sumXi2 from current_size until ori_size
                        if (ires >= cur_half)
                            highres_Xi2 += normFaux;
                    }
                }
            }

            exp_highres_Xi2_img[img_id] = highres_Xi2;
        }
        else
        {
            exp_highres_Xi2_img[img_id] = 0.;
        }

        // We never need any resolutions higher than current_size
        // So resize the Fourier transforms
        windowFourierTransform(Faux_alias, exp_Fimg[img_id], image_current_size[optics_group]);
        // Inside Projector and Backprojector the origin of the Fourier Transform is centered!
        CenterFFTbySign(exp_Fimg[img_id]);

        // Also perform aberration correction on the masked image (which will be used for alignment)
        mydata.obsModel.demodulatePhase(optics_group, exp_Fimg[img_id]);
        mydata.obsModel.divideByMtf(optics_group, exp_Fimg[img_id]);

        // Also store its CTF directly in exp_Fctf[img_id] (zero-initialized while reusing workspace allocation)
        MultidimArray<RFLOAT> &Fctf_cur = exp_Fctf[img_id];
        Fctf_cur.initZeros(exp_Fimg[img_id]);

        // Now calculate the actual CTF
        if (do_ctf_correction)
        {
            if (mymodel.data_dim == 3)
            {
                Image<RFLOAT> Ictf;
                if (do_parallel_disc_io)
                {
                    // Read CTF-image from disc
                    FileName fn_ctf;
                    if (!mydata.getImageNameOnScratch(part_id, fn_ctf, true))
                    {
                        if (metadata_offset < (int)exp_fn_ctf_vec.size())
                        {
                            fn_ctf = exp_fn_ctf_vec[metadata_offset];
                        }
                        else
                        {
                            std::istringstream split(exp_fn_ctf);
                            // Get the right line in the exp_fn_img string
                            for (int i = 0; i <= metadata_offset; i++)
                                getline(split, fn_ctf);
                        }
                    }
                    Ictf.read(fn_ctf);
                }
                else
                {
                    // Unpack the CTF-image from the exp_imagedata array
                    Ictf().resize(image_full_size[optics_group], image_full_size[optics_group], image_full_size[optics_group]);
                    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(Ictf())
                    {
                        DIRECT_A3D_ELEM(Ictf(), k, i, j) = DIRECT_A3D_ELEM(exp_imagedata, image_full_size[optics_group] + k, i, j);
                    }
                }

                get3DCTFAndMulti(Ictf(), Fctf_cur, FstMulti, ctf_premultiplied);
            }
            else
            {
                // Get parameters that change per-particle from the exp_metadata
                CTF ctf;

                if (mydata.is_tomo)
                    ctf.setValuesByGroup(
                            &mydata.obsModel, optics_group,
                            mydata.particles[part_id].images[img_id].defU,
                            mydata.particles[part_id].images[img_id].defV,
                            mydata.particles[part_id].images[img_id].defAngle,
                            mydata.particles[part_id].images[img_id].bfactor,
                            mydata.particles[part_id].images[img_id].scale,
                            mydata.particles[part_id].images[img_id].phase_shift,
                            mydata.particles[part_id].images[img_id].dose);
                else
                {
#ifdef RELION_PPS_EXP
                    const RFLOAT kfac_ctf = shouldUseDeepJointPPS()
                        ? (RFLOAT)1.0
                        : DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR);
#else
                    const RFLOAT kfac_ctf = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR);
#endif
                    ctf.setValuesByGroup(
                        &mydata.obsModel, optics_group,
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_U),
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_V),
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_ANGLE),
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_BFACTOR),
                        kfac_ctf,
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_PHASE_SHIFT),
                        -1.);
                }

                ctf.getFftwImage(Fctf_cur, image_full_size[optics_group], image_full_size[optics_group], my_pixel_size,
                        ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true, do_ctf_padding);

                if (ctf_premultiplied)
                {
                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf_cur)
                    {
                        DIRECT_MULTIDIM_ELEM(Fctf_cur, n) *= DIRECT_MULTIDIM_ELEM(Fctf_cur, n);
                    }
                }
            }
        }
        else
        {
            Fctf_cur.initConstant(1.);
        }

        // Correct images and CTFs by Multiplicity, if required, and store it
        if ( NZYXSIZE(FstMulti) > 0 && img_id == 0)
        {
            applySubtomoCorrection(exp_Fimg[img_id], exp_Fimg_nomask[img_id], Fctf_cur, FstMulti);
            exp_STMulti = FstMulti;
        }
        else if (img_id == 0 && NZYXSIZE(FstMulti) == 0 && YSIZE(exp_STMulti) > 1)
        {
            exp_STMulti.clear();
        }

        // If we're doing multibody refinement, now subtract projections of the other bodies from both the masked and the unmasked particle
        if (mymodel.nr_bodies > 1)
        {
            MultidimArray<Complex> Fsum_obody;
            Fsum_obody.initZeros(exp_Fimg[img_id]);

            for (int obody = 0; obody < mymodel.nr_bodies; obody++)
            {
                if (obody != ibody) // Only subtract if other body is not this body....
                {
                    // Get the right metadata
                    int ocol_rot  = 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_tilt = 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_psi  = 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_xoff = 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_yoff = 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_zoff = 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
                    int ocol_norm = 6 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;

                    Matrix2D<RFLOAT> Aresi,  Abody;
                    // Aresi is the residual orientation for this obody
                    Euler_angles2matrix(DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_rot),
                                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_tilt),
                                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_psi), Aresi, false);
                    // The real orientation to be applied is the obody transformation applied and the original one
                    Abody = Aori * (mymodel.orient_bodies[obody]).transpose() * A_rot90 * Aresi * mymodel.orient_bodies[obody];

                    // Apply anisotropic mag and scaling
                    Abody = mydata.obsModel.applyAnisoMag(Abody, optics_group);
                    Abody = mydata.obsModel.applyScaleDifference(Abody, optics_group, mymodel.ori_size, mymodel.pixel_size);

                    // Get the FT of the projection in the right direction
                    MultidimArray<Complex> FTo;
                    FTo.initZeros(exp_Fimg[img_id]);
                    // The following line gets the correct pointer to account for overlap in the bodies
                    int oobody = DIRECT_A2D_ELEM(mymodel.pointer_body_overlap, ibody, obody);
                    mymodel.PPref[oobody].get2DFourierTransform(FTo, Abody);

#ifdef DEBUG_BODIES
                    if (part_id == ROUND(debug1))
                    {
                        /*
                        for (int j = 0; j < XSIZE(exp_metadata); j++)
                            std::cerr << " j= " << j << " DIRECT_A2D_ELEM(exp_metadata, metadata_offset, j)= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, j) << std::endl;
                        Matrix2D<RFLOAT> B;
                        B = (mymodel.orient_bodies[obody]).transpose() * Aresi * mymodel.orient_bodies[obody];
                        std::cerr << " B= " << B << std::endl;
                        std::cerr << " Aresi= " << Aresi << std::endl;
                        std::cerr << " mymodel.orient_bodies[obody]= " << mymodel.orient_bodies[obody] << std::endl;
                        std::cerr << " Aori= " << Aori << std::endl;
                        std::cerr << " Abody= " << Abody << std::endl;
                        std::cerr << " obody= " << obody+1 << "ocol_rot= " << DIRECT_A2D_ELEM(exp_metadata, mmetadata_offset, ocol_rot)
                                << " obody= " << obody+1 << "ocol_tilt= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_tilt)
                                << " obody= " << obody+1 << "ocol_psi= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_psi)
                                << " ocol_xoff= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_xoff)
                                << " ocol_yoff= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_yoff) << std::endl;
                        */
                        windowFourierTransform(FTo, Faux, mymodel.ori_size);
                        transformer.inverseFourierTransform(Faux, img());
                        CenterFFT(img(), false);
                        FileName fn_img = "unshifted.spi";
                        fn_img = fn_img.insertBeforeExtension("_ibody" + integerToString(ibody+1));
                        fn_img = fn_img.insertBeforeExtension("_obody" + integerToString(obody+1));
                        img.write(fn_img);
                        std::cerr << "written " << fn_img << std::endl;
                    }
#endif

                    // 17May2017: Body is centered at its own COM
                    // move it back to its place in the original particle image
                    int shiftdim = (mymodel.data_dim == 3 || mydata.is_tomo) ? 3 : 2 ;
                    Matrix1D<RFLOAT> other_projected_com(shiftdim);

                    // Projected COM for this body (using Aori, just like above for ibody and my_projected_com!!!)
                    other_projected_com = Aori * (mymodel.com_bodies[obody]);

                    // This will have made other_projected_com of size 3 again! resize to mymodel.data_dim
                    other_projected_com.resize(shiftdim);

                    // Do the exact same as was done for the ibody, but DONT selfROUND here, as later phaseShift applied to ibody below!!!
                    other_projected_com -= my_old_offset_ori;

#ifdef DEBUG_BODIES
                    if (part_id == ROUND(debug1))
                        std::cerr << " obody: " << obody+1 << " projected COM= " << other_projected_com.transpose() << std::endl;
                        std::cerr << " obody: " << obody+1 << " refined (x,y)= " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_xoff)
                            << "  , " << DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_yoff) << std::endl;
#endif

                    // Subtract refined obody-displacement
                    XX(other_projected_com) -= DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_xoff);
                    YY(other_projected_com) -= DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_yoff);
                    if (mymodel.data_dim == 3 || mydata.is_tomo)
                    {
                        ZZ(other_projected_com) -= DIRECT_A2D_ELEM(exp_metadata, metadata_offset, ocol_zoff);
                    }

                    // Add the my_old_offset=selfRound(my_old_offset_ori - my_projected_com) already applied to this image for ibody
                    if (!mydata.is_tomo)
                        other_projected_com += my_old_offset;

#ifdef DEBUG_BODIES
                    if (part_id == ROUND(debug1))
                    {
                        std::cerr << " obody: " << obody+1 << " APPLIED translation obody= " << other_projected_com.transpose() << std::endl;
                    }
#endif

                    if (mydata.is_tomo)
                    {
                        RFLOAT xshift, yshift, zshift;
                        mydata.getTranslationInTiltSeries(part_id, img_id, XX(other_projected_com), YY(other_projected_com), ZZ(other_projected_com), xshift, yshift, zshift);
                        shiftImageInFourierTransform(FTo, Faux, (RFLOAT)mymodel.ori_size, xshift, yshift);
                    }
                    else
                        shiftImageInFourierTransform(FTo, Faux, (RFLOAT)mymodel.ori_size,
                            XX(other_projected_com), YY(other_projected_com), (mymodel.data_dim == 3) ? ZZ(other_projected_com) : 0);

                    // Sum the Fourier transforms of all the obodies
                    Fsum_obody += Faux;

                } // end if obody != ibody
            } // end for obody

            // Now that we have all the summed projections of the obodies, apply CTF, masks etc
            // Apply the CTF to this reference projection
            if (do_ctf_correction)
            {
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsum_obody)
                {
                    DIRECT_MULTIDIM_ELEM(Fsum_obody, n) *= DIRECT_MULTIDIM_ELEM(exp_Fctf[img_id], n);
                }

                // Also do phase modulation, for beam tilt correction and other asymmetric aberrations
                mydata.obsModel.demodulatePhase(optics_group, Fsum_obody, true); // true means do_modulate_instead
                mydata.obsModel.divideByMtf(optics_group, Fsum_obody, true); // true means do_multiply_instead
            }

            // Subtract the other-body FT from the current image FT
            // First the unmasked one, which will be used for reconstruction
            // Only do this if the flag below is true. Otherwise, use the original particles for reconstruction
            if (do_reconstruct_subtracted_bodies)
            {
                exp_Fimg_nomask[img_id]  -= Fsum_obody;
            }

            // For the masked one, have to mask outside the circular mask to prevent negative values outside the mask in the subtracted image!
            windowFourierTransform(Fsum_obody, Faux, image_full_size[optics_group]);
            transformer.inverseFourierTransform(Faux, img());
            CenterFFT(img(), false);

#ifdef DEBUG_BODIES
            if (part_id == ROUND(debug1))
            {
                fn_img = "shifted_beforemask.spi";
                fn_img = fn_img.insertBeforeExtension("_ibody" + integerToString(ibody+1));
                img.write(fn_img);
                std::cerr << "Written::: " << fn_img << std::endl;
            }
#endif
            softMaskOutsideMap(img(), my_mask_radius, (RFLOAT)width_mask_edge);

#ifdef DEBUG_BODIES
            if (part_id == ROUND(debug1))
            {
                fn_img = "shifted_aftermask.spi";
                fn_img = fn_img.insertBeforeExtension("_ibody" + integerToString(ibody+1));
                img.write(fn_img);
                std::cerr << "Written::: " << fn_img << std::endl;
            }
#endif
            // And back to Fourier space now
            transformer.FourierTransform(img(), Faux);
            windowFourierTransform(Faux, Fsum_obody, image_current_size[optics_group]);
            CenterFFTbySign(Fsum_obody);

            // Subtract the other-body FT from the masked exp_Fimgs
            exp_Fimg[img_id] -= Fsum_obody;

            if (!mydata.is_tomo)
            {
                // 23jul17: NEW: as we haven't applied the (nonROUNDED!!)  my_refined_ibody_offset yet, do this now in the FourierTransform
                Faux = exp_Fimg[img_id];
                shiftImageInFourierTransform(Faux, exp_Fimg[img_id], (RFLOAT)image_full_size[optics_group],
                        XX(my_refined_ibody_offset), YY(my_refined_ibody_offset), (mymodel.data_dim == 3) ? ZZ(my_refined_ibody_offset) : 0.);
                Faux = exp_Fimg_nomask[img_id];
                shiftImageInFourierTransform(Faux, exp_Fimg_nomask[img_id], (RFLOAT)image_full_size[optics_group],
                        XX(my_refined_ibody_offset), YY(my_refined_ibody_offset), (mymodel.data_dim == 3) ? ZZ(my_refined_ibody_offset) : 0.);
            }

#ifdef DEBUG_BODIES
            if (part_id == ROUND(debug1))
            {
                windowFourierTransform(exp_Fimg, Faux, image_full_size[optics_group]);
                transformer.inverseFourierTransform(Faux, img());
                CenterFFT(img(), false);
                fn_img = "exp_Fimgs_subtracted.spi";
                fn_img = fn_img.insertBeforeExtension("_ibody" + integerToString(ibody+1));
                img.write(fn_img);
                std::cerr << "written " << fn_img << std::endl;
                windowFourierTransform(exp_Fimg_nomask[img_id], Faux, image_full_size[optics_group]);
                transformer.inverseFourierTransform(Faux, img());
                CenterFFT(img(), false);
                fn_img = "exp_Fimgs_nomask_subtracted.spi";
                fn_img = fn_img.insertBeforeExtension("_ibody" + integerToString(ibody+1));
                img.write(fn_img);
                std::cerr << "written " << fn_img << std::endl;
            }
#endif
        } // end if mymodel.nr_bodies > 1

        // True focused refinement/classification: on-the-fly in-memory subtraction of (1 - focused_mask) * consensus_ref
        if (do_focused_subtract && has_PPref_subtract)
        {
            if (part_id < 0 || (size_t)part_id >= focused_consensus_poses.size())
                REPORT_ERROR("BUG: focused_consensus_poses index out of bounds!");
            const FocusedConsensusPose &cp = focused_consensus_poses[(size_t)part_id];
            Matrix2D<RFLOAT> Asub;
            Euler_angles2matrix((RFLOAT)cp.rot, (RFLOAT)cp.tilt, (RFLOAT)cp.psi, Asub, false);
            Asub = mydata.obsModel.applyAnisoMag(Asub, optics_group);
            Asub = mydata.obsModel.applyScaleDifference(Asub, optics_group, mymodel.ori_size, mymodel.pixel_size);

            MultidimArray<Complex> Fsub;
            Fsub.initZeros(exp_Fimg[img_id]);
            const RFLOAT shift_x = XX(my_old_offset) - (RFLOAT)cp.xoff_A / my_pixel_size;
            const RFLOAT shift_y = YY(my_old_offset) - (RFLOAT)cp.yoff_A / my_pixel_size;
            const RFLOAT oridim_f = (RFLOAT)image_full_size[optics_group];
            if (PPref_subtract.ref_dim == 3 && PPref_subtract.data_dim == 2 && PPref_subtract.interpolator == TRILINEAR)
            {
                PPref_subtract.projectAndPhaseShiftAdd(Fsub, Asub, oridim_f, shift_x, shift_y);
            }
            else
            {
                MultidimArray<Complex> FTo;
                FTo.initZeros(exp_Fimg[img_id]);
                PPref_subtract.get2DFourierTransform(FTo, Asub);
                shiftImageInFourierTransform(FTo, Fsub, oridim_f, shift_x, shift_y);
            }

            // Multiply by exp_Fctf (and METADATA_CTF_KFACTOR when deep joint PPS omitted it from Fctf).
            // NO demodulatePhase or divideByMtf: exp_Fimg and exp_Fimg_nomask are already demodulated & MTF-divided!
            RFLOAT pps_kfac = (RFLOAT)1.0;
#ifdef RELION_PPS_EXP
            if (shouldUseDeepJointPPS())
            {
                const RFLOAT ktmp = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR);
                if (std::isfinite((double)ktmp) && ktmp > (RFLOAT)0.)
                    pps_kfac = ktmp;
            }
#endif
            if (do_ctf_correction || pps_kfac != (RFLOAT)1.0)
            {
                const long int nsz = (long int)MULTIDIM_SIZE(Fsub);
                Complex *sub_p = MULTIDIM_ARRAY(Fsub);
                const RFLOAT *ctf_p = MULTIDIM_ARRAY(exp_Fctf[img_id]);
                if (pps_kfac != (RFLOAT)1.0)
                {
                    for (long int n = 0; n < nsz; n++)
                        sub_p[n] *= (ctf_p[n] * pps_kfac);
                }
                else
                {
                    for (long int n = 0; n < nsz; n++)
                        sub_p[n] *= ctf_p[n];
                }
            }

            // Subtract unmasked Fsub from exp_Fimg_nomask (for reconstruction)
            exp_Fimg_nomask[img_id] -= Fsub;

            // Subtract circularly soft-masked Fsub from exp_Fimg (for alignment / classification)
            MultidimArray<Complex> Faux_sub;
            MultidimArray<RFLOAT> sub_img;
            sub_img.resize(image_full_size[optics_group], image_full_size[optics_group]);
            windowFourierTransform(Fsub, Faux_sub, image_full_size[optics_group]);
            transformer.inverseFourierTransform(Faux_sub, sub_img);
            CenterFFT(sub_img, false);
            if (do_zero_mask)
                softMaskOutsideMap(sub_img, my_mask_radius, (RFLOAT)width_mask_edge);
            else
                softMaskOutsideMapZeroBg(sub_img, my_mask_radius, (RFLOAT)width_mask_edge);
            transformer.FourierTransform(sub_img, Faux_sub);
            windowFourierTransform(Faux_sub, Fsub, image_current_size[optics_group]);
            CenterFFTbySign(Fsub);
            exp_Fimg[img_id] -= Fsub;
        }

    } // end loop img_id


    // Preserve reused per-thread FFTW plans across particles; only clear dangling pointer to local img
    if (&transformer == &local_transformer)
    {
        transformer.clear();
    }
    else
    {
        transformer.fReal = NULL;
        transformer.dataPtr = NULL;
    }

#ifdef DEBUG
    std::cerr << " leaving getFourierTransformsAndCtfs..." << std::endl;
#endif

}

void MlOptimiser::precalculateShiftedImagesCtfsAndInvSigma2s(bool do_also_unmasked, bool is_for_store_wsums,
        long int part_id, int exp_current_oversampling, int metadata_offset,
        int exp_itrans_min, int exp_itrans_max,
        std::vector<MultidimArray<Complex > > &exp_Fimg,
        std::vector<MultidimArray<Complex > > &exp_Fimg_nomask,
        std::vector<MultidimArray<RFLOAT> > &exp_Fctf,
        Matrix1D<RFLOAT> &exp_old_offset,
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted,
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted_nomask,
        std::vector<MultidimArray<RFLOAT> >&exp_local_Fctf,
        std::vector<RFLOAT> &exp_local_sqrtXi2,
        MultidimArray<RFLOAT> &exp_local_Minvsigma2,
        MultidimArray<RFLOAT> &exp_STMulti,
        MultidimArray<RFLOAT> &exp_local_STMulti,
        bool force_refresh_ctf_invsig,
        bool skip_nomask_shift)
{

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (do_also_unmasked)
            timer.tic(TIMING_ESP_PRECW);
        else if (exp_current_oversampling == 0) timer.tic(TIMING_ESP_PREC1);
        else timer.tic(TIMING_ESP_PREC2);
    }
#endif


    const int prep_mode = cpu_sa::prepMode();
    int exp_nr_images = mydata.numberOfImagesInParticle(part_id);
    // CPU-SA3: Fix quadratic vector sizing (exp_nr_images^2 -> exp_nr_images * 1) when do_skip_align || do_shifts_onthefly
    int nr_shifts = (do_shifts_onthefly || do_skip_align)
        ? ((prep_mode > 0) ? 1 : exp_nr_images)
        : exp_nr_images * sampling.NrTranslationalSamplings(exp_current_oversampling);
    // Don't re-do if nothing has changed....

    // Use pre-sized vectors instead of push_backs!!
    // NO! Use .reserve()!!!  --JZ
    exp_local_Fimgs_shifted.resize(exp_nr_images);
    if (do_also_unmasked)
        exp_local_Fimgs_shifted_nomask.resize(exp_nr_images);
    exp_local_Fctf.resize(exp_nr_images);
    exp_local_sqrtXi2.resize(exp_nr_images);

    // This used to be NZYXSIZE(exp_STMulti) > 0, but the GPU resizes this array to non-zero xsize, where ysize=zsize=1!
    bool do_subtomo_correction = YSIZE(exp_STMulti) > 1;

    int group_id = mydata.getGroupId(part_id);
    int optics_group = mydata.getOpticsGroup(part_id);
    RFLOAT my_pixel_size = mydata.getOpticsPixelSize(optics_group);
    int my_image_size = mydata.getOpticsImageSize(optics_group);

    int exp_current_image_size;
    if (is_for_store_wsums)
    {
        // Always use full size of images for weighted sums in reconstruction!
        exp_current_image_size = image_current_size[optics_group];
    }
    else if (strict_highres_exp > 0.)
    {
        // Use smaller images in both passes and keep a maximum on coarse_size, just like in FREALIGN
        exp_current_image_size = image_coarse_size[optics_group];
    }
    else if (adaptive_oversampling > 0)
    {
        // Use smaller images in the first pass, larger ones in the second pass
        exp_current_image_size = (exp_current_oversampling == 0) ? image_coarse_size[optics_group] : image_current_size[optics_group];
    }
    else
    {
        exp_current_image_size = image_current_size[optics_group];
    }
    bool do_ctf_invsig = force_refresh_ctf_invsig || ((exp_local_Fctf.size() > 0) ? YSIZE(exp_local_Fctf[0]) != exp_current_image_size : true);
    // Wave 14A (D5, adapted from moritztng/tt-cryo relion5-precalc-fast):
    // In GPU/SYCL/ALTCPU on-the-fly shift mode (excluding GPU skip_align CPU fallback),
    // exp_local_Fimgs_shifted is never populated or read. Skip dead windowFourierTransform(exp_Fimg)
    // and vector resize unless needed for CC sqrtXi2, and return early when nothing else needs updating.
    static const bool d5_precalc_fast = []() {
        const char *e = std::getenv("RELION_PRECALC_FAST");
        return !(e && *e && std::atoi(e) == 0);
    }();
    const bool acc_onthefly = d5_precalc_fast && !do_shifts_onthefly &&
        ((do_gpu && !do_gpu_skip_align) || do_sycl || do_cpu);
    const bool is_cc_iter = (iter == 1 && do_firstiter_cc) || do_always_cc;
    const bool do_unmasked_work = do_also_unmasked && !skip_nomask_shift;
    if (acc_onthefly && !do_ctf_invsig && !do_unmasked_work && !do_subtomo_correction)
    {
#ifdef TIMING
        if (part_id == mydata.sorted_idx[exp_my_first_part_id])
        {
            if (do_also_unmasked)
                timer.toc(TIMING_ESP_PRECW);
            else if (exp_current_oversampling == 0) timer.toc(TIMING_ESP_PREC1);
            else timer.toc(TIMING_ESP_PREC2);
        }
#endif
        return;
    }
    bool do_masked_shifts = !acc_onthefly && (do_ctf_invsig || nr_shifts != (int)exp_local_Fimgs_shifted[0].size());

    const long int f_y = (long int)exp_current_image_size;
    const long int f_x = (long int)(exp_current_image_size / 2 + 1);
    const long int f_z = (mymodel.data_dim == 3) ? (long int)exp_current_image_size : 1L;
    const size_t f_nzyx = (size_t)f_z * (size_t)f_y * (size_t)f_x;

    MultidimArray<Complex > Fimg, Fimg_nomask;
    for (int img_id = 0, my_trans_image = 0; img_id < exp_nr_images; img_id++)
    {
        const MultidimArray<Complex > *Fimg_src = &Fimg;
        const MultidimArray<Complex > *Fimg_nomask_src = &Fimg_nomask;
        if (do_masked_shifts)
        {
            if (prep_mode > 0 && YSIZE(exp_Fimg[img_id]) == exp_current_image_size && XSIZE(exp_Fimg[img_id]) == f_x)
                Fimg_src = &exp_Fimg[img_id];
            else
                windowFourierTransform(exp_Fimg[img_id], Fimg, exp_current_image_size);
            exp_local_Fimgs_shifted[img_id].resize(nr_shifts);
        }
        else if (do_ctf_invsig && is_cc_iter)
        {
            if (prep_mode > 0 && YSIZE(exp_Fimg[img_id]) == exp_current_image_size && XSIZE(exp_Fimg[img_id]) == f_x)
                Fimg_src = &exp_Fimg[img_id];
            else
                windowFourierTransform(exp_Fimg[img_id], Fimg, exp_current_image_size);
        }
        if (do_unmasked_work)
        {
            if (prep_mode > 0 && YSIZE(exp_Fimg_nomask[img_id]) == exp_current_image_size && XSIZE(exp_Fimg_nomask[img_id]) == f_x)
                Fimg_nomask_src = &exp_Fimg_nomask[img_id];
            else
                windowFourierTransform(exp_Fimg_nomask[img_id], Fimg_nomask, exp_current_image_size);
            exp_local_Fimgs_shifted_nomask[img_id].resize(nr_shifts);
        }

        // Map from model_size sigma2_noise array to my_image_size
        RFLOAT remap_image_sizes = (mymodel.ori_size * mymodel.pixel_size) / (my_image_size * my_pixel_size);
        const bool coarse_grid = (exp_current_image_size == image_coarse_size[optics_group]);
        const MultidimArray<int> &resol = coarse_grid ? Mresol_coarse[optics_group] : Mresol_fine[optics_group];
        int *myMresol = resol.data;
        if (do_ctf_invsig)
        {
            // Also precalculate the sqrt of the sum of all Xi2
            if (is_cc_iter)
            {
                RFLOAT sumxi2 = 0.;
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(*Fimg_src)
                {
                    sumxi2 += norm(DIRECT_MULTIDIM_ELEM(*Fimg_src, n));
                }
                exp_local_sqrtXi2[img_id] = sqrt(sumxi2);
            }

            // Also store downsized Fctfs (zero-overhead reshape+memcpy when size already matches)
            if (prep_mode > 0 && YSIZE(exp_Fctf[img_id]) == exp_current_image_size && XSIZE(exp_Fctf[img_id]) == f_x)
            {
                exp_local_Fctf[img_id].reshape(exp_Fctf[img_id]);
                std::memcpy(MULTIDIM_ARRAY(exp_local_Fctf[img_id]), MULTIDIM_ARRAY(exp_Fctf[img_id]),
                            MULTIDIM_SIZE(exp_Fctf[img_id]) * sizeof(RFLOAT));
            }
            else
            {
                windowFourierTransform(exp_Fctf[img_id], exp_local_Fctf[img_id], exp_current_image_size);
            }

            // Also prepare Minvsigma2, which is the same for all img_id...
            if (img_id == 0)
            {
                auto fill_legacy = [&]() {
                    if (mymodel.data_dim == 3)
                        exp_local_Minvsigma2.initZeros(f_z, f_y, f_x);
                    else
                        exp_local_Minvsigma2.initZeros(f_y, f_x);

                    // With optics_group and relevant size of Fimg, calculate inverse of sigma^2 for relevant parts of Mresol
                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Minvsigma2)
                    {
                        int ires = *(myMresol + n);
                        int ires_remapped = ROUND(remap_image_sizes * ires);
                        // Exclude origin (ires==0) from the Probability-calculation
                        // This way we are invariant to additive factors
                        if (ires > 0 && ires_remapped < XSIZE(mymodel.sigma2_noise[optics_group]))
                            DIRECT_MULTIDIM_ELEM(exp_local_Minvsigma2, n) = 1. / (sigma2_fudge * DIRECT_A1D_ELEM(mymodel.sigma2_noise[optics_group], ires_remapped));
                    }
                };

                const size_t key = 2 * size_t(optics_group) + (coarse_grid ? 0 : 1);
                const bool i85_shape_ok = (key < i85_noise_grids.size() &&
                    f_z == ZSIZE(resol) && f_x == XSIZE(resol) && f_y == YSIZE(resol) &&
                    f_nzyx > 0 && f_nzyx == i85_noise_grids[key].size());
                if (i85_shape_ok && (!do_gpu || !do_subtomo_correction))
                {
                    const auto &grid = i85_noise_grids[key];
                    if (i85NoiseGridMode() == 2 || (!do_gpu && prep_mode == 2))
                    {
                        fill_legacy();
                        if (std::memcmp(exp_local_Minvsigma2.data, grid.data(), grid.size() * sizeof(RFLOAT)) != 0)
                            REPORT_ERROR("I85 inverse-noise grid differs from legacy calculation");
                    }
                    if (f_z > 1)
                        exp_local_Minvsigma2.reshape(f_z, f_y, f_x);
                    else
                        exp_local_Minvsigma2.reshape(f_y, f_x);
                    std::memcpy(exp_local_Minvsigma2.data, grid.data(), grid.size() * sizeof(RFLOAT));
                    if (!i85_noise_used.load(std::memory_order_relaxed))
                        i85_noise_used.store(true, std::memory_order_relaxed);
                }
                else
                    fill_legacy();
            }

        }

        if (do_subtomo_correction)
        {
            MultidimArray<RFLOAT> STmult;
            const MultidimArray<RFLOAT> *STmult_src = &STmult;
            if (prep_mode > 0 && YSIZE(exp_STMulti) == exp_current_image_size && XSIZE(exp_STMulti) == f_x)
                STmult_src = &exp_STMulti;
            else
                windowFourierTransform(exp_STMulti, STmult, exp_current_image_size);

            if (is_for_store_wsums)
            {
                // We store the downsized subtomogram Fourier Multiplicity weights for updates of sigma2_noise in the storeWeightedSums function
                exp_local_STMulti = *STmult_src;

                // We also undo the division by STmult in the first pass for getAllSquareDifferences, if in this pass do_ctf_invsig is false
                if (!do_ctf_invsig)
                {
                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Minvsigma2)
                    {
                        if (DIRECT_MULTIDIM_ELEM(*STmult_src, n) > 0.1)
                        {
                            DIRECT_MULTIDIM_ELEM(exp_local_Minvsigma2, n) *= DIRECT_MULTIDIM_ELEM(*STmult_src, n);
                        }
                    }
                }
            }
            else
            {
                // SHWS 23may2022: For getAllSquareDifferences: use ||CTF X- CTF^2*P*V||^2 / (sigma2_noise * M)
                // For storedWeightedSums, the factor M should not be there anymore!
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Minvsigma2)
                {
                    if (DIRECT_MULTIDIM_ELEM(*STmult_src, n) > 0.1)
                    {
                        DIRECT_MULTIDIM_ELEM(exp_local_Minvsigma2, n) /= DIRECT_MULTIDIM_ELEM(*STmult_src, n);
                    }
                }
            }
        }

        //Shifts are done on the fly on the gpu, if do_gpu || do_sycl || do_cpu, do_shifts_onthefly is always false!
        if (do_shifts_onthefly)
        {
            // Store a single, down-sized version of exp_Fimg[img_id] in exp_local_Fimgs_shifted[img_id]
            if (do_masked_shifts)
                exp_local_Fimgs_shifted[img_id][0] = *Fimg_src;
            if (do_unmasked_work)
                exp_local_Fimgs_shifted_nomask[img_id][0] = *Fimg_nomask_src;
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
            std::cerr << " MlOptimiser::precalculateShiftedImagesCtfsAndInvSigma2s(): do_shifts_onthefly && !do_gpu" << std::endl;
#endif
        }
        else if(!((do_gpu && !do_gpu_skip_align) || do_sycl || do_cpu) && (do_masked_shifts || do_unmasked_work))
        {
            // Store all translated variants of Fimg
            int my_trans_image = 0;
            for (long int itrans = exp_itrans_min; itrans <= exp_itrans_max; itrans++)
            {

                // First get the non-oversampled translations as defined by the sampling object
                std::vector<RFLOAT > oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;
                // Jun01,2014 - Shaoda & Sjors, Helical refinement
                sampling.getTranslationsInPixel(itrans, exp_current_oversampling, my_pixel_size, oversampled_translations_x, oversampled_translations_y, oversampled_translations_z,
                        (do_helical_refine) && (!ignore_helical_symmetry));

                // Then loop over all its oversampled relatives
                for (long int iover_trans = 0; iover_trans < oversampled_translations_x.size(); iover_trans++, my_trans_image++)
                {
                    RFLOAT xshift = oversampled_translations_x[iover_trans];
                    RFLOAT yshift = oversampled_translations_y[iover_trans];
                    RFLOAT zshift = 0.;
                    if (mymodel.data_dim == 3 || mydata.is_tomo)
                        zshift = oversampled_translations_z[iover_trans];

                    // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                    if (mydata.is_tomo)
                    {
                        xshift += XX(exp_old_offset);
                        yshift += YY(exp_old_offset);
                        zshift += ZZ(exp_old_offset);
                    }

                    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                    {
                        RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                        RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                        RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                        transformCartesianAndHelicalCoords(xshift, yshift, zshift, xshift, yshift, zshift, rot_deg, tilt_deg, psi_deg, mymodel.data_dim, HELICAL_TO_CART_COORDS);
                    }

                    // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                    if (mydata.is_tomo)
                    {
                        mydata.getTranslationInTiltSeries(part_id, img_id, xshift, yshift, zshift, xshift, yshift, zshift);
                    }

                    // Shift through phase-shifts in the Fourier transform
                    if (do_masked_shifts && do_unmasked_work && prep_mode > 0)
                    {
                        shiftImagePairInFourierTransform(
                            *Fimg_src, exp_local_Fimgs_shifted[img_id][my_trans_image],
                            *Fimg_nomask_src, exp_local_Fimgs_shifted_nomask[img_id][my_trans_image],
                            (RFLOAT)mymodel.ori_size, xshift, yshift, zshift);

                        if (prep_mode == 2 && cpu_sa_prep_shift_checks.fetch_add(1, std::memory_order_relaxed) < 2)
                        {
                            MultidimArray<Complex> ref1, ref2;
                            MultidimArray<Complex> &m1 = const_cast<MultidimArray<Complex> &>(*Fimg_src);
                            MultidimArray<Complex> &m2 = const_cast<MultidimArray<Complex> &>(*Fimg_nomask_src);
                            shiftImageInFourierTransform(m1, ref1, (RFLOAT)mymodel.ori_size, xshift, yshift, zshift);
                            shiftImageInFourierTransform(m2, ref2, (RFLOAT)mymodel.ori_size, xshift, yshift, zshift);
                            if (std::memcmp(MULTIDIM_ARRAY(ref1), MULTIDIM_ARRAY(exp_local_Fimgs_shifted[img_id][my_trans_image]),
                                            MULTIDIM_SIZE(ref1) * sizeof(Complex)) != 0 ||
                                std::memcmp(MULTIDIM_ARRAY(ref2), MULTIDIM_ARRAY(exp_local_Fimgs_shifted_nomask[img_id][my_trans_image]),
                                            MULTIDIM_SIZE(ref2) * sizeof(Complex)) != 0)
                            {
                                REPORT_ERROR("RELION_CPU_SKIP_ALIGN_PREP=2 self-check FAILED: shiftImagePairInFourierTransform differs from single shifts");
                            }
                        }
                    }
                    else
                    {
                        if (do_masked_shifts)
                        {
                            exp_local_Fimgs_shifted[img_id][my_trans_image].reshape(*Fimg_src);
                            MultidimArray<Complex> &m1 = const_cast<MultidimArray<Complex> &>(*Fimg_src);
                            shiftImageInFourierTransform(m1, exp_local_Fimgs_shifted[img_id][my_trans_image], (RFLOAT)mymodel.ori_size, xshift, yshift, zshift);
                        }
                        if (do_unmasked_work)
                        {
                            exp_local_Fimgs_shifted_nomask[img_id][my_trans_image].reshape(*Fimg_nomask_src);
                            MultidimArray<Complex> &m2 = const_cast<MultidimArray<Complex> &>(*Fimg_nomask_src);
                            shiftImageInFourierTransform(m2, exp_local_Fimgs_shifted_nomask[img_id][my_trans_image], (RFLOAT)mymodel.ori_size, xshift, yshift, zshift);
                        }
                    }
                }
            }
        }
    }
#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (do_also_unmasked)
            timer.toc(TIMING_ESP_PRECW);
        else if (exp_current_oversampling == 0) timer.toc(TIMING_ESP_PREC1);
        else timer.toc(TIMING_ESP_PREC2);
    }
#endif

}

bool MlOptimiser::isSignificantAnyImageAnyTranslation(long int iorient, int exp_itrans_min, int exp_itrans_max, MultidimArray<bool> &exp_Mcoarse_significant)
{

    long int exp_nr_trans = exp_itrans_max - exp_itrans_min + 1;
    long int ihidden = iorient * exp_nr_trans;
    for (long int itrans = exp_itrans_min; itrans <= exp_itrans_max; itrans++, ihidden++)
    {
#ifdef DEBUG_CHECKSIZES
        if (ihidden >= XSIZE(exp_Mcoarse_significant))
        {
            std::cerr << " ihidden= " << ihidden << " XSIZE(exp_Mcoarse_significant)= " << XSIZE(exp_Mcoarse_significant) << std::endl;
            std::cerr << " iorient= " << iorient << " itrans= " << itrans << " exp_nr_trans= " << exp_nr_trans << std::endl;
            REPORT_ERROR("ihidden > XSIZE: ");
        }
#endif
        if (DIRECT_A1D_ELEM(exp_Mcoarse_significant, ihidden))
            return true;
    }
    return false;

}


void MlOptimiser::getAllSquaredDifferences(long int part_id, int ibody,
        int exp_ipass, int exp_current_oversampling, int metadata_offset,
        int exp_idir_min, int exp_idir_max, int exp_ipsi_min, int exp_ipsi_max,
        int exp_itrans_min, int exp_itrans_max, int exp_iclass_min, int exp_iclass_max,
        RFLOAT &exp_min_diff2,
        std::vector<RFLOAT> &exp_highres_Xi2_img,
        std::vector<MultidimArray<Complex > > &exp_Fimg,
        std::vector<MultidimArray<RFLOAT> > &exp_Fctf,
        Matrix1D<RFLOAT> &exp_old_offset,
        MultidimArray<RFLOAT> &exp_Mweight,
        MultidimArray<bool> &exp_Mcoarse_significant,
        std::vector<int> &exp_pointer_dir_nonzeroprior, std::vector<int> &exp_pointer_psi_nonzeroprior,
        std::vector<RFLOAT> &exp_directions_prior, std::vector<RFLOAT> &exp_psi_prior,
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted,
        MultidimArray<RFLOAT> &exp_local_Minvsigma2,
        std::vector<MultidimArray<RFLOAT> > &exp_local_Fctf,
        std::vector<RFLOAT> &exp_local_sqrtXi2,
        MultidimArray<RFLOAT> &exp_STMulti,
        std::vector<MultidimArray<Complex > > *cached_Fref,
        Matrix2D<RFLOAT> *cached_A,
        std::vector<double> *pps_xa_out,
        std::vector<double> *pps_aa_out,
        bool force_refresh_ctf_invsig,
        std::vector<MultidimArray<Complex > > *exp_Fimg_nomask_pair,
        std::vector<std::vector<MultidimArray<Complex > > > *exp_local_Fimgs_shifted_nomask_pair,
        bool *nomask_shifted_out)
{

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (exp_ipass == 0) timer.tic(TIMING_ESP_DIFF1);
        else timer.tic(TIMING_ESP_DIFF2);
    }
#endif

//#define DEBUG_GETALLDIFF2
#ifdef DEBUG_GETALLDIFF2
    std::cerr << " ipass= " << exp_ipass << " exp_current_oversampling= " << exp_current_oversampling << std::endl;
    std::cerr << " sampling.NrPsiSamplings(exp_current_oversampling)= " << sampling.NrPsiSamplings(exp_current_oversampling) << std::endl;
    std::cerr << " sampling.NrTranslationalSamplings(exp_current_oversampling)= " << sampling.NrTranslationalSamplings(exp_current_oversampling) << std::endl;
    std::cerr << " sampling.NrSamplingPoints(exp_current_oversampling)= " << sampling.NrSamplingPoints(exp_current_oversampling) << std::endl;
    std::cerr << " sampling.oversamplingFactorOrientations(exp_current_oversampling)= "<<sampling.oversamplingFactorOrientations(exp_current_oversampling) << std::endl;
    std::cerr << " sampling.oversamplingFactorTranslations(exp_current_oversampling)= "<<sampling.oversamplingFactorTranslations(exp_current_oversampling) << std::endl;
#endif

    // Initialise min_diff and exp_Mweight for this pass
    int exp_nr_images = mydata.numberOfImagesInParticle(part_id);
    long int exp_nr_dir = (do_skip_align || do_skip_rotate) ? 1 : sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior);
    long int exp_nr_psi = (do_skip_align || do_skip_rotate || do_only_sample_tilt) ? 1 : sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior);
    long int exp_nr_trans = (do_skip_align) ? 1 : sampling.NrTranslationalSamplings();
    long int exp_nr_oversampled_rot = sampling.oversamplingFactorOrientations(exp_current_oversampling);
    long int exp_nr_oversampled_trans = sampling.oversamplingFactorTranslations(exp_current_oversampling);

    int group_id = mydata.getGroupId(part_id);
    RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);
    int optics_group = mydata.getOpticsGroup(part_id);

    exp_Mweight.resize(mymodel.nr_classes * exp_nr_dir * exp_nr_psi * exp_nr_trans * exp_nr_oversampled_rot * exp_nr_oversampled_trans);
    exp_Mweight.initConstant(-999.);
    if (exp_ipass==0)
        exp_Mcoarse_significant.clear();

    exp_min_diff2 = LARGE_NUMBER;

    std::vector<MultidimArray<Complex > > dummy;
    std::vector<std::vector<MultidimArray<Complex > > > dummy2;
    MultidimArray<RFLOAT> dymmyR;

    const bool do_paired_nomask = (exp_Fimg_nomask_pair != NULL && exp_local_Fimgs_shifted_nomask_pair != NULL);
    precalculateShiftedImagesCtfsAndInvSigma2s(
            do_paired_nomask, false, part_id, exp_current_oversampling, metadata_offset,
            exp_itrans_min, exp_itrans_max,
            exp_Fimg, do_paired_nomask ? *exp_Fimg_nomask_pair : dummy,
            exp_Fctf, exp_old_offset,
            exp_local_Fimgs_shifted, do_paired_nomask ? *exp_local_Fimgs_shifted_nomask_pair : dummy2,
            exp_local_Fctf, exp_local_sqrtXi2, exp_local_Minvsigma2, exp_STMulti, dymmyR,
            force_refresh_ctf_invsig, false);
    if (do_paired_nomask && nomask_shifted_out != NULL)
        *nomask_shifted_out = true;

    // Hoist per-particle temporaries outside the exp_iclass loop
    std::vector< RFLOAT > oversampled_rot, oversampled_tilt, oversampled_psi;
    std::vector< RFLOAT > oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;
    MultidimArray<Complex > Fimg, Fref, Frefctf, Fimg_otfshift;
    RFLOAT *Minvsigma2 = exp_local_Minvsigma2.data;
    Matrix2D<RFLOAT> A, Abody, Aori;

    if (mymodel.nr_bodies > 1)
    {
        RFLOAT rot_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
        RFLOAT tilt_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
        RFLOAT psi_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
        Euler_angles2matrix(rot_ori, tilt_ori, psi_ori, Aori, false);
    }

    const bool use_cache = (cached_Fref != NULL && cached_A != NULL && mymodel.nr_bodies == 1 && !mydata.is_tomo
            && exp_nr_images == 1 && exp_idir_min == exp_idir_max && exp_ipsi_min == exp_ipsi_max && exp_nr_oversampled_rot == 1);
    const bool is_cc = ((iter == 1 && do_firstiter_cc) || do_always_cc);
#ifdef RELION_PPS_EXP
    const bool use_pps_this_pass = shouldUseDeepJointPPS() &&
        (exp_ipass > 0 || adaptive_oversampling == 0 || do_pps_exp_coarse) &&
        !is_cc && exp_nr_images == 1;
    double pps_XX = 0.0;
    if (use_pps_this_pass)
    {
        if (pps_xa_out != NULL && pps_aa_out != NULL)
        {
            pps_xa_out->assign((size_t)XSIZE(exp_Mweight), 0.0);
            pps_aa_out->assign((size_t)XSIZE(exp_Mweight), 0.0);
        }
        const long int n_pix_pps = MULTIDIM_SIZE(exp_local_Minvsigma2);
        const Complex *fimg0_p = exp_local_Fimgs_shifted[0][0].data;
        for (long int n = 0; n < n_pix_pps; n++)
        {
            const double w = (double)Minvsigma2[n];
            if (w > 0.0)
            {
                const double xr = (double)fimg0_p[n].real;
                const double xi = (double)fimg0_p[n].imag;
                pps_XX += (xr * xr + xi * xi) * w;
            }
        }
    }
#else
    const bool use_pps_this_pass = false;
#endif
    const bool fuse_diff2 = (exp_nr_trans == 1 && exp_nr_oversampled_trans == 1 && !do_shifts_onthefly && !is_cc && !use_pps_this_pass);

    // CPU-SA1: Multi-class 3-tier SIMD tiled fused project+diff2 (SPA 3D & STA Mode A) and rotate3D+diff2 (STA Mode B)
    const int fused_mode = cpu_sa::fusedMode();
    const bool can_cpu_sa1_fused = (fused_mode > 0 && do_skip_align && !do_gpu && !do_shifts_onthefly &&
        !is_cc && !use_pps_this_pass && !use_cache &&
        mymodel.nr_bodies == 1 && mymodel.ref_dim == 3 && mymodel.interpolator == TRILINEAR &&
        exp_nr_oversampled_rot == 1 && exp_nr_oversampled_trans == 1 && !do_helical_refine &&
        exp_idir_min == exp_idir_max && exp_ipsi_min == exp_ipsi_max && exp_itrans_min == exp_itrans_max);

    if (can_cpu_sa1_fused)
    {
        std::vector<int> active_classes;
        std::vector<long int> active_ihidden;
        active_classes.reserve((size_t)(exp_iclass_max - exp_iclass_min + 1));
        active_ihidden.reserve((size_t)(exp_iclass_max - exp_iclass_min + 1));

        for (int exp_iclass = exp_iclass_min; exp_iclass <= exp_iclass_max; exp_iclass++)
        {
            if (mymodel.pdf_class[exp_iclass] > 0.)
            {
                const long int iorientclass = (long int)exp_iclass * exp_nr_dir * exp_nr_psi;
                const bool orient_ok = (exp_ipass == 0) ? true
                    : isSignificantAnyImageAnyTranslation(iorientclass, exp_itrans_min, exp_itrans_max, exp_Mcoarse_significant);
                if (!orient_ok)
                    continue;
                const long int ihidden = iorientclass * exp_nr_trans;
                const bool trans_ok = (exp_ipass == 0) ? true : DIRECT_A1D_ELEM(exp_Mcoarse_significant, ihidden);
                if (!trans_ok)
                    continue;
                const long int ihidden_over = sampling.getPositionOversampledSamplingPoint(ihidden, exp_current_oversampling, 0, 0);
                active_classes.push_back(exp_iclass);
                active_ihidden.push_back(ihidden_over);
            }
        }

        if (active_classes.empty())
        {
#ifdef TIMING
            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
            {
                if (exp_ipass == 0) timer.toc(TIMING_ESP_DIFF1);
                else timer.toc(TIMING_ESP_DIFF2);
            }
#endif
            return;
        }

        if (cpu_sa::projectorsShareGeometry3D(mymodel.PPref, active_classes))
        {
            const size_t n_act = active_classes.size();
            std::vector<double> class_diff2(n_act, 0.0);

            sampling.getOrientations(exp_idir_min, exp_ipsi_min, exp_current_oversampling,
                    oversampled_rot, oversampled_tilt, oversampled_psi,
                    exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior);
            Matrix2D<RFLOAT> A_base;
            Euler_angles2matrix(oversampled_rot[0], oversampled_tilt[0], oversampled_psi[0], A_base, false);

            const bool apply_ctf = (do_ctf_correction && refs_are_ctf_corrected);
            const RFLOAT myscale = do_scale_correction ? mymodel.scale_correction[group_id] : (RFLOAT)1.0;
            const bool is_3d_data = (mymodel.data_dim == 3);
            const int f_zdim = (int)ZSIZE(exp_local_Minvsigma2);
            const int f_ydim = (int)YSIZE(exp_local_Minvsigma2);
            const int f_xdim = (int)XSIZE(exp_local_Minvsigma2);
            const cpu_sa::SimdTier tier = cpu_sa::selectSimdTier();

            for (int img_id = 0; img_id < exp_nr_images; img_id++)
            {
                Matrix2D<RFLOAT> A_img = mydata.is_tomo ? (mydata.getRotationMatrix(part_id, img_id) * A_base) : A_base;
                A_img = mydata.obsModel.applyAnisoMag(A_img, optics_group);
                A_img = mydata.obsModel.applyScaleDifference(A_img, optics_group, mymodel.ori_size, mymodel.pixel_size);

                const Complex *fimg_p = exp_local_Fimgs_shifted[img_id][0].data;
                const RFLOAT *fctf_p = apply_ctf ? exp_local_Fctf[img_id].data : nullptr;

                std::vector<double> img_diff2(n_act, (double)exp_highres_Xi2_img[img_id] * 0.5);
                if (is_3d_data)
                {
                    cpu_sa::fusedRotate3DDiff2MultiClass(
                        mymodel.PPref, active_classes, A_img,
                        f_zdim, f_ydim, f_xdim,
                        fimg_p, fctf_p, myscale, Minvsigma2,
                        img_diff2.data(), tier);
                }
                else
                {
                    cpu_sa::fusedProjectDiff2MultiClass(
                        mymodel.PPref, active_classes, A_img,
                        f_ydim, f_xdim,
                        fimg_p, fctf_p, myscale, Minvsigma2,
                        img_diff2.data(), tier);
                }
                for (size_t ic = 0; ic < n_act; ic++)
                    class_diff2[ic] += img_diff2[ic];
            }

            for (size_t ic = 0; ic < n_act; ic++)
            {
                const RFLOAT d2 = (RFLOAT)class_diff2[ic];
                DIRECT_A1D_ELEM(exp_Mweight, active_ihidden[ic]) = d2;
                if (d2 < exp_min_diff2)
                    exp_min_diff2 = d2;
            }

            // Live self-check (RELION_CPU_SKIP_ALIGN_FUSED=2) vs stock on first 4 particles/iter
            if (fused_mode == 2 && cpu_sa_fused_diff_checks.fetch_add(1, std::memory_order_relaxed) < 4)
            {
                MultidimArray<Complex> Fref_chk;
                Fref_chk.resize(exp_local_Minvsigma2);
                RFLOAT stock_min = LARGE_NUMBER;
                double max_rel = 0.0;
                const long int n_pix = MULTIDIM_SIZE(exp_local_Minvsigma2);

                for (size_t ic = 0; ic < n_act; ic++)
                {
                    const int c = active_classes[ic];
                    RFLOAT stock_sum = (RFLOAT)0.0;
                    for (int img_id = 0; img_id < exp_nr_images; img_id++)
                    {
                        Matrix2D<RFLOAT> A_img = mydata.is_tomo ? (mydata.getRotationMatrix(part_id, img_id) * A_base) : A_base;
                        A_img = mydata.obsModel.applyAnisoMag(A_img, optics_group);
                        A_img = mydata.obsModel.applyScaleDifference(A_img, optics_group, mymodel.ori_size, mymodel.pixel_size);
                        Fref_chk.initZeros();
                        mymodel.PPref[c].get2DFourierTransform(Fref_chk, A_img);

                        const Complex *fref_p = Fref_chk.data;
                        const Complex *fimg_p = exp_local_Fimgs_shifted[img_id][0].data;
                        const RFLOAT *fctf_p = apply_ctf ? exp_local_Fctf[img_id].data : nullptr;
                        double d2 = (double)exp_highres_Xi2_img[img_id] * 0.5;
                        for (long int n = 0; n < n_pix; n++)
                        {
                            const double cs = apply_ctf ? ((double)fctf_p[n] * (double)myscale) : (double)myscale;
                            const double dr = (double)fref_p[n].real * cs - (double)fimg_p[n].real;
                            const double di = (double)fref_p[n].imag * cs - (double)fimg_p[n].imag;
                            d2 += (dr * dr + di * di) * 0.5 * (double)Minvsigma2[n];
                        }
                        stock_sum += (RFLOAT)d2;
                    }
                    if (stock_sum < stock_min)
                        stock_min = stock_sum;
                    const double fv = (double)DIRECT_A1D_ELEM(exp_Mweight, active_ihidden[ic]);
                    const double sv = (double)stock_sum;
                    if (!std::isfinite(fv) || !std::isfinite(sv))
                        REPORT_ERROR("RELION_CPU_SKIP_ALIGN_FUSED=2 diff2 self-check FAILED: non-finite diff2");
                    const double rel = std::fabs(fv - sv) / std::max(1.0, std::fabs(sv));
                    if (rel > max_rel)
                        max_rel = rel;
                }
#ifdef RELION_SINGLE_PRECISION
                const double tol = 1e-4;
#else
                const double tol = 1e-10;
#endif
                if (max_rel > tol)
                {
                    REPORT_ERROR("RELION_CPU_SKIP_ALIGN_FUSED=2 diff2 self-check FAILED: max_rel=" +
                                 std::to_string(max_rel) + " part_id=" + integerToString(part_id));
                }
            }

#ifdef TIMING
            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
            {
                if (exp_ipass == 0) timer.toc(TIMING_ESP_DIFF1);
                else timer.toc(TIMING_ESP_DIFF2);
            }
#endif
            return;
        }
    }

    if (use_cache)
    {
        cached_Fref->resize(mymodel.nr_classes);
        sampling.getOrientations(exp_idir_min, exp_ipsi_min, exp_current_oversampling, oversampled_rot, oversampled_tilt, oversampled_psi,
                exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior);
        Euler_angles2matrix(oversampled_rot[0], oversampled_tilt[0], oversampled_psi[0], *cached_A, false);
        *cached_A = mydata.obsModel.applyAnisoMag(*cached_A, optics_group);
        *cached_A = mydata.obsModel.applyScaleDifference(*cached_A, optics_group, mymodel.ori_size, mymodel.pixel_size);
    }
    else
    {
        Fref.resize(exp_local_Minvsigma2);
    }
    if (!fuse_diff2)
        Frefctf.resize(exp_local_Minvsigma2);
    if (do_shifts_onthefly)
        Fimg_otfshift.resize(exp_local_Minvsigma2);

    // Loop only from exp_iclass_min to exp_iclass_max to deal with seed generation in first iteration
    for (int exp_iclass = exp_iclass_min; exp_iclass <= exp_iclass_max; exp_iclass++)
    {
        if (mymodel.pdf_class[exp_iclass] > 0.)
        {
            for (long int idir = exp_idir_min, iorient = 0; idir <= exp_idir_max; idir++)
            {
                for (long int ipsi = exp_ipsi_min; ipsi <= exp_ipsi_max; ipsi++, iorient++)
                {
                    long int iorientclass = exp_iclass * exp_nr_dir * exp_nr_psi + iorient;

                    // Get prior for this direction and skip calculation if prior==0
                    RFLOAT pdf_orientation;
                    if (do_skip_align || do_skip_rotate)
                    {
                        #ifdef DEBUG_CHECKSIZES
                        if (exp_iclass >= mymodel.pdf_class.size())
                        {
                            std::cerr<< "exp_iclass= "<<exp_iclass<<" mymodel.pdf_class.size()= "<< mymodel.pdf_class.size() <<std::endl;
                            REPORT_ERROR("exp_iclass >= mymodel.pdf_class.size()");
                        }
                        #endif
                        pdf_orientation = mymodel.pdf_class[exp_iclass];
                    }
                    else if (mymodel.orientational_prior_mode == NOPRIOR)
                    {
#ifdef DEBUG_CHECKSIZES
                        if (idir >= XSIZE(mymodel.pdf_direction[exp_iclass]))
                        {
                            std::cerr<< "idir= "<<idir<<" XSIZE(mymodel.pdf_direction[exp_iclass])= "<< XSIZE(mymodel.pdf_direction[exp_iclass]) <<std::endl;
                            REPORT_ERROR("idir >= mymodel.pdf_direction[exp_iclass].size()");
                        }
#endif
                        pdf_orientation = DIRECT_MULTIDIM_ELEM(mymodel.pdf_direction[exp_iclass], idir);
                    }
                    else
                    {
                        pdf_orientation = exp_directions_prior[idir] * exp_psi_prior[ipsi];
                    }
                    // In the first pass, always proceed
                    // In the second pass, check whether one of the translations for this orientation had a significant weight in the first pass
                    // if so, proceed with projecting the reference in that direction
                    bool do_proceed = (exp_ipass==0) ? true :
                        isSignificantAnyImageAnyTranslation(iorientclass, exp_itrans_min, exp_itrans_max, exp_Mcoarse_significant);

                    if (do_proceed && pdf_orientation > 0.)
                    {
                        // Now get the oversampled (rot, tilt, psi) triplets
                        // This will be only the original (rot,tilt,psi) triplet in the first pass (exp_current_oversampling==0)
                        if (!use_cache)
                        {
                            sampling.getOrientations(idir, ipsi, exp_current_oversampling, oversampled_rot, oversampled_tilt, oversampled_psi,
                                    exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior);
                        }
                        // Loop over all oversampled orientations (only a single one in the first pass)
                        for (long int iover_rot = 0; iover_rot < exp_nr_oversampled_rot; iover_rot++)
                        {

                            // loop over all images inside this particle
                            for (int img_id = 0; img_id < exp_nr_images; img_id++)
                            {
                                MultidimArray<Complex > *Fref_ptr = &Fref;
                                if (use_cache)
                                {
                                    Fref_ptr = &((*cached_Fref)[exp_iclass]);
                                    Fref_ptr->initZeros(exp_local_Minvsigma2);
                                }

                                // Project the reference map (into *Fref_ptr)
#ifdef TIMING
                                // Only time one thread, as I also only time one MPI process
                                if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                    timer.tic(TIMING_DIFF_PROJ);
#endif
                                if (use_cache)
                                {
                                    (mymodel.PPref[exp_iclass]).get2DFourierTransform(*Fref_ptr, *cached_A);
                                }
                                else
                                {
                                    // Get the Euler matrix
                                    Euler_angles2matrix(oversampled_rot[iover_rot],
                                            oversampled_tilt[iover_rot],
                                            oversampled_psi[iover_rot], A, false);

                                    // For multi-body refinements, A are only 'residual' orientations, Abody is the complete Euler matrix
                                    if (mymodel.nr_bodies > 1)
                                    {
                                        Abody =  Aori * (mymodel.orient_bodies[ibody]).transpose() * A_rot90 * A * mymodel.orient_bodies[ibody];
                                        if (mydata.is_tomo) Abody = mydata.getRotationMatrix(part_id, img_id) * Abody;
                                        Abody = mydata.obsModel.applyAnisoMag(Abody, optics_group);
                                        Abody = mydata.obsModel.applyScaleDifference(Abody, optics_group, mymodel.ori_size, mymodel.pixel_size);
                                        (mymodel.PPref[ibody]).get2DFourierTransform(*Fref_ptr, Abody);
                                    }
                                    else
                                    {
                                        if (mydata.is_tomo) A = mydata.getRotationMatrix(part_id, img_id) * A;
                                        A = mydata.obsModel.applyAnisoMag(A, optics_group);
                                        A = mydata.obsModel.applyScaleDifference(A, optics_group, mymodel.ori_size, mymodel.pixel_size);
                                        (mymodel.PPref[exp_iclass]).get2DFourierTransform(*Fref_ptr, A);
                                    }
                                }

#ifdef TIMING
                                // Only time one thread, as I also only time one MPI process
                                if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                    timer.toc(TIMING_DIFF_PROJ);
#endif

                                Minvsigma2 = exp_local_Minvsigma2.data;

                                if (!fuse_diff2)
                                {
                                    // Apply CTF to reference projection
                                    if (do_ctf_correction && refs_are_ctf_corrected)
                                    {
                                        // JO 5Mar2020: For both 2D and 3D data, CTF^2 will be provided if ctf_premultiplied!
                                        // TODO: ignore CTF until first peak of premultiplied CTF?
                                        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(*Fref_ptr)
                                        {
                                            DIRECT_MULTIDIM_ELEM(Frefctf, n) = DIRECT_MULTIDIM_ELEM(*Fref_ptr, n) * DIRECT_MULTIDIM_ELEM(exp_local_Fctf[img_id], n);
                                        }
                                    }
                                    else
                                        Frefctf = *Fref_ptr;

                                    if (do_scale_correction)
                                    {
                                        RFLOAT myscale = mymodel.scale_correction[group_id];
                                        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Frefctf)
                                        {
                                            DIRECT_MULTIDIM_ELEM(Frefctf, n) *= myscale;
                                        }
                                    }
                                }
#ifdef RELION_PPS_EXP
                                double pps_AA = 0.0;
                                if (use_pps_this_pass)
                                {
                                    const long int n_pix_aa = MULTIDIM_SIZE(Frefctf);
                                    const Complex *frefctf_aa_p = Frefctf.data;
                                    for (long int n = 0; n < n_pix_aa; n++)
                                    {
                                        const double w = (double)Minvsigma2[n];
                                        if (w > 0.0)
                                        {
                                            const double ar = (double)frefctf_aa_p[n].real;
                                            const double ai = (double)frefctf_aa_p[n].imag;
                                            pps_AA += (ar * ar + ai * ai) * w;
                                        }
                                    }
                                }
#endif

                                long int ihidden = iorientclass * exp_nr_trans;
                                for (long int itrans = exp_itrans_min; itrans <= exp_itrans_max; itrans++, ihidden++)
                                {
#ifdef DEBUG_CHECKSIZES
                                    if (exp_ipass > 0 && ihidden >= XSIZE(exp_Mcoarse_significant))
                                    {
                                        std::cerr<< "ihidden= "<<ihidden<<" XSIZE(exp_Mcoarse_significant)= "<< XSIZE(exp_Mcoarse_significant) <<std::endl;
                                        REPORT_ERROR("ihidden >= XSIZE(exp_Mcoarse_significant)");
                                    }
#endif
                                    // In the first pass, always proceed
                                    // In the second pass, check whether this translations (&orientation) had a significant weight in the first pass
                                    bool do_proceed = (exp_ipass == 0) ? true : DIRECT_A1D_ELEM(exp_Mcoarse_significant, ihidden);
                                    if (do_proceed)
                                    {
                                        // Jun01,2015 - Shaoda & Sjors, Helical refinement
                                        sampling.getTranslationsInPixel(itrans, exp_current_oversampling, my_pixel_size, oversampled_translations_x, oversampled_translations_y, oversampled_translations_z,
                                                (do_helical_refine) && (!ignore_helical_symmetry));
                                        for (long int iover_trans = 0; iover_trans < exp_nr_oversampled_trans; iover_trans++)
                                        {
#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.tic(TIMING_DIFF2_GETSHIFT);
#endif
                                            long int ihidden_over = sampling.getPositionOversampledSamplingPoint(ihidden, exp_current_oversampling,
                                                                                                                 iover_rot, iover_trans);
                                            /// Now get the shifted image
                                            // Use a pointer to avoid copying the entire array again in this highly expensive loop
                                            Complex *Fimg_shift;
                                            if (!do_shifts_onthefly)
                                            {
                                                long int ishift = (do_skip_align) ? 0 : (itrans - exp_itrans_min) * exp_nr_oversampled_trans + iover_trans;
#ifdef DEBUG_CHECKSIZES
                                                if (ishift >= exp_local_Fimgs_shifted.size())
                                                {
                                                    std::cerr<< "ishift= "<<ishift<<" exp_local_Fimgs_shifted.size()= "<< exp_local_Fimgs_shifted.size() <<std::endl;
                                                    std::cerr << " itrans= " << itrans << std::endl;
                                                    std::cerr << " img_id= " << img_id << std::endl;
                                                    std::cerr << " exp_nr_oversampled_trans= " << exp_nr_oversampled_trans << " exp_nr_trans= " << exp_nr_trans << " iover_trans= " << iover_trans << std::endl;
                                                    REPORT_ERROR("ishift >= exp_local_Fimgs_shifted.size()");
                                                }
#endif
                                                Fimg_shift = exp_local_Fimgs_shifted[img_id][ishift].data;
                                            }
                                            else
                                            {
                                                // Calculate shifted image on-the-fly to save replicating memory in multi-threaded jobs.
                                                // Feb01,2017 - Shaoda, on-the-fly shifts in helical reconstuctions (2D and 3D)
                                                bool use_coarse_size = ((exp_current_oversampling == 0) && (YSIZE(Frefctf) == image_coarse_size[optics_group]))
                                                        || ((exp_current_oversampling > 0) && (strict_highres_exp > 0.));

                                                RFLOAT zshift = 0.;
                                                RFLOAT xshift = (exp_current_oversampling == 0) ? (oversampled_translations_x[0]) : (oversampled_translations_x[iover_trans]);
                                                RFLOAT yshift = (exp_current_oversampling == 0) ? (oversampled_translations_y[0]) : (oversampled_translations_y[iover_trans]);
                                                if (mymodel.data_dim == 3 || mydata.is_tomo)
                                                    zshift = (exp_current_oversampling == 0) ? (oversampled_translations_z[0]) : (oversampled_translations_z[iover_trans]);

                                                // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                                                if (mydata.is_tomo)
                                                {
                                                    // exp_old_offset was not yet applied for subtomos!
                                                    // For helices: op.old_offset is in HELICAL COORDS, not CART_COORDS!
                                                    xshift += XX(exp_old_offset);
                                                    yshift += YY(exp_old_offset);
                                                    zshift += ZZ(exp_old_offset);
                                                }

                                                if ((do_helical_refine) && (!ignore_helical_symmetry))
                                                {
                                                    RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                                                    RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                                                    RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                                                    transformCartesianAndHelicalCoords(
                                                                xshift, yshift, zshift,
                                                                xshift, yshift, zshift,
                                                                rot_deg, tilt_deg, psi_deg,
                                                                mymodel.data_dim,
                                                                HELICAL_TO_CART_COORDS);
                                                }

                                                // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                                                if (mydata.is_tomo)
                                                {
                                                    mydata.getTranslationInTiltSeries(part_id, img_id,
                                                                                      xshift, yshift, zshift,
                                                                                      xshift, yshift, zshift);
                                                }

                                                shiftImageInFourierTransformWithTabSincos(
                                                        exp_local_Fimgs_shifted[img_id][0],
                                                        Fimg_otfshift,
                                                        (RFLOAT)mymodel.ori_size,
                                                        (use_coarse_size) ? (image_coarse_size[optics_group]) : (image_current_size[optics_group]),
                                                        tab_sin, tab_cos,
                                                        xshift, yshift, zshift);

                                                Fimg_shift = Fimg_otfshift.data;
                                            }
#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.toc(TIMING_DIFF2_GETSHIFT);
#endif

#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.tic(TIMING_DIFF_DIFF2);
#endif

                                            RFLOAT diff2;
                                            if (is_cc)
                                            {
                                                // Do not calculate squared-differences, but signal product
                                                // Negative values because smaller is worse in this case
                                                diff2 = 0.;
                                                RFLOAT suma2 = 0.;
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Frefctf)
                                                {
                                                    diff2 -= (DIRECT_MULTIDIM_ELEM(Frefctf, n)).real * (*(Fimg_shift + n)).real;
                                                    diff2 -= (DIRECT_MULTIDIM_ELEM(Frefctf, n)).imag * (*(Fimg_shift + n)).imag;
                                                    suma2 += norm(DIRECT_MULTIDIM_ELEM(Frefctf, n));
                                                }
                                                // Normalised cross-correlation coefficient: divide by power of reference (power of image is a constant)
                                                // For multi-images, also divide by nr_images to calculate average CCF over all images
                                                diff2 /= sqrt(suma2) * exp_local_sqrtXi2[img_id];
                                            }
#ifdef RELION_PPS_EXP
                                            else if (use_pps_this_pass)
                                            {
                                                const long int n_pix_xa = MULTIDIM_SIZE(Frefctf);
                                                const Complex *frefctf_xa_p = Frefctf.data;
                                                double pps_XA = 0.0;
                                                for (long int n = 0; n < n_pix_xa; n++)
                                                {
                                                    const double w = (double)Minvsigma2[n];
                                                    if (w > 0.0)
                                                    {
                                                        pps_XA += ((double)frefctf_xa_p[n].real * (double)Fimg_shift[n].real +
                                                                   (double)frefctf_xa_p[n].imag * (double)Fimg_shift[n].imag) * w;
                                                    }
                                                }
                                                const double tau = (per_particle_scale_prior > 0.) ? (double)per_particle_scale_prior : 0.0;
                                                const double smin = (double)per_particle_scale_min;
                                                const double smax = (double)per_particle_scale_max;
                                                double alpha_star = 1.0;
                                                if (pps_AA + tau > 1e-12)
                                                    alpha_star = (pps_XA + tau) / (pps_AA + tau);
                                                if (!std::isfinite(alpha_star))
                                                    alpha_star = 1.0;
                                                if (alpha_star < smin) alpha_star = smin;
                                                if (alpha_star > smax) alpha_star = smax;
                                                double delta_E = 0.5 * alpha_star * alpha_star * pps_AA
                                                               - alpha_star * pps_XA
                                                               + 0.5 * tau * (alpha_star - 1.0) * (alpha_star - 1.0);
                                                if (do_pps_exp_laplace && tau > 0.0)
                                                    delta_E += 0.5 * std::log((pps_AA + tau) / tau);
                                                const double total_val = 0.5 * (pps_XX + (double)exp_highres_Xi2_img[img_id]) + delta_E;
                                                diff2 = (RFLOAT)(total_val > 0.0 ? total_val : 0.0);
                                                if (pps_xa_out != NULL && pps_aa_out != NULL)
                                                {
                                                    (*pps_xa_out)[(size_t)ihidden_over] = pps_XA;
                                                    (*pps_aa_out)[(size_t)ihidden_over] = pps_AA;
                                                }
                                            }
#endif
                                            else if (fuse_diff2)
                                            {
                                                // Fused Fref * Fctf * myscale + diff2 in a single pass (exact same arithmetic)
                                                diff2 = exp_highres_Xi2_img[img_id] / 2.;
                                                const long int n_pix = MULTIDIM_SIZE(*Fref_ptr);
                                                const Complex *fref_p = Fref_ptr->data;
                                                const bool apply_ctf = (do_ctf_correction && refs_are_ctf_corrected);
                                                const RFLOAT myscale = do_scale_correction ? mymodel.scale_correction[group_id] : (RFLOAT)1.;
                                                if (apply_ctf && do_scale_correction)
                                                {
                                                    const RFLOAT *fctf_p = exp_local_Fctf[img_id].data;
                                                    for (long int n = 0; n < n_pix; n++)
                                                    {
                                                        RFLOAT diff_real = (fref_p[n].real * fctf_p[n]) * myscale - Fimg_shift[n].real;
                                                        RFLOAT diff_imag = (fref_p[n].imag * fctf_p[n]) * myscale - Fimg_shift[n].imag;
                                                        diff2 += (diff_real * diff_real + diff_imag * diff_imag) * 0.5 * Minvsigma2[n];
                                                    }
                                                }
                                                else if (apply_ctf)
                                                {
                                                    const RFLOAT *fctf_p = exp_local_Fctf[img_id].data;
                                                    for (long int n = 0; n < n_pix; n++)
                                                    {
                                                        RFLOAT diff_real = fref_p[n].real * fctf_p[n] - Fimg_shift[n].real;
                                                        RFLOAT diff_imag = fref_p[n].imag * fctf_p[n] - Fimg_shift[n].imag;
                                                        diff2 += (diff_real * diff_real + diff_imag * diff_imag) * 0.5 * Minvsigma2[n];
                                                    }
                                                }
                                                else if (do_scale_correction)
                                                {
                                                    for (long int n = 0; n < n_pix; n++)
                                                    {
                                                        RFLOAT diff_real = fref_p[n].real * myscale - Fimg_shift[n].real;
                                                        RFLOAT diff_imag = fref_p[n].imag * myscale - Fimg_shift[n].imag;
                                                        diff2 += (diff_real * diff_real + diff_imag * diff_imag) * 0.5 * Minvsigma2[n];
                                                    }
                                                }
                                                else
                                                {
                                                    for (long int n = 0; n < n_pix; n++)
                                                    {
                                                        RFLOAT diff_real = fref_p[n].real - Fimg_shift[n].real;
                                                        RFLOAT diff_imag = fref_p[n].imag - Fimg_shift[n].imag;
                                                        diff2 += (diff_real * diff_real + diff_imag * diff_imag) * 0.5 * Minvsigma2[n];
                                                    }
                                                }
                                            }
                                            else
                                            {
                                                // Calculate the actual squared difference term of the Gaussian probability function
                                                // If current_size < mymodel.ori_size diff2 is initialised to the sum of
                                                // all |Xij|2 terms that lie between current_size and ori_size
                                                // Factor two because of factor 2 in division below, NOT because of 2-dimensionality of the complex plane!
                                                diff2 = exp_highres_Xi2_img[img_id] / 2.;
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Frefctf)
                                                {
                                                    RFLOAT diff_real = (DIRECT_MULTIDIM_ELEM(Frefctf, n)).real - (*(Fimg_shift + n)).real;
                                                    RFLOAT diff_imag = (DIRECT_MULTIDIM_ELEM(Frefctf, n)).imag - (*(Fimg_shift + n)).imag;
                                                    diff2 += (diff_real * diff_real + diff_imag * diff_imag) * 0.5 * (*(Minvsigma2 + n));
                                                }
                                            }

#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.toc(TIMING_DIFF_DIFF2);
#endif

//#define DEBUG_GETALLDIFF2
#ifdef DEBUG_GETALLDIFF2
                                            omp_set_lock(&global_mutex);
                                            if (itrans == exp_itrans_min && iover_trans == 0 && ipsi == exp_ipsi_min)
                                            //if (ibody==1 && part_id == 0 && exp_ipass==0 && ihidden_over == 40217)
                                            {
                                                //std::cerr << " iover_rot= "<<iover_rot << "exp_nr_oversampled_rot= " << exp_nr_oversampled_rot << " oversampled_rot[iover_rot]= " << oversampled_rot[iover_rot]
                                                //		  << " oversampled_tilt[iover_rot]= " << oversampled_tilt[iover_rot]
                                                //	      << " oversampled_psi[iover_rot]= " <<  oversampled_psi[iover_rot];
                                                RFLOAT rrot,ttilt,ppsi;
                                                Euler_matrix2angles(A, rrot,ttilt,ppsi);
                                                std::cerr << " ihidden_over= " << ihidden_over << " diff2= " << diff2
                                                        << " sumdiff2= " << DIRECT_A1D_ELEM(exp_Mweight, ihidden_over)
                                                        << " rot= " << rrot
                                                        << " tilt= " << ttilt
                                                        << " psi= " << ppsi
                                                        // non-oversampling correct only!!
                                                        << " x= " << oversampled_translations_x[0] << " y=" << oversampled_translations_y[0];
                                                if (mydata.is_tomo)
                                                    std::cerr << " z= " <<  oversampled_translations_z[0];
                                                //std::cerr << " A= " << A << std::endl;
                                                //Euler_matrix2angles(Abody, rrot,ttilt,ppsi);
                                                //std::cerr << " Brot= " << rrot
                                                //		<< " Btilt= " << ttilt
                                                //		<< " Bpsi= " << ppsi << std::endl;

                                                FourierTransformer transformer;
                                                MultidimArray<Complex> Fish;
                                                Fish.resize(exp_local_Minvsigma2);
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fish)
                                                {
                                                    DIRECT_MULTIDIM_ELEM(Fish, n) = *(Fimg_shift + n);
                                                }
                                                Image<RFLOAT> tt;
                                                int exp_current_image_size;
                                                if (strict_highres_exp > 0.)
                                                    // Use smaller images in both passes and keep a maximum on coarse_size, just like in FREALIGN
                                                    exp_current_image_size = image_coarse_size[optics_group];
                                                else if (adaptive_oversampling > 0)
                                                    // Use smaller images in the first pass, larger ones in the second pass
                                                    exp_current_image_size = (exp_current_oversampling == 0) ? image_coarse_size[optics_group] : image_current_size[optics_group];
                                                else
                                                    exp_current_image_size = image_current_size[optics_group];
                                                if (mymodel.data_dim == 3)
                                                    tt().resize(exp_current_image_size, exp_current_image_size, exp_current_image_size);
                                                else
                                                    tt().resize(exp_current_image_size, exp_current_image_size);
                                                transformer.inverseFourierTransform(Fish, tt());
                                                CenterFFT(tt(),false);
                                                FileName fnt = "Fimg.spi";
                                                //fnt.compose("Fimg_shift1_i", ihidden_over, "spi");
                                                tt.write(fnt);

                                                transformer.inverseFourierTransform(Frefctf, tt());
                                                CenterFFT(tt(),false);
                                                fnt="Fref.spi";
                                                //fnt.compose("Fref1_i", ihidden_over, "spi");
                                                tt.write(fnt);

                                                tt().resize(exp_local_Fctf[img_id]);
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(exp_local_Fctf[img_id])
                                                {
                                                    DIRECT_MULTIDIM_ELEM(tt(), n) = DIRECT_MULTIDIM_ELEM(exp_local_Fctf[img_id], n);
                                                }
                                                tt.write("ctf.spi");

                                                //for (int i = 0; i< mymodel.scale_correction.size(); i++)
                                                //	std::cerr << i << " scale="<<mymodel.scale_correction[i]<<std::endl;
                                                int group_id = mydata.getGroupId(part_id);
                                                RFLOAT myscale = mymodel.scale_correction[group_id];
                                                //std::cerr << " oversampled_rot[iover_rot]= " << oversampled_rot[iover_rot] << " oversampled_tilt[iover_rot]= " << oversampled_tilt[iover_rot] << " oversampled_psi[iover_rot]= " << oversampled_psi[iover_rot] << std::endl;
                                                //std::cerr << " group_id= " << group_id << " myscale= " << myscale <<std::endl;
                                                std::cerr << " itrans= " << itrans << " itrans * exp_nr_oversampled_trans +  iover_trans= " << itrans * exp_nr_oversampled_trans +  iover_trans << " ihidden= " << ihidden << std::endl;
                                                std::cerr <<" img_id= "<<img_id<<" name= "<< mydata.particles[part_id].name << std::endl;

                                                //std::cerr << " myrank= "<< myrank<<std::endl;
                                                //std::cerr << "Written Fimg_shift.spi and Fref.spi. Press any key to continue... part_id= " << part_id<< std::endl;
                                                char c;
                                                //std::cin >> c;
                                                //exit(0);
                                            }
                                            omp_unset_lock(&global_mutex);

#endif
//#define DEBUG_DIFF2_ISNAN
#ifdef DEBUG_DIFF2_ISNAN
                                            if (std::isnan(diff2))
                                            {
                                                omp_set_lock(&global_mutex);
                                                std::cerr <<" img_id= "<<img_id<<" name= "<< mydata.particles[part_id].images[img_id].name << std::endl;
                                                std::cerr << " exp_iclass= " << exp_iclass << std::endl;
                                                std::cerr << " diff2= " << diff2 << std::endl;
                                                std::cerr << " exp_highres_Xi2_img[img_id]= " << exp_highres_Xi2_img[img_id] << std::endl;
                                                std::cerr<< " exp_nr_oversampled_trans="<<exp_nr_oversampled_trans<<std::endl;
                                                std::cerr<< " exp_nr_oversampled_rot="<<exp_nr_oversampled_rot<<std::endl;
                                                std::cerr << " iover_rot= " << iover_rot << " iover_trans= " << iover_trans << " ihidden= " << ihidden << std::endl;
                                                std::cerr << " exp_current_oversampling= " << exp_current_oversampling << std::endl;
                                                std::cerr << " ihidden_over= " << ihidden_over << " XSIZE(Mweight)= " << XSIZE(exp_Mweight) << std::endl;
                                                std::cerr << " (mymodel.PPref[exp_iclass]).ori_size= " << (mymodel.PPref[exp_iclass]).ori_size << " (mymodel.PPref[exp_iclass]).r_max= " << (mymodel.PPref[exp_iclass]).r_max << std::endl;
                                                int group_id = mydata.getGroupId(part_id);
                                                std::cerr << " mymodel.scale_correction[group_id]= " << mymodel.scale_correction[group_id] << std::endl;
                                                if (std::isnan(mymodel.scale_correction[group_id]))
                                                {
                                                    for (int i=0; i < mymodel.scale_correction.size(); i++)
                                                        std::cerr << " i= " << i << " mymodel.scale_correction[i]= " << mymodel.scale_correction[i] << std::endl;
                                                }
                                                std::cerr << " group_id= " << group_id << std::endl;
                                                Image<RFLOAT> It;
                                                std::cerr << "Frefctf shape= "; Frefctf.printShape(std::cerr);
                                                MultidimArray<Complex> Fish;
                                                Fish.resize(exp_local_Minvsigma2);
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fish)
                                                {
                                                    DIRECT_MULTIDIM_ELEM(Fish, n) = *(Fimg_shift + n);
                                                }
                                                std::cerr << "Fimg_shift shape= "; (Fish).printShape(std::cerr);
                                                It()=exp_local_Fctf[img_id];
                                                It.write("exp_local_Fctf.spi");
                                                std::cerr << "written exp_local_Fctf.spi" << std::endl;
                                                FourierTransformer transformer;
                                                Image<RFLOAT> tt;
                                                int exp_current_image_size;
                                                if (strict_highres_exp > 0.)
                                                    // Use smaller images in both passes and keep a maximum on coarse_size, just like in FREALIGN
                                                    exp_current_image_size = image_coarse_size[optics_group];
                                                else if (adaptive_oversampling > 0)
                                                    // Use smaller images in the first pass, larger ones in the second pass
                                                    exp_current_image_size = (exp_current_oversampling == 0) ? image_coarse_size[optics_group] : image_current_size[optics_group];
                                                else
                                                    exp_current_image_size = image_current_size[optics_group];
                                                tt().resize(exp_current_image_size, exp_current_image_size);
                                                transformer.inverseFourierTransform(Fish, tt());
                                                CenterFFT(tt(),false);
                                                tt.write("Fimg_shift.spi");
                                                std::cerr << "written Fimg_shift.spi" << std::endl;
                                                FourierTransformer transformer2;
                                                tt().initZeros();
                                                transformer2.inverseFourierTransform(Frefctf, tt());
                                                CenterFFT(tt(),false);
                                                tt.write("Frefctf.spi");
                                                std::cerr << "written Frefctf.spi" << std::endl;
                                                FourierTransformer transformer3;
                                                tt().initZeros();
                                                transformer3.inverseFourierTransform(Fref, tt());
                                                CenterFFT(tt(),false);
                                                tt.write("Fref.spi");
                                                std::cerr << "written Fref.spi" << std::endl;
                                                std::cerr << " A= " << A << std::endl;
                                                std::cerr << "written Frefctf.spi" << std::endl;

                                                std::cerr << " exp_iclass= " << exp_iclass << std::endl;
                                                Fref.resize(exp_local_Minvsigma2);
                                                (mymodel.PPref[exp_iclass]).get2DFourierTransform(Fref, A);
                                                transformer3.inverseFourierTransform(Fref, tt());
                                                CenterFFT(tt(),false);
                                                tt.write("Fref2.spi");
                                                std::cerr << "written Fref2.spi" << std::endl;
                                                Image<RFLOAT> Itt;
                                                Itt().resize(ZSIZE(mymodel.PPref[exp_iclass].data), YSIZE(mymodel.PPref[exp_iclass].data), XSIZE(mymodel.PPref[exp_iclass].data));
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Itt())
                                                {
                                                    DIRECT_MULTIDIM_ELEM(Itt(), n) = abs(DIRECT_MULTIDIM_ELEM(mymodel.PPref[exp_iclass].data, n));
                                                }
                                                Itt.write("PPref_data.spi");
                                                REPORT_ERROR("diff2 is not a number");
                                                omp_unset_lock(&global_mutex);
                                                exit(0);
                                            }
#endif
//#define DEBUG_VERBOSE
#ifdef DEBUG_VERBOSE
                                            omp_set_lock(&global_mutex);
                                            std::cout <<" name= "<< mydata.particles[part_id].images[img_id].name << " rot= " << oversampled_rot[iover_rot] << " tilt= "<< oversampled_tilt[iover_rot] << " psi= " << oversampled_psi[iover_rot] << std::endl;
                                            std::cout <<" name= "<< mydata.particles[part_id].images[img_id].name << " ihidden_over= " << ihidden_over << " diff2= " << diff2 << " exp_min_diff2= " << exp_min_diff2 << std::endl;
                                            omp_unset_lock(&global_mutex);
#endif
#ifdef DEBUG_CHECKSIZES
                                            if (ihidden_over >= XSIZE(exp_Mweight) )
                                            {
                                                std::cerr<< " exp_nr_oversampled_trans="<<exp_nr_oversampled_trans<<std::endl;
                                                std::cerr<< " exp_nr_oversampled_rot="<<exp_nr_oversampled_rot<<std::endl;
                                                std::cerr << " iover_rot= " << iover_rot << " iover_trans= " << iover_trans << " ihidden= " << ihidden << std::endl;
                                                std::cerr << " exp_current_oversampling= " << exp_current_oversampling << std::endl;
                                                std::cerr << " exp_itrans_min= " << exp_itrans_min <<" exp_nr_trans= " << exp_nr_trans << std::endl;
                                                std::cerr << " exp_itrans_max= " << exp_itrans_max << " iorientclass= " << iorientclass << " itrans= " << itrans << std::endl;
                                                std::cerr << " exp_nr_dir= " << exp_nr_dir << " exp_idir_min= " << exp_idir_min << " exp_idir_max= " << exp_idir_max << std::endl;
                                                std::cerr << " exp_nr_psi= " << exp_nr_psi << " exp_ipsi_min= " << exp_ipsi_min << " exp_ipsi_max= " << exp_ipsi_max << std::endl;
                                                std::cerr << " exp_iclass= " << exp_iclass << std::endl;
                                                std::cerr << " iorient= " << iorient << std::endl;
                                                std::cerr << " ihidden_over= " << ihidden_over << " XSIZE(Mweight)= " << XSIZE(exp_Mweight) << std::endl;
                                                REPORT_ERROR("ihidden_over >= XSIZE(Mweight)");
                                            }
#endif

                                            //if (ihidden_over == 0 )
                                            //{
                                            //    std::cerr << "img_id= " << img_id << " Xi2= " << exp_local_sqrtXi2[img_id] << " diff2= " << diff2 << " exp_Mweight= " << DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) << std::endl;
                                            //}

                                            // Store all diff2 in exp_Mweight
                                            // SHWS 6July2022: += instead of =, as summing over all imag_id....
                                            if (fabs(DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) + 999.) < 0.001 )
                                                DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) = diff2;
                                            else
                                                DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) += diff2;

                                            // Keep track of minimum of all diff2, only for the last image in this series
                                            if (img_id == exp_nr_images-1 && DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) < exp_min_diff2)
                                            {
                                                exp_min_diff2 = DIRECT_A1D_ELEM(exp_Mweight, ihidden_over);
#ifdef DEBUG_GETALLDIFF2
                                                    std::cerr << " part_id= " << part_id << " ihidden_over= " << ihidden_over << " exp_min_diff2= " << exp_min_diff2
                                                    << " x= " << oversampled_translations_x[iover_trans] << " y=" <<oversampled_translations_y[iover_trans]
                                                    << " z= " << oversampled_translations_z[iover_trans]
                                                    << std::endl;
#endif

                                            }

                                            /*
                                            if (part_id == 0 && img_id == exp_nr_images-1)
                                            {
                                                std::cout << " ihidden_over= " << ihidden_over
                                                << " exp_min_diff2= " << exp_min_diff2 << " diff2= " << DIRECT_A1D_ELEM(exp_Mweight, ihidden_over)
                                                << " x= " << oversampled_translations_x[iover_trans] << " y= " <<oversampled_translations_y[iover_trans]
                                                << " z= " << oversampled_translations_z[iover_trans]
                                                << " rot= " << oversampled_rot[iover_rot] << " tilt= " <<  oversampled_tilt[iover_rot]
                                                << " psi= " << oversampled_psi[iover_rot]
                                                << std::endl;
                                            }
                                            */

                                        } // end loop iover_trans
                                    } // end if do_proceed translations
                                } // end loop itrans
                            } // end loop img_id
                        }// end loop iover_rot
                    } // end if do_proceed orientations
                } // end loop ipsi
            } // end loop idir
        } // end if mymodel.pdf_class[iclass] > 0.
    } // end loop iclass

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (exp_ipass == 0) timer.toc(TIMING_ESP_DIFF1);
        else timer.toc(TIMING_ESP_DIFF2);
    }
#endif
}


void MlOptimiser::convertAllSquaredDifferencesToWeights(long int part_id, int ibody, int exp_ipass,
        int exp_current_oversampling, int metadata_offset,
        int exp_idir_min, int exp_idir_max, int exp_ipsi_min, int exp_ipsi_max,
        int exp_itrans_min, int exp_itrans_max, int exp_iclass_min, int exp_iclass_max,
        MultidimArray<RFLOAT> &exp_Mweight, MultidimArray<bool> &exp_Mcoarse_significant,
        RFLOAT &exp_significant_weight, RFLOAT &exp_sum_weight,
        Matrix1D<RFLOAT> &exp_old_offset, Matrix1D<RFLOAT> &exp_prior, RFLOAT &exp_min_diff2,
        std::vector<int> &exp_pointer_dir_nonzeroprior, std::vector<int> &exp_pointer_psi_nonzeroprior,
        std::vector<RFLOAT> &exp_directions_prior, std::vector<RFLOAT> &exp_psi_prior)
{

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (exp_ipass == 0) timer.tic(TIMING_ESP_WEIGHT1);
        else timer.tic(TIMING_ESP_WEIGHT2);
    }
#endif

    // Convert the squared differences into weights
    // Note there is only one weight for each part_id, because a whole series of images is treated as one particle

    long int exp_nr_dir = (do_skip_align || do_skip_rotate) ? 1 : sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior);
    long int exp_nr_psi = (do_skip_align || do_skip_rotate || do_only_sample_tilt) ? 1 : sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior);
    long int exp_nr_trans = (do_skip_align) ? 1 : sampling.NrTranslationalSamplings();
    int exp_nr_images = mydata.numberOfImagesInParticle(part_id);
    long int exp_nr_oversampled_rot = sampling.oversamplingFactorOrientations(exp_current_oversampling);
    long int exp_nr_oversampled_trans = sampling.oversamplingFactorTranslations(exp_current_oversampling);

    // Initialising...
    exp_sum_weight = 0.;

    RFLOAT my_sigma2_offset_x, my_sigma2_offset_y, my_sigma2_offset_z;
    if (offset_range_x > 0.) // after initialise() this implies also y/z ranges are > 0
    {
        my_sigma2_offset_x = (offset_range_x * offset_range_x) / 9.; // The search ranges are 3 sigma wide
        my_sigma2_offset_y = (offset_range_y * offset_range_y) / 9.; // The search ranges are 3 sigma wide
        my_sigma2_offset_z = (offset_range_z * offset_range_z) / 9.; // The search ranges are 3 sigma wide
    }
    else
    {
        my_sigma2_offset_x = my_sigma2_offset_y = my_sigma2_offset_z = (mymodel.nr_bodies > 1) ?
            mymodel.sigma_offset_bodies[ibody]*mymodel.sigma_offset_bodies[ibody] : mymodel.sigma2_offset;
    }
    RFLOAT my_offset_norm = 2. * PI * sqrt(my_sigma2_offset_x) * sqrt(my_sigma2_offset_y);
    if (mymodel.data_dim == 3 || mydata.is_tomo) my_offset_norm *= sqrt(2. * PI * my_sigma2_offset_z);

//#define DEBUG_CONVERTDIFF2W
#ifdef DEBUG_CONVERTDIFF2W
    RFLOAT max_weight = -1.;
    RFLOAT opt_psi, opt_xoff, opt_yoff;
    int opt_iover_rot, opt_iover_trans, opt_ipsi, opt_itrans;
    long int opt_ihidden, opt_ihidden_over;
#endif

    RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);

    RFLOAT exp_thisimage_sumweight = 0.;
    RFLOAT old_offset_x, old_offset_y, old_offset_z;
    if (mymodel.nr_bodies > 1)
    {
        old_offset_x = old_offset_y = old_offset_z = 0.;
    }
    else
    {
        old_offset_x = XX(exp_old_offset);
        old_offset_y = YY(exp_old_offset);
        if (mymodel.data_dim == 3 || mydata.is_tomo)
            old_offset_z = ZZ(exp_old_offset);
    }

    if ((iter == 1 && do_firstiter_cc) || do_always_cc)
    {
        // Binarize the squared differences array to skip marginalisation
        RFLOAT mymindiff2 = 99.e10;
        long int myminidx = -1;
        // Find the smallest element in this row of exp_Mweight
        for (long int i = 0; i < XSIZE(exp_Mweight); i++)
        {

            RFLOAT cc = DIRECT_A1D_ELEM(exp_Mweight, i);
            // ignore non-determined cc
            if (cc == -999.)
                continue;

            // just search for the maximum
            if (cc < mymindiff2)
            {
                mymindiff2 = cc;
                myminidx = i;
            }
        }
        // Set all except for the best hidden variable to zero and the smallest element to 1
        for (long int i = 0; i < XSIZE(exp_Mweight); i++)
            DIRECT_A1D_ELEM(exp_Mweight, i)= 0.;

        DIRECT_A1D_ELEM(exp_Mweight, myminidx)= 1.;
        exp_thisimage_sumweight += 1.;

    }
    else
    {

        // Extra normalization
        RFLOAT pdf_orientation_mean(0),pdf_offset_mean(0);
        unsigned long pdf_orientation_count(0), pdf_offset_count(0);
        for (int exp_iclass = exp_iclass_min; exp_iclass <= exp_iclass_max; exp_iclass++)
        {
            for (long int idir = exp_idir_min, iorient = 0; idir <= exp_idir_max; idir++)
                for (long int ipsi = exp_ipsi_min; ipsi <= exp_ipsi_max; ipsi++, iorient++)
                {
                    if (do_skip_align || do_skip_rotate)
                        pdf_orientation_mean += mymodel.pdf_class[exp_iclass];
                    else if (mymodel.orientational_prior_mode == NOPRIOR)
                        pdf_orientation_mean += DIRECT_MULTIDIM_ELEM(mymodel.pdf_direction[exp_iclass], idir);
                    else
                        pdf_orientation_mean += exp_directions_prior[idir] * exp_psi_prior[ipsi];
                    pdf_orientation_count++;
                }

            RFLOAT myprior_x, myprior_y, myprior_z;
            if (mymodel.nr_bodies > 1)
            {
                myprior_x = myprior_y = myprior_z = 0.;
            }
            else if (mymodel.ref_dim == 2 && !do_helical_refine)
            {
                myprior_x = XX(mymodel.prior_offset_class[exp_iclass]);
                myprior_y = YY(mymodel.prior_offset_class[exp_iclass]);
            }
            else
            {
                myprior_x = XX(exp_prior);
                myprior_y = YY(exp_prior);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    myprior_z = ZZ(exp_prior);
            }
            for (long int itrans = exp_itrans_min; itrans <= exp_itrans_max; itrans++)
            {
                RFLOAT offset_x = old_offset_x + sampling.translations_x[itrans];
                RFLOAT offset_y = old_offset_y + sampling.translations_y[itrans];
                RFLOAT tdiff2 = 0.;
                if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                    tdiff2 += (offset_x - myprior_x) * (offset_x - myprior_x) / (-2. * my_sigma2_offset_x);
                tdiff2 += (offset_y - myprior_y) * (offset_y - myprior_y) / (-2. * my_sigma2_offset_y);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                {
                    RFLOAT offset_z = old_offset_z + sampling.translations_z[itrans];
                    if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                        tdiff2 += (offset_z - myprior_z) * (offset_z - myprior_z) / (-2. * my_sigma2_offset_z);
                }
                // As of version 3.1, sigma_offsets are in Angstroms!
                tdiff2 *= my_pixel_size * my_pixel_size;

                // P(offset|sigma2_offset)
                // This is the probability of the offset, given the model offset and variance.
                RFLOAT pdf_offset;
                if (my_sigma2_offset_x < 0.0001)
                    pdf_offset_mean += ( tdiff2 > 0.) ? 0. : 1.;
                else
                {
                    pdf_offset_mean += exp(tdiff2) / my_offset_norm;
                }
                pdf_offset_count ++;
            }
        }
        pdf_orientation_mean /= (RFLOAT) pdf_orientation_count;
        pdf_offset_mean /= (RFLOAT) pdf_offset_count;

        // Loop from iclass_min to iclass_max to deal with seed generation in first iteration
        for (int exp_iclass = exp_iclass_min; exp_iclass <= exp_iclass_max; exp_iclass++)
        {

            // Make PdfOffset calculation much faster...
            RFLOAT myprior_x, myprior_y, myprior_z;
            if (mymodel.nr_bodies > 1)
            {
                myprior_x = myprior_y = myprior_z = 0.;
            }
            else if (mymodel.ref_dim == 2)
            {
                myprior_x = XX(mymodel.prior_offset_class[exp_iclass]);
                myprior_y = YY(mymodel.prior_offset_class[exp_iclass]);
            }
            else
            {
                myprior_x = XX(exp_prior);
                myprior_y = YY(exp_prior);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    myprior_z = ZZ(exp_prior);
            }

            for (long int idir = exp_idir_min, iorient = 0; idir <= exp_idir_max; idir++)
            {
                for (long int ipsi = exp_ipsi_min; ipsi <= exp_ipsi_max; ipsi++, iorient++)
                {
                    long int iorientclass = exp_iclass * exp_nr_dir * exp_nr_psi + iorient;
                    RFLOAT pdf_orientation;

                    // Get prior for this direction
                    if (do_skip_align || do_skip_rotate)
                    {
                        pdf_orientation = mymodel.pdf_class[exp_iclass];
                    }
                    else if (mymodel.orientational_prior_mode == NOPRIOR)
                    {
                        pdf_orientation = DIRECT_MULTIDIM_ELEM(mymodel.pdf_direction[exp_iclass], idir);
                    }
                    else
                    {
                        // P(orientation) = P(idir|dir_prior) * P(ipsi|psi_prior)
                        // This is the probability of the orientation, given the gathered
                        // statistics of all assigned orientations of the dataset, since we
                        // are assigning a gaussian prior to all parameters.
                        pdf_orientation = exp_directions_prior[idir] * exp_psi_prior[ipsi];
                    }

                    if (pdf_orientation_mean != 0.)
                        pdf_orientation /= pdf_orientation_mean;

                    // Loop over all translations
                    long int ihidden = iorientclass * exp_nr_trans;
                    for (long int itrans = exp_itrans_min; itrans <= exp_itrans_max; itrans++, ihidden++)
                    {
                        // May18,2015 - Shaoda & Sjors - Helical refinement (translational searches)
                        // Calculate the vector length of myprior
                        RFLOAT mypriors_len2 = myprior_x * myprior_x + myprior_y * myprior_y;
                        if (mymodel.data_dim == 3 || mydata.is_tomo)
                            mypriors_len2 += myprior_z * myprior_z;
                        // If it is doing helical refinement AND Cartesian vector myprior has a length > 0, transform the vector to its helical coordinates
                        if ( (do_helical_refine) && (!ignore_helical_symmetry) && (mypriors_len2 > 0.00001) )
                        {
                            RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                            RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                            RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                            transformCartesianAndHelicalCoords(myprior_x, myprior_y, myprior_z, myprior_x, myprior_y, myprior_z, rot_deg, tilt_deg, psi_deg, mymodel.data_dim, CART_TO_HELICAL_COORDS);
                        }
                        // (For helical refinement) Now offset, old_offset, sampling.translations and myprior are all in helical coordinates

                        // To speed things up, only calculate pdf_offset at the coarse sampling.
                        // That should not matter much, and that way one does not need to calculate all the OversampledTranslations
                        RFLOAT offset_x = old_offset_x + sampling.translations_x[itrans];
                        RFLOAT offset_y = old_offset_y + sampling.translations_y[itrans];
                        RFLOAT tdiff2 = 0.;
                        if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                            tdiff2 += (offset_x - myprior_x) * (offset_x - myprior_x) / (-2. * my_sigma2_offset_x);
                        tdiff2 += (offset_y - myprior_y) * (offset_y - myprior_y) / (-2. * my_sigma2_offset_y);
                        if (mymodel.data_dim == 3 || mydata.is_tomo)
                        {
                            RFLOAT offset_z = old_offset_z + sampling.translations_z[itrans];
                            if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                                tdiff2 += (offset_z - myprior_z) * (offset_z - myprior_z) / (-2. * my_sigma2_offset_z);
                        }

                        // As of version 3.1, sigma_offsets are in Angstroms!
                        tdiff2 *= my_pixel_size * my_pixel_size;

                        // P(offset|sigma2_offset)
                        // This is the probability of the offset, given the model offset and variance.
                        RFLOAT pdf_offset;
                        if (my_sigma2_offset_x < 0.0001)
                            pdf_offset = ( tdiff2 > 0.) ? 0. : 1.;
                        else
                        {
                            pdf_offset = exp ( tdiff2 ) / my_offset_norm;
                        }

                        if (pdf_offset_mean > 0.)
                            pdf_offset /= pdf_offset_mean;

#ifdef TIMING
                        // Only time one thread, as I also only time one MPI process
                        if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                            timer.tic(TIMING_WEIGHT_EXP);
#endif
                        // Now first loop over iover_rot, because that is the order in exp_Mweight as well
                        long int ihidden_over = ihidden * exp_nr_oversampled_rot * exp_nr_oversampled_trans;
                        for (long int iover_rot = 0; iover_rot < exp_nr_oversampled_rot; iover_rot++)
                        {
                            // Then loop over iover_trans
                            for (long int iover_trans = 0; iover_trans < exp_nr_oversampled_trans; iover_trans++, ihidden_over++)
                            {
                                // Only exponentiate for determined values of exp_Mweight
                                // (this is always true in the first pass, but not so in the second pass)
                                // Only deal with this sampling point if its weight was significant
                                if (DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) < 0.)
                                {
                                    DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) = 0.;
                                }
                                else
                                {
                                    // Set the weight base to the probability of the parameters given the prior
                                    RFLOAT weight = pdf_orientation * pdf_offset;
                                    RFLOAT diff2 = DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) - exp_min_diff2;
                                    // next line because of numerical precision of exp-function
#ifdef RELION_SINGLE_PRECISION
                                    if (diff2 > 88.)
                                        weight = 0.;
#else
                                    if (diff2 > 700.)
                                        weight = 0.;
#endif
                                    // TODO: use tabulated exp function?
                                    else weight *= exp(-diff2);


                                    //std::cerr << "ihidden_over= "<<ihidden_over << " weight= " << weight << " diff2= " << diff2
                                    //		<< " pdf_orientation= " << pdf_orientation << " pdf_offset= " << pdf_offset<< std::endl;
//#define DEBUG_PSIANGLE_PDISTRIBUTION
#ifdef DEBUG_PSIANGLE_PDISTRIBUTION
                                    std::cout << ipsi*360./sampling.NrPsiSamplings() << " "<< weight << std::endl;
#endif
                                    // Store the weight
                                    DIRECT_A1D_ELEM(exp_Mweight, ihidden_over) = weight;
#ifdef DEBUG_CHECKSIZES
                                    if (std::isnan(weight))
                                    {
                                        omp_set_lock(&global_mutex);
                                        std::cerr<< "weight= "<<weight<<" is not a number! " <<std::endl;
                                        std::cerr << " exp_min_diff2= " << exp_min_diff2 << std::endl;
                                        std::cerr << " part_id= " << part_id << " img_id= "<< img_id << std::endl;
                                        std::cerr << " DIRECT_A2D_ELEM(exp_Mweight, img_id, ihidden_over)= " << DIRECT_A2D_ELEM(exp_Mweight, img_id, ihidden_over) << std::endl;
                                        REPORT_ERROR("weight is not a number");
                                        omp_unset_lock(&global_mutex);
                                    }
#endif
                                    // Keep track of sum and maximum of all weights for this particle
                                    // Later add all to exp_thisimage_sumweight, but inside this loop sum to local thisthread_sumweight first
                                    exp_thisimage_sumweight += weight;
                                } // end if/else exp_Mweight < 0.
                            } // end loop iover_trans
                        }// end loop iover_rot
#ifdef TIMING
                        // Only time one thread, as I also only time one MPI process
                        if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                            timer.toc(TIMING_WEIGHT_EXP);
#endif
                    } // end loop itrans
                } // end loop ipsi
            } // end loop idir
        } // end loop exp_iclass
    } // end if iter==1

    //Store parameters for this image
    exp_sum_weight = exp_thisimage_sumweight;

    // Check the sum of weights is not zero
// On a Mac, the isnan function does not compile. Just uncomment the define statement, as this is merely a debugging statement
//#define MAC_OSX
#ifndef MAC_OSX
    if (exp_thisimage_sumweight == 0. || std::isnan(exp_thisimage_sumweight))
    {
        std::cerr << " exp_thisimage_sumweight= " << exp_thisimage_sumweight << std::endl;
        Image<RFLOAT> It;
        It() = exp_Mweight;
        It.write("Mweight.spi");
        //It() = DEBUGGING_COPY_exp_Mweight;
        //It.write("Mweight_copy.spi");
        It().resize(exp_Mcoarse_significant);
        if (MULTIDIM_SIZE(It()) > 0)
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(It())
            {
                if (DIRECT_MULTIDIM_ELEM(exp_Mcoarse_significant, n))
                    DIRECT_MULTIDIM_ELEM(It(), n) = 1.;
                else
                    DIRECT_MULTIDIM_ELEM(It(), n) = 0.;
            }
            It.write("Mcoarse_significant.spi");
        }
        std::cerr << " part_id= " << part_id << std::endl;
        /*
        MultidimArray<Complex> Faux;
        FourierTransformer transformer;
        windowFourierTransform(exp_Fimg, Faux, mymodel.ori_size);
        It().resize(mymodel.ori_size, mymodel.ori_size);
        transformer.inverseFourierTransform(Faux, It());
        CenterFFT(It(), false);
        It.write("exp_Fimg.spi");
        std::cerr << "written exp_Fimgs.spi " << std::endl;
        */
        int group_id = mydata.getGroupId(part_id);
        int optics_group = mydata.getOpticsGroup(part_id);
        std::cerr << " group_id= " << group_id << " mymodel.scale_correction[group_id]= " << mymodel.scale_correction[group_id] << std::endl;
        std::cerr << " exp_ipass= " << exp_ipass << std::endl;
        std::cerr << " sampling.NrDirections(0, true)= " << sampling.NrDirections()
                << " sampling.NrDirections(0, false)= " << sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior) << std::endl;
        std::cerr << " sampling.NrPsiSamplings(0, true)= " << sampling.NrPsiSamplings()
                << " sampling.NrPsiSamplings(0, false)= " << sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior) << std::endl;
        std::cerr << " mymodel.sigma2_noise[optics_group]= " << mymodel.sigma2_noise[optics_group] << std::endl;
        if (do_norm_correction)
        {
            std::cerr << " mymodel.avg_norm_correction= " << mymodel.avg_norm_correction << std::endl;
            std::cerr << " wsum_model.avg_norm_correction= " << wsum_model.avg_norm_correction << std::endl;
        }

        std::cerr << "written out Mweight.spi" << std::endl;
        std::cerr << " exp_thisimage_sumweight= " << exp_thisimage_sumweight << std::endl;
        std::cerr << " exp_min_diff2= " << exp_min_diff2 << std::endl;
        REPORT_ERROR("ERROR!!! zero sum of weights....");
    }
#endif

    // Initialise exp_Mcoarse_significant
    if (exp_ipass==0)
        exp_Mcoarse_significant.resize(XSIZE(exp_Mweight));

    // Now, for each image,  find the exp_significant_weight that encompasses adaptive_fraction of exp_sum_weight
    exp_significant_weight = 0.;

#ifdef TIMING
        if (part_id == mydata.sorted_idx[exp_my_first_part_id])
            timer.tic(TIMING_WEIGHT_SORT);
#endif
    MultidimArray<RFLOAT> sorted_weight = exp_Mweight;

    // Only select non-zero probabilities to speed up sorting
    long int np = 0;
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sorted_weight)
    {
        if (DIRECT_MULTIDIM_ELEM(sorted_weight, n) > 0.)
        {
            DIRECT_MULTIDIM_ELEM(sorted_weight, np) = DIRECT_MULTIDIM_ELEM(sorted_weight, n);
            np++;
        }
    }

    if (np == 0)
    {
        std::cerr << " part_id= " << part_id << std::endl;
        REPORT_ERROR("ERROR: zero non-zero weights were encountered...");
    }
    sorted_weight.resize(np);

    // Sort from low to high values
    sorted_weight.sort();

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
        timer.toc(TIMING_WEIGHT_SORT);
#endif
    RFLOAT frac_weight = 0.;
    RFLOAT my_significant_weight;
    long int my_nr_significant_coarse_samples = 0;
    for (long int i = XSIZE(sorted_weight) - 1; i >= 0; i--)
    {
        if (maximum_significants > 0 )
        {
            if(my_nr_significant_coarse_samples < maximum_significants)
            {
                if (exp_ipass==0)
                    my_nr_significant_coarse_samples++;
                my_significant_weight = DIRECT_A1D_ELEM(sorted_weight, i);
            }
        }
        else
        {
            if (exp_ipass==0)
                my_nr_significant_coarse_samples++;
            my_significant_weight = DIRECT_A1D_ELEM(sorted_weight, i);
        }
        frac_weight += DIRECT_A1D_ELEM(sorted_weight, i);
        if (frac_weight > adaptive_fraction * exp_sum_weight)
            break;
    }

#ifdef DEBUG_SORT
    // Check sorted array is really sorted
    RFLOAT prev = 0.;
    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sorted_weight)
    {
        if (DIRECT_MULTIDIM_ELEM(sorted_weight, n) < prev)
        {
            Image<RFLOAT> It;
            It()=sorted_weight;
            It() *= 10000;
            It.write("sorted_weight.spi");
            std::cerr << "written sorted_weight.spi" << std::endl;
            REPORT_ERROR("Error in sorting!");
        }
        prev=DIRECT_MULTIDIM_ELEM(sorted_weight, n);
    }
#endif

    if (exp_ipass==0 && my_nr_significant_coarse_samples == 0)
    {
        std::cerr << " part_id= " << part_id << " adaptive_fraction= " << adaptive_fraction << std::endl;
        std::cerr << " frac-weight= " << frac_weight << std::endl;
        std::cerr << " exp_sum_weight= " << exp_sum_weight << std::endl;
        Image<RFLOAT> It;
        std::cerr << " XSIZE(exp_Mweight)= " << XSIZE(exp_Mweight) << std::endl;
        It()=exp_Mweight;
        It() *= 10000;
        It.write("Mweight2.spi");
        std::cerr << "written Mweight2.spi" << std::endl;
        std::cerr << " np= " << np << std::endl;
        It()=sorted_weight;
        It() *= 10000;
        std::cerr << " XSIZE(sorted_weight)= " << XSIZE(sorted_weight) << std::endl;
        if (XSIZE(sorted_weight) > 0)
        {
            It.write("sorted_weight.spi");
            std::cerr << "written sorted_weight.spi" << std::endl;
        }
        REPORT_ERROR("my_nr_significant_coarse_samples == 0");
    }

    if (exp_ipass==0)
    {
        // Store nr_significant_coarse_samples for this particle
        // Don't do this for multibody, as it would be overwritten for each body,
        // and we also use METADATA_NR_SIGN in the new safeguard for the gold-standard separation
        if (mymodel.nr_bodies == 1)
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NR_SIGN) = (RFLOAT)my_nr_significant_coarse_samples;

        // Keep track of which coarse samplings were significant were significant for this particle
        for (int ihidden = 0; ihidden < XSIZE(exp_Mcoarse_significant); ihidden++)
        {
            if (DIRECT_A1D_ELEM(exp_Mweight, ihidden) >= my_significant_weight)
                DIRECT_A1D_ELEM(exp_Mcoarse_significant, ihidden) = true;
            else
                DIRECT_A1D_ELEM(exp_Mcoarse_significant, ihidden) = false;
        }

    }
    exp_significant_weight = my_significant_weight;

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
    {
        if (exp_ipass == 0) timer.toc(TIMING_ESP_WEIGHT1);
        else timer.toc(TIMING_ESP_WEIGHT2);
    }
#endif

}

void MlOptimiser::storeWeightedSums(long int part_id, int ibody,
        int exp_current_oversampling, int metadata_offset,
        int exp_idir_min, int exp_idir_max, int exp_ipsi_min, int exp_ipsi_max,
        int exp_itrans_min, int exp_itrans_max, int exp_iclass_min, int exp_iclass_max,
        RFLOAT &exp_min_diff2,
        std::vector<RFLOAT> &exp_highres_Xi2_img,
        std::vector<MultidimArray<Complex > > &exp_Fimg,
        std::vector<MultidimArray<Complex > > &exp_Fimg_nomask,
        std::vector<MultidimArray<RFLOAT> > &exp_Fctf,
        std::vector<MultidimArray<RFLOAT> > &exp_power_img,
        Matrix1D<RFLOAT> &exp_old_offset,
        Matrix1D<RFLOAT> &exp_prior,
        MultidimArray<RFLOAT> &exp_Mweight,
        MultidimArray<bool> &exp_Mcoarse_significant,
        RFLOAT &exp_significant_weight,
        RFLOAT &exp_sum_weight,
        RFLOAT &exp_max_weight,
        std::vector<int> &exp_pointer_dir_nonzeroprior, std::vector<int> &exp_pointer_psi_nonzeroprior,
        std::vector<RFLOAT> &exp_directions_prior, std::vector<RFLOAT> &exp_psi_prior,
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted,
        std::vector<std::vector<MultidimArray<Complex > > > &exp_local_Fimgs_shifted_nomask,
        MultidimArray<RFLOAT> &exp_local_Minvsigma2,
        std::vector<MultidimArray<RFLOAT> > &exp_local_Fctf,
        std::vector<RFLOAT> &exp_local_sqrtXi2,
        MultidimArray<RFLOAT> &exp_STMulti,
        const std::vector<MultidimArray<Complex > > *cached_Fref,
        const Matrix2D<RFLOAT> *cached_A,
        int thread_id,
        bool skip_nomask_shift)
{
#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
        timer.tic(TIMING_ESP_WSUM);
#endif

    int exp_nr_images = mydata.numberOfImagesInParticle(part_id);
    long int exp_nr_dir = (do_skip_align || do_skip_rotate) ? 1 : sampling.NrDirections(0, &exp_pointer_dir_nonzeroprior);
    long int exp_nr_psi = (do_skip_align || do_skip_rotate || do_only_sample_tilt) ? 1 : sampling.NrPsiSamplings(0, &exp_pointer_psi_nonzeroprior);
    long int exp_nr_trans = (do_skip_align) ? 1 : sampling.NrTranslationalSamplings();
    long int exp_nr_oversampled_rot = sampling.oversamplingFactorOrientations(exp_current_oversampling);
    long int exp_nr_oversampled_trans = sampling.oversamplingFactorTranslations(exp_current_oversampling);

    // Assuming one group_id and optics_group for all images in this particle....
    int group_id = mydata.getGroupId(part_id);
    const int optics_group = mydata.getOpticsGroup(part_id);
    RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);
    int my_image_size = mydata.getOpticsImageSize(optics_group);
    bool ctf_premultiplied = mydata.obsModel.getCtfPremultiplied(optics_group);

    MultidimArray<RFLOAT> exp_local_STMulti;
    bool do_subtomo_correction = YSIZE(exp_STMulti) > 1;

    // Re-do below because now also want unmasked images AND if (stricht_highres_exp >0.) then may need to resize
    precalculateShiftedImagesCtfsAndInvSigma2s(true, true, part_id, exp_current_oversampling, metadata_offset,
            exp_itrans_min, exp_itrans_max, exp_Fimg, exp_Fimg_nomask, exp_Fctf, exp_old_offset, exp_local_Fimgs_shifted, exp_local_Fimgs_shifted_nomask,
            exp_local_Fctf, exp_local_sqrtXi2, exp_local_Minvsigma2, exp_STMulti, exp_local_STMulti,
            false, skip_nomask_shift);

    // In doThreadPrecalculateShiftedImagesCtfsAndInvSigma2s() the origin of the exp_local_Minvsigma2s was omitted.
    // Set those back here
    DIRECT_MULTIDIM_ELEM(exp_local_Minvsigma2, 0) = 1. / (sigma2_fudge * DIRECT_A1D_ELEM(mymodel.sigma2_noise[optics_group], 0));

    // Initialise the maximum of all weights to a negative value
    exp_max_weight = -1.;

    // For norm_correction and scale_correction of this particle
    RFLOAT exp_wsum_norm_correction = 0.;
    RFLOAT exp_wsum_scale_correction_XA = 0., exp_wsum_scale_correction_AA = 0.;
    double exp_wsum_part_scale_XA = 0., exp_wsum_part_scale_AA = 0.;
    const bool do_pps = shouldUpdatePerParticleScale() && !shouldUseDeepJointPPS();
    RFLOAT thr_wsum_signal_product_spectra = 0., thr_wsum_reference_power_spectra = 0.;

    //Sigma2_noise estimation
    MultidimArray<RFLOAT> thr_wsum_sigma2_noise, thr_wsum_ctf2, thr_wsum_stMulti;
    thr_wsum_sigma2_noise.initZeros(image_full_size[optics_group]/2 + 1);
    thr_wsum_ctf2.initZeros(image_full_size[optics_group]/2 + 1);
    if (do_subtomo_correction)
        thr_wsum_stMulti.initZeros(image_full_size[optics_group]/2 + 1);

    std::vector< RFLOAT> oversampled_rot, oversampled_tilt, oversampled_psi;
    std::vector<RFLOAT> oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;
    Matrix2D<RFLOAT> A, Abody, Aori;
    MultidimArray<Complex > Fimg, Fref, Frefctf, Fimg_otfshift, Fimg_otfshift_nomask, Fimg_store_grad;
    MultidimArray<RFLOAT> Minvsigma2, Mctf, Fweight;
    RFLOAT rot, tilt, psi;
    bool have_warned_small_scale = false;
    RFLOAT clamped_myscale = 1.;
    if (!do_skip_maximization && do_scale_correction)
    {
        clamped_myscale = mymodel.scale_correction[group_id];
        if (clamped_myscale > 10000.)
        {
            std::cerr << " rlnMicrographScaleCorrection= " << clamped_myscale << " group= " << group_id + 1 << std::endl;
            REPORT_ERROR("ERROR: rlnMicrographScaleCorrection is very high. Did you normalize your data?");
        }
        else if (clamped_myscale < 0.001)
        {
            if (!have_warned_small_scale)
            {
                std::cout << " WARNING: ignoring group " << group_id + 1 << " with very small or negative scale (" << clamped_myscale <<
                        "); Use larger groups for more stable scale estimates." << std::endl;
                have_warned_small_scale = true;
            }
            clamped_myscale = 0.001;
        }
    }
    const bool can_use_cached = (cached_Fref != NULL && cached_A != NULL
            && mymodel.nr_bodies == 1 && !mydata.is_tomo && exp_nr_images == 1
            && exp_idir_min == exp_idir_max && exp_ipsi_min == exp_ipsi_max && exp_nr_oversampled_rot == 1);


    if (mymodel.nr_bodies > 1)
    {
        RFLOAT rot_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
        RFLOAT tilt_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
        RFLOAT psi_ori = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
        Euler_angles2matrix(rot_ori, tilt_ori, psi_ori, Aori, false);
    }

    // Make local copies of weighted sums (except BPrefs, which are too big)
    // so that there are not too many mutex locks below
    std::vector<MultidimArray<RFLOAT> > thr_wsum_pdf_direction;
    RFLOAT thr_sumw_group =0.;
    std::vector<RFLOAT> thr_wsum_pdf_class, thr_wsum_prior_offsetx_class, thr_wsum_prior_offsety_class;
    RFLOAT thr_wsum_sigma2_offset;
    MultidimArray<RFLOAT> thr_metadata, zeroArray;
    // wsum_pdf_direction is unused when skipping alignment or rotation
    if (!(do_skip_align || do_skip_rotate))
    {
        zeroArray.initZeros(sampling.NrDirections());
        thr_wsum_pdf_direction.resize(mymodel.nr_classes * mymodel.nr_bodies, zeroArray);
    }
    // wsum_pdf_class is a RFLOAT for each class
    thr_wsum_pdf_class.resize(mymodel.nr_classes, 0.);
    if (mymodel.ref_dim == 2)
    {
        thr_wsum_prior_offsetx_class.resize(mymodel.nr_classes, 0.);
        thr_wsum_prior_offsety_class.resize(mymodel.nr_classes, 0.);
    }
    // wsum_sigma2_offset is just a RFLOAT
    thr_wsum_sigma2_offset = 0.;

    // CPU-SA1 + CPU-SA2: Fused multi-class residual pass & hybrid contention-free backprojection
    const int fused_mode = cpu_sa::fusedMode();
    const bool eligible_cpu_sa_wsum = (do_skip_align && !do_gpu && !do_shifts_onthefly &&
        !do_skip_maximization && !do_grad && !grad_pseudo_halfsets &&
        mymodel.nr_bodies == 1 && mymodel.ref_dim == 3 && mymodel.interpolator == TRILINEAR &&
        exp_nr_oversampled_rot == 1 && exp_nr_oversampled_trans == 1 && !do_helical_refine &&
        exp_idir_min == exp_idir_max && exp_ipsi_min == exp_ipsi_max && exp_itrans_min == exp_itrans_max &&
        (fused_mode > 0 || (cpu_sa_hybrid_bp_active && !cpu_sa_bp_force_stock)));

    bool did_cpu_sa_wsum = false;
    if (eligible_cpu_sa_wsum)
    {
        std::vector<int> sig_classes;
        std::vector<RFLOAT> sig_weights;
        sig_classes.reserve((size_t)(exp_iclass_max - exp_iclass_min + 1));
        sig_weights.reserve((size_t)(exp_iclass_max - exp_iclass_min + 1));

        for (int exp_iclass = exp_iclass_min; exp_iclass <= exp_iclass_max; exp_iclass++)
        {
            const long int iorientclass = (long int)exp_iclass * exp_nr_dir * exp_nr_psi;
            if (!isSignificantAnyImageAnyTranslation(iorientclass, exp_itrans_min, exp_itrans_max, exp_Mcoarse_significant))
                continue;
            const long int ihidden = iorientclass * exp_nr_trans;
            const long int ihidden_over = ihidden * exp_nr_oversampled_trans * exp_nr_oversampled_rot;
            const RFLOAT raw_w = DIRECT_A1D_ELEM(exp_Mweight, ihidden_over);
            if (raw_w >= exp_significant_weight)
            {
                sig_classes.push_back(exp_iclass);
                sig_weights.push_back(raw_w / exp_sum_weight);
            }
        }

        const bool use_fused_resid = (fused_mode > 0) && !sig_classes.empty() &&
            cpu_sa::projectorsShareGeometry3D(mymodel.PPref, sig_classes);
        const bool use_hybrid_bp = (cpu_sa_hybrid_bp_active && !cpu_sa_bp_force_stock) && !sig_classes.empty() &&
            BackProjector::backprojectorsShareGeometry3D(wsum_model.BPref, sig_classes.data(), (int)sig_classes.size());

        if (sig_classes.empty() || use_fused_resid || use_hybrid_bp)
        {
            did_cpu_sa_wsum = true;
            if (!sig_classes.empty())
            {
                sampling.getOrientations(exp_idir_min, exp_ipsi_min, adaptive_oversampling,
                        oversampled_rot, oversampled_tilt, oversampled_psi,
                        exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior);
                sampling.getTranslationsInPixel(exp_itrans_min, exp_current_oversampling, my_pixel_size,
                        oversampled_translations_x, oversampled_translations_y, oversampled_translations_z, false);

                rot = oversampled_rot[0];
                tilt = oversampled_tilt[0];
                psi = oversampled_psi[0];
                Matrix2D<RFLOAT> A_base;
                Euler_angles2matrix(rot, tilt, psi, A_base, false);

                const RFLOAT old_offset_x = XX(exp_old_offset);
                const RFLOAT old_offset_y = YY(exp_old_offset);
                const RFLOAT old_offset_z = (mymodel.data_dim == 3 || mydata.is_tomo) ? ZZ(exp_old_offset) : (RFLOAT)0.;
                const RFLOAT myprior_x = XX(exp_prior);
                const RFLOAT myprior_y = YY(exp_prior);
                const RFLOAT myprior_z = (mymodel.data_dim == 3 || mydata.is_tomo) ? ZZ(exp_prior) : (RFLOAT)0.;
                const RFLOAT diffx = myprior_x - old_offset_x - oversampled_translations_x[0];
                const RFLOAT diffy = myprior_y - old_offset_y - oversampled_translations_y[0];
                const RFLOAT diffz = (mymodel.data_dim == 3 || mydata.is_tomo)
                    ? (myprior_z - old_offset_z - oversampled_translations_z[0]) : (RFLOAT)0.;
                const RFLOAT offset_sq_A2 = my_pixel_size * my_pixel_size * (diffx * diffx + diffy * diffy +
                    ((mymodel.data_dim == 3 || mydata.is_tomo) ? (diffz * diffz) : (RFLOAT)0.));

                // Optimal hidden variables & metadata (img_id == 0 only, matching stock)
                for (size_t s = 0; s < sig_classes.size(); s++)
                {
                    const RFLOAT w = sig_weights[s];
                    if (w > exp_max_weight)
                    {
                        exp_max_weight = w;
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT) = rot;
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT) = tilt;
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI) = psi;
                        RFLOAT sx = XX(exp_old_offset) + oversampled_translations_x[0];
                        RFLOAT sy = YY(exp_old_offset) + oversampled_translations_y[0];
                        if (do_focused_center_pivot)
                        {
                            RFLOAT pcom_x = 0., pcom_y = 0.;
                            computeFocusedComShift2D(rot, tilt, psi, my_pixel_size, pcom_x, pcom_y);
                            sx += pcom_x;
                            sy += pcom_y;
                        }
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF) = sx;
                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF) = sy;
                        if (mymodel.data_dim == 3 || mydata.is_tomo)
                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF) = ZZ(exp_old_offset) + oversampled_translations_z[0];
                        if (ibody == 0)
                        {
                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CLASS) = (RFLOAT)sig_classes[s] + 1;
                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PMAX) = exp_max_weight;
                        }
                    }
                }

                const bool apply_ctf_ref = (do_ctf_correction && refs_are_ctf_corrected);
                const bool is_3d_data = (mymodel.data_dim == 3);
                const int f_zdim = (int)ZSIZE(exp_Fimg[0]);
                const int f_ydim = (int)YSIZE(exp_Fimg[0]);
                const int f_xdim = (int)XSIZE(exp_Fimg[0]);
                const int *mresol_p = Mresol_fine[optics_group].data;
                const RFLOAT *invsig_p = do_map ? exp_local_Minvsigma2.data : nullptr;
                const cpu_sa::SimdTier tier = cpu_sa::selectSimdTier();
                const int eff_tid = (thread_id >= 0) ? thread_id : omp_get_thread_num();

                for (int img_id = 0; img_id < exp_nr_images; img_id++)
                {
                    Matrix2D<RFLOAT> A_img = mydata.is_tomo ? (mydata.getRotationMatrix(part_id, img_id) * A_base) : A_base;
                    A_img = mydata.obsModel.applyAnisoMag(A_img, optics_group);
                    A_img = mydata.obsModel.applyScaleDifference(A_img, optics_group, mymodel.ori_size, mymodel.pixel_size);

                    const Complex *fimg_shift_p = exp_local_Fimgs_shifted[img_id][0].data;
                    const RFLOAT *fctf_ref_p = apply_ctf_ref ? exp_local_Fctf[img_id].data : nullptr;

                    // 1) Residual pass (fused multi-class SIMD when FUSED>0, else stock per-class projection)
                    if (use_fused_resid)
                    {
                        if (is_3d_data)
                        {
                            cpu_sa::fusedWsumResid3DMultiClass(
                                mymodel.PPref, mymodel.data_vs_prior_class,
                                sig_classes, sig_weights, A_img,
                                f_zdim, f_ydim, f_xdim,
                                mresol_p, fimg_shift_p, fctf_ref_p, clamped_myscale, invsig_p,
                                do_scale_correction, do_pps,
                                thr_wsum_sigma2_noise.data, exp_wsum_norm_correction,
                                exp_wsum_scale_correction_XA, exp_wsum_scale_correction_AA,
                                exp_wsum_part_scale_XA, exp_wsum_part_scale_AA, tier);
                        }
                        else
                        {
                            cpu_sa::fusedWsumResid2DMultiClass(
                                mymodel.PPref, mymodel.data_vs_prior_class,
                                sig_classes, sig_weights, A_img,
                                f_ydim, f_xdim,
                                mresol_p, fimg_shift_p, fctf_ref_p, clamped_myscale, invsig_p,
                                do_scale_correction, do_pps,
                                thr_wsum_sigma2_noise.data, exp_wsum_norm_correction,
                                exp_wsum_scale_correction_XA, exp_wsum_scale_correction_AA,
                                exp_wsum_part_scale_XA, exp_wsum_part_scale_AA, tier);
                        }
                    }
                    else
                    {
                        Fref.resize(exp_Fimg[0]);
                        const long int n_pix = MULTIDIM_SIZE(Mresol_fine[optics_group]);
                        for (size_t s = 0; s < sig_classes.size(); s++)
                        {
                            const int cls = sig_classes[s];
                            const RFLOAT w = sig_weights[s];
                            Fref.initZeros();
                            mymodel.PPref[cls].get2DFourierTransform(Fref, A_img);
                            for (long int n = 0; n < n_pix; n++)
                            {
                                const int ires = mresol_p[n];
                                if (ires > -1)
                                {
                                    const RFLOAT cs = apply_ctf_ref ? (fctf_ref_p[n] * clamped_myscale) : clamped_myscale;
                                    const RFLOAT ar = Fref.data[n].real * cs;
                                    const RFLOAT ai = Fref.data[n].imag * cs;
                                    const RFLOAT dr = ar - fimg_shift_p[n].real;
                                    const RFLOAT di = ai - fimg_shift_p[n].imag;
                                    const RFLOAT wd2 = w * (dr * dr + di * di);
                                    thr_wsum_sigma2_noise.data[ires] += wd2;
                                    exp_wsum_norm_correction += wd2;
                                    if ((do_scale_correction || do_pps) &&
                                        ires < XSIZE(mymodel.data_vs_prior_class[cls]) &&
                                        DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[cls], ires) > 3.)
                                    {
                                        const RFLOAT sxa = ar * fimg_shift_p[n].real + ai * fimg_shift_p[n].imag;
                                        const RFLOAT sa2 = ar * ar + ai * ai;
                                        if (do_scale_correction)
                                        {
                                            exp_wsum_scale_correction_XA += w * sxa;
                                            exp_wsum_scale_correction_AA += w * sa2;
                                        }
                                        if (do_pps && ires > 0)
                                        {
                                            const double is2 = do_map ? (double)exp_local_Minvsigma2.data[n] : 1.0;
                                            if (is2 > 0.0)
                                            {
                                                exp_wsum_part_scale_XA += (double)w * is2 * (double)sxa;
                                                exp_wsum_part_scale_AA += (double)w * is2 * (double)sa2;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 2) Per-class scalar weights for this img_id
                    for (size_t s = 0; s < sig_classes.size(); s++)
                    {
                        const RFLOAT w = sig_weights[s];
                        thr_sumw_group += w;
                        thr_wsum_pdf_class[sig_classes[s]] += w;
                        thr_wsum_sigma2_offset += w * offset_sq_A2;
                    }

                    // 3) Multi-class backprojection (hybrid core + 64 Z-slab locks, or stock locked fallback if BP=0)
                    if (use_hybrid_bp)
                    {
                        const RFLOAT *fctf_bp_p = do_ctf_correction ? exp_local_Fctf[img_id].data : nullptr;
                        const RFLOAT scale_bp = do_scale_correction ? clamped_myscale : (RFLOAT)1.0;
                        if (is_3d_data)
                        {
                            BackProjector::backrotate3DMultiClass(
                                wsum_model.BPref, sig_classes.data(), sig_weights.data(), (int)sig_classes.size(),
                                exp_local_Fimgs_shifted_nomask[img_id][0], A_img,
                                fctf_bp_p, scale_bp, invsig_p, ctf_premultiplied,
                                &cpu_sa_bpref_ctx, eff_tid);
                        }
                        else
                        {
                            BackProjector::backprojectMultiClass(
                                wsum_model.BPref, sig_classes.data(), sig_weights.data(), (int)sig_classes.size(),
                                exp_local_Fimgs_shifted_nomask[img_id][0], A_img,
                                fctf_bp_p, scale_bp, invsig_p, ctf_premultiplied,
                                &cpu_sa_bpref_ctx, eff_tid);
                        }
                    }
                    else
                    {
                        // Stock per-class locked backprojection fallback (when RELION_CPU_SKIP_ALIGN_BP=0)
                        Fimg.resize(exp_Fimg[0]);
                        Fweight.resize(exp_Fimg[0]);
                        const Complex *fimg_nomask_p = exp_local_Fimgs_shifted_nomask[img_id][0].data;
                        const RFLOAT *fctf_bp_p = do_ctf_correction ? exp_local_Fctf[img_id].data : nullptr;
                        const RFLOAT scale_bp = do_scale_correction ? clamped_myscale : (RFLOAT)1.0;
                        const long int n_pix = MULTIDIM_SIZE(exp_Fimg[0]);
                        for (size_t s = 0; s < sig_classes.size(); s++)
                        {
                            const int cls = sig_classes[s];
                            const RFLOAT w = sig_weights[s];
                            if (ctf_premultiplied)
                            {
                                for (long int n = 0; n < n_pix; n++)
                                {
                                    const RFLOAT myctf = (fctf_bp_p != nullptr ? fctf_bp_p[n] : (RFLOAT)1.0) * scale_bp;
                                    const RFLOAT wx = w * (invsig_p != nullptr ? invsig_p[n] : (RFLOAT)1.0);
                                    Fimg.data[n].real = fimg_nomask_p[n].real * wx;
                                    Fimg.data[n].imag = fimg_nomask_p[n].imag * wx;
                                    Fweight.data[n] = wx * myctf;
                                }
                            }
                            else
                            {
                                for (long int n = 0; n < n_pix; n++)
                                {
                                    const RFLOAT myctf = (fctf_bp_p != nullptr ? fctf_bp_p[n] : (RFLOAT)1.0) * scale_bp;
                                    const RFLOAT wx = w * myctf * (invsig_p != nullptr ? invsig_p[n] : (RFLOAT)1.0);
                                    Fimg.data[n].real = fimg_nomask_p[n].real * wx;
                                    Fimg.data[n].imag = fimg_nomask_p[n].imag * wx;
                                    Fweight.data[n] = wx * myctf;
                                }
                            }
                            if (cls >= 0 && cls < (int)class_bpref_locks.size())
                            {
                                omp_set_lock(&class_bpref_locks[cls]);
                                wsum_model.BPref[cls].set2DFourierTransform(Fimg, A_img, &Fweight);
                                omp_unset_lock(&class_bpref_locks[cls]);
                            }
                            else
                            {
                                const int my_mutex = cls % NR_CLASS_MUTEXES;
                                omp_set_lock(&global_mutex2[my_mutex]);
                                wsum_model.BPref[cls].set2DFourierTransform(Fimg, A_img, &Fweight);
                                omp_unset_lock(&global_mutex2[my_mutex]);
                            }
                        }
                    }
                }

                // Live self-check (RELION_CPU_SKIP_ALIGN_FUSED=2) for storeWeightedSums residuals on first 4 particles/iter
                if (use_fused_resid && fused_mode == 2 && cpu_sa_fused_wsum_checks.fetch_add(1, std::memory_order_relaxed) < 4)
                {
                    MultidimArray<RFLOAT> ref_s2;
                    ref_s2.initZeros(thr_wsum_sigma2_noise);
                    RFLOAT ref_norm = 0., ref_xa = 0., ref_aa = 0.;
                    double ref_pxa = 0., ref_paa = 0.;
                    MultidimArray<Complex> ref_Fref;
                    ref_Fref.resize(exp_Fimg[0]);
                    const long int n_pix = MULTIDIM_SIZE(Mresol_fine[optics_group]);

                    for (size_t s = 0; s < sig_classes.size(); s++)
                    {
                        const int cls = sig_classes[s];
                        const RFLOAT w = sig_weights[s];
                        for (int img_id = 0; img_id < exp_nr_images; img_id++)
                        {
                            Matrix2D<RFLOAT> A_img = mydata.is_tomo ? (mydata.getRotationMatrix(part_id, img_id) * A_base) : A_base;
                            A_img = mydata.obsModel.applyAnisoMag(A_img, optics_group);
                            A_img = mydata.obsModel.applyScaleDifference(A_img, optics_group, mymodel.ori_size, mymodel.pixel_size);
                            ref_Fref.initZeros();
                            mymodel.PPref[cls].get2DFourierTransform(ref_Fref, A_img);
                            const Complex *fimg_p = exp_local_Fimgs_shifted[img_id][0].data;
                            const RFLOAT *fctf_p = apply_ctf_ref ? exp_local_Fctf[img_id].data : nullptr;
                            for (long int n = 0; n < n_pix; n++)
                            {
                                const int ires = mresol_p[n];
                                if (ires > -1)
                                {
                                    const RFLOAT cs = apply_ctf_ref ? (fctf_p[n] * clamped_myscale) : clamped_myscale;
                                    const RFLOAT ar = ref_Fref.data[n].real * cs;
                                    const RFLOAT ai = ref_Fref.data[n].imag * cs;
                                    const RFLOAT dr = ar - fimg_p[n].real;
                                    const RFLOAT di = ai - fimg_p[n].imag;
                                    const RFLOAT wd2 = w * (dr * dr + di * di);
                                    ref_s2.data[ires] += wd2;
                                    ref_norm += wd2;
                                    if ((do_scale_correction || do_pps) &&
                                        ires < XSIZE(mymodel.data_vs_prior_class[cls]) &&
                                        DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[cls], ires) > 3.)
                                    {
                                        const RFLOAT sxa = ar * fimg_p[n].real + ai * fimg_p[n].imag;
                                        const RFLOAT sa2 = ar * ar + ai * ai;
                                        if (do_scale_correction) { ref_xa += w * sxa; ref_aa += w * sa2; }
                                        if (do_pps && ires > 0)
                                        {
                                            const double is2 = do_map ? (double)exp_local_Minvsigma2.data[n] : 1.0;
                                            if (is2 > 0.0) { ref_pxa += (double)w * is2 * (double)sxa; ref_paa += (double)w * is2 * (double)sa2; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    auto chkRel = [](double a, double b) -> double {
                        if (!std::isfinite(a) || !std::isfinite(b))
                            REPORT_ERROR("RELION_CPU_SKIP_ALIGN_FUSED=2 wsum self-check FAILED: non-finite residual");
                        return std::fabs(a - b) / std::max(1.0, std::fabs(b));
                    };
                    double max_rel = chkRel((double)exp_wsum_norm_correction, (double)ref_norm);
                    max_rel = std::max(max_rel, chkRel((double)exp_wsum_scale_correction_XA, (double)ref_xa));
                    max_rel = std::max(max_rel, chkRel((double)exp_wsum_scale_correction_AA, (double)ref_aa));
                    max_rel = std::max(max_rel, chkRel(exp_wsum_part_scale_XA, ref_pxa));
                    max_rel = std::max(max_rel, chkRel(exp_wsum_part_scale_AA, ref_paa));
                    for (long int i = 0; i < XSIZE(ref_s2); i++)
                        max_rel = std::max(max_rel, chkRel((double)thr_wsum_sigma2_noise.data[i], (double)ref_s2.data[i]));
#ifdef RELION_SINGLE_PRECISION
                    const double tol = 1e-4;
#else
                    const double tol = 1e-10;
#endif
                    if (max_rel > tol)
                    {
                        REPORT_ERROR("RELION_CPU_SKIP_ALIGN_FUSED=2 wsum self-check FAILED: max_rel=" +
                                     std::to_string(max_rel) + " part_id=" + integerToString(part_id));
                    }
                }
            }
        }
    }

    // Loop from iclass_min to iclass_max to deal with seed generation in first iteration
    if (!did_cpu_sa_wsum)
    {
        Fref.resize(exp_Fimg[0]);
        Frefctf.resize(exp_Fimg[0]);
        Fweight.resize(exp_Fimg[0]);
        Fimg.resize(exp_Fimg[0]);
        Mctf.resize(exp_Fimg[0]);
        if (!do_ctf_correction)
            Mctf.initConstant(1.);
        if (!do_skip_maximization && do_map)
        {
            Minvsigma2 = exp_local_Minvsigma2;
        }
        else
        {
            Minvsigma2.resize(exp_Fimg[0]);
            Minvsigma2.initConstant(1.);
        }
        if (!do_skip_maximization && exp_nr_images == 1)
        {
            if (do_ctf_correction)
                Mctf = exp_local_Fctf[0];
            else
                Mctf.initConstant(1.);
            if (do_scale_correction)
                Mctf *= clamped_myscale;
        }
        if (do_shifts_onthefly)
        {
            Fimg_otfshift.resize(Frefctf);
            Fimg_otfshift_nomask.resize(Frefctf);
        }
        if (do_grad)
        {
            Fimg_store_grad.resize(Frefctf);
        }
    for (int exp_iclass = exp_iclass_min; exp_iclass <= exp_iclass_max; exp_iclass++)
    {
        for (long int idir = exp_idir_min, iorient = 0; idir <= exp_idir_max; idir++)
        {
            for (long int ipsi = exp_ipsi_min; ipsi <= exp_ipsi_max; ipsi++, iorient++)
            {
                long int iorientclass = exp_iclass * exp_nr_dir * exp_nr_psi + iorient;

                // Only proceed if there was a significant coarsely sampled translation
                if (isSignificantAnyImageAnyTranslation(iorientclass, exp_itrans_min, exp_itrans_max, exp_Mcoarse_significant))
                {

                    // Now get the oversampled (rot, tilt, psi) triplets
                    // This will be only the original (rot,tilt,psi) triplet if (adaptive_oversampling==0)
                    sampling.getOrientations(idir, ipsi, adaptive_oversampling, oversampled_rot, oversampled_tilt, oversampled_psi,
                            exp_pointer_dir_nonzeroprior, exp_directions_prior, exp_pointer_psi_nonzeroprior, exp_psi_prior);

                    // The order of the looping here has changed for 3.1: different img_id have different optics_group and therefore different applyAnisoMag....
                    for (int img_id = 0; img_id < exp_nr_images; img_id++)
                    {

                        // Loop over all oversampled orientations (only a single one in the first pass)
                        for (long int iover_rot = 0; iover_rot < exp_nr_oversampled_rot; iover_rot++)
                        {
                            rot = oversampled_rot[iover_rot];
                            tilt = oversampled_tilt[iover_rot];
                            psi = oversampled_psi[iover_rot];

                            const bool hit_cache = can_use_cached
                                && exp_iclass < (int)cached_Fref->size()
                                && XSIZE((*cached_Fref)[exp_iclass]) == XSIZE(Fref)
                                && YSIZE((*cached_Fref)[exp_iclass]) == YSIZE(Fref);
                            const Matrix2D<RFLOAT> *A_ptr = &A;
                            const MultidimArray<Complex > *Fref_ptr = &Fref;

                            if (hit_cache)
                            {
                                A_ptr = cached_A;
                                Fref_ptr = &((*cached_Fref)[exp_iclass]);
                            }
                            else
                            {
                                // Get the Euler matrix
                                Euler_angles2matrix(rot, tilt, psi, A, false);

                                // For multi-body refinements, A are only 'residual' orientations, Abody is the complete Euler matrix
                                if (mymodel.nr_bodies > 1)
                                {
                                    Abody = Aori * (mymodel.orient_bodies[ibody]).transpose() * A_rot90 * A * mymodel.orient_bodies[ibody];
                                    if (mydata.is_tomo) Abody = mydata.getRotationMatrix(part_id, img_id) * Abody;
                                    Abody = mydata.obsModel.applyAnisoMag(Abody, optics_group);
                                    Abody = mydata.obsModel.applyScaleDifference(Abody, optics_group, mymodel.ori_size, mymodel.pixel_size);
                                }
                                else
                                {
                                    if (mydata.is_tomo) A = mydata.getRotationMatrix(part_id, img_id) * A;
                                    A = mydata.obsModel.applyAnisoMag(A, optics_group);
                                    A = mydata.obsModel.applyScaleDifference(A, optics_group, mymodel.ori_size, mymodel.pixel_size);
                                }

#ifdef TIMING
                                // Only time one thread, as I also only time one MPI process
                                if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                    timer.tic(TIMING_WSUM_PROJ);
#endif
                                // Project the reference map (into Fref)
                                if (!do_skip_maximization)
                                {
                                    if (mymodel.nr_bodies > 1)
                                    {
                                        mymodel.PPref[ibody].get2DFourierTransform(Fref, Abody);
                                    }
                                    else
                                    {
                                        mymodel.PPref[exp_iclass].get2DFourierTransform(Fref, A);
                                    }
                                }
#ifdef TIMING
                                // Only time one thread, as I also only time one MPI process
                                if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                    timer.toc(TIMING_WSUM_PROJ);
#endif
                            }
                            // Inside the loop over all translations and all part_id sum all shift Fimg's and their weights
                            // Then outside this loop do the actual backprojection
                            Fimg.initZeros();
                            Fweight.initZeros();

                            // This is an attempt to speed up illogically slow updates of wsum_sigma2_offset....
                            // It seems to make a big difference!
                            RFLOAT myprior_x, myprior_y, myprior_z, old_offset_z;
                            RFLOAT old_offset_x = XX(exp_old_offset);
                            RFLOAT old_offset_y = YY(exp_old_offset);
                            if (mymodel.ref_dim == 2 && mymodel.nr_bodies == 1)
                            {
                                myprior_x = XX(mymodel.prior_offset_class[exp_iclass]);
                                myprior_y = YY(mymodel.prior_offset_class[exp_iclass]);
                            }
                            else
                            {
                                myprior_x = XX(exp_prior);
                                myprior_y = YY(exp_prior);
                                if (mymodel.data_dim == 3 || mydata.is_tomo)
                                {
                                    myprior_z = ZZ(exp_prior);
                                    old_offset_z = ZZ(exp_old_offset);
                                }
                            }

                            const MultidimArray<Complex > *Frefctf_ptr = &Frefctf;
                            if (!do_skip_maximization)
                            {
                                if (exp_nr_images > 1)
                                {
                                    if (do_ctf_correction)
                                        Mctf = exp_local_Fctf[img_id];
                                    else
                                        Mctf.initConstant(1.);
                                    if (do_scale_correction)
                                        Mctf *= clamped_myscale;
                                }
                                // Apply CTF and scale to reference projection in a single pass
                                const long int n_pix = MULTIDIM_SIZE(*Fref_ptr);
                                const Complex *fref_p = Fref_ptr->data;
                                Complex *frefctf_p = Frefctf.data;
                                if (do_ctf_correction && refs_are_ctf_corrected)
                                {
                                    const RFLOAT *fctf_p = exp_local_Fctf[img_id].data;
                                    if (do_scale_correction)
                                    {
                                        for (long int n = 0; n < n_pix; n++)
                                        {
                                            frefctf_p[n].real = (fref_p[n].real * fctf_p[n]) * clamped_myscale;
                                            frefctf_p[n].imag = (fref_p[n].imag * fctf_p[n]) * clamped_myscale;
                                        }
                                    }
                                    else
                                    {
                                        for (long int n = 0; n < n_pix; n++)
                                        {
                                            frefctf_p[n].real = fref_p[n].real * fctf_p[n];
                                            frefctf_p[n].imag = fref_p[n].imag * fctf_p[n];
                                        }
                                    }
                                }
                                else if (do_scale_correction)
                                {
                                    for (long int n = 0; n < n_pix; n++)
                                    {
                                        frefctf_p[n].real = fref_p[n].real * clamped_myscale;
                                        frefctf_p[n].imag = fref_p[n].imag * clamped_myscale;
                                    }
                                }
                                else
                                {
                                    Frefctf_ptr = Fref_ptr;
                                }
                            } // end if !do_skip_maximization

                            long int ihidden = iorientclass * exp_nr_trans;
                            for (long int itrans = exp_itrans_min, iitrans = 0; itrans <= exp_itrans_max; itrans++, ihidden++)
                            {
                                // Jun01,2015 - Shaoda & Sjors, Helical refinement
                                sampling.getTranslationsInPixel(itrans, exp_current_oversampling, my_pixel_size, oversampled_translations_x, oversampled_translations_y, oversampled_translations_z,
                                        (do_helical_refine) && (!ignore_helical_symmetry));

                                for (long int iover_trans = 0; iover_trans < exp_nr_oversampled_trans; iover_trans++, iitrans++)
                                {
                                    // Only deal with this sampling point if its weight was significant
                                    long int ihidden_over = ihidden * exp_nr_oversampled_trans * exp_nr_oversampled_rot +
                                            iover_rot * exp_nr_oversampled_trans + iover_trans;
                                    RFLOAT weight = DIRECT_A1D_ELEM(exp_Mweight, ihidden_over);

                                    // Only sum weights for non-zero weights
                                    if (weight >= exp_significant_weight)
                                    {
                                        // Normalise the weight (do this after the comparison with exp_significant_weight!)
                                        weight /= exp_sum_weight;

                                        if (!do_skip_maximization)
                                        {

#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.tic(TIMING_WSUM_GETSHIFT);
#endif

                                            /// Now get the shifted image
                                            // Use a pointer to avoid copying the entire array again in this highly expensive loop
                                            Complex *Fimg_shift, *Fimg_shift_nomask;
                                            if (!do_shifts_onthefly)
                                            {
                                                Fimg_shift = exp_local_Fimgs_shifted[img_id][iitrans].data;
                                                Fimg_shift_nomask = exp_local_Fimgs_shifted_nomask[img_id][iitrans].data;
                                            }
                                            else
                                            {

                                                RFLOAT zshift = 0.;
                                                RFLOAT xshift = oversampled_translations_x[iover_trans];
                                                RFLOAT yshift = oversampled_translations_y[iover_trans];
                                                if (mymodel.data_dim == 3 || mydata.is_tomo)
                                                    zshift = oversampled_translations_z[iover_trans];

                                                // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                                                if (mydata.is_tomo)
                                                {
                                                    // exp_old_offset was not yet applied for subtomos!
                                                    // For helices: op.old_offset is in HELICAL COORDS, not CART_COORDS!
                                                    xshift += XX(exp_old_offset);
                                                    yshift += YY(exp_old_offset);
                                                    zshift += ZZ(exp_old_offset);
                                                }

                                                // Feb01,2017 - Shaoda, on-the-fly shifts in helical reconstuctions (2D and 3D)
                                                if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                                                {

                                                    RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                                                    RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                                                    RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                                                    transformCartesianAndHelicalCoords(
                                                                xshift, yshift, zshift,
                                                                xshift, yshift, zshift,
                                                                rot_deg, tilt_deg, psi_deg,
                                                                mymodel.data_dim,
                                                                HELICAL_TO_CART_COORDS);
                                                }

                                                // For subtomo: convert 3D shifts in the tomogram to 2D shifts in the tilt series images
                                                if (mydata.is_tomo)
                                                {
                                                    mydata.getTranslationInTiltSeries(part_id, img_id,
                                                                                      xshift, yshift, zshift,
                                                                                      xshift, yshift, zshift);
                                                }

                                                // Fimg_shift
                                                shiftImageInFourierTransformWithTabSincos(
                                                        exp_local_Fimgs_shifted[img_id][0],
                                                        Fimg_otfshift,
                                                        (RFLOAT)image_full_size[optics_group],
                                                        image_current_size[optics_group],
                                                        tab_sin, tab_cos,
                                                        xshift, yshift, zshift);
                                                // Fimg_shift_nomask
                                                shiftImageInFourierTransformWithTabSincos(
                                                        exp_local_Fimgs_shifted_nomask[img_id][0],
                                                        Fimg_otfshift_nomask,
                                                        (RFLOAT)image_full_size[optics_group],
                                                        image_current_size[optics_group],
                                                        tab_sin, tab_cos,
                                                        xshift, yshift, zshift);

                                                Fimg_shift = Fimg_otfshift.data;
                                                Fimg_shift_nomask = Fimg_otfshift_nomask.data;
                                            }
#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                            {
                                                timer.toc(TIMING_WSUM_GETSHIFT);
                                                timer.tic(TIMING_WSUM_DIFF2);
                                            }
#endif
                                            // Store weighted sum of squared differences for sigma2_noise estimation
                                            // Suggestion Robert Sinkovitz: merge difference and scale steps to make better use of cache
                                            const Complex *frefctf_arr = Frefctf_ptr->data;
                                            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[optics_group])
                                            {
                                                int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
                                                if (ires > -1)
                                                {
                                                    // Use FT of masked image for noise estimation!
                                                    RFLOAT diff_real = frefctf_arr[n].real - (*(Fimg_shift + n)).real;
                                                    RFLOAT diff_imag = frefctf_arr[n].imag - (*(Fimg_shift + n)).imag;
                                                    RFLOAT wdiff2 = weight * (diff_real*diff_real + diff_imag*diff_imag);
                                                    // group-wise sigma2_noise
                                                    DIRECT_MULTIDIM_ELEM(thr_wsum_sigma2_noise, ires) += wdiff2;
                                                    // For norm_correction
                                                    exp_wsum_norm_correction += wdiff2;
                                                    if ((do_scale_correction || do_pps) &&
                                                        ires < XSIZE(mymodel.data_vs_prior_class[exp_iclass]) &&
                                                        DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[exp_iclass], ires) > 3.)
                                                    {
                                                        RFLOAT sumXA, sumA2;
                                                        sumXA = frefctf_arr[n].real * (*(Fimg_shift + n)).real;
                                                        sumXA += frefctf_arr[n].imag * (*(Fimg_shift + n)).imag;
                                                        sumA2 = frefctf_arr[n].real * frefctf_arr[n].real;
                                                        sumA2 += frefctf_arr[n].imag * frefctf_arr[n].imag;
                                                        if (do_scale_correction)
                                                        {
                                                            exp_wsum_scale_correction_XA += weight * sumXA;
                                                            exp_wsum_scale_correction_AA += weight * sumA2;
                                                        }
                                                        if (do_pps && ires > 0)
                                                        {
                                                            const double inv_s2 = do_map ? (double)DIRECT_MULTIDIM_ELEM(exp_local_Minvsigma2, n) : 1.0;
                                                            if (inv_s2 > 0.0)
                                                            {
                                                                exp_wsum_part_scale_XA += (double)weight * inv_s2 * (double)sumXA;
                                                                exp_wsum_part_scale_AA += (double)weight * inv_s2 * (double)sumA2;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                            {
                                                timer.toc(TIMING_WSUM_DIFF2);
                                                timer.tic(TIMING_WSUM_LOCALSUMS);
                                            }
#endif

                                            // Store sum of weights for this group
                                            thr_sumw_group += weight;
                                            // Store weights for this class and orientation
                                            thr_wsum_pdf_class[exp_iclass] += weight;

                                            // The following goes MUCH faster than the original lines below....
                                            if (mymodel.ref_dim == 2)
                                            {
                                                thr_wsum_prior_offsetx_class[exp_iclass] += weight * my_pixel_size * (old_offset_x + oversampled_translations_x[iover_trans]);
                                                thr_wsum_prior_offsety_class[exp_iclass] += weight * my_pixel_size * (old_offset_y + oversampled_translations_y[iover_trans]);
                                            }
                                            // May18,2015 - Shaoda & Sjors, Helical refinement (translational searches)
                                            // Calculate the vector length of myprior
                                            RFLOAT mypriors_len2 = myprior_x * myprior_x + myprior_y * myprior_y;
                                            if (mymodel.data_dim == 3 || mydata.is_tomo)
                                                mypriors_len2 += myprior_z * myprior_z;
                                            // If it is doing helical refinement AND Cartesian vector myprior has a length > 0, transform the vector to its helical coordinates
                                            if ( (do_helical_refine) && (!ignore_helical_symmetry) && (mypriors_len2 > 0.00001) )
                                            {
                                                RFLOAT rot_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                                                RFLOAT tilt_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                                                RFLOAT psi_deg = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                                                transformCartesianAndHelicalCoords(myprior_x, myprior_y, myprior_z, myprior_x, myprior_y, myprior_z, rot_deg, tilt_deg, psi_deg, mymodel.data_dim, CART_TO_HELICAL_COORDS);
                                            }

                                            if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                                            {
                                                RFLOAT diffx = myprior_x - old_offset_x - oversampled_translations_x[iover_trans];
                                                thr_wsum_sigma2_offset += weight * my_pixel_size * my_pixel_size * diffx * diffx;
                                            }
                                            RFLOAT diffy = myprior_y - old_offset_y - oversampled_translations_y[iover_trans];
                                            thr_wsum_sigma2_offset += weight * my_pixel_size * my_pixel_size * diffy * diffy;
                                            if (mymodel.data_dim == 3 || mydata.is_tomo)
                                            {
                                                RFLOAT diffz  = myprior_z - old_offset_z - oversampled_translations_z[iover_trans];
                                                if ( (!do_helical_refine) || (ignore_helical_symmetry) )
                                                    thr_wsum_sigma2_offset += weight * my_pixel_size * my_pixel_size * diffz * diffz;
                                            }

                                            // Store weight for this direction of this class
                                            if (do_skip_align || do_skip_rotate )
                                            {
                                                //ignore pdf_direction
                                            }
                                            else if (mymodel.orientational_prior_mode == NOPRIOR)
                                            {
                                                DIRECT_MULTIDIM_ELEM(thr_wsum_pdf_direction[exp_iclass], idir) += weight;
                                            }
                                            else
                                            {
                                                // In the case of orientational priors, get the original number of the direction back
                                                long int mydir = exp_pointer_dir_nonzeroprior[idir];
                                                if (mymodel.nr_bodies > 1)
                                                    DIRECT_MULTIDIM_ELEM(thr_wsum_pdf_direction[ibody], mydir) += weight;
                                                else
                                                    DIRECT_MULTIDIM_ELEM(thr_wsum_pdf_direction[exp_iclass], mydir) += weight;
                                            }

#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                            {
                                                timer.toc(TIMING_WSUM_LOCALSUMS);
                                                timer.tic(TIMING_WSUM_SUMSHIFT);
                                            }
#endif

                                            Complex *Fimg_store;
                                            if (do_grad)
                                            {
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(*Frefctf_ptr)
                                                {
                                                    (DIRECT_MULTIDIM_ELEM(Fimg_store_grad, n)).real = (*(Fimg_shift_nomask + n)).real - frefctf_arr[n].real;
                                                    (DIRECT_MULTIDIM_ELEM(Fimg_store_grad, n)).imag = (*(Fimg_shift_nomask + n)).imag - frefctf_arr[n].imag;
                                                }
                                                Fimg_store = Fimg_store_grad.data;
                                            }
                                            else
                                            {
                                                Fimg_store = Fimg_shift_nomask;
                                            }

//#define DEBUG_BODIES2
#ifdef DEBUG_BODIES2
                                            FourierTransformer transformer;
                                            MultidimArray<Complex> Ftt(Frefctf);
                                            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Ftt)
                                                DIRECT_MULTIDIM_ELEM(Ftt, n) = *(Fimg_store + n);

                                            Image<RFLOAT> tt;
                                            tt().resize(exp_current_image_size, exp_current_image_size);
                                            transformer.inverseFourierTransform(Ftt, tt());
                                            CenterFFT(tt(),false);
                                            FileName fnt;
                                            fnt= "BPimg_body"+integerToString(ibody+1,1)+"_ihidden"+integerToString(ihidden_over)+".spi";
                                            tt.write(fnt);
                                            Ftt = Frefctf;
                                            tt().resize(exp_current_image_size, exp_current_image_size);
                                            transformer.inverseFourierTransform(Ftt, tt());
                                            CenterFFT(tt(),false);
                                            fnt= "Fref_body"+integerToString(ibody+1,1)+"_ihidden"+integerToString(ihidden_over)+".spi";
                                            tt.write(fnt);


                                            std::cerr << " rot= " << rot << " tilt= " << tilt << " psi= " << psi << std::endl;
                                            std::cerr << " itrans= " << itrans << " iover_trans= " << iover_trans << std::endl;
                                            std::cerr << " ihidden_over= " << ihidden_over << " weight= " << weight << std::endl;
                                            std::cerr << "written " << fnt <<std::endl;
#endif

                                            // Store sum of weight*SSNR*Fimg in data and sum of weight*SSNR in weight
                                            // Use the FT of the unmasked image to back-project in order to prevent reconstruction artefacts! SS 25oct11
                                            if (ctf_premultiplied)
                                            {
                                                // JO 5Mar2020: For both 2D and 3D data, CTF^2 will be provided if ctf_premultiplied!
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fimg)
                                                {
                                                    RFLOAT myctf = DIRECT_MULTIDIM_ELEM(Mctf, n);
                                                    RFLOAT weightxinvsigma2 = weight * DIRECT_MULTIDIM_ELEM(Minvsigma2, n);
                                                    // now Fimg stores sum of all shifted w*Fimg
                                                    (DIRECT_MULTIDIM_ELEM(Fimg, n)).real += (*(Fimg_store + n)).real * weightxinvsigma2;
                                                    (DIRECT_MULTIDIM_ELEM(Fimg, n)).imag += (*(Fimg_store + n)).imag * weightxinvsigma2;
                                                    // now Fweight stores sum of all w and multiply by CTF^2
                                                    DIRECT_MULTIDIM_ELEM(Fweight, n) += weightxinvsigma2 * myctf;
                                                }
                                            }
                                            else
                                            {
                                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fimg)
                                                {
                                                    RFLOAT myctf = DIRECT_MULTIDIM_ELEM(Mctf, n);
                                                    RFLOAT weightxinvsigma2 = weight * myctf * DIRECT_MULTIDIM_ELEM(Minvsigma2, n);
                                                    // now Fimg stores sum of all shifted w*Fimg
                                                    (DIRECT_MULTIDIM_ELEM(Fimg, n)).real += (*(Fimg_store + n)).real * weightxinvsigma2;
                                                    (DIRECT_MULTIDIM_ELEM(Fimg, n)).imag += (*(Fimg_store + n)).imag * weightxinvsigma2;
                                                    // now Fweight stores sum of all w
                                                    // Note that CTF needs to be squared in Fweight, weightxinvsigma2 already contained one copy
                                                    DIRECT_MULTIDIM_ELEM(Fweight, n) += weightxinvsigma2 * myctf;
                                                }
                                            }

#ifdef TIMING
                                            // Only time one thread, as I also only time one MPI process
                                            if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                                timer.toc(TIMING_WSUM_SUMSHIFT);
#endif
                                        } // end if !do_skip_maximization

                                        // Keep track of max_weight and the corresponding optimal hidden variables
                                        // SHWS7July2022: only do this for the first img_id
                                        if (img_id == 0 && weight > exp_max_weight)
                                        {
                                            // Store optimal image parameters
                                            exp_max_weight = weight;

                                            //This is not necessary as rot, tilt and psi remain unchanged!
                                            //Euler_matrix2angles(A, rot, tilt, psi);

                                            int icol_rot  = (mymodel.nr_bodies == 1) ? METADATA_ROT  : 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                                            int icol_tilt = (mymodel.nr_bodies == 1) ? METADATA_TILT : 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                                            int icol_psi  = (mymodel.nr_bodies == 1) ? METADATA_PSI  : 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                                            int icol_xoff = (mymodel.nr_bodies == 1) ? METADATA_XOFF : 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                                            int icol_yoff = (mymodel.nr_bodies == 1) ? METADATA_YOFF : 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                                            int icol_zoff = (mymodel.nr_bodies == 1) ? METADATA_ZOFF : 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;

                                            RFLOAT old_rot = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_rot);
                                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_rot) = rot;
                                            RFLOAT old_tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_tilt);
                                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_tilt) = tilt;
                                            RFLOAT old_psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_psi);
                                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_psi) = psi;
                                            int shiftdim = (mymodel.data_dim == 3 || mydata.is_tomo) ? 3 : 2 ;
                                            Matrix1D<RFLOAT> shifts(shiftdim);

                                            // include old_offsets for normal refinement (i.e. non multi-body)
                                            XX(shifts) = XX(exp_old_offset) + oversampled_translations_x[iover_trans];
                                            YY(shifts) = YY(exp_old_offset) + oversampled_translations_y[iover_trans];
                                            if (mymodel.data_dim == 3 || mydata.is_tomo)
                                            {
                                                ZZ(shifts) = ZZ(exp_old_offset) + oversampled_translations_z[iover_trans];
                                            }

#ifdef DEBUG_BODIES2
                                            std::cerr << ihidden_over << " weight= " << weight;
                                            std::cerr << " exp_old_offset= " << exp_old_offset[img_id].transpose() << std::endl;
                                            std::cerr << " SET: rot= " << rot << " tilt= " << tilt << " psi= " << psi;
                                            std::cerr << " xx-old= " << XX(exp_old_offset[img_id]);
                                            std::cerr << " yy-old= " << YY(exp_old_offset[img_id]);
                                            std::cerr << " add-xx= " << oversampled_translations_x[iover_trans];
                                            std::cerr << " add-yy= " << oversampled_translations_y[iover_trans];
                                            std::cerr << " xnew= " << XX(shifts);
                                            std::cerr << " ynew= " << YY(shifts) << std::endl;
#endif

#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                                            std::cerr << "MlOptimiser::storeWeightedSums()" << std::endl;
                                            if (mymodel.data_dim == 2)
                                            {
                                                std::cerr << " exp_old_offset = (" << XX(exp_old_offset[img_id]) << ", " << YY(exp_old_offset[img_id]) << ")" << std::endl;
                                                std::cerr << " Oversampled trans = (" << oversampled_translations_x[iover_trans] << ", " << oversampled_translations_y[iover_trans] << ")" << std::endl;
                                                std::cerr << " shifts = (" << XX(shifts) << ", " << YY(shifts) << ")" << std::endl;
                                            }
                                            else
                                            {
                                                std::cerr << " exp_old_offset = (" << XX(exp_old_offset[img_id]) << ", " << YY(exp_old_offset[img_id]) << ", " << ZZ(exp_old_offset[img_id]) << ")" << std::endl;
                                                std::cerr << " Oversampled trans = (" << oversampled_translations_x[iover_trans] << ", " << oversampled_translations_y[iover_trans] << ", " << oversampled_translations_z[iover_trans] << ")" << std::endl;
                                                std::cerr << " shifts = (" << XX(shifts) << ", " << YY(shifts) << ", " << ZZ(shifts) << ")" << std::endl;
                                            }
#endif

                                            // Helical reconstruction: use oldpsi-angle to rotate back the XX(exp_old_offset) + oversampled_translations_x[iover_trans] and
                                            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                                            {
                                                // Bring xshift, yshift and zshift back to cartesian coords for outputting in the STAR file
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                                                std::cerr << "MlOptimiser::storeWeightedSums()" << std::endl;
                                                std::cerr << "Bring xy(z) shifts back to Cartesian coordinates for output in the STAR file" << std::endl;
                                                std::cerr << " itrans = " << itrans << ", iover_trans = " << iover_trans << std::endl;
                                                if(shifts.size() == 2)
                                                {
                                                    std::cerr << "  old_psi = " << old_psi << " degrees" << std::endl;
                                                    std::cerr << "  Helical offsets (r, p) = (" << XX(shifts) << ", " << YY(shifts) << ")" << std::endl;
                                                }
                                                else
                                                {
                                                    std::cerr << "  old_psi = " << old_psi << " degrees, old_tilt = " << old_tilt << " degrees" << std::endl;
                                                    std::cerr << "  Helical offsets (p1, p2, r) = (" << XX(shifts) << ", " << YY(shifts) << ", " << ZZ(shifts) << ")" << std::endl;
                                                }
#endif
                                                transformCartesianAndHelicalCoords(shifts, shifts, old_rot, old_tilt, old_psi, HELICAL_TO_CART_COORDS);
#ifdef DEBUG_HELICAL_ORIENTATIONAL_SEARCH
                                                if(shifts.size() == 2)
                                                    std::cerr << "  Cartesian offsets (x, y) = (" << XX(shifts) << ", " << YY(shifts) << ")" << std::endl;
                                                else
                                                    std::cerr << "  Cartesian offsets (x, y, z) = (" << XX(shifts) << ", " << YY(shifts) << ", " << ZZ(shifts) << ")" << std::endl;
#endif
                                            }

                                            if (do_focused_center_pivot)
                                            {
                                                RFLOAT pcom_x = 0., pcom_y = 0.;
                                                computeFocusedComShift2D(rot, tilt, psi, my_pixel_size, pcom_x, pcom_y);
                                                XX(shifts) += pcom_x;
                                                YY(shifts) += pcom_y;
                                            }

                                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_xoff) = XX(shifts);
                                            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_yoff) = YY(shifts);
                                            if (mymodel.data_dim == 3 || mydata.is_tomo)
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_zoff) = ZZ(shifts);

                                            if (ibody == 0)
                                            {
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CLASS) = (RFLOAT)exp_iclass + 1;
                                                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PMAX) = exp_max_weight;
                                            }
                                        } // end if weight > exp_max_weight[img_id]
                                    } // end if weight >= exp_significant_weight
                                } // end loop iover_trans
                            } // end loop itrans
#ifdef RELION_TESTING
                            std::string fnm = std::string("cpu_out_exp_wsum_norm_correction.txt");
                            char *text = &fnm[0];
                            freopen(text,"w",stdout);
                            printf("%4.8f \n",exp_wsum_norm_correction);
                            fclose(stdout);
                            //----------
                            fnm = std::string("cpu_out_thr_wsum_sigma2_noise.txt");
                            text = &fnm[0];
                            freopen(text,"w",stdout);
                            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[optics_group])
                            {
                                printf("%4.8f \n",thr_wsum_sigma2_noise[0].data[n]);
                            }
                            fclose(stdout);
                            //----------
                            fnm = std::string("cpu_out_Fweights.txt");
                            text = &fnm[0];
                            freopen(text,"w",stdout);
                            for(int n = 0; n < 1000; n++)
                            {
                                printf("%4.8f \n",*(Fweight.data + n*60+50));
                            }
                            fclose(stdout);
#endif

                            if (!do_skip_maximization)
                            {
#ifdef TIMING
                                // Only time one thread, as I also only time one MPI process
                                if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                    timer.tic(TIMING_WSUM_BACKPROJ);
#endif
                                // Perform the actual back-projection.
                                // This is done with the sum of all (in-plane) shifted Fimg's

                                // If doing pseudo gold standard select random half-model
                                int iproj_offset = 0;
                                if (grad_pseudo_halfsets)
                                    // Backproject every other particle into separate volumes
                                    iproj_offset = (part_id % 2) * mymodel.nr_classes;

                                // Perform backprojection under per-class/body lock (eliminates mod-5 lock collisions)
                                const int bpref_idx = (mymodel.nr_bodies > 1) ? (ibody + iproj_offset) : (exp_iclass + iproj_offset);
                                if (bpref_idx >= 0 && bpref_idx < (int)class_bpref_locks.size())
                                {
                                    omp_set_lock(&class_bpref_locks[bpref_idx]);
                                    if (mymodel.nr_bodies > 1)
                                        (wsum_model.BPref[bpref_idx]).set2DFourierTransform(Fimg, Abody, &Fweight);
                                    else
                                        (wsum_model.BPref[bpref_idx]).set2DFourierTransform(Fimg, *A_ptr, &Fweight);
                                    omp_unset_lock(&class_bpref_locks[bpref_idx]);
                                }
                                else
                                {
                                    int my_mutex = exp_iclass % NR_CLASS_MUTEXES;
                                    omp_set_lock(&global_mutex2[my_mutex]);
                                    if (mymodel.nr_bodies > 1)
                                        (wsum_model.BPref[bpref_idx]).set2DFourierTransform(Fimg, Abody, &Fweight);
                                    else
                                        (wsum_model.BPref[bpref_idx]).set2DFourierTransform(Fimg, *A_ptr, &Fweight);
                                    omp_unset_lock(&global_mutex2[my_mutex]);
                                }
    #ifdef TIMING
                                // Only time one thread, as I also only time one MPI process
                                if (part_id == mydata.sorted_idx[exp_my_first_part_id])
                                    timer.toc(TIMING_WSUM_BACKPROJ);
    #endif
                            } // end if !do_skip_maximization
                        } // end loop iover_rot
                    } // end loop img_id
                }// end loop do_proceed
            } // end loop ipsi
        } // end loop idir
    } // end loop iclass
    } // end if !did_cpu_sa_wsum

    // Extend norm_correction and sigma2_noise estimation to higher resolutions for all particles
    // Also calculate dLL for each particle and store in metadata
    RFLOAT thr_avg_norm_correction = 0.;
    RFLOAT thr_sum_dLL = 0., thr_sum_Pmax = 0.;

    // loop over all images inside this particle
    for (int img_id = 0; img_id < exp_nr_images; img_id++)
    {
        // If the current images were smaller than the original size, fill the rest of wsum_model.sigma2_noise with the power_class spectrum of the images
        for (int ires = image_current_size[optics_group]/2 + 1; ires < image_full_size[optics_group]/2 + 1; ires++)
        {
            DIRECT_A1D_ELEM(thr_wsum_sigma2_noise, ires) += DIRECT_A1D_ELEM(exp_power_img[img_id], ires);
            // Also extend the weighted sum of the norm_correction
            exp_wsum_norm_correction += DIRECT_A1D_ELEM(exp_power_img[img_id], ires);
        }
    }

    // Store norm_correction
    // Multiply by old value because the old norm_correction term was already applied to the image
    // Don't do this for multi-body refinement, where one always uses the norm_correction from the consensus refinement
    if (do_norm_correction && mymodel.nr_bodies == 1)
    {
        RFLOAT old_norm_correction = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM);
        old_norm_correction /= mymodel.avg_norm_correction;
        // The factor two below is because exp_wsum_norm_correctiom is similar to sigma2_noise, which is the variance for the real/imag components
        // The variance of the total image (on which one normalizes) is twice this value!
        RFLOAT normcorr = old_norm_correction * sqrt(exp_wsum_norm_correction * 2.);
        thr_avg_norm_correction += normcorr;
        // Now set the new norm_correction in the relevant position of exp_metadata
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM) = normcorr;

        // Print warning for strange norm-correction values
        if (!((iter == 1 && do_firstiter_cc) || do_always_cc) && DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM) > 10.)
        {
            std::cout << " WARNING: norm_correction= "<< DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM)
                    << " for particle " << part_id << " in group " << group_id + 1
                    << "; Are your groups large enough?  Or is the reference on the correct greyscale?" << std::endl;
        }

    }

    // Store weighted sums for scale_correction
    if (do_scale_correction)
    {
        // Divide XA by the old scale_correction and AA by the square of that, because was incorporated into Fctf
        exp_wsum_scale_correction_XA /= mymodel.scale_correction[group_id];
        exp_wsum_scale_correction_AA/= mymodel.scale_correction[group_id] * mymodel.scale_correction[group_id];

        thr_wsum_signal_product_spectra += exp_wsum_scale_correction_XA;
        thr_wsum_reference_power_spectra += exp_wsum_scale_correction_AA;
    }

    // Opt-in per-particle scale update (stored directly in METADATA_CTF_KFACTOR -> _rlnCtfScalefactor)
    if (do_pps)
    {
        const RFLOAT old_kfac = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR);
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR) =
            computeUpdatedPerParticleScale(old_kfac, exp_wsum_part_scale_XA, exp_wsum_part_scale_AA);
    }

    // Calculate DLL for each particle (use precomputed per-optics-group logsigma2_per_image)
    RFLOAT logsigma2 = 0.;
    if (optics_group < (int)cached_logsigma2_per_image.size())
    {
        logsigma2 = (RFLOAT)exp_nr_images * cached_logsigma2_per_image[optics_group];
    }
    else
    {
        RFLOAT remap_image_sizes = (mymodel.ori_size * mymodel.pixel_size) / (my_image_size * my_pixel_size);
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[optics_group])
        {
            int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
            int ires_remapped = ROUND(remap_image_sizes * ires);
            // Note there is no sqrt in the normalisation term because of the 2-dimensionality of the complex-plane
            // Also exclude origin from logsigma2, as this will not be considered in the P-calculations
            if (ires > 0 && ires_remapped < XSIZE(mymodel.sigma2_noise[optics_group]))
                logsigma2 += exp_nr_images * log( 2. * PI * DIRECT_A1D_ELEM(mymodel.sigma2_noise[optics_group], ires_remapped));
        }
    }
    if (exp_sum_weight==0)
    {
        std::cerr << " part_id= " << part_id << std::endl;
        std::cerr << " exp_min_diff2= " << exp_min_diff2<< std::endl;
        std::cerr << " logsigma2= " << logsigma2 << std::endl;
        int group_id = mydata.getGroupId(part_id);
        std::cerr << " group_id= " << group_id << std::endl;
        std::cerr << " ml_model.scale_correction[group_id]= " << mymodel.scale_correction[group_id] << std::endl;
        std::cerr << " exp_significant_weight= " << exp_significant_weight << std::endl;
        std::cerr << " exp_max_weight= " << exp_max_weight << std::endl;
        std::cerr << " ml_model.sigma2_noise[optics_group]= " << mymodel.sigma2_noise[optics_group] << std::endl;
        REPORT_ERROR("ERROR: exp_sum_weight==0");
    }
    RFLOAT dLL;
    if ((iter==1 && do_firstiter_cc) || do_always_cc)
        dLL = -exp_min_diff2/exp_nr_images;
    else
        dLL = log(exp_sum_weight) - exp_min_diff2 - logsigma2;

    // Store dLL of each image in the output array, and keep track of total sum
    DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_DLL) = dLL;
    thr_sum_dLL += dLL;

    // Also store sum of Pmax
    thr_sum_Pmax += DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PMAX);

    // Now, inside a global_mutex, update the other weighted sums among all threads
    if (!do_skip_maximization)
    {
        // Compute thread-local thr_wsum_stMulti and thr_wsum_ctf2 OUTSIDE global_mutex
        const long int igroup = group_id;
        if (do_subtomo_correction)
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[optics_group])
            {
                int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
                if (ires > -1)
                    DIRECT_MULTIDIM_ELEM(thr_wsum_stMulti, ires) += DIRECT_MULTIDIM_ELEM(exp_local_STMulti, n);
            }
        }

        if (ctf_premultiplied)
        {
            RFLOAT myscale = XMIPP_MAX(0.001, mymodel.scale_correction[igroup]);
            for (int img_id = 0; img_id < exp_nr_images; img_id++)
            {
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mresol_fine[optics_group])
                {
                    int ires = DIRECT_MULTIDIM_ELEM(Mresol_fine[optics_group], n);
                    if (ires > -1)
                        DIRECT_MULTIDIM_ELEM(thr_wsum_ctf2, ires) += myscale * DIRECT_MULTIDIM_ELEM(exp_local_Fctf[img_id], n);
                }
            }
        }

        RFLOAT remap_image_sizes = (mymodel.ori_size * mymodel.pixel_size) / (my_image_size * my_pixel_size);

        const int eff_wsum_tid = (thread_id >= 0) ? thread_id : omp_get_thread_num();
        const bool use_lockfree_wsum = (cpu_sa_hybrid_bp_active && !cpu_sa_bp_force_stock &&
                                        (do_skip_align || do_skip_rotate) &&
                                        eff_wsum_tid >= 0 && eff_wsum_tid < (int)cpu_sa_wsum_accum.size());

        if (use_lockfree_wsum)
        {
            ThreadWsumAccum &acc = cpu_sa_wsum_accum[eff_wsum_tid];
            acc.active = true;
            if (do_subtomo_correction)
                acc.has_stmulti = true;

            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(thr_wsum_sigma2_noise)
            {
                int i_resam = ROUND(i * remap_image_sizes);
                if (i_resam < XSIZE(acc.sigma2_noise[optics_group]))
                {
                    DIRECT_A1D_ELEM(acc.sigma2_noise[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_sigma2_noise, i);
                    DIRECT_A1D_ELEM(acc.sumw_ctf2[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_ctf2, i);
                    if (do_subtomo_correction)
                        DIRECT_A1D_ELEM(acc.sumw_stMulti[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_stMulti, i);
                }
            }
            acc.sumw_group[optics_group] += thr_sumw_group;
            if (do_scale_correction)
            {
                acc.wsum_signal_product[igroup] += thr_wsum_signal_product_spectra;
                acc.wsum_reference_power[igroup] += thr_wsum_reference_power_spectra;
            }
            for (int n = 0; n < mymodel.nr_classes; n++)
            {
                acc.pdf_class[n] += thr_wsum_pdf_class[n];
                if (mymodel.ref_dim == 2)
                {
                    acc.prior_offsetx_class[n] += thr_wsum_prior_offsetx_class[n];
                    acc.prior_offsety_class[n] += thr_wsum_prior_offsety_class[n];
                }
            }
            acc.sigma2_offset += thr_wsum_sigma2_offset;
            if (do_norm_correction && mymodel.nr_bodies == 1)
                acc.avg_norm_correction += thr_avg_norm_correction;
            acc.LL += thr_sum_dLL;
            acc.ave_Pmax += exp_nr_images * thr_sum_Pmax;
        }
        else
        {
            omp_set_lock(&global_mutex);

            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(thr_wsum_sigma2_noise)
            {
                int i_resam = ROUND(i * remap_image_sizes);
                if (i_resam < XSIZE(wsum_model.sigma2_noise[optics_group]))
                {
                    DIRECT_A1D_ELEM(wsum_model.sigma2_noise[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_sigma2_noise, i);
                    DIRECT_A1D_ELEM(wsum_model.sumw_ctf2[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_ctf2, i);
                    if (do_subtomo_correction)
                        DIRECT_A1D_ELEM(wsum_model.sumw_stMulti[optics_group], i_resam) += DIRECT_A1D_ELEM(thr_wsum_stMulti, i);
                }
            }
            wsum_model.sumw_group[optics_group] += thr_sumw_group;
            if (do_scale_correction)
            {
                wsum_model.wsum_signal_product[igroup] += thr_wsum_signal_product_spectra;
                wsum_model.wsum_reference_power[igroup] += thr_wsum_reference_power_spectra;
            }

            for (int n = 0; n < mymodel.nr_classes; n++)
            {
                wsum_model.pdf_class[n] += thr_wsum_pdf_class[n];
                if (mymodel.ref_dim == 2)
                {
                    XX(wsum_model.prior_offset_class[n]) += thr_wsum_prior_offsetx_class[n];
                    YY(wsum_model.prior_offset_class[n]) += thr_wsum_prior_offsety_class[n];
                }
#ifdef CHECKSIZES
                if (!(do_skip_align || do_skip_rotate) && XSIZE(wsum_model.pdf_direction[n]) != XSIZE(thr_wsum_pdf_direction[n]))
                {
                    std::cerr << " XSIZE(wsum_model.pdf_direction[n])= " << XSIZE(wsum_model.pdf_direction[n]) << " XSIZE(thr_wsum_pdf_direction[n])= " << XSIZE(thr_wsum_pdf_direction[n]) << std::endl;
                    REPORT_ERROR("XSIZE(wsum_model.pdf_direction[n]) != XSIZE(thr_wsum_pdf_direction[n])");
                }
#endif
            }
            for (int n = 0; n < mymodel.nr_classes * mymodel.nr_bodies; n++)
            {
                if (!(do_skip_align || do_skip_rotate) )
                    wsum_model.pdf_direction[n] += thr_wsum_pdf_direction[n];
            }
            wsum_model.sigma2_offset += thr_wsum_sigma2_offset;
            if (do_norm_correction && mymodel.nr_bodies == 1)
                wsum_model.avg_norm_correction += thr_avg_norm_correction;
            wsum_model.LL += thr_sum_dLL;
            // Multiply by exp_nr_images because sumweight above has been summed over all images,
            // and by this wsum_model.ave_Pmax will be divided in maximizationOtherParameters()...
            wsum_model.ave_Pmax += exp_nr_images * thr_sum_Pmax;
            omp_unset_lock(&global_mutex);
        }
    } // end if !do_skip_maximization

#ifdef TIMING
    if (part_id == mydata.sorted_idx[exp_my_first_part_id])
        timer.toc(TIMING_ESP_WSUM);
#endif
}

/** Monitor the changes in the optimal translations, orientations and class assignments for some particles */
void MlOptimiser::monitorHiddenVariableChanges(long int my_first_part_id, long int my_last_part_id)
{

    for (long int part_id_sorted = my_first_part_id, metadata_offset = 0; part_id_sorted <= my_last_part_id; part_id_sorted++, metadata_offset++)
    {

        long int part_id = mydata.sorted_idx[part_id_sorted];

        RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);

        for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
        {

            if (mymodel.nr_bodies > 1 && mymodel.keep_fixed_bodies[ibody] > 0)
                continue;

            RFLOAT old_rot, old_tilt, old_psi, old_xoff, old_yoff, old_zoff = 0.;
            RFLOAT rot, tilt, psi, xoff, yoff, zoff = 0.;
            int old_iclass, iclass;

            if (mymodel.nr_bodies > 1)
            {

                // Old optimal parameters
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ROT,  old_rot, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_TILT, old_tilt, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_PSI,  old_psi, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, old_xoff, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, old_yoff, part_id);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                {
                    mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, old_zoff, part_id);
                }
                old_iclass = 0;

                // New optimal parameters
                rot = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                xoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                yoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    zoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS);
                iclass = 0;

            }
            else
            {

                // Old optimal parameters
                mydata.MDimg.getValue(EMDL_ORIENT_ROT,  old_rot, part_id);
                mydata.MDimg.getValue(EMDL_ORIENT_TILT, old_tilt, part_id);
                mydata.MDimg.getValue(EMDL_ORIENT_PSI,  old_psi, part_id);
                mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, old_xoff, part_id);
                mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, old_yoff, part_id);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                {
                    mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, old_zoff, part_id);
                }
                mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, old_iclass, part_id);

                // New optimal parameters
                rot = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                psi = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);
                xoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF);
                yoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    zoff = my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF);
                iclass = (int)DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CLASS);

            }

            // Some orientational distance....
            sum_changes_optimal_orientations += sampling.calculateAngularDistance(rot, tilt, psi, old_rot, old_tilt, old_psi);
            sum_changes_optimal_offsets += (xoff-old_xoff)*(xoff-old_xoff) + (yoff-old_yoff)*(yoff-old_yoff) + (zoff-old_zoff)*(zoff-old_zoff);
            if (iclass != old_iclass)
                sum_changes_optimal_classes += 1.;
            sum_changes_count += 1.;

        } // end loop ibody

    } //end loop part_id


}

void MlOptimiser::updateOverallChangesInHiddenVariables()
{

    // Calculate hidden variable changes
    if (sum_changes_count > 0.)
    {
        current_changes_optimal_classes = sum_changes_optimal_classes / sum_changes_count;
        current_changes_optimal_orientations = sum_changes_optimal_orientations / sum_changes_count;
        current_changes_optimal_offsets = sqrt(sum_changes_optimal_offsets / (2. * sum_changes_count));
    }
    else
    {
        current_changes_optimal_classes = 0.;
        current_changes_optimal_orientations = 0.;
        current_changes_optimal_offsets = 0.;
    }

    // Reset the sums
    sum_changes_optimal_classes = 0.;
    sum_changes_optimal_orientations = 0.;
    sum_changes_optimal_offsets = 0.;
    sum_changes_count = 0.;

    RFLOAT ratio_orient_changes = current_changes_optimal_orientations /  sampling.getAngularSampling(adaptive_oversampling);
    RFLOAT ratio_trans_changes = current_changes_optimal_offsets /  sampling.getTranslationalSampling(adaptive_oversampling);

    // Update nr_iter_wo_large_hidden_variable_changes if all three assignment types are within 3% of the smallest thus far
    // Or if changes in offsets or orientations are smaller than 40% of the current sampling
    if (1.03 * current_changes_optimal_classes >= smallest_changes_optimal_classes &&
        (ratio_trans_changes < 0.40 || 1.03 * current_changes_optimal_offsets >= smallest_changes_optimal_offsets) &&
        (ratio_orient_changes < 0.40 || 1.03 * current_changes_optimal_orientations >= smallest_changes_optimal_orientations) )
        nr_iter_wo_large_hidden_variable_changes++;
    else
        nr_iter_wo_large_hidden_variable_changes = 0;

    // Update smallest changes in hidden variables thus far
    if (current_changes_optimal_classes < smallest_changes_optimal_classes)
        smallest_changes_optimal_classes = ROUND(current_changes_optimal_classes);
    if (current_changes_optimal_offsets < smallest_changes_optimal_offsets)
        smallest_changes_optimal_offsets = current_changes_optimal_offsets;
    if (current_changes_optimal_orientations < smallest_changes_optimal_orientations)
        smallest_changes_optimal_orientations = current_changes_optimal_orientations;


}


void MlOptimiser::calculateExpectedAngularErrors(long int my_first_part_id, long int my_last_part_id)
{

    // Separate angular error estimate for each of the classes
    acc_rot = acc_trans = 999.; // later XMIPP_MIN will be taken to find the best class...

    // P(X | X_1) / P(X | X_2) = exp ( |F_1 - F_2|^2 / (-2 sigma2) )
    // exp(-4.60517) = 0.01
    const RFLOAT pvalue = 4.60517;

    std::cout << " Estimating accuracies in the orientational assignment ... " << std::endl;
    const int nr_particles = (int)(my_last_part_id - my_first_part_id + 1);
    const int nr_classes_total = mymodel.nr_classes * mymodel.nr_bodies;
    init_progress_bar( nr_particles * nr_classes_total );

    std::vector<int> active_classes;
    active_classes.reserve(nr_classes_total);
    for (int iclass = 0; iclass < nr_classes_total; iclass++)
    {
        // Don't do this for (almost) empty classes, but always for multi-body refinement
        if (mymodel.nr_bodies == 1 && mymodel.pdf_class[iclass] < 0.01)
        {
            mymodel.acc_rot[iclass]   = 999.;
            mymodel.acc_trans[iclass] = 999.;
            continue;
        }
#ifdef DEBUG_CHECKSIZES
        if (iclass >= (mymodel.orientability_contrib).size())
        {
            std::cerr<< "iclass= "<<iclass<<" (mymodel.orientability_contrib).size()= "<< (mymodel.orientability_contrib).size() <<std::endl;
            REPORT_ERROR("iclass >= (mymodel.orientability_contrib).size()");
        }
#endif
        (mymodel.orientability_contrib)[iclass].initZeros(mymodel.ori_size/2 + 1);
        active_classes.push_back(iclass);
    }

    if (!active_classes.empty() && nr_particles > 0)
    {
        // Pre-split exp_fn_ctf once for 3D subtomogram CTF filenames
        std::vector<FileName> ctf_fn_vec;
        if (do_ctf_correction && mymodel.data_dim == 3 && !exp_fn_ctf.empty())
        {
            ctf_fn_vec.reserve((size_t)nr_particles);
            size_t pos = 0;
            const size_t len = exp_fn_ctf.size();
            while (pos <= len)
            {
                size_t nl = exp_fn_ctf.find('\n', pos);
                if (nl == std::string::npos)
                {
                    if (pos < len) ctf_fn_vec.emplace_back(exp_fn_ctf.substr(pos));
                    break;
                }
                ctf_fn_vec.emplace_back(exp_fn_ctf.substr(pos, nl - pos));
                pos = nl + 1;
            }
        }

        // Precompute per-optics-group 1 / (2 * sigma2_fudge * sigma2_noise) LUT
        const int n_og = mydata.numberOfOpticsGroups();
        std::vector<std::vector<RFLOAT> > inv_2sigma2(n_og);
        for (int og = 0; og < n_og; og++)
        {
            if (og < (int)mymodel.sigma2_noise.size())
            {
                const int sz = XSIZE(mymodel.sigma2_noise[og]);
                inv_2sigma2[og].resize(sz, 0.);
                for (int r = 0; r < sz; r++)
                {
                    const RFLOAT s2 = DIRECT_A1D_ELEM(mymodel.sigma2_noise[og], r);
                    inv_2sigma2[og][r] = (s2 > 0.) ? (1. / (2. * sigma2_fudge * s2)) : 0.;
                }
            }
        }

        const int n_active = (int)active_classes.size();
        const int orient_len = mymodel.ori_size / 2 + 1;
        const int use_threads = std::max(1, std::min(nr_threads, nr_particles));
        std::vector<RFLOAT> part_acc_rot((size_t)n_active * (size_t)nr_particles, 0.);
        std::vector<RFLOAT> part_acc_trans((size_t)n_active * (size_t)nr_particles, 0.);
        std::vector<std::vector<RFLOAT> > thr_orient_contrib((size_t)use_threads,
                std::vector<RFLOAT>((size_t)n_active * (size_t)orient_len, 0.));

        // Guard FFTW thread count during OpenMP region (ctf.getFftwImage uses FourierTransformer when do_ctf_padding is enabled)
        const int prev_fftw_threads = FourierTransformer::getFftwPlanThreads();
        if (use_threads > 1)
            FourierTransformer::setFftwPlanThreads(1);

        #pragma omp parallel num_threads(use_threads)
        {
            const int tid = omp_get_thread_num();
            std::vector<RFLOAT> &my_orient = thr_orient_contrib[tid];

            #pragma omp for schedule(dynamic, 4)
            for (int metadata_offset = 0; metadata_offset < nr_particles; metadata_offset++)
            {
                const long int part_id_sorted = my_first_part_id + metadata_offset;
                const long int part_id = mydata.sorted_idx[part_id_sorted];
                const int nr_images = mydata.numberOfImagesInParticle(part_id);
                const RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);
                const int optics_group = mydata.getOpticsGroup(part_id);
                const bool ctf_premultiplied = mydata.obsModel.getCtfPremultiplied(optics_group);

                int current_image_size;
                if (strict_highres_exp > 0. && !do_acc_currentsize_despite_highres_exp)
                    current_image_size = image_coarse_size[optics_group];
                else
                    current_image_size = image_current_size[optics_group];

                const RFLOAT remap_image_sizes = (mymodel.ori_size * mymodel.pixel_size) / (image_full_size[optics_group] * my_pixel_size);
                const MultidimArray<int> *myMresol = (current_image_size == image_coarse_size[optics_group]) ? &Mresol_coarse[optics_group] : &Mresol_fine[optics_group];
                const int *mresol_ptr = myMresol->data;
                const int sig_sz = XSIZE(mymodel.sigma2_noise[optics_group]);
                const RFLOAT *inv2s2_ptr = inv_2sigma2[optics_group].data();

                // Pre-calculate CTFs ONCE per particle (shared across all classes)
                std::vector<MultidimArray<RFLOAT> > Fctfs;
                if (do_ctf_correction)
                {
                    Fctfs.resize(nr_images);
                    for (int img_id = 0; img_id < nr_images; img_id++)
                    {
                        MultidimArray<RFLOAT> &Fctf = Fctfs[img_id];
                        if (mymodel.data_dim == 3)
                        {
                            Image<RFLOAT> Ictf;
                            FileName fn_ctf;
                            if (!mydata.getImageNameOnScratch(part_id, fn_ctf, true))
                            {
                                if (metadata_offset < (int)ctf_fn_vec.size())
                                    fn_ctf = ctf_fn_vec[metadata_offset];
                                else
                                {
                                    std::istringstream split(exp_fn_ctf);
                                    for (int i = 0; i <= metadata_offset; i++)
                                        getline(split, fn_ctf);
                                }
                            }
                            Ictf.read(fn_ctf);
                            Fctf.resize(current_image_size, current_image_size, current_image_size / 2 + 1);

                            MultidimArray<RFLOAT> FstMulti;
                            get3DCTFAndMulti(Ictf(), Fctf, FstMulti, ctf_premultiplied);

                            if (NZYXSIZE(FstMulti) > 0)
                            {
                                if (normalised_subtomos)
                                {
                                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
                                        DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(FstMulti, n);
                                }
                                else if (do_skip_subtomo_correction)
                                {
                                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
                                    {
                                        RFLOAT mySTMulti = DIRECT_MULTIDIM_ELEM(FstMulti, n);
                                        if (mySTMulti > 0)
                                            DIRECT_MULTIDIM_ELEM(Fctf, n) /= mySTMulti;
                                    }
                                }
                            }
                        }
                        else
                        {
                            Fctf.resize(current_image_size, current_image_size / 2 + 1);
                            CTF ctf;
                            if (mydata.is_tomo)
                                ctf.setValuesByGroup(
                                        &mydata.obsModel, optics_group,
                                        mydata.particles[part_id].images[img_id].defU,
                                        mydata.particles[part_id].images[img_id].defV,
                                        mydata.particles[part_id].images[img_id].defAngle,
                                        mydata.particles[part_id].images[img_id].bfactor,
                                        mydata.particles[part_id].images[img_id].scale,
                                        mydata.particles[part_id].images[img_id].phase_shift,
                                        mydata.particles[part_id].images[img_id].dose);
                            else
                                ctf.setValuesByGroup(
                                        &mydata.obsModel, optics_group,
                                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_U),
                                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_V),
                                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_ANGLE),
                                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_BFACTOR),
                                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR),
                                        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_PHASE_SHIFT),
                                        -1.);

                            ctf.getFftwImage(Fctf, image_full_size[optics_group], image_full_size[optics_group], my_pixel_size,
                                             ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true,
                                             do_ctf_padding);

                            if (ctf_premultiplied)
                            {
                                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
                                    DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
                            }
                        }
                    }
                }

                const RFLOAT rot1 = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT);
                const RFLOAT tilt1 = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT);
                const RFLOAT psi1 = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI);

                // Precompute A1 for each img_id ONCE per particle (shared across all classes and while-iterations)
                std::vector<Matrix2D<RFLOAT> > A1_vec(nr_images);
                Matrix2D<RFLOAT> A1_base;
                Euler_angles2matrix(rot1, tilt1, psi1, A1_base, false);
                for (int img_id = 0; img_id < nr_images; img_id++)
                {
                    Matrix2D<RFLOAT> A1 = mydata.is_tomo ? (mydata.getRotationMatrix(part_id, img_id) * A1_base) : A1_base;
                    A1 = mydata.obsModel.applyAnisoMag(A1, optics_group);
                    A1 = mydata.obsModel.applyScaleDifference(A1, optics_group, mymodel.ori_size, mymodel.pixel_size);
                    A1_vec[img_id] = std::move(A1);
                }

                // Precompute per-pixel remapped inv_2sigma2 & ires_remapped for this particle's Mresol
                const long int n_pix = MULTIDIM_SIZE(*myMresol);
                std::vector<int> pix_ires_remapped(n_pix, -1);
                std::vector<RFLOAT> pix_inv2s2(n_pix, 0.);
                for (long int n = 0; n < n_pix; n++)
                {
                    const int ires = mresol_ptr[n];
                    if (ires > 0)
                    {
                        const int ires_remapped = ROUND(remap_image_sizes * ires);
                        if (ires_remapped < sig_sz)
                        {
                            pix_ires_remapped[n] = ires_remapped;
                            pix_inv2s2[n] = inv2s2_ptr[ires_remapped];
                        }
                    }
                }

                std::vector<MultidimArray<Complex > > F1_raw(nr_images), F1_ctf(nr_images);
                MultidimArray<Complex > F2;
                Matrix2D<RFLOAT> A2;
                const int imode_start = (do_skip_rotate) ? 1 : 0;

                for (int a_idx = 0; a_idx < n_active; a_idx++)
                {
                    const int iclass = active_classes[a_idx];

                    // Project F1 ONCE per (particle, class, img_id) instead of on every step of both while-loops
                    for (int img_id = 0; img_id < nr_images; img_id++)
                    {
                        if (mymodel.data_dim == 2)
                            F1_raw[img_id].initZeros(current_image_size, current_image_size / 2 + 1);
                        else
                            F1_raw[img_id].initZeros(current_image_size, current_image_size, current_image_size / 2 + 1);
                        (mymodel.PPref[iclass]).get2DFourierTransform(F1_raw[img_id], A1_vec[img_id]);

                        if (do_ctf_correction)
                        {
                            F1_ctf[img_id].reshape(F1_raw[img_id]);
                            const Complex *src = F1_raw[img_id].data;
                            const RFLOAT *ctf_p = Fctfs[img_id].data;
                            Complex *dst = F1_ctf[img_id].data;
                            for (long int n = 0; n < n_pix; n++)
                                dst[n] = src[n] * ctf_p[n];
                        }
                    }

                    for (int imode = imode_start; imode < 2; imode++)
                    {
                        RFLOAT ang_error = 0.;
                        RFLOAT sh_error = 0.;
                        RFLOAT ang_step;
                        RFLOAT sh_step;
                        RFLOAT my_snr = 0.;

                        while (my_snr <= pvalue)
                        {
                            if (ang_error < 0.2)
                                ang_step = 0.05;
                            else if (ang_error < 1.)
                                ang_step = 0.1;
                            else if (ang_error < 2.)
                                ang_step = 0.2;
                            else if (ang_error < 5.)
                                ang_step = 0.5;
                            else if (ang_error < 10.)
                                ang_step = 1.0;
                            else if (ang_error < 20.)
                                ang_step = 2;
                            else
                                ang_step = 5.0;

                            if (sh_error < 1.)
                                sh_step = 0.1;
                            else if (sh_error < 2.)
                                sh_step = 0.2;
                            else if (sh_error < 5.)
                                sh_step = 0.5;
                            else if (sh_error < 10.)
                                sh_step = 1.0;
                            else
                                sh_step = 2.0;

                            ang_error += ang_step;
                            sh_error += sh_step;

                            if ((imode == 0 && ang_error > 30.) || (imode == 1 && sh_error > 10.))
                                break;

                            RandomStream rng(random_seed, RANDOM_ACCURACY, part_id);

                            my_snr = 0.;
                            for (int img_id = 0; img_id < nr_images; img_id++)
                            {
                                RFLOAT rot2 = rot1;
                                RFLOAT tilt2 = tilt1;
                                RFLOAT psi2 = psi1;
                                RFLOAT xshift = 0.;
                                RFLOAT yshift = 0.;
                                RFLOAT zshift = 0.;

                                if (imode == 0)
                                {
                                    if (mymodel.ref_dim == 3)
                                    {
                                        RFLOAT ran = rng.unif();
                                        if (ran < 0.3333)
                                            rot2 = rot1 + ang_error;
                                        else if (ran < 0.6667)
                                            tilt2 = tilt1 + ang_error;
                                        else
                                            psi2 = psi1 + ang_error;
                                    }
                                    else
                                    {
                                        psi2 = psi1 + ang_error;
                                    }
                                }
                                else
                                {
                                    RFLOAT ran = rng.unif();
                                    if (mymodel.data_dim == 3 || mydata.is_tomo)
                                    {
                                        if (ran < 0.3333)
                                            xshift = sh_error;
                                        else if (ran < 0.6667)
                                            yshift = sh_error;
                                        else
                                            zshift = sh_error;
                                    }
                                    else
                                    {
                                        if (ran < 0.5)
                                            xshift = sh_error;
                                        else
                                            yshift = sh_error;
                                    }
                                }

                                if (imode == 0)
                                {
                                    if (mymodel.data_dim == 2)
                                        F2.initZeros(current_image_size, current_image_size / 2 + 1);
                                    else
                                        F2.initZeros(current_image_size, current_image_size, current_image_size / 2 + 1);

                                    Euler_angles2matrix(rot2, tilt2, psi2, A2, false);
                                    if (mydata.is_tomo) A2 = mydata.getRotationMatrix(part_id, img_id) * A2;
                                    A2 = mydata.obsModel.applyAnisoMag(A2, optics_group);
                                    A2 = mydata.obsModel.applyScaleDifference(A2, optics_group, mymodel.ori_size, mymodel.pixel_size);
                                    (mymodel.PPref[iclass]).get2DFourierTransform(F2, A2);
                                }
                                else
                                {
                                    if (mydata.is_tomo)
                                    {
                                        mydata.getTranslationInTiltSeries(part_id, img_id, xshift, yshift, zshift, xshift, yshift, zshift);
                                    }
                                    shiftImageInFourierTransform(F1_raw[img_id], F2, (RFLOAT)image_full_size[optics_group], -xshift, -yshift, -zshift);
                                }

                                const Complex *f1_p = do_ctf_correction ? F1_ctf[img_id].data : F1_raw[img_id].data;
                                Complex *f2_p = F2.data;
                                if (do_ctf_correction)
                                {
                                    const RFLOAT *ctf_p = Fctfs[img_id].data;
                                    for (long int n = 0; n < n_pix; n++)
                                    {
                                        f2_p[n] *= ctf_p[n];
                                        if (pix_ires_remapped[n] >= 0)
                                        {
                                            const RFLOAT dr = f1_p[n].real - f2_p[n].real;
                                            const RFLOAT di = f1_p[n].imag - f2_p[n].imag;
                                            my_snr += (dr * dr + di * di) * pix_inv2s2[n];
                                        }
                                    }
                                }
                                else
                                {
                                    for (long int n = 0; n < n_pix; n++)
                                    {
                                        if (pix_ires_remapped[n] >= 0)
                                        {
                                            const RFLOAT dr = f1_p[n].real - f2_p[n].real;
                                            const RFLOAT di = f1_p[n].imag - f2_p[n].imag;
                                            my_snr += (dr * dr + di * di) * pix_inv2s2[n];
                                        }
                                    }
                                }
                            } // end for img_id

                            // Only for the angular mode when my_snr > pvalue calculate a histogram of the contributions at each resolution shell
                            if (my_snr > pvalue && imode == 0)
                            {
                                const Complex *f1_last = do_ctf_correction ? F1_ctf[nr_images - 1].data : F1_raw[nr_images - 1].data;
                                const Complex *f2_last = F2.data;
                                RFLOAT *orient_dst = &my_orient[(size_t)a_idx * (size_t)orient_len];
                                for (long int n = 0; n < n_pix; n++)
                                {
                                    const int ir = pix_ires_remapped[n];
                                    if (ir >= 0)
                                    {
                                        const RFLOAT dr = f1_last[n].real - f2_last[n].real;
                                        const RFLOAT di = f1_last[n].imag - f2_last[n].imag;
                                        orient_dst[ir] += (dr * dr + di * di) * pix_inv2s2[n];
                                    }
                                }
                            }
                        } // end while my_snr <= pvalue

                        if (imode == 0)
                            part_acc_rot[(size_t)a_idx * (size_t)nr_particles + (size_t)metadata_offset] = ang_error;
                        else if (imode == 1)
                            part_acc_trans[(size_t)a_idx * (size_t)nr_particles + (size_t)metadata_offset] = my_pixel_size * sh_error;
                    } // end for imode
                } // end for a_idx
            } // end omp for metadata_offset
        } // end omp parallel

        if (use_threads > 1)
            FourierTransformer::setFftwPlanThreads(prev_fftw_threads);

        // Deterministic serial reduction in particle order
        for (int a_idx = 0; a_idx < n_active; a_idx++)
        {
            const int iclass = active_classes[a_idx];
            RFLOAT acc_rot_class = 0.;
            RFLOAT acc_trans_class = 0.;
            const size_t base = (size_t)a_idx * (size_t)nr_particles;
            for (int p = 0; p < nr_particles; p++)
            {
                acc_rot_class += part_acc_rot[base + p];
                acc_trans_class += part_acc_trans[base + p];
            }
            for (int t = 0; t < use_threads; t++)
            {
                const RFLOAT *src = &thr_orient_contrib[t][(size_t)a_idx * (size_t)orient_len];
                for (int r = 0; r < orient_len; r++)
                    DIRECT_A1D_ELEM(mymodel.orientability_contrib[iclass], r) += src[r];
            }

            mymodel.acc_rot[iclass]   = acc_rot_class / (RFLOAT)nr_particles;
            mymodel.acc_trans[iclass] = acc_trans_class / (RFLOAT)nr_particles;

            // Store normalised spectral contributions to orientability
            if (mymodel.orientability_contrib[iclass].sum() > 0.)
                mymodel.orientability_contrib[iclass] /= mymodel.orientability_contrib[iclass].sum();

            // Keep the orientational accuracy of the best class for the auto-sampling approach
            acc_rot   = XMIPP_MIN(mymodel.acc_rot[iclass], acc_rot);
            acc_trans = XMIPP_MIN(mymodel.acc_trans[iclass], acc_trans);
        }
    }
    progress_bar(nr_particles * nr_classes_total);


    std::cout << " Auto-refine: Estimated accuracy angles= " << acc_rot<< " degrees; offsets= " << acc_trans << " Angstroms" << std::endl;
    // Warn for inflated resolution estimates
    if (acc_rot > 10. && do_auto_refine)
    {
        std::cout << " Auto-refine: WARNING: Iter = " << iter << " The angular accuracy is worse than 10 degrees, so basically you cannot align your particles (yet)!" << std::endl;
        std::cout << " Auto-refine: WARNING: You probably need not worry if the accuracy improves during the next few iterations." << std::endl;
        std::cout << " Auto-refine: WARNING: However, if the problem persists it may lead to spurious FSC curves, so be wary of inflated resolution estimates..." << std::endl;
        std::cout << " Auto-refine: WARNING: Sometimes it is better to tune resolution yourself by adjusting T in a 3D-classification with a single class." << std::endl;
    }

}

void MlOptimiser::updateAngularSampling(bool myverb)
{

    if ( mymodel.nr_classes > 1 && allow_coarser_samplings)
    {

        // A. Coarser rotational sampling
        // Stay a bit on the safe side: 80% of estimated accuracy
        if (mymodel.ref_dim == 3)
        {

            // If doing CC first iteration, there will not be a acc_rot yet: use minimum sampling based on resolution instead
            RFLOAT my_min_sampling = (iter == 1 && do_firstiter_cc) ? 360. / CEIL(PI * particle_diameter * mymodel.current_resolution) : acc_rot;

            // 3D classification
            int previous_healpix_order = sampling.healpix_order;
            // Always go down from original healpix order
            sampling.healpix_order = sampling.healpix_order_ori;
            bool is_decreased = false;
            while (sampling.getAngularSampling(adaptive_oversampling) < 0.8 * my_min_sampling)
            {
                sampling.healpix_order--;
                is_decreased = true;
            }
            // Now have healpix_order that gives coarser sampling than min_sampling, go one up to have finer sampling than min_sampling
            // Only do this is (is_decreased), as we don't want to go finer than the original one...
            if (is_decreased) sampling.healpix_order++;

            // Don't go beyond original sampling
            sampling.healpix_order = XMIPP_MIN(sampling.healpix_order, sampling.healpix_order_ori);
            if (sampling.healpix_order != previous_healpix_order)
            {
                sampling.setOrientations(sampling.healpix_order, sampling.getAngularSampling());

                // Resize the pdf_direction arrays to the correct size and fill with an even distribution
                mymodel.initialisePdfDirection(sampling.NrDirections());

                // Also reset the nr_directions in wsum_model
                wsum_model.nr_directions = mymodel.nr_directions;

                // Also resize and initialise wsum_model.pdf_direction for each class!
                for (int iclass=0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
                    wsum_model.pdf_direction[iclass].initZeros(mymodel.nr_directions);

            }
        }
        else
        {
            // 2D classification
            RFLOAT new_psi_step = 0.8 * acc_rot * std::pow(2., adaptive_oversampling);
            new_psi_step = XMIPP_MAX(new_psi_step, sampling.psi_step_ori);
            if (fabs(new_psi_step - sampling.psi_step) > 0.001 )
            {
                sampling.setOrientations(-1, new_psi_step);
            }
        }

        // B. Coarser translational sampling
        // Stay a bit on the safe side: 80% of estimated accuracy
        RFLOAT new_offset_step = 0.8 * acc_trans * std::pow(2., adaptive_oversampling);
        // Don't go coarser than the 95% of the offset_range (so at least 5 samplings are done)
        new_offset_step = XMIPP_MIN(new_offset_step, 0.95*sampling.offset_range);
        // Don't go finer than the original offset_step!
        new_offset_step = XMIPP_MAX(new_offset_step, sampling.offset_step_ori);
        sampling.setTranslations(new_offset_step, sampling.offset_range, false,
                (do_helical_refine) && (!ignore_helical_symmetry), sampling.helical_offset_step, helical_rise_initial, helical_twist_initial);

        // Print to screen
        if (myverb)
        {
            std::cout << " Coarser-sampling: Angular step= " << sampling.getAngularSampling(adaptive_oversampling) << " degrees." << std::endl;
            std::cout << " Coarser-sampling: Offset search range= " << sampling.offset_range << " Angstroms; offset step= " << sampling.getTranslationalSampling(adaptive_oversampling) << " Angstroms" << std::endl;
        }


    }
    else
    {

        if (!(do_split_random_halves || do_auto_sampling))
            REPORT_ERROR("MlOptimiser::updateAngularSampling: BUG! updating of angular sampling should only happen for gold-standard (auto-) refinements.");

        if (do_skip_rotate)
            REPORT_ERROR("ERROR: --skip_rotate can only be used in movie-frame refinement ...");

        // Only change the sampling if the resolution has not improved during the last 2 iterations
        // AND the hidden variables have not changed during the last 2 iterations
        RFLOAT old_rottilt_step = sampling.getAngularSampling(adaptive_oversampling);

        // If the angular accuracy and the necessary angular step for the current resolution is finer than the current angular step, make it finer.
        // But don't go to local search until it stabilises or look at change in angles?
        int nr_ang_steps = CEIL(PI * particle_diameter * mymodel.current_resolution);
        RFLOAT myresol_angstep = 360. / nr_ang_steps;
        // But don't go down to local searches too early, i.e. at last exhaustive sampling first stabilise resolution
        bool do_proceed_resolution = (auto_resolution_based_angles &&
                                      myresol_angstep < old_rottilt_step &&
                                      sampling.healpix_order + 1 != autosampling_hporder_local_searches);
        do_proceed_resolution = (do_proceed_resolution || nr_iter_wo_resol_gain >= MAX_NR_ITER_WO_RESOL_GAIN);

        const bool do_proceed_hidden_variables = (auto_ignore_angle_changes || nr_iter_wo_large_hidden_variable_changes >= MAX_NR_ITER_WO_LARGE_HIDDEN_VARIABLE_CHANGES);

        // Only use a finer angular sampling if the angular accuracy is still above 75% of the estimated accuracy
        // If it is already below, nothing will change and eventually nr_iter_wo_resol_gain or nr_iter_wo_large_hidden_variable_changes will go above MAX_NR_ITER_WO_RESOL_GAIN
        if (do_proceed_resolution && do_proceed_hidden_variables || grad_suspended_local_searches_iter >= 0)
        {

            bool all_bodies_are_done = false;
            // For multi-body refinement: switch off those bodies that don't have high enough angular accuracy
            if (mymodel.nr_bodies > 1)
            {
                all_bodies_are_done = true;
                for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
                {
                    // Stop multi-body refinements a bit earlier than normal ones: no 75%, but 90% of accuracy
                    // if has_converged: in the final iteration include all bodies again!
                    if (old_rottilt_step < 0.90 * mymodel.acc_rot[ibody] && !has_converged)
                    {
                        if (myverb)
                            std::cout << " Body: " <<ibody << " with rotational accuracy of " << mymodel.acc_rot[ibody] << " will be kept fixed " << std::endl;
                        mymodel.keep_fixed_bodies[ibody] = 1;
                    }
                    else
                        all_bodies_are_done = false;
                }
            }

            // Old rottilt step is already below 75% of estimated accuracy: have to stop refinement?
            // If a minimum_angular_sampling is given and we're not there yet, also just continue
            if (all_bodies_are_done
                || (maximum_angular_sampling > 0. && old_rottilt_step < maximum_angular_sampling)
                || (old_rottilt_step < 0.75 * acc_rot && !(minimum_angular_sampling > 0. && old_rottilt_step > minimum_angular_sampling)))
            {
                // don't change angular sampling, as it is already fine enough
                has_fine_enough_angular_sampling = true;
            }
            else
            {
                has_fine_enough_angular_sampling = false;

                // A. Use translational sampling as suggested by acc_trans

                // Prevent very coarse translational samplings: max 1.5
                // Also stay a bit on the safe side with the translational sampling: 75% of estimated accuracy
                RFLOAT new_step = XMIPP_MIN(1.5, 0.75 * acc_trans) * std::pow(2., adaptive_oversampling);

                // For subtomogram averaging: use at least half times previous step size
                if (mymodel.data_dim == 3 || mydata.is_tomo) // TODO: check: this might just as well work for 2D data...
                    new_step = XMIPP_MAX(sampling.offset_step / 2., new_step);

                // Search ranges are five times the last observed changes in offsets
                // Only 3x for subtomogram averaging....
                RFLOAT new_range = (mymodel.data_dim == 2) ? 5. * current_changes_optimal_offsets : 3 * current_changes_optimal_offsets;

                // New range can only become 30% bigger than the previous range (to prevent very slow iterations in the beginning)
                new_range = XMIPP_MIN(1.3*sampling.offset_range, new_range);

                // Prevent too narrow searches: always at least 3x3 pixels in the coarse search
                new_range= XMIPP_MAX(new_range, 1.5 * new_step);

                // Also prevent too wide searches: that will lead to memory problems:
                // If steps size < 1/4th of search range, then decrease search range by 50%
                if (new_range > 4. * new_step)
                    new_range /= 2.;

                // If even that was not enough: use coarser step size and hope things will settle down later...
                if (new_range > 4. * new_step)
                    new_step = new_range / 4.;

                // Jun08,2015 Shaoda & Sjors, Helical refinement
                RFLOAT new_helical_offset_step = sampling.helical_offset_step;
                if (mymodel.ref_dim == 3)
                {
                    // Jun08,2015 Shaoda & Sjors, Helical refinement
                    //new_helical_offset_step /= 2.;

                    // AFTER AUG17,2015
                    // ??? new_step ~= 1/4 * helical_offset_step ??? still divide helical_offset_step by 2 ! That is reasonable... Because it cannot happen (see above)
                    if (new_step < new_helical_offset_step)
                        new_helical_offset_step /= 2.;
                }

                // B. Use twice as fine angular sampling
                int new_hp_order;
                RFLOAT new_rottilt_step, new_psi_step;
                // For gradient-driven classifications/initial model calculations: don't go to samplings that require local searches!
                if (mymodel.ref_dim == 3)
                {

                    if (!(do_grad && !do_auto_refine && sampling.healpix_order + 1 >= autosampling_hporder_local_searches) )
                    {
                        new_hp_order = sampling.healpix_order + 1;
                        new_rottilt_step = new_psi_step = 360. / (6 * ROUND(std::pow(2., new_hp_order + adaptive_oversampling)));

                        // Set the new sampling in the sampling-object
                        sampling.setOrientations(new_hp_order, new_psi_step * std::pow(2., adaptive_oversampling));

                        // Resize the pdf_direction arrays to the correct size and fill with an even distribution
                        mymodel.initialisePdfDirection(sampling.NrDirections());

                        // Also reset the nr_directions in wsum_model
                        wsum_model.nr_directions = mymodel.nr_directions;

                        // Also resize and initialise wsum_model.pdf_direction for each class!
                        for (int iclass=0; iclass < mymodel.nr_classes * mymodel.nr_bodies; iclass++)
                            wsum_model.pdf_direction[iclass].initZeros(mymodel.nr_directions);
                    }

                }
                else if (mymodel.ref_dim == 2)
                {
                    sampling.psi_step /= 2.;
                }
                else
                    REPORT_ERROR("MlOptimiser::autoAdjustAngularSampling BUG: ref_dim should be two or three");

                // Jun08,2015 Shaoda & Sjors, Helical refinement
                bool do_local_searches_helical = ((do_auto_refine || do_auto_sampling) && (do_helical_refine) &&
                        (sampling.healpix_order >= autosampling_hporder_local_searches));

                // Don't go to coarse angular samplings. Then just keep doing as it was
                if (new_step > sampling.offset_step)
                {
                    new_step = sampling.offset_step;
                    new_range = sampling.offset_range;
                }

                sampling.setTranslations(new_step, new_range, do_local_searches_helical, (do_helical_refine) && (!ignore_helical_symmetry), new_helical_offset_step, helical_rise_initial, helical_twist_initial);

                // Reset iteration counters
                nr_iter_wo_resol_gain = 0;
                nr_iter_wo_large_hidden_variable_changes = 0;

                // Reset smallest changes hidden variables
                smallest_changes_optimal_classes = 9999999;
                smallest_changes_optimal_offsets = 999.;
                smallest_changes_optimal_orientations = 999.;

                // If the angular sampling is smaller than autosampling_hporder_local_searches, then use local searches of +/- 6 times the angular sampling
                if (mymodel.ref_dim == 3 && new_hp_order >= autosampling_hporder_local_searches)
                {
                    // Switch ON local angular searches
                    mymodel.orientational_prior_mode = PRIOR_ROTTILT_PSI;
                    mymodel.sigma2_rot = mymodel.sigma2_psi = 2. * 2. * new_rottilt_step * new_rottilt_step;
                    if (!(do_helical_refine && helical_keep_tilt_prior_fixed))
                        mymodel.sigma2_tilt = mymodel.sigma2_rot;

                    // Aug20,2015 - Shaoda, Helical refinement
                    if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                        mymodel.sigma2_rot = getHelicalSigma2Rot(helical_rise_initial, helical_twist_initial, sampling.helical_offset_step, new_rottilt_step, mymodel.sigma2_rot);
                }
            }
        }

        // Print to screen
        if (myverb)
        {
            std::cout << " Auto-refine: Angular step= " << sampling.getAngularSampling(adaptive_oversampling) << " degrees; local searches= ";
            if (mymodel.orientational_prior_mode == NOPRIOR)
                std:: cout << "false" << std::endl;
            else
                std:: cout << "true" << std::endl;
            // Jun08,2015 Shaoda & Sjors, Helical refine
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
            {
                std::cout << " Auto-refine: Helical refinement... Local translational searches along helical axis= ";
                if ( (mymodel.ref_dim == 3) && (do_auto_refine || do_auto_sampling) && (sampling.healpix_order >= autosampling_hporder_local_searches) )
                    std:: cout << "true" << std::endl;
                else
                    std:: cout << "false" << std::endl;
            }
            std::cout << " Auto-refine: Offset search range= " << sampling.offset_range << " Angstroms; offset step= " << sampling.getTranslationalSampling(adaptive_oversampling) << " Angstroms";
            if ( (do_helical_refine) && (!ignore_helical_symmetry) )
                std::cout << "; offset step along helical axis= " << sampling.getHelicalTranslationalSampling(adaptive_oversampling) << " pixels";
            std::cout << std::endl;
        }
    }

}

void MlOptimiser::updateSubsetSize(bool myverb)
{
    // If we're doing cisTEM-like acceleration of refinement through subsets: set the subset size here
    long int old_subset_size = subset_size;
    if (do_fast_subsets)
    {
        long int min_parts_per_class = (mymodel.ref_dim == 2) ? 100 : 1500;
        if (iter <= 5)
        {
            subset_size = min_parts_per_class*mymodel.nr_classes;
        }
        else if (iter <= 10)
        {
            subset_size = 3*min_parts_per_class*mymodel.nr_classes;
        }
        else if (iter <= 15)
        {
            subset_size = XMIPP_MAX(3*min_parts_per_class*mymodel.nr_classes, 0.3 * mydata.numberOfParticles());
        }
        else
        {
            subset_size = -1;
        }
        if (subset_size > mydata.numberOfParticles())
            subset_size = -1;
    }
    else if (gradient_refine)
    {
        if (do_auto_refine)
        {
            subset_size = grad_ini_subset_size * std::pow(2, auto_subset_size_order);
            subset_size = XMIPP_MIN(subset_size, grad_fin_subset_size);
        }
        else
        {
            // Do grad_ini_iter iterations with completely identical K references, sigd_ini_subset_size, enforce non-negativity and grad_ini_resol resolution limit
            if (iter < grad_ini_iter) {
                subset_size = grad_ini_subset_size;
            }
            else if (iter < grad_ini_iter + grad_inbetween_iter) {
                subset_size = grad_ini_subset_size +
                              ROUND((RFLOAT(iter - grad_ini_iter) / RFLOAT(grad_inbetween_iter)) *
                                    (grad_fin_subset_size - grad_ini_subset_size));
            }
            else {
                subset_size = grad_fin_subset_size;
            }
        }

        long nr_particles = mydata.numberOfParticles();
        if (do_split_random_halves)
            nr_particles = floor(nr_particles/2);

        if (!do_grad ||
            nr_iter - iter < grad_em_iters ||
            (nr_iter == iter && mymodel.nr_classes > 1) || // If initial model with single class, then skip all particles in final iter
            subset_size >= nr_particles ||
            grad_suspended_local_searches_iter > 0 ||
            has_converged || grad_has_converged)
            subset_size = -1;
    }

    if (myverb && subset_size != old_subset_size && !gradient_refine)
        std::cout << " Setting subset size to " << subset_size << " particles" << std::endl;
}

void MlOptimiser::updateStepSize()
{
    RFLOAT _stepsize = grad_stepsize;
    std::string _scheme = grad_stepsize_scheme;

    if (_stepsize <= 0)
    {
        if (mymodel.ref_dim == 3 && !is_3d_model) // 3D classification
            _stepsize = 0.3;
        else if (mymodel.ref_dim == 3 && is_3d_model) // 3D initial model
            _stepsize = 0.5;
        else //2D classification
            _stepsize = 0.3;
    }

    if (_scheme.empty())
    {
        if (mymodel.ref_dim == 3 && !is_3d_model) // 3D classification
            _scheme = "plain";
        else if (mymodel.ref_dim == 3 && is_3d_model) // 3D initial model
            _scheme = std::to_string(0.9 / _stepsize) + "-step";
        else //2D classification
            _scheme = std::to_string(0.9 / _stepsize) + "-step";
    }

    if (_scheme == "plain")
    {
        grad_current_stepsize = _stepsize;
        return;
    }

    // If not plain scheme
    if (_scheme.find("-step") != std::string::npos)
    {
        float inflate = textToFloat(_scheme.substr(0, _scheme.find("-step")));
        if (inflate <= 0.)
            REPORT_ERROR("Invalid inflate value for --grad_stepsize_scheme <inflate>-step (inflate > 1)");

        float x = iter;
        float a = grad_inbetween_iter/2; //Sigmoid length
        float b = grad_ini_iter; //Sigmoid start
        float scale = 1. / (pow(10, (x - b - a / 2.) / (a / 4.)) + 1.); //Sigmoid function
        grad_current_stepsize = (_stepsize * inflate) * scale + _stepsize * (1-scale);
        return;
    }

    REPORT_ERROR("Invalid value for --grad_stepsize_scheme");
}

void MlOptimiser::updateTau2Fudge()
{
    RFLOAT _fudge = tau2_fudge_arg;
    std::string _scheme = tau2_fudge_scheme;

    if (_fudge <= 0)
    {
        if (do_auto_refine)
            _fudge = 1;
        else
        {
            if (mymodel.ref_dim == 3 && !is_3d_model) // 3D classification
                _fudge = 4;
            else if (mymodel.ref_dim == 3 && is_3d_model) // 3D initial model
                _fudge = 4;
            else //2D classification
                _fudge = 4;
        }
    }

    if (_scheme.empty())
    {
        if (mymodel.ref_dim == 3 && !is_3d_model) // 3D classification
            _scheme = "plain";
        else if (mymodel.ref_dim == 3 && is_3d_model) // 3D initial model
            _scheme = std::to_string(_fudge / 1.) + "-step";
        else //2D classification
            _scheme = std::to_string(_fudge / 1.) + "-step";
    }

    if (_scheme == "plain")
    {
        mymodel.tau2_fudge_factor = _fudge;
        return;
    }

    // If not plain scheme
    if (_scheme.find("-step") != std::string::npos)
    {
        float deflate = textToFloat(_scheme.substr(0, _scheme.find("-step")));
        if (deflate <= 0.)
            REPORT_ERROR("Invalid deflate value for --tau2_fudge_scheme <deflate>-step (deflate > 1)");

        float x = iter;
        float a = grad_inbetween_iter/4; //Sigmoid length
        float b = grad_ini_iter; //Sigmoid start
        float scale = 1. / (pow(10, (x - b - a / 2.) / (a / 4.)) + 1.); //Sigmoid function
        mymodel.tau2_fudge_factor = (_fudge / deflate) * scale + _fudge * (1-scale);
        return;
    }

    REPORT_ERROR("Invalid value for --tau2_fudge_scheme");
}

void MlOptimiser::checkConvergence(bool myverb)
{
    bool em_converged = nr_iter_wo_resol_gain >= MAX_NR_ITER_WO_RESOL_GAIN &&
                        (auto_ignore_angle_changes || nr_iter_wo_large_hidden_variable_changes >= MAX_NR_ITER_WO_LARGE_HIDDEN_VARIABLE_CHANGES);

    bool gd_converged = nr_iter_wo_resol_gain >= MAX_NR_ITER_WO_RESOL_GAIN_GRAD;

    if (gradient_refine && !grad_has_converged && gd_converged) {
        if (myverb)
            std::cout << " Auto-refine: Switching to Expectation Maximization " << std::endl;
        grad_has_converged = true;
        nr_iter_wo_resol_gain = 0;
        nr_iter_wo_large_hidden_variable_changes = 0;
        em_converged = false;
        gd_converged = false;
    }

    if (
            has_fine_enough_angular_sampling &&
            ( (!do_grad && em_converged) || (do_grad && gd_converged))
       )
    {
        has_converged = true;
        do_join_random_halves = true;
        // In the last iteration, include all data until Nyquist
        do_use_all_data = true;

        // For multibody refinement: reset all bodies to not-fixed (if they were originally) for the final iteration with all data to Nyquist
        if (mymodel.nr_bodies > 1)
        {
            for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
            {
                if (mymodel.sigma_tilt_bodies[ibody] < 0.001 &&
                    mymodel.sigma_psi_bodies[ibody] < 0.001 &&
                    mymodel.sigma_offset_bodies[ibody] < 0.001)
                    mymodel.keep_fixed_bodies[ibody] = 1;
                else
                    mymodel.keep_fixed_bodies[ibody] = 0;
            }
        }
    }


    if (myverb)
    {
        std::cout << " Auto-refine: Iteration= "<< iter<< std::endl;
        if (do_grad)
        {
            if (iter > 10 && nr_iter_wo_resol_gain >= 0)
                std::cout << " Auto-refine: Resolution= "<< 1./mymodel.current_resolution<< " (no gain for " << nr_iter_wo_resol_gain << " iter) " << std::endl;
            else
                std::cout << " Auto-refine: Convergence check suspended" << std::endl;
        }
        else
        {
            std::cout << " Auto-refine: Resolution= "<< 1./mymodel.current_resolution<< " (no gain for " << nr_iter_wo_resol_gain << " iter) "<< std::endl;
            std::cout << " Auto-refine: Changes in angles= " << current_changes_optimal_orientations
                      << " degrees; and in offsets= " << current_changes_optimal_offsets
                      << " Angstroms (no gain for " << nr_iter_wo_large_hidden_variable_changes << " iter) "
                      << std::endl;
        }

        if (has_converged)
        {
            std::cout << " Auto-refine: Refinement has converged, entering last iteration where two halves will be combined..."<<std::endl;
            std::cout << " Auto-refine: The last iteration will use data to Nyquist frequency, which may take more CPU and RAM."<<std::endl;
        }
    }

}

void MlOptimiser::setMetaDataSubset(long int first_part_id, long int last_part_id)
{

    for (long int part_id_sorted = first_part_id, metadata_offset = 0; part_id_sorted <= last_part_id; part_id_sorted++, metadata_offset++)
    {

        long int part_id = mydata.sorted_idx[part_id_sorted];

        RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);

        if (mymodel.ref_dim > 2)
        {
            mydata.MDimg.setValue(EMDL_ORIENT_ROT,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT), part_id);
            mydata.MDimg.setValue(EMDL_ORIENT_TILT, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT), part_id);
        }
        mydata.MDimg.setValue(EMDL_ORIENT_PSI,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI), part_id);
        mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF), part_id);
        mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF), part_id);
        if (mymodel.data_dim == 3 || mydata.is_tomo)
        {
            mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, my_pixel_size * DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF), part_id);
        }
        mydata.MDimg.setValue(EMDL_PARTICLE_CLASS, (int)DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CLASS) , part_id);
        mydata.MDimg.setValue(EMDL_PARTICLE_DLL,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_DLL), part_id);
        mydata.MDimg.setValue(EMDL_PARTICLE_PMAX, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PMAX), part_id);
        mydata.MDimg.setValue(EMDL_PARTICLE_NR_SIGNIFICANT_SAMPLES,(int)DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NR_SIGN), part_id);
        mydata.MDimg.setValue(EMDL_IMAGE_NORM_CORRECTION, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM), part_id);
        if (shouldUpdatePerParticleScale())
            mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR), part_id);

        // For the moment, CTF, prior and transformation matrix info is NOT updated...
        RFLOAT prior_x = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF_PRIOR);
        RFLOAT prior_y = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF_PRIOR);
        if (prior_x < 999.)
        {
            mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM, my_pixel_size * prior_x, part_id);
        }
        if (prior_y < 999.)
        {
            mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM, my_pixel_size * prior_y, part_id);
        }
        if (mymodel.data_dim == 3 || mydata.is_tomo)
        {
            RFLOAT prior_z = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF_PRIOR);
            if (prior_z < 999.)
            {
                mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_PRIOR_ANGSTROM, my_pixel_size * prior_z, part_id);
            }
        }

        // For multi-body refinement
        if (mymodel.nr_bodies > 1)
        {
            for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
            {
                int icol_rot  = 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_tilt = 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_psi  = 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_xoff = 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_yoff = 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_zoff = 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                RFLOAT rot =  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_rot);
                RFLOAT tilt = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_tilt);
                RFLOAT psi =  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_psi);
                RFLOAT xoff = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_xoff);
                RFLOAT yoff = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_yoff);
                RFLOAT zoff = DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_zoff);
                mydata.MDbodies[ibody].setValue(EMDL_ORIENT_ROT, rot, part_id);
                mydata.MDbodies[ibody].setValue(EMDL_ORIENT_TILT, tilt, part_id);
                mydata.MDbodies[ibody].setValue(EMDL_ORIENT_PSI,  psi, part_id);
                mydata.MDbodies[ibody].setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, my_pixel_size * xoff, part_id);
                mydata.MDbodies[ibody].setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, my_pixel_size * yoff, part_id);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    mydata.MDbodies[ibody].setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, my_pixel_size * zoff, part_id);
            }
        }

    } // end for part_id

}

bool MlOptimiser::shouldUseDeepJointPPS() const
{
#ifdef RELION_PPS_EXP
    return shouldUpdatePerParticleScale()
        && !do_skip_align && !do_skip_rotate
        && !do_scale_correction;
#else
    return false;
#endif
}

void MlOptimiser::applyDeepJointPpsGaugeLock(double s_h)
{
    if (!std::isfinite(s_h) || s_h <= 1e-6 || std::fabs(s_h - 1.0) <= 1e-12)
        return;
    const RFLOAT inv_s = (RFLOAT)(1.0 / s_h);
    const RFLOAT inv_s2 = (RFLOAT)(1.0 / (s_h * s_h));
    for (size_t c = 0; c < wsum_model.BPref.size(); c++)
    {
        if (NZYXSIZE(wsum_model.BPref[c].data) > 0)
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(wsum_model.BPref[c].data)
            {
                DIRECT_MULTIDIM_ELEM(wsum_model.BPref[c].data, n).real *= inv_s;
                DIRECT_MULTIDIM_ELEM(wsum_model.BPref[c].data, n).imag *= inv_s;
            }
        }
        if (NZYXSIZE(wsum_model.BPref[c].weight) > 0)
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(wsum_model.BPref[c].weight)
            {
                DIRECT_MULTIDIM_ELEM(wsum_model.BPref[c].weight, n) *= inv_s2;
            }
        }
    }
}

void MlOptimiser::normalisePerParticleScales(bool force)
{
    pps_gauge_scale[0] = 1.0;
    pps_gauge_scale[1] = 1.0;
    pps_gauge_scale[2] = 1.0;

    if (!force && !shouldUpdatePerParticleScale())
        return;

    const long int n_img = mydata.MDimg.numberOfObjects();
    if (n_img <= 0)
        return;

    // Normalize mean(scale) = 1.0 independently per random half-set (Gold-Standard pure!) or globally
    const bool split_halves = do_split_random_halves && mydata.MDimg.containsLabel(EMDL_PARTICLE_RANDOM_SUBSET);
    double sum_s[3] = {0.0, 0.0, 0.0};
    long int cnt_s[3] = {0, 0, 0};

    std::vector<double> vals((size_t)n_img, 1.0);
    std::vector<int> halves((size_t)n_img, 0);

    for (long int i = 0; i < n_img; i++)
    {
        RFLOAT kfac = 1.0;
        if (!mydata.MDimg.getValue(EMDL_CTF_SCALEFACTOR, kfac, i) || !std::isfinite((double)kfac) || kfac <= 0.)
            kfac = 1.0;
        vals[(size_t)i] = (double)kfac;
        int h = 0;
        if (split_halves)
        {
            int rs = 1;
            mydata.MDimg.getValue(EMDL_PARTICLE_RANDOM_SUBSET, rs, i);
            h = (rs == 2) ? 2 : 1;
        }
        halves[(size_t)i] = h;
        sum_s[h] += vals[(size_t)i];
        cnt_s[h]++;
    }

    double mean_s[3] = {1.0, 1.0, 1.0};
    for (int h = 0; h < 3; h++)
    {
        if (cnt_s[h] > 0 && sum_s[h] > 0.0)
            mean_s[h] = sum_s[h] / (double)cnt_s[h];
    }
    pps_gauge_scale[0] = mean_s[0];
    pps_gauge_scale[1] = mean_s[1];
    pps_gauge_scale[2] = mean_s[2];

    const int n_og = mydata.obsModel.numberOfOpticsGroups();
    std::vector<double> og_sum((size_t)std::max(1, n_og), 0.0);
    std::vector<long int> og_cnt((size_t)std::max(1, n_og), 0);
    std::vector<double> normed((size_t)n_img, 1.0);

    double g_sum = 0.0, g_sum2 = 0.0;
    double g_min = 1e30, g_max = -1e30;
    long int n_low = 0, n_clip_min = 0, n_clip_max = 0;
    const double smin = (double)per_particle_scale_min;
    const double smax = (double)per_particle_scale_max;

    for (long int i = 0; i < n_img; i++)
    {
        double v = vals[(size_t)i] / mean_s[halves[(size_t)i]];
        if (v <= smin) { v = smin; n_clip_min++; }
        else if (v >= smax) { v = smax; n_clip_max++; }
        mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)v, i);
        normed[(size_t)i] = v;
        g_sum += v;
        g_sum2 += v * v;
        if (v < g_min) g_min = v;
        if (v > g_max) g_max = v;
        if (v < 0.5) n_low++;
        if (n_og > 1 && i < (long int)mydata.particles.size())
        {
            const int og = mydata.getOpticsGroup(i);
            if (og >= 0 && og < n_og)
            {
                og_sum[(size_t)og] += v;
                og_cnt[(size_t)og]++;
            }
        }
    }

    if (verb > 0)
    {
        std::sort(normed.begin(), normed.end());
        const size_t idx05 = (size_t)std::min<long int>(n_img - 1, (long int)std::llround(0.05 * (double)(n_img - 1)));
        const size_t idx50 = (size_t)std::min<long int>(n_img - 1, (long int)std::llround(0.50 * (double)(n_img - 1)));
        const size_t idx95 = (size_t)std::min<long int>(n_img - 1, (long int)std::llround(0.95 * (double)(n_img - 1)));
        const double mean_all = g_sum / (double)n_img;
        const double var_all = std::max(0.0, g_sum2 / (double)n_img - mean_all * mean_all);
        const double pct_low = 100.0 * (double)n_low / (double)n_img;
        const double pct_cmin = 100.0 * (double)n_clip_min / (double)n_img;
        const double pct_cmax = 100.0 * (double)n_clip_max / (double)n_img;
        std::cout << " Per-particle scale (iter " << iter << "): mean=" << mean_all
                  << ", std=" << std::sqrt(var_all)
                  << ", p05/p50/p95=" << normed[idx05] << "/" << normed[idx50] << "/" << normed[idx95]
                  << ", min=" << g_min << ", max=" << g_max
                  << ", <0.5=" << pct_low << "%"
                  << ", clipped=" << pct_cmin << "%/" << pct_cmax << "%";
        if (n_og > 1)
        {
            std::cout << ", OG_means=[";
            bool first_og = true;
            for (int og = 0; og < n_og; og++)
            {
                if (og_cnt[(size_t)og] > 0)
                {
                    if (!first_og) std::cout << ", ";
                    std::cout << (og + 1) << ":" << (og_sum[(size_t)og] / (double)og_cnt[(size_t)og]);
                    first_og = false;
                }
            }
            std::cout << "]";
        }
        std::cout << std::endl;
    }
}

void MlOptimiser::validateConsensusScaleInit() const
{
    if (fn_ref == "None" || mymodel.Iref.empty())
        REPORT_ERROR("ERROR: --per_particle_scale_consensus_init requires an initial 3D reference (--ref).");
    if (mymodel.ref_dim != 3 || mymodel.data_dim != 2 || mydata.is_tomo)
        REPORT_ERROR("ERROR: --per_particle_scale_consensus_init requires 2D SPA data and a 3D reference.");
    if (mymodel.nr_classes <= 1)
        REPORT_ERROR("ERROR: --per_particle_scale_consensus_init requires multi-class 3D classification (K > 1).");
    if (!do_ctf_correction || !refs_are_ctf_corrected)
        REPORT_ERROR("ERROR: --per_particle_scale_consensus_init requires --ctf with CTF-corrected reference.");
    if (!mydata.MDimg.containsLabel(EMDL_ORIENT_ROT) ||
        !mydata.MDimg.containsLabel(EMDL_ORIENT_TILT) ||
        !mydata.MDimg.containsLabel(EMDL_ORIENT_PSI))
        REPORT_ERROR("ERROR: --per_particle_scale_consensus_init requires input Euler angles (rlnAngleRot/Tilt/Psi) in the data STAR file.");
}

void MlOptimiser::runConsensusScaleInitRange(long int first_idx, long int last_idx, std::vector<double> &out_scales)
{
    const long int count = std::max<long int>(0, last_idx - first_idx);
    out_scales.assign((size_t)count, 1.0);
    if (count == 0)
        return;

    const int n_shells_model = mymodel.ori_size / 2 + 1;
    std::vector<char> shell_valid((size_t)n_shells_model, (char)0);
    int n_dvp_pass = 0;
    const int dvp_sz = (!mymodel.data_vs_prior_class.empty()) ? XSIZE(mymodel.data_vs_prior_class[0]) : 0;
    for (int ires = 1; ires < n_shells_model && ires < dvp_sz; ires++)
    {
        if (DIRECT_A1D_ELEM(mymodel.data_vs_prior_class[0], ires) > 3.)
        {
            shell_valid[(size_t)ires] = (char)1;
            n_dvp_pass++;
        }
    }
    if (n_dvp_pass < 3)
    {
        std::fill(shell_valid.begin(), shell_valid.end(), (char)0);
        const int tau_sz = (!mymodel.tau2_class.empty()) ? XSIZE(mymodel.tau2_class[0]) : 0;
        for (int ires = 1; ires < n_shells_model && ires < tau_sz; ires++)
        {
            if (DIRECT_A1D_ELEM(mymodel.tau2_class[0], ires) > 0.)
                shell_valid[(size_t)ires] = (char)1;
        }
    }

    int max_valid_shell = 0;
    for (int ires = 1; ires < n_shells_model; ires++)
    {
        if (shell_valid[(size_t)ires])
            max_valid_shell = ires;
    }
    if (max_valid_shell < 1)
        return;

    int proj_size = std::min(mymodel.ori_size, std::max(16, (max_valid_shell + 2) * 2));
    if (proj_size % 2 != 0) proj_size = std::min(mymodel.ori_size, proj_size + 1);

    // Build ONE temporary read-only Projector from a copy of mymodel.Iref[0] (never mutates Iref[0]!)
    Projector consensus_proj(mymodel.ori_size, mymodel.interpolator, mymodel.padding_factor, mymodel.r_min_nn, 2);
    MultidimArray<RFLOAT> Iref0_copy = mymodel.Iref[0];
    MultidimArray<RFLOAT> dummy_power;
    consensus_proj.computeFourierTransformMap(Iref0_copy, dummy_power, proj_size, nr_threads, true, true);

    // Precompute per-OG sizes and warm ObservationModel lazy caches serially before OpenMP region
    const int n_og = mydata.obsModel.numberOfOpticsGroups();
    std::vector<int> og_img_size((size_t)n_og, mymodel.ori_size);
    std::vector<int> og_cur_size((size_t)n_og, proj_size);
    std::vector<RFLOAT> og_angpix((size_t)n_og, mymodel.pixel_size);
    std::vector<RFLOAT> og_remap((size_t)n_og, 1.0);
    for (int og = 0; og < n_og; og++)
    {
        og_img_size[(size_t)og] = mydata.getOpticsImageSize(og);
        og_angpix[(size_t)og] = mydata.getOpticsPixelSize(og);
        og_remap[(size_t)og] = (mymodel.ori_size * mymodel.pixel_size) / (og_img_size[(size_t)og] * og_angpix[(size_t)og]);
        int csz = ROUND((RFLOAT)proj_size / og_remap[(size_t)og]);
        if (csz % 2 != 0) csz++;
        csz = std::min(og_img_size[(size_t)og], std::max(16, csz));
        og_cur_size[(size_t)og] = csz;

        MultidimArray<Complex> warm_f(csz, csz / 2 + 1);
        warm_f.initZeros();
        mydata.obsModel.demodulatePhase(og, warm_f);
        mydata.obsModel.divideByMtf(og, warm_f);
        CTF warm_ctf;
        warm_ctf.setValuesByGroup(&mydata.obsModel, og, 10000., 10000., 0., 0., 1.0, 0., -1.);
        MultidimArray<RFLOAT> warm_ctf_img(csz, csz / 2 + 1);
        warm_ctf.getFftwImage(warm_ctf_img, og_img_size[(size_t)og], og_img_size[(size_t)og], og_angpix[(size_t)og],
                              ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true, do_ctf_padding);
    }

    const bool has_xoff_A = mydata.MDimg.containsLabel(EMDL_ORIENT_ORIGIN_X_ANGSTROM);
    const bool has_yoff_A = mydata.MDimg.containsLabel(EMDL_ORIENT_ORIGIN_Y_ANGSTROM);
    const bool has_xoff_p = mydata.MDimg.containsLabel(EMDL_ORIENT_ORIGIN_X);
    const bool has_yoff_p = mydata.MDimg.containsLabel(EMDL_ORIENT_ORIGIN_Y);
    const bool has_norm   = mydata.MDimg.containsLabel(EMDL_IMAGE_NORM_CORRECTION);

    #pragma omp parallel num_threads(nr_threads)
    {
        FourierTransformer transformer;
        Image<RFLOAT> img;
        MultidimArray<Complex> Faux_alias, Fimg, Fimg_shift, Fref;
        MultidimArray<RFLOAT> Fctf;

        #pragma omp for schedule(dynamic, 16)
        for (long int part_id = first_idx; part_id < last_idx; part_id++)
        {
            const int og = mydata.getOpticsGroup(part_id);
            const int my_image_size = og_img_size[(size_t)og];
            const int img_cur_size = og_cur_size[(size_t)og];
            const RFLOAT my_pixel_size = og_angpix[(size_t)og];
            const RFLOAT remap_image_sizes = og_remap[(size_t)og];

            if (do_preread_images && part_id < (long int)mydata.particles.size() && NZYXSIZE(mydata.particles[part_id].img) > 0)
            {
                img().reshape(mydata.particles[part_id].img);
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mydata.particles[part_id].img)
                    DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(mydata.particles[part_id].img, n);
            }
            else
            {
                FileName fn_img;
                bool on_scratch = (do_parallel_disc_io && mydata.getImageNameOnScratch(part_id, fn_img));
                if (!on_scratch)
                    mydata.MDimg.getValue(EMDL_IMAGE_NAME, fn_img, part_id);
                img.read(fn_img);
            }
            img().setXmippOrigin();

            if (do_norm_correction && has_norm)
            {
                RFLOAT normcorr = 1.0;
                if (mydata.MDimg.getValue(EMDL_IMAGE_NORM_CORRECTION, normcorr, part_id) && normcorr > 0.)
                    img() *= mymodel.avg_norm_correction / normcorr;
            }

            RFLOAT xoff_pix = 0., yoff_pix = 0.;
            if (has_xoff_A)
            {
                RFLOAT xa = 0.;
                if (mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xa, part_id))
                    xoff_pix = xa / my_pixel_size;
            }
            else if (has_xoff_p)
            {
                mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X, xoff_pix, part_id);
            }
            if (has_yoff_A)
            {
                RFLOAT ya = 0.;
                if (mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, ya, part_id))
                    yoff_pix = ya / my_pixel_size;
            }
            else if (has_yoff_p)
            {
                mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y, yoff_pix, part_id);
            }

            const RFLOAT int_x = ROUND(xoff_pix);
            const RFLOAT int_y = ROUND(yoff_pix);
            const RFLOAT frac_x = xoff_pix - int_x;
            const RFLOAT frac_y = yoff_pix - int_y;

            if (int_x != 0. || int_y != 0.)
            {
                Matrix1D<RFLOAT> int_off(2);
                XX(int_off) = int_x;
                YY(int_off) = int_y;
                selfTranslate(img(), int_off, DONT_WRAP);
            }

            const RFLOAT my_mask_radius = particle_diameter / (2. * my_pixel_size);
            softMaskOutsideMap(img(), my_mask_radius, (RFLOAT)width_mask_edge);

            transformer.FourierTransform(img(), Faux_alias, false);
            windowFourierTransform(Faux_alias, Fimg, img_cur_size);
            CenterFFTbySign(Fimg);
            mydata.obsModel.demodulatePhase(og, Fimg);
            mydata.obsModel.divideByMtf(og, Fimg);

            if (std::fabs((double)frac_x) > 1e-6 || std::fabs((double)frac_y) > 1e-6)
            {
                Fimg_shift.resize(Fimg);
                shiftImageInFourierTransform(Fimg, Fimg_shift, (RFLOAT)my_image_size, frac_x, frac_y);
            }
            else
            {
                Fimg_shift = Fimg;
            }

            RFLOAT rot = 0., tilt = 0., psi = 0.;
            mydata.MDimg.getValue(EMDL_ORIENT_ROT, rot, part_id);
            mydata.MDimg.getValue(EMDL_ORIENT_TILT, tilt, part_id);
            mydata.MDimg.getValue(EMDL_ORIENT_PSI, psi, part_id);
            Matrix2D<RFLOAT> A;
            Euler_angles2matrix(rot, tilt, psi, A, false);
            A = mydata.obsModel.applyAnisoMag(A, og);
            A = mydata.obsModel.applyScaleDifference(A, og, mymodel.ori_size, mymodel.pixel_size);

            Fref.initZeros(Fimg_shift);
            consensus_proj.get2DFourierTransform(Fref, A);

            RFLOAT defU = 0., defV = 0., defAngle = 0., bfac = 0., phase_shift = 0.;
            mydata.MDimg.getValue(EMDL_CTF_DEFOCUSU, defU, part_id);
            if (!mydata.MDimg.getValue(EMDL_CTF_DEFOCUSV, defV, part_id))
                defV = defU;
            mydata.MDimg.getValue(EMDL_CTF_DEFOCUS_ANGLE, defAngle, part_id);
            mydata.MDimg.getValue(EMDL_CTF_BFACTOR, bfac, part_id);
            mydata.MDimg.getValue(EMDL_CTF_PHASESHIFT, phase_shift, part_id);

            CTF ctf;
            ctf.setValuesByGroup(&mydata.obsModel, og, defU, defV, defAngle, bfac, (RFLOAT)1.0, phase_shift, -1.);
            Fctf.resize(Fimg_shift);
            ctf.getFftwImage(Fctf, my_image_size, my_image_size, my_pixel_size,
                             ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak, true, do_ctf_padding);

            double xa = 0.0, aa = 0.0;
            const int sig_sz = XSIZE(mymodel.sigma2_noise[og]);
            const int max_r_img = XSIZE(Fimg_shift) - 1;
            FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D(Fimg_shift)
            {
                if (jp == 0 && ip < 0)
                    continue;
                const int ires = ROUND(std::sqrt((double)(ip * ip + jp * jp)));
                if (ires <= 0 || ires > max_r_img)
                    continue;
                const int ires_model = ROUND((double)remap_image_sizes * (double)ires);
                if (ires_model <= 0 || ires_model >= n_shells_model || !shell_valid[(size_t)ires_model] || ires_model >= sig_sz)
                    continue;
                const double s2 = (double)sigma2_fudge * (double)DIRECT_A1D_ELEM(mymodel.sigma2_noise[og], ires_model);
                if (s2 <= 0.0)
                    continue;
                const double inv_s2 = 1.0 / s2;
                const double c_val = (double)DIRECT_A2D_ELEM(Fctf, i, j);
                const double ar = (double)DIRECT_A2D_ELEM(Fref, i, j).real * c_val;
                const double ai = (double)DIRECT_A2D_ELEM(Fref, i, j).imag * c_val;
                const double xr = (double)DIRECT_A2D_ELEM(Fimg_shift, i, j).real;
                const double xi = (double)DIRECT_A2D_ELEM(Fimg_shift, i, j).imag;
                xa += inv_s2 * (ar * xr + ai * xi);
                aa += inv_s2 * (ar * ar + ai * ai);
            }

            out_scales[(size_t)(part_id - first_idx)] = (double)computeUpdatedPerParticleScale((RFLOAT)1.0, xa, aa);
        }
    }
}

void MlOptimiser::runConsensusScaleInit()
{
    validateConsensusScaleInit();
    const long int n_img = mydata.MDimg.numberOfObjects();
    if (verb > 0)
        std::cout << " + Running read-only consensus per-particle scale initialisation on " << n_img
                  << " particles against initial 3D reference (will freeze scales before Class3D iter 1)..." << std::endl;

    std::vector<double> scales;
    runConsensusScaleInitRange(0, n_img, scales);

    if (!mydata.MDimg.containsLabel(EMDL_CTF_SCALEFACTOR))
        mydata.MDimg.addLabel(EMDL_CTF_SCALEFACTOR);
    for (long int i = 0; i < n_img; i++)
        mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)scales[(size_t)i], i);

    normalisePerParticleScales(true);
    per_particle_scale_freeze_after_iter = 0;
}

void MlOptimiser::getMetaAndImageDataSubset(long int first_part_id, long int last_part_id, bool do_also_imagedata)
{

    // TODO!!! passing pre-read imagedata does not yet work for 2D stacks of tomo data....
    // Also logic of img_id needs checking below....

    // In case we're reading images here, only open stacks once and then read multiple images
    fImageHandler hFile;
    FileName fn_img, fn_stack, fn_open_stack="";;
    long int dump;

    // Initialise filename strings if not reading imagedata here
    if (!do_also_imagedata)
    {
        exp_fn_img = "";
        exp_fn_ctf = "";
        exp_fn_recimg = "";
    }

    int nr_images = 0;
    for (long int part_id_sorted = first_part_id; part_id_sorted <= last_part_id; part_id_sorted++)
    {
        long int part_id = mydata.sorted_idx[part_id_sorted];
        nr_images += mydata.numberOfImagesInParticle(part_id);
    }
    exp_metadata.initZeros(last_part_id-first_part_id+1, METADATA_LINE_LENGTH_BEFORE_BODIES + (mymodel.nr_bodies) * METADATA_NR_BODY_PARAMS);

    // This assumes all images in first_part_id to last_part_id have the same image_size
    // If not, then do_also_imagedata will not work! Also warn during intialiseGeneral!
    int common_image_size = mydata.getOpticsImageSize(mydata.getOpticsGroup(first_part_id));

    if (do_also_imagedata)
    {
        if (mymodel.data_dim == 3 || mydata.is_tomo) REPORT_ERROR("BUG: there should not be do_also_imagedata, i.e !do_parallel_disc_io for STA...");

        if (has_converged && do_use_reconstruct_images)
            exp_imagedata.resize(2*nr_images, common_image_size, common_image_size);
        else
            exp_imagedata.resize(nr_images, common_image_size, common_image_size);
    }

    for (long int part_id_sorted = first_part_id, metadata_offset = 0; part_id_sorted <= last_part_id; part_id_sorted++, metadata_offset++)
    {

        long int part_id = mydata.sorted_idx[part_id_sorted];
        RFLOAT my_pixel_size = mydata.getImagePixelSize(part_id);
        int my_image_size = mydata.getOpticsImageSize(mydata.getOpticsGroup(part_id));

        // Get the image names from the MDimg table
        FileName fn_img="", fn_rec_img="", fn_ctf="";
        bool on_scratch_img = mydata.isLazyScratchEnabled()
            ? mydata.ensureParticleCachedOnScratch(part_id, fn_img)
            : mydata.getImageNameOnScratch(part_id, fn_img);
        if (!on_scratch_img)
            fn_img = mydata.particles[part_id].name;

        if (mymodel.data_dim == 3 && do_ctf_correction)
        {
            // Also read the CTF image from disc
            if (!mydata.getImageNameOnScratch(part_id, fn_ctf, true))
            {
                if (!mydata.MDimg.getValue(EMDL_CTF_IMAGE, fn_ctf, part_id))
                    REPORT_ERROR("MlOptimiser::getMetaAndImageDataSubset ERROR: cannot find rlnCtfImage for 3D CTF correction!");
            }
        }
        if (has_converged && do_use_reconstruct_images)
        {
            mydata.MDimg.getValue(EMDL_IMAGE_RECONSTRUCT_NAME, fn_rec_img, part_id);
        }

        if (do_also_imagedata)
        {
            if (my_image_size != common_image_size)
                REPORT_ERROR("ERROR: non-parallel disc I/O is not supported when images with different box sizes are present in the data set.");

            // First read the image from disc or get it from the preread images in the mydata structure
            Image<RFLOAT> img, rec_img;
            if (do_preread_images)
            {
                img().reshape(mydata.particles[part_id].img);
                FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(mydata.particles[part_id].img)
                {
                    DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(mydata.particles[part_id].img, n);
                }
            }
            else
            {
                // only open new stacks
                fn_img.decompose(dump, fn_stack);
                if (fn_stack != fn_open_stack)
                {
                    hFile.openFile(fn_stack, WRITE_READONLY);
                    fn_open_stack = fn_stack;
                }
                img.readFromOpenFile(fn_img, hFile, -1, false);
                img().setXmippOrigin();
            }

            if (XSIZE(img()) != XSIZE(exp_imagedata) || YSIZE(img()) != YSIZE(exp_imagedata) )
            {
                std::cerr << " fn_img= " << fn_img << " XSIZE(img())= " << XSIZE(img()) << " YSIZE(img())= " << YSIZE(img()) << std::endl;
                std::cerr << " while XSIZE(exp_imagedata)= " << XSIZE(exp_imagedata) << " and YSIZE(exp_imagedata)= " << YSIZE(exp_imagedata) << std::endl;
                REPORT_ERROR("MlOptimiser::getMetaAndImageDataSubset ERROR: incorrect image size");
            }

            if (has_converged && do_use_reconstruct_images)
            {
                rec_img.read(fn_rec_img);
                if (XSIZE(rec_img()) != XSIZE(exp_imagedata) || YSIZE(rec_img()) != YSIZE(exp_imagedata) )
                {
                    std::cerr << " fn_rec_img= " << fn_rec_img << " XSIZE(rec_img())= " << XSIZE(rec_img()) << " YSIZE(rec_img())= " << YSIZE(rec_img()) << std::endl;
                    REPORT_ERROR("MlOptimiser::getMetaAndImageDataSubset ERROR: incorrect reconstruct_image size");
                }
            }

            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(img())
            {
                DIRECT_A3D_ELEM(exp_imagedata, metadata_offset, i, j) = DIRECT_A2D_ELEM(img(), i, j);
            }

            if (has_converged && do_use_reconstruct_images)
            {
                FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(rec_img())
                {
                    DIRECT_A3D_ELEM(exp_imagedata, nr_images + metadata_offset, i, j) = DIRECT_A2D_ELEM(rec_img(), i, j);
                }
            }

        }
        else
        {
            exp_fn_img += fn_img + "\n";
            if (fn_ctf != "")
                exp_fn_ctf += fn_ctf + "\n";
            if (fn_rec_img != "")
                exp_fn_recimg += fn_rec_img + "\n";
        }

        // Now get the metadata

        int iaux;
        mydata.MDimg.getValue(EMDL_ORIENT_ROT,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT), part_id);
        mydata.MDimg.getValue(EMDL_ORIENT_TILT, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT), part_id);
        mydata.MDimg.getValue(EMDL_ORIENT_PSI,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI), part_id);
        RFLOAT xoff_A, yoff_A, zoff_A;
        mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff_A, part_id);
        mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff_A, part_id);
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF) = xoff_A / my_pixel_size;
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF) = yoff_A / my_pixel_size;
        if (mymodel.data_dim == 3 || mydata.is_tomo)
        {
            mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zoff_A, part_id);
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF) = zoff_A / my_pixel_size;
        }

        mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, iaux, part_id);
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CLASS) = (RFLOAT)iaux;
        mydata.MDimg.getValue(EMDL_PARTICLE_DLL,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_DLL), part_id);
        mydata.MDimg.getValue(EMDL_PARTICLE_PMAX, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PMAX), part_id);

        // 5jul17: we do not need EMDL_PARTICLE_NR_SIGNIFICANT_SAMPLES for calculations. Send randomsubset instead!
        if (do_split_random_halves)
            mydata.MDimg.getValue(EMDL_PARTICLE_RANDOM_SUBSET, iaux, part_id);
        else
            mydata.MDimg.getValue(EMDL_PARTICLE_NR_SIGNIFICANT_SAMPLES, iaux, part_id);
        DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NR_SIGN) = (RFLOAT)iaux;
        if (!mydata.MDimg.getValue(EMDL_IMAGE_NORM_CORRECTION, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM), part_id))
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_NORM) = 1.;

        // If the priors are NOT set, then set their values to 999.
        if (!mydata.MDimg.getValue(EMDL_ORIENT_ROT_PRIOR,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT_PRIOR), part_id))
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ROT_PRIOR) = 999.;
        if (!mydata.MDimg.getValue(EMDL_ORIENT_TILT_PRIOR, DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT_PRIOR), part_id))
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_TILT_PRIOR) = 999.;
        if (!mydata.MDimg.getValue(EMDL_ORIENT_PSI_PRIOR,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR), part_id))
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR) = 999.;
        if (mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM, xoff_A, part_id))
        {
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF_PRIOR) = xoff_A / my_pixel_size;
        }
        else
        {
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_XOFF_PRIOR) = 999.;
        }
        if (mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM, yoff_A, part_id))
        {
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF_PRIOR) = yoff_A / my_pixel_size;
        }
        else
        {
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_YOFF_PRIOR) = 999.;
        }
        if (mymodel.data_dim == 3 || mydata.is_tomo)
        {
            if (mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Z_PRIOR_ANGSTROM, zoff_A, part_id))
            {
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF_PRIOR) = zoff_A / my_pixel_size;
            }
            else
            {
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_ZOFF_PRIOR) = 999.;
            }
        }
        if (!mydata.MDimg.getValue(EMDL_ORIENT_PSI_PRIOR_FLIP_RATIO,  DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR_FLIP_RATIO), part_id))
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_PSI_PRIOR_FLIP_RATIO) = 999.;

        // The following per-particle parameters are passed around through metadata
        // Note beamtilt is no longer part of this: it is now in the optics group
        if (do_ctf_correction)
        {
            RFLOAT DeltafU, DeltafV, azimuthal_angle, Bfac, kfac, phase_shift;

            if (!mydata.MDimg.getValue(EMDL_CTF_DEFOCUSU, DeltafU, part_id))
                DeltafU=0;

            if (!mydata.MDimg.getValue(EMDL_CTF_DEFOCUSV, DeltafV, part_id))
                DeltafV=DeltafU;

            if (!mydata.MDimg.getValue(EMDL_CTF_DEFOCUS_ANGLE, azimuthal_angle, part_id))
                azimuthal_angle=0;

            if (!mydata.MDimg.getValue(EMDL_CTF_BFACTOR, Bfac, part_id))
                Bfac=0.;

            if (!mydata.MDimg.getValue(EMDL_CTF_SCALEFACTOR, kfac, part_id))
                kfac=1.;
            else if (do_per_particle_scale && (!std::isfinite((double)kfac) || kfac <= 0.))
                kfac=1.;

            if (!mydata.MDimg.getValue(EMDL_CTF_PHASESHIFT, phase_shift, part_id))
                phase_shift=0.;

            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_U) = DeltafU;
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_V) = DeltafV;
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_DEFOCUS_ANGLE) = azimuthal_angle;
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_BFACTOR) = Bfac;
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_KFACTOR) = kfac;
            DIRECT_A2D_ELEM(exp_metadata, metadata_offset, METADATA_CTF_PHASE_SHIFT) = phase_shift;

        }

        // For multi-body refinement
        if (mymodel.nr_bodies > 1)
        {
            for (int ibody = 0; ibody < mymodel.nr_bodies; ibody++)
            {
                int icol_rot  = 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_tilt = 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_psi  = 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_xoff = 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_yoff = 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                int icol_zoff = 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
                RFLOAT rot, tilt, psi, xoff, yoff, zoff=0.;
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ROT, rot, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_TILT, tilt, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_PSI,  psi, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff, part_id);
                mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff, part_id);
                if (mymodel.data_dim == 3 || mydata.is_tomo)
                    mydata.MDbodies[ibody].getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zoff, part_id);
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_rot)  = rot;
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_tilt) = tilt;
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_psi)  = psi;
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_xoff) = xoff / my_pixel_size;
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_yoff) = yoff / my_pixel_size;
                DIRECT_A2D_ELEM(exp_metadata, metadata_offset, icol_zoff) = zoff / my_pixel_size;
            }
        }

    } // end for part_id

}

void MlOptimiser::get3DCTFAndMulti(MultidimArray<RFLOAT> &Ictf, MultidimArray<RFLOAT> &Fctf, MultidimArray<RFLOAT> &FstMulti,
                            bool ctf_premultiplied)
{
    // If there is a redundant half, get rid of it
    if (XSIZE(Ictf) == YSIZE(Ictf))
    {
        // Set the CTF-image in Fctf
        Ictf.setXmippOrigin();
        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
        {
            // Use negative kp,ip and jp indices, because the origin in the ctf_img lies half a pixel to the right of the actual center....
            DIRECT_A3D_ELEM(Fctf, k, i, j) = A3D_ELEM(Ictf, -kp, -ip, -jp);
        }
    }
    // In case we store a half it may be just CTF or CTF+Multiplicity
    else if (XSIZE(Ictf) == YSIZE(Ictf) / 2 + 1)
    {
        // CTF only. Just window the CTF to the current resolution
        if (ZSIZE(Ictf) == YSIZE(Ictf))
        {
            windowFourierTransform(Ictf, Fctf, YSIZE(Fctf));
        }
        // Subtomo Multiplicity weights included. Read both or solo CTF according to parameters
        else if (ZSIZE(Ictf) == YSIZE(Ictf)*2)
        {
            MultidimArray<RFLOAT> &Mctf = Ictf;
            long int max_r2 = (XSIZE(Mctf) -1) * (XSIZE(Mctf) - 1);
            // We just read the CTF from the file in case we don't apply subtomo correction
            if (do_skip_subtomo_correction && normalised_subtomos)
            {
                FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
                {
                    // Make sure windowed FT has nothing in the corners, otherwise we end up with an asymmetric FT!
                    if (kp*kp + ip*ip + jp*jp <= max_r2)
                    {
                        FFTW_ELEM(Fctf, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + YSIZE(Mctf)) : (kp)), \
                        ((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);
                    }
                }
            }
            else if (!ctf_premultiplied)
            {
                REPORT_ERROR("ERROR: subtomo multiplicity correction only applies to ctf_premultiplied data");
            }
            else
            {
                FstMulti.resize(Fctf);

                FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
                {
                    // Make sure windowed FT has nothing in the corners, otherwise we end up with an asymmetric FT!
                    if (kp*kp + ip*ip + jp*jp <= max_r2)
                    {
                        FFTW_ELEM(Fctf, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + YSIZE(Mctf)) : (kp)), \
                        ((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);

                        RFLOAT mySTMulti = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + ZSIZE(Mctf)) : (kp + YSIZE(Mctf))), \
                        ((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);

                        // We store the sqrt(Multi) to speed up calculations
                        if (mySTMulti < 0)
                            REPORT_ERROR("MULTIPLICITY volume cannot contain negative values!");
                        // threshold to avoid dividing by small values
                        if (mySTMulti > subtomo_multi_thr)
                            FFTW_ELEM(FstMulti, kp, ip, jp) = mySTMulti;
                    }
                }
            }
        }
            // if Z dimension is neither containing CTF or CTF+MULTI, stop
        else
        {
            REPORT_ERROR("3D CTF volume in FFTW format must cointain CTF or CTF and MULTI concatenated along Z !");
        }
    }
        // if dimensions are neither cubical nor FFTW, stop
    else
    {
        REPORT_ERROR("3D CTF volume must be either cubical or adhere to FFTW format!");
    }

    if (ctf_premultiplied)
    {
        // SHWS 13feb2020: when using CTF-premultiplied on 3D data, Fctf will now contain ctf^2, but make sure they are all positive!!
        if (ctf3d_squared)
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
            {
                DIRECT_MULTIDIM_ELEM(Fctf, n) = fabs(DIRECT_MULTIDIM_ELEM(Fctf, n));
            }
        }
        else
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
            {
                DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
            }
        }
    }
}

void MlOptimiser::applySubtomoCorrection(MultidimArray<Complex > &Fimg, MultidimArray<Complex > &Fimg_nomask,
                                         MultidimArray<RFLOAT> &Fctf, MultidimArray<RFLOAT> &FstMulti)
{
    if (normalised_subtomos)
    {
        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fimg)
        {
            //SHWS 11may2022: removed sqrt!
            RFLOAT mySTMulti = FFTW_ELEM(FstMulti, kp, ip, jp);
            FFTW_ELEM(Fimg, kp, ip, jp) *= mySTMulti;
            FFTW_ELEM(Fimg_nomask, kp, ip, jp) *= mySTMulti;
            FFTW_ELEM(Fctf, kp, ip, jp) *= mySTMulti;
        }
    }
    else if (!do_skip_subtomo_correction)
    {
        // This is the default for subtomogram averaging in RELION-4.0: just use the sums!
        // SHWS 11may2022: removed all pre-divisions!
        // Just enforce the images are zero when M is zero!
        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fimg)
        {
            if (FFTW_ELEM(FstMulti, kp, ip, jp) < subtomo_multi_thr)
            {
                FFTW_ELEM(Fimg, kp, ip, jp) = 0.;
                FFTW_ELEM(Fimg_nomask, kp, ip, jp) = 0.;
                FFTW_ELEM(Fctf, kp, ip, jp) = 0.;
                FFTW_ELEM(FstMulti, kp, ip, jp) = 0.;
            }
        }
    }
    else // We apply the multiplicity normalisation to process in the old way, without the corrected algorithm
    {
        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fimg)
        {
            RFLOAT mySTMulti = FFTW_ELEM(FstMulti, kp, ip, jp);
            if (mySTMulti == 0)
            {
                FFTW_ELEM(Fimg, kp, ip, jp) = 0;
                FFTW_ELEM(Fimg_nomask, kp, ip, jp) = 0;
                FFTW_ELEM(Fctf, kp, ip, jp) = 0;
            }
            else
            {
                FFTW_ELEM(Fimg, kp, ip, jp) /= mySTMulti;
                FFTW_ELEM(Fimg_nomask, kp, ip, jp) /= mySTMulti;
                FFTW_ELEM(Fctf, kp, ip, jp)  /= mySTMulti;
            }
        }
        // We don't store the multiplicity to prevent applying the corrected algorithm during reconstruction/averaging
        FstMulti.clear();
    }
}

void MlOptimiser::selfTranslateSubtomoStack2D(MultidimArray<RFLOAT> &img, const Matrix1D<RFLOAT> &v, long int part_id, int img_id)
{


    RFLOAT xshift, yshift, zshift;
    mydata.getTranslationInTiltSeries(part_id, img_id, XX(v), YY(v), ZZ(v), xshift, yshift, zshift);

    FourierTransformer transformer;
    MultidimArray<Complex> FT, Faux;
    transformer.FourierTransform(img, FT, true);
    Faux = FT;
    
    shiftImageInFourierTransformWithTabSincos(Faux, FT, (RFLOAT)mymodel.ori_size, mymodel.ori_size, tab_sin, tab_cos, xshift, yshift);
    transformer.inverseFourierTransform(FT, img);

}

void MlOptimiser::softMaskOutsideMapZeroBg(MultidimArray<RFLOAT> &vol, RFLOAT radius, RFLOAT cosine_width)
{
    vol.setXmippOrigin();
    if (radius < (RFLOAT)0.)
        radius = (RFLOAT)XSIZE(vol) / (RFLOAT)2.;
    const RFLOAT radius_p = radius + cosine_width;
    const RFLOAT radius2 = radius * radius;
    const RFLOAT radius_p2 = radius_p * radius_p;
    const RFLOAT pi_over_cw = (cosine_width > (RFLOAT)0.) ? (PI / cosine_width) : (RFLOAT)0.;
    const long int z0 = STARTINGZ(vol), z1 = FINISHINGZ(vol);
    const long int y0 = STARTINGY(vol), y1 = FINISHINGY(vol);
    const long int x0 = STARTINGX(vol), x1 = FINISHINGX(vol);
    for (long int k = z0; k <= z1; k++)
    {
        const RFLOAT k2 = (RFLOAT)(k * k);
        for (long int i = y0; i <= y1; i++)
        {
            const RFLOAT ki2 = k2 + (RFLOAT)(i * i);
            RFLOAT *row = &A3D_ELEM(vol, k, i, 0);
            for (long int j = x0; j <= x1; j++)
            {
                const RFLOAT r2 = ki2 + (RFLOAT)(j * j);
                if (r2 < radius2)
                    continue;
                else if (r2 > radius_p2)
                    row[j] = (RFLOAT)0.;
                else
                {
                    const RFLOAT r = sqrt(r2);
                    const RFLOAT raisedcos = (RFLOAT)0.5 + (RFLOAT)0.5 * cos(pi_over_cw * (radius_p - r));
                    row[j] *= ((RFLOAT)1. - raisedcos);
                }
            }
        }
    }
}

namespace
{
struct FocusedConsensusPoseFileHeader
{
    char magic[8];
    uint32_t version;
    uint32_t reserved;
    uint64_t nr_parts;
};
} // anonymous namespace

void MlOptimiser::saveFocusedConsensusPoses(const FileName &fn) const
{
    std::ofstream ofs(fn.c_str(), std::ios::out | std::ios::binary | std::ios::trunc);
    if (!ofs)
        REPORT_ERROR("MlOptimiser::saveFocusedConsensusPoses: cannot open file for writing: " + fn);
    FocusedConsensusPoseFileHeader hdr;
    std::memcpy(hdr.magic, "RLNFCP01", 8);
    hdr.version = 1U;
    hdr.reserved = 0U;
    hdr.nr_parts = (uint64_t)focused_consensus_poses.size();
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    if (!focused_consensus_poses.empty())
        ofs.write(reinterpret_cast<const char *>(focused_consensus_poses.data()),
                  (std::streamsize)(focused_consensus_poses.size() * sizeof(FocusedConsensusPose)));
    if (!ofs)
        REPORT_ERROR("MlOptimiser::saveFocusedConsensusPoses: failed while writing file: " + fn);
    ofs.close();
}

bool MlOptimiser::loadFocusedConsensusPoses(const FileName &fn, long int expected_n)
{
    std::ifstream ifs(fn.c_str(), std::ios::in | std::ios::binary);
    if (!ifs)
        return false;
    FocusedConsensusPoseFileHeader hdr;
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "RLNFCP01", 8) != 0 || hdr.version != 1U)
        REPORT_ERROR("MlOptimiser::loadFocusedConsensusPoses: invalid or corrupted consensus poses file: " + fn);
    if ((long int)hdr.nr_parts != expected_n)
        REPORT_ERROR("MlOptimiser::loadFocusedConsensusPoses: particle count mismatch in " + fn +
                     " (file=" + std::to_string(hdr.nr_parts) +
                     ", dataset=" + std::to_string(expected_n) + ").");
    focused_consensus_poses.resize((size_t)expected_n);
    if (expected_n > 0)
    {
        ifs.read(reinterpret_cast<char *>(focused_consensus_poses.data()),
                 (std::streamsize)((size_t)expected_n * sizeof(FocusedConsensusPose)));
        if (!ifs)
            REPORT_ERROR("MlOptimiser::loadFocusedConsensusPoses: truncated consensus poses file: " + fn);
    }
    return true;
}

void MlOptimiser::initialiseFocusedMode(int rank)
{
    has_PPref_subtract = false;
    PPref_subtract.clear();
    focused_consensus_poses.clear();

    // 1. Read, validate, and normalize focused mask in-memory identically on all ranks
    Image<RFLOAT> Ifoc;
    Ifoc.read(fn_focused_mask);
    Ifoc().setXmippOrigin();
    RFLOAT mask_pixel_size = 0.;
    Ifoc.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, mask_pixel_size);
    if (mask_pixel_size > (RFLOAT)0. && fabs(mask_pixel_size - mymodel.pixel_size) > (RFLOAT)0.001)
    {
        int rescale_size = ROUND(XSIZE(Ifoc()) * mask_pixel_size / mymodel.pixel_size);
        rescale_size += rescale_size % 2;
        resizeMap(Ifoc(), rescale_size);
        Ifoc().setXmippOrigin();
    }
    if (XSIZE(Ifoc()) != mymodel.ori_size || YSIZE(Ifoc()) != mymodel.ori_size || ZSIZE(Ifoc()) != mymodel.ori_size)
    {
        Ifoc().setXmippOrigin();
        Ifoc().window(FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size), FIRST_XMIPP_INDEX(mymodel.ori_size),
                      LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size), LAST_XMIPP_INDEX(mymodel.ori_size));
        Ifoc().setXmippOrigin();
    }
    {
        RFLOAT *mp = MULTIDIM_ARRAY(Ifoc());
        const long int nsz = (long int)MULTIDIM_SIZE(Ifoc());
        for (long int n = 0; n < nsz; n++)
        {
            if (mp[n] < (RFLOAT)0.) mp[n] = (RFLOAT)0.;
            else if (mp[n] > (RFLOAT)1.) mp[n] = (RFLOAT)1.;
        }
    }
    if (!Ifoc().sameShape(mymodel.Iref[0]))
        REPORT_ERROR("ERROR: --focused_mask shape does not match reference volume shape!");
    if (Ifoc().computeMax() <= (RFLOAT)0.01)
        REPORT_ERROR("ERROR: --focused_mask has no voxels > 0.01!");

    focused_mask.moveFrom(Ifoc());
    focused_mask.setXmippOrigin();

    // 2. Compute rounded center-of-mass (in reference pixels) and tight focused radius (in Angstroms)
    Matrix1D<RFLOAT> com(3);
    focused_mask.centerOfMass(com);
    focused_com.resize(3);
    XX(focused_com) = (RFLOAT)ROUND(XX(com));
    YY(focused_com) = (RFLOAT)ROUND(YY(com));
    ZZ(focused_com) = (RFLOAT)ROUND(ZZ(com));

    // Guard: non-zero COM pivot requires C1 symmetry
    const bool sym_is_c1 = (sampling.fn_sym == "C1" || sampling.fn_sym == "c1") && fn_multi_sym.empty();
    if (do_focused_center_pivot && focusedComIsNonZero() && !sym_is_c1)
        REPORT_ERROR("ERROR: --focused_mask with COM center pivot and non-zero COM requires C1 symmetry (use --sym C1 or --no_focused_center_pivot)!");

    double max_d2 = 0.0;
    {
        const double cx = (double)XX(focused_com);
        const double cy = (double)YY(focused_com);
        const double cz = (double)ZZ(focused_com);
        const long int z0 = STARTINGZ(focused_mask), z1 = FINISHINGZ(focused_mask);
        const long int y0 = STARTINGY(focused_mask), y1 = FINISHINGY(focused_mask);
        const long int x0 = STARTINGX(focused_mask), x1 = FINISHINGX(focused_mask);
        #pragma omp parallel for schedule(static) num_threads(nr_threads) reduction(max:max_d2) if(NZYXSIZE(focused_mask) > 65536)
        for (long int k = z0; k <= z1; k++)
        {
            const double dz = (double)k - cz;
            const double dz2 = dz * dz;
            for (long int i = y0; i <= y1; i++)
            {
                const double dy = (double)i - cy;
                const double dyz2 = dz2 + dy * dy;
                const RFLOAT *row = &A3D_ELEM(focused_mask, k, i, 0);
                for (long int j = x0; j <= x1; j++)
                {
                    if (row[j] > (RFLOAT)0.01)
                    {
                        const double dx = (double)j - cx;
                        const double d2 = dyz2 + dx * dx;
                        if (d2 > max_d2) max_d2 = d2;
                    }
                }
            }
        }
    }
    const RFLOAT box_radius_A = (RFLOAT)0.5 * (RFLOAT)mymodel.ori_size * mymodel.pixel_size;
    focused_radius = std::min(box_radius_A, std::max(mymodel.pixel_size, (RFLOAT)(mymodel.pixel_size * std::sqrt(max_d2))));

    // 3. Optional on-the-fly in-memory subtraction setup
    if (do_focused_subtract)
    {
        const bool has_single = (!fn_focused_subtract_ref.empty() && fn_focused_subtract_ref != "None");
        const bool has_h1 = (!fn_focused_subtract_ref_half1.empty() && fn_focused_subtract_ref_half1 != "None");
        const bool has_h2 = (!fn_focused_subtract_ref_half2.empty() && fn_focused_subtract_ref_half2 != "None");
        if (has_h1 != has_h2)
            REPORT_ERROR("ERROR: --focused_subtract_ref_half1 and --focused_subtract_ref_half2 must both be provided!");
        if (!has_single && !has_h1)
            REPORT_ERROR("ERROR: --focused_subtract_ref or --focused_subtract_ref_half1/2 must be provided!");

        if (do_split_random_halves && has_single && !has_h1 && rank == 0)
        {
            std::cerr << " + WARNING: Single --focused_subtract_ref provided with --split_random_halves." << std::endl
                      << " + WARNING: For strict Gold-Standard purity, use --focused_subtract_ref_half1 and --focused_subtract_ref_half2 instead!" << std::endl;
        }

        // Snapshot or reload persistent consensus poses (BEFORE follower mydata.MDimg.clear())
        const long int n_parts = mydata.MDimg.numberOfObjects();
        if (iter == 0 || !continued_was_focused)
        {
            if (!mydata.MDimg.containsLabel(EMDL_ORIENT_ROT) ||
                !mydata.MDimg.containsLabel(EMDL_ORIENT_TILT) ||
                !mydata.MDimg.containsLabel(EMDL_ORIENT_PSI) ||
                !mydata.MDimg.containsLabel(EMDL_ORIENT_ORIGIN_X_ANGSTROM) ||
                !mydata.MDimg.containsLabel(EMDL_ORIENT_ORIGIN_Y_ANGSTROM))
            {
                REPORT_ERROR("ERROR: --focused_subtract_ref* requires consensus orientations (rlnAngleRot/Tilt/Psi and rlnOriginXAngst/YAngst) in the input particle STAR file!");
            }
            focused_consensus_poses.resize((size_t)n_parts);
            for (long int p = 0; p < n_parts; p++)
            {
                RFLOAT r = 0., t = 0., ps = 0., ox = 0., oy = 0.;
                mydata.MDimg.getValue(EMDL_ORIENT_ROT, r, p);
                mydata.MDimg.getValue(EMDL_ORIENT_TILT, t, p);
                mydata.MDimg.getValue(EMDL_ORIENT_PSI, ps, p);
                mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, ox, p);
                mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, oy, p);
                focused_consensus_poses[(size_t)p] = { (float)r, (float)t, (float)ps, (float)ox, (float)oy };
            }
            fn_focused_consensus_poses = fn_out + "_focused_consensus_poses.bin";
            if (rank == 0)
                saveFocusedConsensusPoses(fn_focused_consensus_poses);
        }
        else
        {
            // Continuation of an existing focused run: NEVER overwrite consensus poses from drifted MDimg!
            std::vector<FileName> candidates;
            candidates.push_back(fn_out + "_focused_consensus_poses.bin");
            if (!fn_focused_consensus_poses.empty() && fn_focused_consensus_poses != "None")
                candidates.push_back(fn_focused_consensus_poses);
            if (!fn_out_before_continue.empty() && fn_out_before_continue != "None")
                candidates.push_back(fn_out_before_continue + "_focused_consensus_poses.bin");
            if (!fn_continue_in.empty())
            {
                size_t it_pos = fn_continue_in.rfind("_it");
                if (it_pos != std::string::npos)
                    candidates.push_back(fn_continue_in.substr(0, it_pos) + "_focused_consensus_poses.bin");
            }
            bool loaded = false;
            FileName loaded_fn;
            for (size_t c = 0; c < candidates.size(); c++)
            {
                if (!candidates[c].empty() && exists(candidates[c]) && loadFocusedConsensusPoses(candidates[c], n_parts))
                {
                    loaded = true;
                    loaded_fn = candidates[c];
                    break;
                }
            }
            if (!loaded)
                REPORT_ERROR("ERROR: Continuing a focused subtraction run requires the persisted consensus poses file (<fn_out>_focused_consensus_poses.bin), which was not found!");
            fn_focused_consensus_poses = loaded_fn;
        }

        // Build read-only PPref_subtract ONCE at full ori_size on worker ranks (skip on MPI Rank 0!)
        if (!is_mpi_leader)
        {
            Image<RFLOAT> Isub;
            if (do_split_random_halves)
            {
                FileName fn_sub_use;
                if (has_h1 && has_h2)
                    fn_sub_use = (my_halfset == 2) ? fn_focused_subtract_ref_half2 : fn_focused_subtract_ref_half1;
                else
                    fn_sub_use = fn_focused_subtract_ref;
                Isub.read(fn_sub_use);
                Isub().setXmippOrigin();
            }
            else if (has_single)
            {
                Isub.read(fn_focused_subtract_ref);
                Isub().setXmippOrigin();
            }
            else
            {
                Image<RFLOAT> Isub2;
                Isub.read(fn_focused_subtract_ref_half1);
                Isub2.read(fn_focused_subtract_ref_half2);
                Isub().setXmippOrigin();
                Isub2().setXmippOrigin();
                if (!Isub().sameShape(Isub2()))
                    REPORT_ERROR("ERROR: --focused_subtract_ref_half1 and --focused_subtract_ref_half2 have mismatched shapes!");
                const long int nsz = (long int)MULTIDIM_SIZE(Isub());
                RFLOAT *p1 = MULTIDIM_ARRAY(Isub());
                const RFLOAT *p2 = MULTIDIM_ARRAY(Isub2());
                for (long int n = 0; n < nsz; n++)
                    p1[n] = (RFLOAT)0.5 * (p1[n] + p2[n]);
            }

            if (!Isub().sameShape(focused_mask))
                REPORT_ERROR("ERROR: --focused_subtract_ref* volume shape does not match reference volume shape!");

            // Keep complement volume (1 - focused_mask) * consensus_ref in original box frame
            {
                const long int nsz = (long int)MULTIDIM_SIZE(Isub());
                RFLOAT *vp = MULTIDIM_ARRAY(Isub());
                const RFLOAT *mp = MULTIDIM_ARRAY(focused_mask);
                #pragma omp parallel for schedule(static) num_threads(nr_threads) if(nsz > 65536)
                for (long int n = 0; n < nsz; n++)
                    vp[n] *= ((RFLOAT)1.0 - mp[n]);
            }

            PPref_subtract = Projector(mymodel.ori_size, mymodel.interpolator, mymodel.padding_factor, mymodel.r_min_nn, mymodel.data_dim);
            MultidimArray<RFLOAT> dummy_ps;
            PPref_subtract.computeFourierTransformMap(
                Isub(), dummy_ps, mymodel.ori_size, nr_threads, true, true,
                -1, NULL, false);
            has_PPref_subtract = true;
        }
    }

    if (rank == 0 && verb > 0)
    {
        std::cout << " + True focused mode enabled (--focused_mask " << fn_focused_mask << "): "
                  << "COM=(" << XX(focused_com) << ", " << YY(focused_com) << ", " << ZZ(focused_com) << ") pix, "
                  << "focused_radius=" << focused_radius << " A, "
                  << "center_pivot=" << (do_focused_center_pivot ? "ON" : "OFF") << ", "
                  << "subtract=" << (do_focused_subtract ? "ON" : "OFF") << ", "
                  << "solvent_fsc=" << (do_phase_random_fsc ? "ON" : "OFF");
        if (do_focused_subtract)
        {
            const bool has_halves = (!fn_focused_subtract_ref_half1.empty() && !fn_focused_subtract_ref_half2.empty());
            std::cout << " (" << (has_halves ? "gold-standard half1/half2" : "single ref")
                      << ", poses=" << fn_focused_consensus_poses << ")";
        }
        std::cout << "." << std::endl;
    }
}

bool MlOptimiser::sortParticlesByPriorBucket(const E2HalfSortParams *h1_override,
                                             const E2HalfSortParams *h2_override)
{
#if defined(_CUDA_ENABLED) && defined(RELION_A2_BATCH_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
    if (!do_gpu || e2::mode() == 0)
        return false;
    const int grad_bucket = e2::gradBucketMode();
    if (mymodel.ref_dim != 3 || mymodel.data_dim != 2 || mymodel.nr_bodies != 1 ||
        mydata.is_tomo || do_helical_refine || do_skip_align || do_skip_rotate ||
        do_only_sample_tilt ||
        (grad_bucket == 0 && (do_grad || subset_size > 0)) ||
        ((iter == 1 && do_firstiter_cc) || do_always_cc))
        return false;
#ifdef RELION_PPS_EXP
    if (shouldUseDeepJointPPS())
        return false;
#endif

    E2HalfSortParams local_p{
        sampling.healpix_order,
        mymodel.orientational_prior_mode,
        sampling.isRelax ? 1 : 0,
        (double)mymodel.sigma2_rot,
        (double)mymodel.sigma2_tilt,
        (double)mymodel.sigma2_psi,
        getCoarsePixelsMin()
    };
    const E2HalfSortParams &p1 = h1_override ? *h1_override : local_p;
    const E2HalfSortParams &p2 = h2_override ? *h2_override : p1;

    auto halfEligible = [](const E2HalfSortParams &p) -> bool {
        return p.orientational_prior_mode == PRIOR_ROTTILT_PSI &&
               p.sigma2_rot > 0. && p.sigma2_tilt > 0. && p.sigma2_psi > 0. &&
               p.is_relax == 0 && p.healpix_order >= 3 &&
               (e2::mode() == 2 || p.coarse_pixels_min <= e2::maxP());
    };
    const bool sort_h1 = halfEligible(p1);
    const bool sort_h2 = do_split_random_halves && halfEligible(p2);
    if (!sort_h1 && !sort_h2)
        return false;

    const size_t N = mydata.sorted_idx.size();
    if (N < 8 || N != (size_t)mydata.numberOfParticles() || (size_t)mydata.MDimg.numberOfObjects() < N)
        return false;

    // Build flat M_j^T = R_j * L_j^T symmetry matrices matching HealpixSampling
    std::vector<e2bucket::SymMat3> syms;
    const size_t nsym = std::max<size_t>(1, sampling.R_repository.size());
    syms.reserve(nsym);
    e2bucket::SymMat3 eye{{1., 0., 0., 0., 1., 0., 0., 0., 1.}};
    syms.push_back(eye);
    for (size_t j = 1; j < sampling.R_repository.size() && j < sampling.L_repository.size(); j++)
    {
        const Matrix2D<RFLOAT> &L = sampling.L_repository[j];
        const Matrix2D<RFLOAT> &R = sampling.R_repository[j];
        if (L.mdimx < 3 || L.mdimy < 3 || R.mdimx < 3 || R.mdimy < 3)
            continue;
        e2bucket::SymMat3 mt;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                mt.m[r * 3 + c] = (double)(R(r, 0) * L(c, 0) + R(r, 1) * L(c, 1) + R(r, 2) * L(c, 2));
        syms.push_back(mt);
    }

    const size_t nr_half1 = do_split_random_halves ? (size_t)mydata.numberOfParticles(1) : N;
    const size_t nr_half2 = do_split_random_halves ? (N - nr_half1) : 0;

    std::vector<int> subset_of_part(N, 0);
    std::vector<int> og_of_part(N, 0);
    std::vector<uint64_t> key_of_part(N, 0);

    const bool has_rot_prior  = mydata.MDimg.containsLabel(EMDL_ORIENT_ROT_PRIOR);
    const bool has_tilt_prior = mydata.MDimg.containsLabel(EMDL_ORIENT_TILT_PRIOR);
    const bool has_psi_prior  = mydata.MDimg.containsLabel(EMDL_ORIENT_PSI_PRIOR);
    const bool has_class      = mydata.MDimg.containsLabel(EMDL_PARTICLE_CLASS);
    const bool has_subset     = do_split_random_halves && mydata.MDimg.containsLabel(EMDL_PARTICLE_RANDOM_SUBSET);

    for (size_t i = 0; i < N; i++)
    {
        const long int pid = mydata.sorted_idx[i];
        if (pid < 0 || (size_t)pid >= N)
            return false;
    }

    const size_t active_end_h1 = (subset_size > 0) ? std::min<size_t>((size_t)subset_size, nr_half1) : nr_half1;
    const size_t active_end_h2 = (subset_size > 0) ? std::min<size_t>(nr_half1 + (size_t)subset_size, N) : N;

    std::vector<long int> before_full;
    if (grad_bucket == 2)
        before_full = mydata.sorted_idx;

    auto sortOneHalf = [&](size_t beg, size_t end, const E2HalfSortParams &hp) -> bool {
        if (end <= beg + 1) return true;
        const size_t n_half = end - beg;
        int patch_order = 2;
        double psi_bin_deg = 1.0;
        const double cone_rad_deg = 3.0 * std::sqrt(std::max(hp.sigma2_rot, hp.sigma2_tilt));
        e2bucket::choosePatchOrderAndPsiBin(
            n_half, syms.size(), hp.healpix_order, e2::batchSize(),
            patch_order, psi_bin_deg, cone_rad_deg);

        const bool do_auto_refine_local = do_auto_refine && (hp.healpix_order >= autosampling_hporder_local_searches);
        const bool do_class_local = (!do_auto_refine) && (hp.orientational_prior_mode == PRIOR_ROTTILT_PSI) &&
                                    (hp.sigma2_rot > 0. && hp.sigma2_tilt > 0. && hp.sigma2_psi > 0.);
        const bool override_priors = (!do_helical_refine && (do_auto_refine_local || do_class_local) && !keep_angular_priors_fixed);

        for (size_t sidx = beg; sidx < end; sidx++)
        {
            const long int pid = mydata.sorted_idx[sidx];
            if (pid < 0 || (size_t)pid >= N)
                return false;
            if (has_subset)
            {
                int s = 0;
                mydata.MDimg.getValue(EMDL_PARTICLE_RANDOM_SUBSET, s, pid);
                subset_of_part[(size_t)pid] = s;
            }
            og_of_part[(size_t)pid] = mydata.getOpticsGroup(pid);

            RFLOAT rot = 0., tilt = 0., psi = 0.;
            RFLOAT p_rot = 999., p_tilt = 999., p_psi = 999.;
            bool has_fixed_prior = false;
            if (!override_priors)
            {
                if (has_rot_prior)  mydata.MDimg.getValue(EMDL_ORIENT_ROT_PRIOR,  p_rot,  pid);
                if (has_tilt_prior) mydata.MDimg.getValue(EMDL_ORIENT_TILT_PRIOR, p_tilt, pid);
                if (has_psi_prior)  mydata.MDimg.getValue(EMDL_ORIENT_PSI_PRIOR,  p_psi,  pid);
                has_fixed_prior = !(p_rot > 998.99 && p_rot < 999.01) ||
                                  !(p_tilt > 998.99 && p_tilt < 999.01) ||
                                  !(p_psi > 998.99 && p_psi < 999.01);
            }
            if (override_priors || (p_rot > 998.99 && p_rot < 999.01))
                mydata.MDimg.getValue(EMDL_ORIENT_ROT, rot, pid);
            else
                rot = p_rot;
            if (override_priors || (p_tilt > 998.99 && p_tilt < 999.01))
                mydata.MDimg.getValue(EMDL_ORIENT_TILT, tilt, pid);
            else
                tilt = p_tilt;
            if (override_priors || (p_psi > 998.99 && p_psi < 999.01))
                mydata.MDimg.getValue(EMDL_ORIENT_PSI, psi, pid);
            else
                psi = p_psi;

            const uint64_t patch_key = e2bucket::computeCanonicalPatchAndPsiKey(
                (double)rot, (double)tilt, (double)psi, syms, patch_order, psi_bin_deg);
            if (do_grad)
            {
                int iclass_prev = 0;
                if (has_class)
                    mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, iclass_prev, pid);
                const bool is_unseen = !has_fixed_prior && (iclass_prev == 0) &&
                                       (rot == (RFLOAT)0. && tilt == (RFLOAT)0. && psi == (RFLOAT)0.);
                key_of_part[(size_t)pid] = is_unseen
                    ? 0ULL
                    : ((1ULL << 63) | (patch_key & ((1ULL << 63) - 1ULL)));
            }
            else
            {
                key_of_part[(size_t)pid] = patch_key;
            }
        }

        // Sort strictly within each contiguous (random_subset, optics_group) run inside [beg, end)
        size_t lo = beg;
        while (lo < end)
        {
            const long int p0 = mydata.sorted_idx[lo];
            const int s0 = subset_of_part[(size_t)p0];
            const int g0 = og_of_part[(size_t)p0];
            size_t hi = lo + 1;
            while (hi < end)
            {
                const long int pk = mydata.sorted_idx[hi];
                if (subset_of_part[(size_t)pk] != s0 || og_of_part[(size_t)pk] != g0)
                    break;
                hi++;
            }
            if (hi - lo > 1)
            {
                std::stable_sort(
                    mydata.sorted_idx.begin() + (std::ptrdiff_t)lo,
                    mydata.sorted_idx.begin() + (std::ptrdiff_t)hi,
                    [&](long int a, long int b) {
                        return key_of_part[(size_t)a] < key_of_part[(size_t)b];
                    });
            }
            lo = hi;
        }
        return true;
    };

    if (sort_h1 && !sortOneHalf(0, active_end_h1, p1))
        return false;
    if (sort_h2 && nr_half2 > 1 && !sortOneHalf(nr_half1, active_end_h2, p2))
        return false;

    if (grad_bucket == 2)
    {
        auto verifySliceMultiset = [&](size_t beg, size_t end) {
            if (end <= beg) return;
            std::vector<long int> a(before_full.begin() + (std::ptrdiff_t)beg, before_full.begin() + (std::ptrdiff_t)end);
            std::vector<long int> b(mydata.sorted_idx.begin() + (std::ptrdiff_t)beg, mydata.sorted_idx.begin() + (std::ptrdiff_t)end);
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            if (a != b)
                REPORT_ERROR("RELION_E2_GRAD_BUCKET=2 self-check failed: active slice multiset changed");
        };
        if (sort_h1) verifySliceMultiset(0, active_end_h1);
        if (sort_h2 && nr_half2 > 1) verifySliceMultiset(nr_half1, active_end_h2);

        for (size_t i = 0; i < N; i++)
        {
            const bool in_h1 = sort_h1 && (i < active_end_h1);
            const bool in_h2 = sort_h2 && (nr_half2 > 1) && (i >= nr_half1 && i < active_end_h2);
            if (!in_h1 && !in_h2 && mydata.sorted_idx[i] != before_full[i])
                REPORT_ERROR("RELION_E2_GRAD_BUCKET=2 self-check failed: sorted_idx modified outside active slice");
        }
    }
    return true;
#else
    (void)h1_override;
    (void)h2_override;
    return false;
#endif
}
