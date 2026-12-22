/*
#undef ALTCPU
#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/cuda_kernels/BP.cuh"
#elif _HIP_ENABLED
#include <hip/hip_runtime.h>
#include "src/acc/hip/hip_settings.h"
#include "src/acc/hip/hip_kernels/BP.h"
#endif
#include "src/macros.h"
#include "src/error.h"
*/
#ifdef _CUDA_ENABLED
	using deviceStream_t = cudaStream_t;
#include <cstdint>
#include "src/acc/acc_kernel_impl_select.h"
#include "src/acc/cuda/architecture_policy.h"
#include "src/acc/cuda/cuda_kernels/i86_shift_table.cuh"
#ifndef ACC_DOUBLE_PRECISION
#include "src/acc/cuda/cuda_kernels/diff2_coarse_tiled.cuh"
#include "src/acc/cuda/i93_act.cuh"
#include "src/acc/cuda/cuda_kernels/d9_sums_z.cuh"
#include "src/acc/cuda/d10_sparse_cand.cuh"
#include "src/acc/cuda/cuda_kernels/bp8_2d.cuh"
#endif
#elif _HIP_ENABLED
	using deviceStream_t = hipStream_t;
#elif _SYCL_ENABLED
	#include "src/acc/sycl/sycl_virtual_dev.h"
	using deviceStream_t = virtualSYCL*;
#else
	using deviceStream_t = float;
#endif

long int makeJobsForDiff2Fine(
		OptimisationParamters &op,  SamplingParameters &sp,
		long int orientation_num, long int translation_num,
		ProjectionParams &FineProjectionData,
		std::vector< long unsigned > &iover_transes,
		std::vector< long unsigned > &ihiddens,
		long int nr_over_orient, long int nr_over_trans,
		IndexedDataArray &FPW, // FPW=FinePassWeights
		IndexedDataArrayMask &dataMask,
		int chunk,
		size_t start_offset,
		bool grouped)
{
	long unsigned w_base = dataMask.firstPos, w(0), k(0);
	// be on the safe side with the jobArrays: make them as large as they could possibly be
	// (this will be reduced at exit of this function)
	// I61 fix (adapted from genisvalentin/relion): +1 prevents off-by-one heap write
	// when orientation_num * translation_num == 1 and the trailing sentinel job is recorded.
	dataMask.setNumberOfJobs(orientation_num*translation_num + 1);
	dataMask.setNumberOfWeights(orientation_num*translation_num);
	dataMask.jobOrigin.freeHostIfSet();
	dataMask.jobExtent.freeHostIfSet();
	dataMask.jobOrigin.hostAlloc();
	dataMask.jobExtent.hostAlloc();

	dataMask.jobOrigin[k]=0;
	for (long unsigned i = 0; i < orientation_num; i++)
	{
		dataMask.jobExtent[k]=0;
		long int tk=0;
		long int iover_rot = FineProjectionData.iover_rots[start_offset + i];
		const long int iorientclass_i = FineProjectionData.iorientclasses[start_offset + i];
		const long int rot_id_i = iorientclass_i % (sp.nr_dir * sp.nr_psi);
		const long int ihidden_base = iorientclass_i * sp.nr_trans;
		for (long unsigned j = 0; j < translation_num; j++)
		{
			long int iover_trans = iover_transes[j];
			long int ihidden = ihidden_base + ihiddens[j];

			if(DIRECT_A1D_ELEM(op.Mcoarse_significant, ihidden)==1)
			{
				FPW.rot_id[w_base+w] = rot_id_i; 	// where to look for priors etc
				FPW.rot_idx[w_base+w] = i;					// which rot for this significant task
				FPW.trans_idx[w_base+w] = j;					// which trans       - || -
				FPW.ihidden_overs[w_base+w]= (ihidden * nr_over_orient + iover_rot) * nr_over_trans + iover_trans;

				if(tk>=chunk)
				{
					tk=0;             // reset counter
					k++;              // use new element
					dataMask.jobOrigin[k]=w;
					dataMask.jobExtent[k]=0;   // prepare next element for ++ incrementing
				}
				tk++;                 		   // increment limit-checker
				dataMask.jobExtent[k]++;       // increment number of transes this job
				w++;
			}
			else if(tk!=0 && !grouped) // start a new one with the same rotidx - we expect transes to be sequential.
			{                          // (H13-FD3 grouped jobs carry per-entry translation indices: no split)
				tk=0;             // reset counter
				k++;              // use new element
				dataMask.jobOrigin[k]=w;
				dataMask.jobExtent[k]=0;   // prepare next element for ++ incrementing
			}
		}
		if(tk>0) // use new element (if tk==0) then we are currently on an element with no signif, so we should continue using this element
		{
			k++;
			dataMask.jobOrigin[k]=w;
			dataMask.jobExtent[k]=0;
		}
	}
	if(dataMask.jobExtent[k]!=0) // if we started putting somehting in last element, then the count is one higher than the index
		k+=1;

	dataMask.setNumberOfJobs(k);
	dataMask.setNumberOfWeights(w);
//	if(dataMask.weightNum>0)
//	{
//		dataMask.jobOrigin.device_alloc();
//		dataMask.jobExtent.device_alloc();
//	}
	return(w);
}

#ifdef _CUDA_ENABLED
// I82 (adapted from genisvalentin/relion): for short translation rows (nr_trans <= 64),
// decode the coarse mask once for all consecutive oversampled orientations of the same parent
// and consume set bits in increasing order. Preserves Neon's zero-copy start_offset.
size_t makeJobsForDiff2FineRuns(const OptimisationParamters &op, const SamplingParameters &sp,
		size_t rows, size_t translation_num, const ProjectionParams &projection,
		size_t nr_over_orient, size_t nr_over_trans, IndexedDataArray &fpw,
		IndexedDataArrayMask &mask, size_t chunk, size_t start_offset, bool grouped)
{
	mask.setNumberOfJobs(rows * translation_num + 1);
	mask.jobOrigin.freeHostIfSet();
	mask.jobExtent.freeHostIfSet();
	mask.jobOrigin.hostAlloc();
	mask.jobExtent.hostAlloc();
	auto *origin = mask.jobOrigin.getHostPtr(), *extent = mask.jobExtent.getHostPtr();
	auto *rid = fpw.rot_id.getHostPtr() + mask.firstPos;
	auto *rot = fpw.rot_idx.getHostPtr() + mask.firstPos;
	auto *trans = fpw.trans_idx.getHostPtr() + mask.firstPos;
	auto *hidden = fpw.ihidden_overs.getHostPtr() + mask.firstPos;
	const size_t children = sp.nr_oversampled_trans;
	const size_t orientations_per_class = size_t(sp.nr_dir) * sp.nr_psi;
	size_t jobs = 0, weights = 0, parent = 0, rid_value = 0;
	uint64_t significant = 0;
	for (size_t i = 0; i < rows; ++i)
	{
		const size_t current = projection.iorientclasses[start_offset + i];
		if (i == 0 || current != parent)
		{
			parent = current;
			rid_value = parent % orientations_per_class;
			significant = 0;
			const bool *row = op.Mcoarse_significant.data + parent * sp.nr_trans;
			for (size_t t = 0; t < size_t(sp.nr_trans); ++t)
				significant |= uint64_t(row[t]) << t;
		}

		const size_t over_rot = projection.iover_rots[start_offset + i];
		size_t room = 0, previous = 0;
		for (uint64_t bits = significant; bits; bits &= bits - 1)
		{
			const size_t t = __builtin_ctzll(bits);
			if (!grouped && t != previous + 1)
				room = 0;
			previous = t;
			const size_t trans_base = t * children;
			const size_t hidden_base = ((parent * sp.nr_trans + t) * nr_over_orient + over_rot) * nr_over_trans;
			for (size_t child = 0; child < children;)
			{
				if (room == 0)
				{
					origin[jobs] = weights;
					extent[jobs++] = 0;
					room = chunk;
				}
				const size_t take = std::min(room, children - child);
				room -= take;
				extent[jobs - 1] += take;
				const size_t end = child + take;
				for (; child < end; ++child, ++weights)
				{
					rid[weights] = rid_value;
					rot[weights] = i;
					trans[weights] = trans_base + child;
					hidden[weights] = hidden_base + child;
				}
			}
		}
	}
	mask.setNumberOfJobs(jobs);
	mask.setNumberOfWeights(weights);
	return weights;
}

#ifndef ACC_DOUBLE_PRECISION
// Wave 14C (D10): Emit fine-pass jobs directly from sorted sparse significant (iorientclass, itrans) pairs,
// without allocating or reading dense op.Mcoarse_significant. Preserves exact FD3 / I61 / H13-S4 layout.
size_t d10MakeJobsForDiff2FineSparse(
		const std::vector<d10cand::CandPair> &sig_pairs,
		const SamplingParameters &sp,
		size_t rows, size_t translation_num, const ProjectionParams &projection,
		size_t nr_over_orient, size_t nr_over_trans, IndexedDataArray &fpw,
		IndexedDataArrayMask &mask, size_t chunk, size_t start_offset, bool grouped)
{
	const size_t max_jobs_tight = std::min<size_t>(
			rows * translation_num + 1,
			sig_pairs.size() * std::max<size_t>(1, nr_over_orient) * std::max<size_t>(1, sp.nr_oversampled_trans) + 1);
	mask.setNumberOfJobs(max_jobs_tight);
	mask.jobOrigin.freeHostIfSet();
	mask.jobExtent.freeHostIfSet();
	mask.jobOrigin.hostAlloc();
	mask.jobExtent.hostAlloc();
	auto *origin = mask.jobOrigin.getHostPtr(), *extent = mask.jobExtent.getHostPtr();
	auto *rid = fpw.rot_id.getHostPtr() + mask.firstPos;
	auto *rot = fpw.rot_idx.getHostPtr() + mask.firstPos;
	auto *trans = fpw.trans_idx.getHostPtr() + mask.firstPos;
	auto *hidden = fpw.ihidden_overs.getHostPtr() + mask.firstPos;
	const size_t children = sp.nr_oversampled_trans;
	const size_t orientations_per_class = size_t(sp.nr_dir) * sp.nr_psi;
	size_t jobs = 0, weights = 0, parent = 0, rid_value = 0;
	size_t p_lo = 0, p_hi = 0, scan = 0;
	const size_t n_pairs = sig_pairs.size();
	for (size_t i = 0; i < rows; ++i)
	{
		const size_t current = projection.iorientclasses[start_offset + i];
		if (i == 0 || current != parent)
		{
			parent = current;
			rid_value = parent % orientations_per_class;
			while (scan < n_pairs && (size_t)sig_pairs[scan].iorientclass < parent)
				++scan;
			p_lo = scan;
			p_hi = scan;
			while (p_hi < n_pairs && (size_t)sig_pairs[p_hi].iorientclass == parent)
				++p_hi;
		}
		const size_t over_rot = projection.iover_rots[start_offset + i];
		size_t room = 0, previous = 0;
		for (size_t k = p_lo; k < p_hi; ++k)
		{
			const size_t t = (size_t)sig_pairs[k].itrans;
			if (!grouped && (k == p_lo || t != previous + 1))
				room = 0;
			previous = t;
			const size_t trans_base = t * children;
			const size_t hidden_base = ((parent * sp.nr_trans + t) * nr_over_orient + over_rot) * nr_over_trans;
			for (size_t child = 0; child < children;)
			{
				if (room == 0)
				{
					origin[jobs] = weights;
					extent[jobs++] = 0;
					room = chunk;
				}
				const size_t take = std::min(room, children - child);
				room -= take;
				extent[jobs - 1] += take;
				const size_t end = child + take;
				for (; child < end; ++child, ++weights)
				{
					rid[weights] = rid_value;
					rot[weights] = i;
					trans[weights] = trans_base + child;
					hidden[weights] = hidden_base + child;
				}
			}
		}
	}
	mask.setNumberOfJobs(jobs);
	mask.setNumberOfWeights(weights);
	return weights;
}

long unsigned d10GenerateProjectionSetupFineSparse(
		const std::vector<d10cand::CandPair> &sig_pairs,
		OptimisationParamters &op,
		SamplingParameters &sp,
		MlOptimiser *baseMLO,
		ProjectionParams &ProjectionData)
{
	std::vector<RFLOAT> oversampled_rot, oversampled_tilt, oversampled_psi;
	const size_t orientations_per_class = (size_t)sp.nr_dir * (size_t)sp.nr_psi;
	long unsigned total_oris = 0;
	for (unsigned long c = sp.iclass_min; c <= sp.iclass_max; c++)
	{
		ProjectionData.class_entries[c] = 0;
		ProjectionData.orientation_num[c] = 0;
		ProjectionData.class_idx[c] = 0;
	}

	size_t idx = 0;
	const size_t n_pairs = sig_pairs.size();
	for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
	{
		if (iclass > 0)
			ProjectionData.class_idx[iclass] = ProjectionData.rots.size();
		long unsigned class_oris = 0;
		const size_t c_lo = (size_t)iclass * orientations_per_class;
		const size_t c_hi = c_lo + orientations_per_class;
		while (idx < n_pairs && (size_t)sig_pairs[idx].iorientclass < c_lo)
			idx++;
		while (idx < n_pairs && (size_t)sig_pairs[idx].iorientclass < c_hi)
		{
			const size_t ioc = (size_t)sig_pairs[idx].iorientclass;
			while (idx < n_pairs && (size_t)sig_pairs[idx].iorientclass == ioc)
				idx++;
			const size_t iorient = ioc - c_lo;
			const long int idir = (long int)sp.idir_min + (long int)(iorient / (size_t)sp.nr_psi);
			const long int ipsi = (long int)sp.ipsi_min + (long int)(iorient % (size_t)sp.nr_psi);
			baseMLO->sampling.getOrientations(idir, ipsi, sp.current_oversampling,
					oversampled_rot, oversampled_tilt, oversampled_psi,
					op.pointer_dir_nonzeroprior, op.directions_prior,
					op.pointer_psi_nonzeroprior, op.psi_prior);
			for (long int iover_rot = 0; iover_rot < sp.nr_oversampled_rot; iover_rot++)
			{
				ProjectionData.pushBackAll((long unsigned)iclass,
						oversampled_rot[iover_rot],
						oversampled_tilt[iover_rot],
						oversampled_psi[iover_rot],
						(long unsigned)ioc,
						iover_rot);
				class_oris++;
			}
		}
		ProjectionData.orientation_num[iclass] = class_oris;
		total_oris += class_oris;
	}
	ProjectionData.orientationNumAllClasses = total_oris;
	return total_oris;
}
#endif
#endif

long int  makeJobsForCollect(IndexedDataArray &FPW,
    IndexedDataArrayMask &dataMask, unsigned long NewJobNum) // FPW=FinePassWeights
{
	// reset the old (diff2Fine) job-definitions
//	dataMask.jobOrigin.free_host();
//    dataMask.jobOrigin.free_device();
//    dataMask.jobExtent.free_host();
//    dataMask.jobExtent.free_device();
    dataMask.setNumberOfJobs(NewJobNum);
//    dataMask.jobOrigin.hostAlloc();
//    dataMask.jobExtent.hostAlloc();

	long int jobid=0;
	dataMask.jobOrigin[jobid]=0;
	dataMask.jobExtent[jobid]=1;
    long int crot =FPW.rot_idx[jobid]; // set current rot
	for(long int n=1; n<FPW.rot_idx.getSize(); n++)
	{
        if(FPW.rot_idx[n]==crot)
		{
            dataMask.jobExtent[jobid]++;
		}
		else
		{
			jobid++;
            dataMask.jobExtent[jobid]=1;
			dataMask.jobOrigin[jobid]=n;
			crot=FPW.rot_idx[n];
		}
	}
	dataMask.setNumberOfJobs(jobid+1); // because max index is one less than size
//	dataMask.jobOrigin.putOnDevice();
//	dataMask.jobExtent.putOnDevice();

	return (jobid+1);
}

/*
 * Maps weights to a decoupled indexing of translations and orientations
 */
void mapWeights(
		unsigned long orientation_start,
		XFLOAT *mapped_weights,
		unsigned long orientation_num,
		unsigned long idxArr_start,
		unsigned long idxArr_end,
		unsigned long translation_num,
		XFLOAT *weights,
		long unsigned *rot_idx,
		long unsigned *trans_idx,
		unsigned long current_oversampling)
{

	for (long unsigned i = 0; i < orientation_num*translation_num; i++)
		mapped_weights[i] = std::numeric_limits<XFLOAT>::lowest();

	for (long unsigned i = idxArr_start; i < idxArr_end; i++)
		mapped_weights[ (rot_idx[i]-orientation_start) * translation_num + trans_idx[i] ]= weights[i];
}

void buildCorrImage(MlOptimiser *baseMLO,
		OptimisationParamters &op,
		AccPtr<XFLOAT> &corr_img,
		int img_id,
		long int group_id)
{

	// CC or not
	if((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc)
		for(size_t i = 0; i < corr_img.getSize(); i++)
			corr_img[i] = 1. / (op.local_sqrtXi2[img_id]*op.local_sqrtXi2[img_id]);
	else
		for(size_t i = 0; i < corr_img.getSize(); i++)
			corr_img[i] = *(op.local_Minvsigma2.data + i );

	// ctf-correction or not ( NOTE this is not were the difference metric is ctf-corrected, but
	// rather where we apply the additional correction to make the GPU-specific arithmetic equal
	// to the CPU method)
	if (baseMLO->do_ctf_correction)
	{
		if (baseMLO->refs_are_ctf_corrected)
			for(size_t i = 0; i < corr_img.getSize(); i++)
				corr_img[i] *= DIRECT_MULTIDIM_ELEM(op.local_Fctf[img_id], i)*DIRECT_MULTIDIM_ELEM(op.local_Fctf[img_id], i);
	}

	// scale-correction or not ( NOTE this is not were the difference metric is scale-corrected, but
	// rather where we apply the additional correction to make the GPU-specific arithmetic equal
	// to the CPU method)
	XFLOAT myscale = baseMLO->mymodel.scale_correction[group_id];
	if (baseMLO->do_scale_correction)
		for(size_t i = 0; i < corr_img.getSize(); i++)
			corr_img[i] *= myscale * myscale;
}

void generateEulerMatrices(
		ProjectionParams &ProjectionData,
		size_t start,
		size_t end,
		XFLOAT *eulers,
		bool inverse,
		Matrix2D<RFLOAT> &L,
		Matrix2D<RFLOAT> &R)
{
	if (start >= end)
		return;

	static const bool d4_euler_fast = []() {
		const char *e = std::getenv("RELION_EULER_FAST");
		return !(e && *e && std::atoi(e) == 0);
	}();

	const bool doL = (L.mdimx == 3 && L.mdimy == 3);
	const bool doR = (R.mdimx == 3 && R.mdimy == 3);

	if (d4_euler_fast)
	{
		// Wave 14A (D4c, adapted from moritztng/tt-cryo relion5-euler-fast):
		// Reuse sincos(rot)/sincos(tilt) across consecutive psi samples sharing (rot, tilt)
		// and use stack 3x3 double arithmetic (no Matrix2D heap temporaries), keeping exact inverse.
		RFLOAT l00 = 0, l01 = 0, l02 = 0, l10 = 0, l11 = 0, l12 = 0, l20 = 0, l21 = 0, l22 = 0;
		RFLOAT r00 = 0, r01 = 0, r02 = 0, r10 = 0, r11 = 0, r12 = 0, r20 = 0, r21 = 0, r22 = 0;
		if (doL)
		{
			l00 = L(0, 0); l01 = L(0, 1); l02 = L(0, 2);
			l10 = L(1, 0); l11 = L(1, 1); l12 = L(1, 2);
			l20 = L(2, 0); l21 = L(2, 1); l22 = L(2, 2);
		}
		if (doR)
		{
			r00 = R(0, 0); r01 = R(0, 1); r02 = R(0, 2);
			r10 = R(1, 0); r11 = R(1, 1); r12 = R(1, 2);
			r20 = R(2, 0); r21 = R(2, 1); r22 = R(2, 2);
		}

		const RFLOAT *rots = ProjectionData.rots.data();
		const RFLOAT *tilts = ProjectionData.tilts.data();
		const RFLOAT *psis = ProjectionData.psis.data();

		RFLOAT prev_rot = 0, prev_tilt = 0;
		RFLOAT ca = 0, sa = 0, cb = 0, sb = 0;
		RFLOAT cc = 0, cs = 0, sc = 0, ss = 0;

		for (size_t idx = start, out = 0; idx < end; idx++, out++)
		{
			const RFLOAT rot_deg = rots[idx];
			const RFLOAT tilt_deg = tilts[idx];
			if (idx == start || rot_deg != prev_rot || tilt_deg != prev_tilt)
			{
				prev_rot = rot_deg;
				prev_tilt = tilt_deg;
				const RFLOAT alpha = DEG2RAD(rot_deg);
				const RFLOAT beta  = DEG2RAD(tilt_deg);
#ifdef RELION_SINGLE_PRECISION
				sincosf(alpha, &sa, &ca);
				sincosf(beta,  &sb, &cb);
#else
				sincos(alpha, &sa, &ca);
				sincos(beta,  &sb, &cb);
#endif
				cc = cb * ca;
				cs = cb * sa;
				sc = sb * ca;
				ss = sb * sa;
			}

			const RFLOAT gamma = DEG2RAD(psis[idx]);
			RFLOAT cg, sg;
#ifdef RELION_SINGLE_PRECISION
			sincosf(gamma, &sg, &cg);
#else
			sincos(gamma, &sg, &cg);
#endif

			RFLOAT a00 =  cg * cc - sg * sa;
			RFLOAT a01 =  cg * cs + sg * ca;
			RFLOAT a02 = -cg * sb;
			RFLOAT a10 = -sg * cc - cg * sa;
			RFLOAT a11 = -sg * cs + cg * ca;
			RFLOAT a12 =  sg * sb;
			RFLOAT a20 = sc;
			RFLOAT a21 = ss;
			RFLOAT a22 = cb;

			if (doL)
			{
				const RFLOAT b00 = l00 * a00 + l01 * a10 + l02 * a20;
				const RFLOAT b01 = l00 * a01 + l01 * a11 + l02 * a21;
				const RFLOAT b02 = l00 * a02 + l01 * a12 + l02 * a22;
				const RFLOAT b10 = l10 * a00 + l11 * a10 + l12 * a20;
				const RFLOAT b11 = l10 * a01 + l11 * a11 + l12 * a21;
				const RFLOAT b12 = l10 * a02 + l11 * a12 + l12 * a22;
				const RFLOAT b20 = l20 * a00 + l21 * a10 + l22 * a20;
				const RFLOAT b21 = l20 * a01 + l21 * a11 + l22 * a21;
				const RFLOAT b22 = l20 * a02 + l21 * a12 + l22 * a22;
				a00 = b00; a01 = b01; a02 = b02;
				a10 = b10; a11 = b11; a12 = b12;
				a20 = b20; a21 = b21; a22 = b22;
			}

			if (doR)
			{
				const RFLOAT b00 = a00 * r00 + a01 * r10 + a02 * r20;
				const RFLOAT b01 = a00 * r01 + a01 * r11 + a02 * r21;
				const RFLOAT b02 = a00 * r02 + a01 * r12 + a02 * r22;
				const RFLOAT b10 = a10 * r00 + a11 * r10 + a12 * r20;
				const RFLOAT b11 = a10 * r01 + a11 * r11 + a12 * r21;
				const RFLOAT b12 = a10 * r02 + a11 * r12 + a12 * r22;
				const RFLOAT b20 = a20 * r00 + a21 * r10 + a22 * r20;
				const RFLOAT b21 = a20 * r01 + a21 * r11 + a22 * r21;
				const RFLOAT b22 = a20 * r02 + a21 * r12 + a22 * r22;
				a00 = b00; a01 = b01; a02 = b02;
				a10 = b10; a11 = b11; a12 = b12;
				a20 = b20; a21 = b21; a22 = b22;
			}

			XFLOAT *dst = eulers + 9 * out;
			if (inverse)
			{
				if (doL)
				{
					const RFLOAT c00 = a11 * a22 - a12 * a21;
					const RFLOAT c01 = a12 * a20 - a10 * a22;
					const RFLOAT c02 = a10 * a21 - a11 * a20;
					const RFLOAT det = a00 * c00 + a01 * c01 + a02 * c02;
					const RFLOAT inv_det = (RFLOAT)1.0 / det;
					dst[0] = (XFLOAT)(c00 * inv_det);
					dst[1] = (XFLOAT)((a02 * a21 - a01 * a22) * inv_det);
					dst[2] = (XFLOAT)((a01 * a12 - a02 * a11) * inv_det);
					dst[3] = (XFLOAT)(c01 * inv_det);
					dst[4] = (XFLOAT)((a00 * a22 - a02 * a20) * inv_det);
					dst[5] = (XFLOAT)((a02 * a10 - a00 * a12) * inv_det);
					dst[6] = (XFLOAT)(c02 * inv_det);
					dst[7] = (XFLOAT)((a01 * a20 - a00 * a21) * inv_det);
					dst[8] = (XFLOAT)((a00 * a11 - a01 * a10) * inv_det);
				}
				else
				{
					dst[0] = (XFLOAT)a00; dst[1] = (XFLOAT)a10; dst[2] = (XFLOAT)a20;
					dst[3] = (XFLOAT)a01; dst[4] = (XFLOAT)a11; dst[5] = (XFLOAT)a21;
					dst[6] = (XFLOAT)a02; dst[7] = (XFLOAT)a12; dst[8] = (XFLOAT)a22;
				}
			}
			else
			{
				dst[0] = (XFLOAT)a00; dst[1] = (XFLOAT)a01; dst[2] = (XFLOAT)a02;
				dst[3] = (XFLOAT)a10; dst[4] = (XFLOAT)a11; dst[5] = (XFLOAT)a12;
				dst[6] = (XFLOAT)a20; dst[7] = (XFLOAT)a21; dst[8] = (XFLOAT)a22;
			}
		}
		return;
	}

	RFLOAT alpha, beta, gamma;
    RFLOAT ca, sa, cb, sb, cg, sg;
    RFLOAT cc, cs, sc, ss;

    Matrix2D<RFLOAT> A(3,3);

	for (size_t idx = start, out = 0; idx < end; idx++, out++)
	{
	    alpha = DEG2RAD(ProjectionData.rots[idx]);
	    beta  = DEG2RAD(ProjectionData.tilts[idx]);
	    gamma = DEG2RAD(ProjectionData.psis[idx]);

#ifdef RELION_SINGLE_PRECISION
	    sincosf(alpha, &sa, &ca);
	    sincosf(beta,  &sb, &cb);
	    sincosf(gamma, &sg, &cg);
#else
	    sincos(alpha, &sa, &ca);
	    sincos(beta,  &sb, &cb);
	    sincos(gamma, &sg, &cg);
#endif

	    cc = cb * ca;
	    cs = cb * sa;
	    sc = sb * ca;
	    ss = sb * sa;

	    A(0, 0) =  cg * cc - sg * sa;
	    A(0, 1) =  cg * cs + sg * ca;
	    A(0, 2) = -cg * sb;
	    A(1, 0) = -sg * cc - cg * sa;
	    A(1, 1) = -sg * cs + cg * ca;
	    A(1, 2) = sg * sb;
	    A(2, 0) = sc;
	    A(2, 1) = ss;
	    A(2, 2) = cb;

		if (doL)
			A = L * A;

		if (doR)
			A = A * R;

		if (inverse)
		{
			if (doL)
			{
				A = A.inv();
			}
			else
			{
				// Pure rotation matrix: inverse == transpose
				eulers[9 * out + 0] = (XFLOAT)A(0, 0);
				eulers[9 * out + 1] = (XFLOAT)A(1, 0);
				eulers[9 * out + 2] = (XFLOAT)A(2, 0);
				eulers[9 * out + 3] = (XFLOAT)A(0, 1);
				eulers[9 * out + 4] = (XFLOAT)A(1, 1);
				eulers[9 * out + 5] = (XFLOAT)A(2, 1);
				eulers[9 * out + 6] = (XFLOAT)A(0, 2);
				eulers[9 * out + 7] = (XFLOAT)A(1, 2);
				eulers[9 * out + 8] = (XFLOAT)A(2, 2);
				continue;
			}
		}

		for (int m = 0; m < 3; m ++)
			for (int n = 0; n < 3; n ++)
				eulers[9 * out + (m*3 + n)] = (XFLOAT)A(m, n);
	}
}

void generateEulerMatrices(
		ProjectionParams &ProjectionData,
		XFLOAT *eulers,
		bool inverse,
		Matrix2D<RFLOAT> &L,
		Matrix2D<RFLOAT> &R)
{
	generateEulerMatrices(ProjectionData, 0, ProjectionData.rots.size(), eulers, inverse, L, R);
}


long unsigned generateProjectionSetupFine(
		OptimisationParamters &op,
		SamplingParameters &sp,
		MlOptimiser *baseMLO,
		unsigned iclass,
		ProjectionParams &ProjectionData)
// FIXME : For coarse iteration this is **SLOW**    HERE ARE SOME NOTES FOR PARALLELIZING IT (GPU OFFLOAD):
/*
 *    Since it is based on push_back, parallelizing sould be fine given som atomic opreation appends,
 *    what takes time is looping through all this. The job-splitting in collect2jobs-preproccesing and
 *    divideOrientationsIntoBlockjobs() relies on chunks of shared orientations being adjacent in
 *    ProjectionData.rot_id (and thus also .rot_idx), but does not care which order those chunks appear
 *    in. So as long as a parallelilsm and "atomic push_back" is organised to use an orientation as a
 *    minimum unit, the job-splitting should be fine with the output.
 */
{
	//Local variables
	std::vector< RFLOAT > oversampled_rot, oversampled_tilt, oversampled_psi;
	long int orientation_num = 0;

	for (long int idir = sp.idir_min, iorient = 0; idir <= sp.idir_max; idir++)
	{
		for (long int ipsi = sp.ipsi_min; ipsi <= sp.ipsi_max; ipsi++, iorient++)
		{
			long int iorientclass = iclass * sp.nr_dir * sp.nr_psi + iorient;

			if (baseMLO->isSignificantAnyImageAnyTranslation(iorientclass, sp.itrans_min, sp.itrans_max, op.Mcoarse_significant))
			{
				// Now get the oversampled (rot, tilt, psi) triplets
				// This will be only the original (rot,tilt,psi) triplet in the first pass (sp.current_oversampling==0)
				baseMLO->sampling.getOrientations(idir, ipsi, sp.current_oversampling, oversampled_rot, oversampled_tilt, oversampled_psi,
						op.pointer_dir_nonzeroprior, op.directions_prior, op.pointer_psi_nonzeroprior, op.psi_prior);

				// Loop over all oversampled orientations (only a single one in the first pass)
				for (long int iover_rot = 0; iover_rot < sp.nr_oversampled_rot; iover_rot++)
				{
					ProjectionData.pushBackAll(	(long unsigned)iclass,
												oversampled_rot[iover_rot],
											    oversampled_tilt[iover_rot],
											    oversampled_psi[iover_rot],
											    iorientclass,
											    iover_rot 					);
					orientation_num ++;
				}
			}
		}
	}
	ProjectionData.orientation_num[iclass]=orientation_num;
	return orientation_num;
}

void runWavgKernel(
		AccProjectorKernel &projector,
		XFLOAT *eulers,
		XFLOAT *Fimg_real,
		XFLOAT *Fimg_imag,
		XFLOAT *trans_x,
		XFLOAT *trans_y,
		XFLOAT *trans_z,
		XFLOAT *sorted_weights,
		XFLOAT *ctfs,
		XFLOAT *wdiff2s_parts,
		XFLOAT *wdiff2s_AA,
		XFLOAT *wdiff2s_XA,
		OptimisationParamters &op,
		long unsigned orientation_num,
		long unsigned translation_num,
		unsigned long image_size,
		int img_id,
		int group_id,
		int exp_iclass,
		XFLOAT part_scale,
		bool refs_are_ctf_corrected,
		bool ctf_premultiplied,
		bool data_is_3D,
		deviceStream_t stream,
		const unsigned *act_list,
		unsigned act_n)
{
	//cudaFuncSetCacheConfig(cuda_kernel_wavg_fast, cudaFuncCachePreferShared);

#ifdef _CUDA_ENABLED
	// Wave 2B (I93-P1-3D): 3D active-voxel sphere compaction for Mode B (data_is_3D == true)
	if (data_is_3D && act_list != nullptr && act_n > 0 && tomoRefineOptMode() > 0 && orientation_num > 0)
	{
		if (tomoRefineOptMode() == 2)
		{
			static std::atomic<unsigned long long> wavg3d_chk_ctr{0};
			const unsigned long long cidx = wavg3d_chk_ctr.fetch_add(1, std::memory_order_relaxed);
			if (cidx < 8ULL || (cidx & 31ULL) == 0ULL)
			{
				const bool do_scale = (wdiff2s_AA != NULL && wdiff2s_XA != NULL);
				const size_t nbytes = (size_t)image_size * sizeof(XFLOAT);
				XFLOAT *gp = nullptr, *rp = nullptr, *gaa = nullptr, *raa = nullptr, *gxa = nullptr, *rxa = nullptr;
				const bool alloc_ok =
					cudaMalloc(&gp, nbytes) == cudaSuccess && cudaMalloc(&rp, nbytes) == cudaSuccess &&
					(!do_scale || (cudaMalloc(&gaa, nbytes) == cudaSuccess && cudaMalloc(&raa, nbytes) == cudaSuccess &&
					               cudaMalloc(&gxa, nbytes) == cudaSuccess && cudaMalloc(&rxa, nbytes) == cudaSuccess));
				if (alloc_ok)
				{
					cudaMemsetAsync(gp, 0, nbytes, stream); cudaMemsetAsync(rp, 0, nbytes, stream);
					if (do_scale)
					{
						cudaMemsetAsync(gaa, 0, nbytes, stream); cudaMemsetAsync(raa, 0, nbytes, stream);
						cudaMemsetAsync(gxa, 0, nbytes, stream); cudaMemsetAsync(rxa, 0, nbytes, stream);
					}
					if (refs_are_ctf_corrected)
					{
						cuda_kernel_wavg<true,true,true,WAVG_BLOCK_SIZE_DATA3D><<<(unsigned)orientation_num,WAVG_BLOCK_SIZE_DATA3D,0,stream>>>(
							eulers, projector, (unsigned)image_size, orientation_num, Fimg_real, Fimg_imag,
							trans_x, trans_y, trans_z, sorted_weights, ctfs, gp, gaa, gxa,
							translation_num, (XFLOAT)op.sum_weight, (XFLOAT)op.significant_weight, part_scale,
							act_list, act_n);
						cuda_kernel_wavg<true,true,true,WAVG_BLOCK_SIZE_DATA3D><<<(unsigned)orientation_num,WAVG_BLOCK_SIZE_DATA3D,0,stream>>>(
							eulers, projector, (unsigned)image_size, orientation_num, Fimg_real, Fimg_imag,
							trans_x, trans_y, trans_z, sorted_weights, ctfs, rp, raa, rxa,
							translation_num, (XFLOAT)op.sum_weight, (XFLOAT)op.significant_weight, part_scale);
					}
					else
					{
						cuda_kernel_wavg<false,true,true,WAVG_BLOCK_SIZE_DATA3D><<<(unsigned)orientation_num,WAVG_BLOCK_SIZE_DATA3D,0,stream>>>(
							eulers, projector, (unsigned)image_size, orientation_num, Fimg_real, Fimg_imag,
							trans_x, trans_y, trans_z, sorted_weights, ctfs, gp, gaa, gxa,
							translation_num, (XFLOAT)op.sum_weight, (XFLOAT)op.significant_weight, part_scale,
							act_list, act_n);
						cuda_kernel_wavg<false,true,true,WAVG_BLOCK_SIZE_DATA3D><<<(unsigned)orientation_num,WAVG_BLOCK_SIZE_DATA3D,0,stream>>>(
							eulers, projector, (unsigned)image_size, orientation_num, Fimg_real, Fimg_imag,
							trans_x, trans_y, trans_z, sorted_weights, ctfs, rp, raa, rxa,
							translation_num, (XFLOAT)op.sum_weight, (XFLOAT)op.significant_weight, part_scale);
					}
					std::vector<unsigned> h_act(act_n);
					std::vector<XFLOAT> hgp(image_size), hrp(image_size), hgaa, hraa, hgxa, hrxa;
					cudaMemcpyAsync(h_act.data(), act_list, (size_t)act_n * sizeof(unsigned), cudaMemcpyDeviceToHost, stream);
					cudaMemcpyAsync(hgp.data(), gp, nbytes, cudaMemcpyDeviceToHost, stream);
					cudaMemcpyAsync(hrp.data(), rp, nbytes, cudaMemcpyDeviceToHost, stream);
					if (do_scale)
					{
						hgaa.resize(image_size); hraa.resize(image_size);
						hgxa.resize(image_size); hrxa.resize(image_size);
						cudaMemcpyAsync(hgaa.data(), gaa, nbytes, cudaMemcpyDeviceToHost, stream);
						cudaMemcpyAsync(hraa.data(), raa, nbytes, cudaMemcpyDeviceToHost, stream);
						cudaMemcpyAsync(hgxa.data(), gxa, nbytes, cudaMemcpyDeviceToHost, stream);
						cudaMemcpyAsync(hrxa.data(), rxa, nbytes, cudaMemcpyDeviceToHost, stream);
					}
					cudaStreamSynchronize(stream);
					auto chk3d = [&](const std::vector<XFLOAT> &a, const std::vector<XFLOAT> &b, const char *tag) {
						double e2 = 0.0, r2 = 0.0;
						for (unsigned k = 0; k < act_n; k++)
						{
							const unsigned idx = h_act[k];
							const double va = (double)a[idx], vb = (double)b[idx];
							if (!std::isfinite(va) || !std::isfinite(vb))
								REPORT_ERROR(std::string("RELION_TOMO_REFINE_OPT=2 I93-P1-3D wavg non-finite on ") + tag);
							const double d = va - vb;
							e2 += d * d; r2 += vb * vb;
						}
						const double rel = (r2 > 1e-24) ? std::sqrt(e2 / r2) : std::sqrt(e2);
						if (rel > 1e-5)
							REPORT_ERROR(std::string("RELION_TOMO_REFINE_OPT=2 I93-P1-3D wavg mismatch on ") + tag + ": rel=" + std::to_string(rel));
					};
					chk3d(hgp, hrp, "wdiff2s_parts");
					if (do_scale) { chk3d(hgaa, hraa, "wdiff2s_AA"); chk3d(hgxa, hrxa, "wdiff2s_XA"); }
				}
				else
					cudaGetLastError();
				if (gp) cudaFree(gp); if (rp) cudaFree(rp);
				if (gaa) cudaFree(gaa); if (raa) cudaFree(raa);
				if (gxa) cudaFree(gxa); if (rxa) cudaFree(rxa);
			}
		}
		if (refs_are_ctf_corrected)
			cuda_kernel_wavg<true,true,true,WAVG_BLOCK_SIZE_DATA3D><<<(unsigned)orientation_num,WAVG_BLOCK_SIZE_DATA3D,0,stream>>>(
				eulers, projector, (unsigned)image_size, orientation_num, Fimg_real, Fimg_imag,
				trans_x, trans_y, trans_z, sorted_weights, ctfs, wdiff2s_parts, wdiff2s_AA, wdiff2s_XA,
				translation_num, (XFLOAT)op.sum_weight, (XFLOAT)op.significant_weight, part_scale,
				act_list, act_n);
		else
			cuda_kernel_wavg<false,true,true,WAVG_BLOCK_SIZE_DATA3D><<<(unsigned)orientation_num,WAVG_BLOCK_SIZE_DATA3D,0,stream>>>(
				eulers, projector, (unsigned)image_size, orientation_num, Fimg_real, Fimg_imag,
				trans_x, trans_y, trans_z, sorted_weights, ctfs, wdiff2s_parts, wdiff2s_AA, wdiff2s_XA,
				translation_num, (XFLOAT)op.sum_weight, (XFLOAT)op.significant_weight, part_scale,
				act_list, act_n);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		return;
	}
#endif

	if (refs_are_ctf_corrected)
	{
		if(data_is_3D)
			AccUtilities::kernel_wavg<true,true,true,WAVG_BLOCK_SIZE_DATA3D>(
				eulers,
				projector,
				image_size,
				orientation_num,
				Fimg_real,
				Fimg_imag,
				trans_x,
				trans_y,
				trans_z,
				sorted_weights,
				ctfs,
				wdiff2s_parts,
				wdiff2s_AA,
				wdiff2s_XA,
				translation_num,
				(XFLOAT) op.sum_weight,
				(XFLOAT) op.significant_weight,
				part_scale,
				stream,
				act_list,
				act_n
				);
		else if (projector.mdlZ!=0)
#if defined ALTCPU || defined _SYCL_ENABLED
			AccUtilities::kernel_wavg<true,true,false,WAVG_BLOCK_SIZE_REF3D>(
#else
			AccUtilities::kernel_wavg<true,true,false,WAVG_BLOCK_SIZE>(
#endif
				eulers,
				projector,
				image_size,
				orientation_num,
				Fimg_real,
				Fimg_imag,
				trans_x,
				trans_y,
				trans_z,
				sorted_weights,
				ctfs,
				wdiff2s_parts,
				wdiff2s_AA,
				wdiff2s_XA,
				translation_num,
				(XFLOAT) op.sum_weight,
				(XFLOAT) op.significant_weight,
				part_scale,
				stream,
				act_list,
				act_n
				);
		else
#if defined ALTCPU || defined _SYCL_ENABLED
			AccUtilities::kernel_wavg<true,false,false,WAVG_BLOCK_SIZE_2D>(
#else
			AccUtilities::kernel_wavg<true,false,false,WAVG_BLOCK_SIZE>(
#endif
				eulers,
				projector,
				image_size,
				orientation_num,
				Fimg_real,
				Fimg_imag,
				trans_x,
				trans_y,
				trans_z,
				sorted_weights,
				ctfs,
				wdiff2s_parts,
				wdiff2s_AA,
				wdiff2s_XA,
				translation_num,
				(XFLOAT) op.sum_weight,
				(XFLOAT) op.significant_weight,
				part_scale,
				stream,
				act_list,
				act_n
				);
	}
	else
	{
		if(data_is_3D)
			AccUtilities::kernel_wavg<false,true,true,WAVG_BLOCK_SIZE_DATA3D>(
				eulers,
				projector,
				image_size,
				orientation_num,
				Fimg_real,
				Fimg_imag,
				trans_x,
				trans_y,
				trans_z,
				sorted_weights,
				ctfs,
				wdiff2s_parts,
				wdiff2s_AA,
				wdiff2s_XA,
				translation_num,
				(XFLOAT) op.sum_weight,
				(XFLOAT) op.significant_weight,
				part_scale,
				stream,
				act_list,
				act_n
				);
		else if (projector.mdlZ!=0)
#if defined ALTCPU || defined _SYCL_ENABLED
			AccUtilities::kernel_wavg<false,true,false,WAVG_BLOCK_SIZE_REF3D>(
#else
			AccUtilities::kernel_wavg<false,true,false,WAVG_BLOCK_SIZE>(
#endif
				eulers,
				projector,
				image_size,
				orientation_num,
				Fimg_real,
				Fimg_imag,
				trans_x,
				trans_y,
				trans_z,
				sorted_weights,
				ctfs,
				wdiff2s_parts,
				wdiff2s_AA,
				wdiff2s_XA,
				translation_num,
				(XFLOAT) op.sum_weight,
				(XFLOAT) op.significant_weight,
				part_scale,
				stream,
				act_list,
				act_n
				);
		else
#if defined ALTCPU || defined _SYCL_ENABLED
			AccUtilities::kernel_wavg<false,false,false,WAVG_BLOCK_SIZE_2D>(
#else
			AccUtilities::kernel_wavg<false,false,false,WAVG_BLOCK_SIZE>(
#endif
				eulers,
				projector,
				image_size,
				orientation_num,
				Fimg_real,
				Fimg_imag,
				trans_x,
				trans_y,
				trans_z,
				sorted_weights,
				ctfs,
				wdiff2s_parts,
				wdiff2s_AA,
				wdiff2s_XA,
				translation_num,
				(XFLOAT) op.sum_weight,
				(XFLOAT) op.significant_weight,
				part_scale,
				stream,
				act_list,
				act_n
				);
	}
#ifdef _CUDA_ENABLED
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
#elif _HIP_ENABLED
	LAUNCH_HANDLE_ERROR(hipGetLastError());
#endif
}

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
template <typename LaunchFn>
inline void verifyBpCompactVsDense(
		const AccBackprojector &BP,
		cudaStream_t optStream,
		bool use_inner,
		const char *tag,
		LaunchFn &&launch_fn)
{
	if (!BP.isCompact() || bpCompactMode() != 2 || BP.mdlXYZ == 0 || BP.compactXYZ == 0)
		return;
	static std::atomic<unsigned long long> bp_compact_chk_ctr{0};
	const unsigned long long cidx = bp_compact_chk_ctr.fetch_add(1, std::memory_order_relaxed);
	if (!(cidx < 8ULL || (cidx & 63ULL) == 0ULL))
		return;

	size_t free_b = 0, total_b = 0;
	const size_t dense_b = BP.mdlXYZ * sizeof(XFLOAT);
	const size_t compact_b = BP.compactXYZ * sizeof(XFLOAT);
	const bool do_in = (use_inner && BP.d_inner != NULL && BP.innerR > 0 && BP.innerXYZ > 0);
	const size_t in_b = do_in ? ((size_t)BP.innerRep * BP.innerXYZ * sizeof(float4)) : 0;
	const size_t need_b = 3 * dense_b + 3 * compact_b + 2 * in_b;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || need_b >= free_b / 2)
		return;

	XFLOAT *cr = nullptr, *ci = nullptr, *cw = nullptr;
	XFLOAT *dr = nullptr, *di = nullptr, *dw = nullptr;
	float4 *cin = nullptr, *din = nullptr;
	const bool alloc_ok =
		cudaMalloc(&cr, compact_b) == cudaSuccess &&
		cudaMalloc(&ci, compact_b) == cudaSuccess &&
		cudaMalloc(&cw, compact_b) == cudaSuccess &&
		cudaMalloc(&dr, dense_b) == cudaSuccess &&
		cudaMalloc(&di, dense_b) == cudaSuccess &&
		cudaMalloc(&dw, dense_b) == cudaSuccess &&
		(in_b == 0 || (cudaMalloc(&cin, in_b) == cudaSuccess && cudaMalloc(&din, in_b) == cudaSuccess));
	if (alloc_ok)
	{
		auto free_temps = [&]() {
			if (cr) { cudaFree(cr); cr = nullptr; }
			if (ci) { cudaFree(ci); ci = nullptr; }
			if (cw) { cudaFree(cw); cw = nullptr; }
			if (dr) { cudaFree(dr); dr = nullptr; }
			if (di) { cudaFree(di); di = nullptr; }
			if (dw) { cudaFree(dw); dw = nullptr; }
			if (cin) { cudaFree(cin); cin = nullptr; }
			if (din) { cudaFree(din); din = nullptr; }
		};

		cudaError_t chk_err = cudaSuccess;
		auto acc_err = [&](cudaError_t e) { if (chk_err == cudaSuccess && e != cudaSuccess) chk_err = e; };
		acc_err(cudaMemsetAsync(cr, 0, compact_b, optStream));
		acc_err(cudaMemsetAsync(ci, 0, compact_b, optStream));
		acc_err(cudaMemsetAsync(cw, 0, compact_b, optStream));
		acc_err(cudaMemsetAsync(dr, 0, dense_b, optStream));
		acc_err(cudaMemsetAsync(di, 0, dense_b, optStream));
		acc_err(cudaMemsetAsync(dw, 0, dense_b, optStream));
		if (in_b > 0)
		{
			acc_err(cudaMemsetAsync(cin, 0, in_b, optStream));
			acc_err(cudaMemsetAsync(din, 0, in_b, optStream));
		}

		launch_fn(cr, ci, cw, cin, BP.d_compactPlanes);
		acc_err(cudaGetLastError());
		if (cin != nullptr)
		{
			e3inner::launchFlushInnerToMdl(cin, BP.innerR, BP.innerRep, BP.innerXYZ, cr, ci, cw,
					(size_t)BP.mdlX, (size_t)BP.mdlX * (size_t)BP.mdlY, BP.mdlInitY, BP.mdlInitZ, optStream, BP.d_compactPlanes);
			acc_err(cudaGetLastError());
		}

		launch_fn(dr, di, dw, din, nullptr);
		acc_err(cudaGetLastError());
		if (din != nullptr)
		{
			e3inner::launchFlushInnerToMdl(din, BP.innerR, BP.innerRep, BP.innerXYZ, dr, di, dw,
					(size_t)BP.mdlX, (size_t)BP.mdlX * (size_t)BP.mdlY, BP.mdlInitY, BP.mdlInitZ, optStream, nullptr);
			acc_err(cudaGetLastError());
		}

		std::vector<XFLOAT> hcr, hci, hcw, hdr, hdi, hdw;
		try
		{
			hcr.resize(BP.compactXYZ); hci.resize(BP.compactXYZ); hcw.resize(BP.compactXYZ);
			hdr.resize(BP.mdlXYZ); hdi.resize(BP.mdlXYZ); hdw.resize(BP.mdlXYZ);
		}
		catch (...)
		{
			free_temps();
			throw;
		}
		acc_err(cudaMemcpyAsync(hcr.data(), cr, compact_b, cudaMemcpyDeviceToHost, optStream));
		acc_err(cudaMemcpyAsync(hci.data(), ci, compact_b, cudaMemcpyDeviceToHost, optStream));
		acc_err(cudaMemcpyAsync(hcw.data(), cw, compact_b, cudaMemcpyDeviceToHost, optStream));
		acc_err(cudaMemcpyAsync(hdr.data(), dr, dense_b, cudaMemcpyDeviceToHost, optStream));
		acc_err(cudaMemcpyAsync(hdi.data(), di, dense_b, cudaMemcpyDeviceToHost, optStream));
		acc_err(cudaMemcpyAsync(hdw.data(), dw, dense_b, cudaMemcpyDeviceToHost, optStream));
		acc_err(cudaStreamSynchronize(optStream));

		free_temps();
		if (chk_err != cudaSuccess)
			REPORT_ERROR(std::string("RELION_BP_COMPACT=2 ") + tag + " CUDA error: " + cudaGetErrorString(chk_err));

		size_t pad_bad = 0;
		if (!bpcompact::checkCompactPaddingZero(hcr.data(), hci.data(), hcw.data(), BP.compactHostPlanes, pad_bad))
			REPORT_ERROR(std::string("RELION_BP_COMPACT=2 ") + tag + " non-zero compact padding voxels: " + std::to_string(pad_bad));

		std::vector<XFLOAT> her(BP.mdlXYZ), hei(BP.mdlXYZ), hew(BP.mdlXYZ);
		bpcompact::expandCompactToDense(
				hcr.data(), hci.data(), hcw.data(),
				her.data(), hei.data(), hew.data(),
				BP.mdlX, BP.mdlY, BP.mdlZ, BP.compactHostPlanes);

		double er = 0.0, rr2 = 0.0, ei = 0.0, ri2 = 0.0, ew = 0.0, rw2 = 0.0;
		size_t out_nonzero = 0;
		const size_t mdl_xy = (size_t)BP.mdlX * (size_t)BP.mdlY;
		for (int z = 0; z < BP.mdlZ; ++z)
		{
			const bpcompact::BpCompactHostPlane &p = BP.compactHostPlanes[z];
			const bool has_plane = (p.x_count > 0 && p.y_max >= p.y_min);
			const size_t z_base = (size_t)z * mdl_xy;
			for (int y = 0; y < BP.mdlY; ++y)
			{
				const bool active_y = has_plane && (y >= p.y_min && y <= p.y_max);
				const size_t row = z_base + (size_t)y * (size_t)BP.mdlX;
				for (int x = 0; x < BP.mdlX; ++x)
				{
					const size_t idx = row + (size_t)x;
					const bool in_support = active_y && (x < p.x_count);
					const double crv = (double)her[idx], civ = (double)hei[idx], cwv = (double)hew[idx];
					const double drv = (double)hdr[idx], div = (double)hdi[idx], dwv = (double)hdw[idx];
					if (!std::isfinite(crv) || !std::isfinite(civ) || !std::isfinite(cwv) ||
					    !std::isfinite(drv) || !std::isfinite(div) || !std::isfinite(dwv))
						REPORT_ERROR(std::string("RELION_BP_COMPACT=2 ") + tag + " non-finite value detected");
					if (!in_support)
					{
						if (hdr[idx] != 0.0f || hdi[idx] != 0.0f || hdw[idx] != 0.0f)
							++out_nonzero;
					}
					else
					{
						const double ddr = crv - drv; er += ddr * ddr; rr2 += drv * drv;
						const double ddi = civ - div; ei += ddi * ddi; ri2 += div * div;
						const double ddw = cwv - dwv; ew += ddw * ddw; rw2 += dwv * dwv;
					}
				}
			}
		}

		if (out_nonzero > 0)
			REPORT_ERROR(std::string("RELION_BP_COMPACT=2 ") + tag + " dense reference wrote non-zero outside compact support: " + std::to_string(out_nonzero));

		const double rel_r = (rr2 > 0.0) ? std::sqrt(er / rr2) : std::sqrt(er);
		const double rel_i = (ri2 > 0.0) ? std::sqrt(ei / ri2) : std::sqrt(ei);
		const double rel_w = (rw2 > 0.0) ? std::sqrt(ew / rw2) : std::sqrt(ew);
		if (rel_r > 1e-5 || rel_i > 1e-5 || rel_w > 1e-5)
			REPORT_ERROR(std::string("RELION_BP_COMPACT=2 ") + tag + " mismatch vs dense: rel_r=" +
					std::to_string(rel_r) + " rel_i=" + std::to_string(rel_i) + " rel_w=" + std::to_string(rel_w));
		return;
	}
	else
	{
		cudaGetLastError();
	}
	if (cr) cudaFree(cr); if (ci) cudaFree(ci); if (cw) cudaFree(cw);
	if (dr) cudaFree(dr); if (di) cudaFree(di); if (dw) cudaFree(dw);
	if (cin) cudaFree(cin); if (din) cudaFree(din);
}
#endif

void runBackProjectKernel(
		AccBackprojector &BP,
		AccProjectorKernel &projector,
		XFLOAT *d_img_real,
		XFLOAT *d_img_imag,
		XFLOAT *trans_x,
		XFLOAT *trans_y,
		XFLOAT *trans_z,
		XFLOAT* d_weights,
		XFLOAT* d_Minvsigma2s,
		XFLOAT* d_ctfs,
		unsigned long translation_num,
		XFLOAT significant_weight,
		XFLOAT weight_norm,
		XFLOAT *d_eulers,
		int imgX,
		int imgY,
		int imgZ,
		unsigned long imageCount,
		bool data_is_3D,
		bool do_grad,
		bool ctf_premultiplied,
		deviceStream_t optStream)
{

	if(BP.mdlZ==1)
	{
#ifdef _CUDA_ENABLED
#ifndef ACC_DOUBLE_PRECISION
		if (bp8_2d::enabled() && imageCount > 0)
		{
			const i86tab::Ctx &tc = i86tab::ctx();
			const float2 *bp_tab = (tc.bp != nullptr && tc.T == translation_num &&
			                        tc.np == (unsigned long)imgX * (unsigned long)imgY &&
			                        tc.src_bp == d_img_real && tc.trans_x == trans_x)
			                       ? tc.bp : nullptr;
			bp8_2d::launchSingleClass(
				BP, projector, d_img_real, d_img_imag, trans_x, trans_y,
				d_weights, d_Minvsigma2s, d_ctfs, bp_tab,
				translation_num, significant_weight, weight_norm, d_eulers,
				imgX, imgY, imageCount, do_grad, ctf_premultiplied, optStream);
			LAUNCH_HANDLE_ERROR(cudaGetLastError());
			return;
		}
#endif
		if(do_grad)
			if(ctf_premultiplied)
				cuda_kernel_backproject2D_SGD<true><<<imageCount, BP_2D_BLOCK_SIZE, 0, optStream>>>(
						projector,
                                                d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgX*imgY,
						BP.mdlX, BP.mdlInitY);
			else
				cuda_kernel_backproject2D_SGD<false><<<imageCount, BP_2D_BLOCK_SIZE, 0, optStream>>>(
						projector,
                                                d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgX*imgY,
						BP.mdlX, BP.mdlInitY);
		else
			if(ctf_premultiplied)
				cuda_kernel_backproject2D<true><<<imageCount,BP_2D_BLOCK_SIZE,0,optStream>>>(
					d_img_real, d_img_imag,
					trans_x, trans_y,
					d_weights, d_Minvsigma2s, d_ctfs,
					translation_num, significant_weight, weight_norm, d_eulers,
					BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
					BP.maxR, BP.maxR2, BP.padding_factor,
					imgX, imgY, imgX*imgY,
					BP.mdlX, BP.mdlInitY);
			else
				cuda_kernel_backproject2D<false><<<imageCount,BP_2D_BLOCK_SIZE,0,optStream>>>(
					d_img_real, d_img_imag,
					trans_x, trans_y,
					d_weights, d_Minvsigma2s, d_ctfs,
					translation_num, significant_weight, weight_norm, d_eulers,
					BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
					BP.maxR, BP.maxR2, BP.padding_factor,
					imgX, imgY, imgX*imgY,
					BP.mdlX, BP.mdlInitY);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
#elif  _HIP_ENABLED
		if(do_grad)
			if(ctf_premultiplied)
				hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject2D_SGD<true>), dim3(imageCount), dim3(BP_2D_BLOCK_SIZE), 0, optStream,
						projector,
                        d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgX*imgY,
						BP.mdlX, BP.mdlInitY);
			else
				hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject2D_SGD<false>), dim3(imageCount), dim3(BP_2D_BLOCK_SIZE), 0, optStream,
						projector,
                        d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgX*imgY,
						BP.mdlX, BP.mdlInitY);
		else
			if(ctf_premultiplied)
				hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject2D<true>), dim3(imageCount), dim3(BP_2D_BLOCK_SIZE), 0, optStream,
					d_img_real, d_img_imag,
					trans_x, trans_y,
					d_weights, d_Minvsigma2s, d_ctfs,
					translation_num, significant_weight, weight_norm, d_eulers,
					BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
					BP.maxR, BP.maxR2, BP.padding_factor,
					imgX, imgY, imgX*imgY,
					BP.mdlX, BP.mdlInitY);
			else
				hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject2D<false>), dim3(imageCount), dim3(BP_2D_BLOCK_SIZE), 0, optStream,
					d_img_real, d_img_imag,
					trans_x, trans_y,
					d_weights, d_Minvsigma2s, d_ctfs,
					translation_num, significant_weight, weight_norm, d_eulers,
					BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
					BP.maxR, BP.maxR2, BP.padding_factor,
					imgX, imgY, imgX*imgY,
					BP.mdlX, BP.mdlInitY);
		LAUNCH_HANDLE_ERROR(hipGetLastError());
#elif _SYCL_ENABLED
		if(do_grad)
			if(ctf_premultiplied)
				syclKernels::backproject2D<true, true>(
						imageCount, BP_2D_BLOCK_SIZE,
						projector,
						d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						imgX, imgY, imgX*imgY,
						BP.mdlX, BP.mdlInitY, BP.mdlY, optStream);
			else
				syclKernels::backproject2D<false, true>(
						imageCount, BP_2D_BLOCK_SIZE,
						projector,
						d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						imgX, imgY, imgX*imgY,
						BP.mdlX, BP.mdlInitY, BP.mdlY, optStream);
		else
			if(ctf_premultiplied)
				syclKernels::backproject2D<true, false>(
						imageCount, BP_2D_BLOCK_SIZE,
						projector,
						d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						imgX, imgY, imgX*imgY,
						BP.mdlX, BP.mdlInitY, BP.mdlY, optStream);
			else
				syclKernels::backproject2D<false, false>(
						imageCount, BP_2D_BLOCK_SIZE,
						projector,
						d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						imgX, imgY, imgX*imgY,
						BP.mdlX, BP.mdlInitY, BP.mdlY, optStream);
#else
		if(do_grad)
			if(ctf_premultiplied)
				CpuKernels::backproject2D_SGD<true>(
						imageCount, BP_2D_BLOCK_SIZE,
						projector,
                        d_img_real, d_img_imag,
                        trans_x, trans_y,
                        d_weights, d_Minvsigma2s, d_ctfs,
                        translation_num, significant_weight, weight_norm, d_eulers,
                        BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
                        BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
                        (unsigned)imgX, (unsigned)imgY, (unsigned)imgX*imgY,
                        (unsigned)BP.mdlX, BP.mdlInitY, BP.mutexes);
			else
				CpuKernels::backproject2D_SGD<false>(
						imageCount, BP_2D_BLOCK_SIZE,
						projector,
						d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						(unsigned)imgX, (unsigned)imgY, (unsigned)imgX*imgY,
						(unsigned)BP.mdlX, BP.mdlInitY, BP.mutexes);
		else
			if(ctf_premultiplied)
				CpuKernels::backproject2D<true>(
						imageCount, BP_2D_BLOCK_SIZE,
						d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						(unsigned)imgX, (unsigned)imgY, (unsigned)imgX*imgY,
						(unsigned)BP.mdlX, BP.mdlInitY, BP.mutexes);
			else
				CpuKernels::backproject2D<false>(
						imageCount, BP_2D_BLOCK_SIZE,
						d_img_real, d_img_imag,
						trans_x, trans_y,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						(unsigned)imgX, (unsigned)imgY, (unsigned)imgX*imgY,
						(unsigned)BP.mdlX, BP.mdlInitY, BP.mutexes);
#endif
	}
	else
	{
#ifdef _CUDA_ENABLED
#ifndef ACC_DOUBLE_PRECISION
		const bpcompact::BpCompactPlane * const bp_planes = BP.d_compactPlanes;
#else
		const bpcompact::BpCompactPlane * const bp_planes = nullptr;
#endif
#endif
		if(do_grad)
		{
			if(data_is_3D)
#ifdef _CUDA_ENABLED
			{
				const tomo3dact::BpActCtx &bact = tomo3dact::bpCtx();
				const bool use_3d_act = (tomoRefineOptMode() > 0 && bact.d != nullptr && bact.n > 0 &&
						bact.imgX == imgX && bact.imgY == imgY && bact.imgZ == imgZ);
				if (use_3d_act && tomoRefineOptMode() == 2 && BP.mdlXYZ > 0 && imageCount > 0)
				{
					static std::atomic<unsigned long long> bp3d_sgd_chk_ctr{0};
					const unsigned long long cidx = bp3d_sgd_chk_ctr.fetch_add(1, std::memory_order_relaxed);
					if (cidx < 8ULL || (cidx & 31ULL) == 0ULL)
					{
						size_t free_b = 0, total_b = 0;
						const size_t vol_b = BP.mdlXYZ * sizeof(XFLOAT);
						if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && 6 * vol_b < free_b / 2)
						{
							XFLOAT *tr = nullptr, *ti = nullptr, *tw = nullptr;
							XFLOAT *rr = nullptr, *ri = nullptr, *rw = nullptr;
							const bool ok =
								cudaMalloc(&tr, vol_b) == cudaSuccess && cudaMalloc(&ti, vol_b) == cudaSuccess && cudaMalloc(&tw, vol_b) == cudaSuccess &&
								cudaMalloc(&rr, vol_b) == cudaSuccess && cudaMalloc(&ri, vol_b) == cudaSuccess && cudaMalloc(&rw, vol_b) == cudaSuccess;
							if (ok)
							{
								cudaMemsetAsync(tr, 0, vol_b, optStream); cudaMemsetAsync(ti, 0, vol_b, optStream); cudaMemsetAsync(tw, 0, vol_b, optStream);
								cudaMemsetAsync(rr, 0, vol_b, optStream); cudaMemsetAsync(ri, 0, vol_b, optStream); cudaMemsetAsync(rw, 0, vol_b, optStream);
								if (ctf_premultiplied)
								{
									cuda_kernel_backproject3D_SGD<true, true><<<imageCount, BP_DATA3D_BLOCK_SIZE, 0, optStream>>>(
										projector, d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
										tr, ti, tw, BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgZ, imgX * imgY * imgZ,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, bact.d, bact.n);
									cuda_kernel_backproject3D_SGD<true, true><<<imageCount, BP_DATA3D_BLOCK_SIZE, 0, optStream>>>(
										projector, d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
										rr, ri, rw, BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgZ, imgX * imgY * imgZ,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
								}
								else
								{
									cuda_kernel_backproject3D_SGD<true, false><<<imageCount, BP_DATA3D_BLOCK_SIZE, 0, optStream>>>(
										projector, d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
										tr, ti, tw, BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgZ, imgX * imgY * imgZ,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, bact.d, bact.n);
									cuda_kernel_backproject3D_SGD<true, false><<<imageCount, BP_DATA3D_BLOCK_SIZE, 0, optStream>>>(
										projector, d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
										rr, ri, rw, BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgZ, imgX * imgY * imgZ,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
								}
								std::vector<XFLOAT> htr(BP.mdlXYZ), hti(BP.mdlXYZ), htw(BP.mdlXYZ), hrr(BP.mdlXYZ), hri(BP.mdlXYZ), hrw(BP.mdlXYZ);
								cudaMemcpyAsync(htr.data(), tr, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaMemcpyAsync(hti.data(), ti, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaMemcpyAsync(htw.data(), tw, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaMemcpyAsync(hrr.data(), rr, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaMemcpyAsync(hri.data(), ri, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaMemcpyAsync(hrw.data(), rw, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaStreamSynchronize(optStream);
								double er = 0, rr2 = 0, ei = 0, ri2 = 0, ew = 0, rw2 = 0;
								for (size_t idx = 0; idx < BP.mdlXYZ; ++idx)
								{
									if (!std::isfinite((double)htr[idx]) || !std::isfinite((double)hti[idx]) || !std::isfinite((double)htw[idx]) ||
									    !std::isfinite((double)hrr[idx]) || !std::isfinite((double)hri[idx]) || !std::isfinite((double)hrw[idx]))
										REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 I93-P1-3D backproject3D_SGD non-finite");
									const double dr = (double)htr[idx] - (double)hrr[idx]; er += dr * dr; rr2 += (double)hrr[idx] * (double)hrr[idx];
									const double di = (double)hti[idx] - (double)hri[idx]; ei += di * di; ri2 += (double)hri[idx] * (double)hri[idx];
									const double dw = (double)htw[idx] - (double)hrw[idx]; ew += dw * dw; rw2 += (double)hrw[idx] * (double)hrw[idx];
								}
								const double rel_r = (rr2 > 1e-24) ? std::sqrt(er / rr2) : std::sqrt(er);
								const double rel_i = (ri2 > 1e-24) ? std::sqrt(ei / ri2) : std::sqrt(ei);
								const double rel_w = (rw2 > 1e-24) ? std::sqrt(ew / rw2) : std::sqrt(ew);
								if (rel_r > 1e-5 || rel_i > 1e-5 || rel_w > 1e-5)
									REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 I93-P1-3D backproject3D_SGD mismatch vs full-cube");
							}
							else
								cudaGetLastError();
							if (tr) cudaFree(tr); if (ti) cudaFree(ti); if (tw) cudaFree(tw);
							if (rr) cudaFree(rr); if (ri) cudaFree(ri); if (rw) cudaFree(rw);
						}
					}
				}
				if(ctf_premultiplied)
                    cuda_kernel_backproject3D_SGD<true, true><<<imageCount, BP_DATA3D_BLOCK_SIZE, 0, optStream>>>(
                            projector, d_img_real, d_img_imag,
                            trans_x, trans_y, trans_z,
                            d_weights, d_Minvsigma2s, d_ctfs,
                            translation_num, significant_weight, weight_norm, d_eulers,
                            BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
                            BP.maxR, BP.maxR2, BP.padding_factor,
                            imgX, imgY, imgZ, imgX * imgY * imgZ,
                            BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
                            use_3d_act ? bact.d : nullptr, use_3d_act ? bact.n : 0u, bp_planes);
				else
                    cuda_kernel_backproject3D_SGD<true, false><<<imageCount, BP_DATA3D_BLOCK_SIZE, 0, optStream>>>(
                            projector, d_img_real, d_img_imag,
                            trans_x, trans_y, trans_z,
                            d_weights, d_Minvsigma2s, d_ctfs,
                            translation_num, significant_weight, weight_norm, d_eulers,
                            BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
                            BP.maxR, BP.maxR2, BP.padding_factor,
                            imgX, imgY, imgZ, imgX * imgY * imgZ,
                            BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
                            use_3d_act ? bact.d : nullptr, use_3d_act ? bact.n : 0u, bp_planes);
			}
#elif _HIP_ENABLED
				if(ctf_premultiplied)
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject3D_SGD<true, true>),dim3(imageCount), dim3(BP_DATA3D_BLOCK_SIZE), 0, optStream,
                            projector, d_img_real, d_img_imag,
                            trans_x, trans_y, trans_z,
                            d_weights, d_Minvsigma2s, d_ctfs,
                            translation_num, significant_weight, weight_norm, d_eulers,
                            BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
                            BP.maxR, BP.maxR2, BP.padding_factor,
                            imgX, imgY, imgZ, imgX * imgY * imgZ,
                            BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
				else
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject3D_SGD<true, false>),  dim3(imageCount), dim3(BP_DATA3D_BLOCK_SIZE), 0, optStream,
                            projector, d_img_real, d_img_imag,
                            trans_x, trans_y, trans_z,
                            d_weights, d_Minvsigma2s, d_ctfs,
                            translation_num, significant_weight, weight_norm, d_eulers,
                            BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
                            BP.maxR, BP.maxR2, BP.padding_factor,
                            imgX, imgY, imgZ, imgX * imgY * imgZ,
                            BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
#elif _SYCL_ENABLED
				if(ctf_premultiplied)
					syclKernels::backproject3D<true, true, true>(imageCount, BP_DATA3D_BLOCK_SIZE,
						projector, d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY,  BP.mdlInitZ, BP.mdlXYZ, optStream);
				else
					syclKernels::backproject3D<true, false, true>(imageCount, BP_DATA3D_BLOCK_SIZE,
						projector, d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY,  BP.mdlInitZ, BP.mdlXYZ, optStream);
#else
				if(ctf_premultiplied)
					CpuKernels::backproject3D_SGD<true, true>(imageCount, BP_DATA3D_BLOCK_SIZE,
						projector, d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, (size_t)imgX*(size_t)imgY*(size_t)imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ, BP.mutexes);
				else
					CpuKernels::backproject3D_SGD<true, false>(imageCount, BP_DATA3D_BLOCK_SIZE,
						projector, d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, (size_t)imgX*(size_t)imgY*(size_t)imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ, BP.mutexes);

#endif
			else
#ifdef _CUDA_ENABLED
			{
#ifndef ACC_DOUBLE_PRECISION
				static const int bp8_grad_mode = []() {
					const char *e = std::getenv("RELION_BP8_GRAD");
					if (!e || !*e) return 1;
					int v = std::atoi(e);
					return (v < 0) ? 0 : ((v > 2) ? 2 : v);
				}();
				static const bool bb7_grad_req = !(std::getenv("RELION_BB7_BPAGG") != nullptr && std::getenv("RELION_BB7_BPAGG")[0] == '0');
				static const bool bp8_grad_env_on = !(std::getenv("RELION_BP8") != nullptr && std::getenv("RELION_BP8")[0] == '0');
				const bool use_bp8_grad = (bp8_grad_mode > 0) && bp8_grad_env_on &&
						relion_cuda::allowsVoltaPaths(relion_cuda::deviceComputeMajor()) && bb7_grad_req &&
						!accUseOrigBackprojectKernel() && imageCount > 0 &&
						imageCount <= ACC_TILED_MAX_ORIENTATIONS &&
						(translation_num <= BP8_CAP_PAIRS || tomoRefineOptMode() > 0);
				if (use_bp8_grad)
				{
					static const int bp8_split_env = std::getenv("RELION_BP8_SPLIT") ? std::atoi(std::getenv("RELION_BP8_SPLIT")) : 0;
					static const bool h13_policy = !(std::getenv("RELION_H13_BP8POLICY") != nullptr && std::getenv("RELION_H13_BP8POLICY")[0] == '0');
					const unsigned npxb = ((unsigned)(imgX * imgY) + BP8_THREADS - 1) / BP8_THREADS;
					static std::atomic<int> bp8g_nsm_cache[64];
					static std::atomic<unsigned> bp8g_resident_cache[64];
					int bp8_dev = 0;
					unsigned ny = 1;
					if (bp8_split_env > 0)
						ny = (unsigned)bp8_split_env;
					else if (h13_policy)
					{
						if (cudaGetDevice(&bp8_dev) != cudaSuccess)
						{
							bp8_dev = 0;
							cudaGetLastError();
						}
						unsigned resident = (bp8_dev >= 0 && bp8_dev < 64) ? bp8g_resident_cache[bp8_dev].load(std::memory_order_relaxed) : 0u;
						if (resident == 0u)
						{
							int nsm = (bp8_dev >= 0 && bp8_dev < 64) ? bp8g_nsm_cache[bp8_dev].load(std::memory_order_relaxed) : 0;
							if (nsm <= 0)
							{
								nsm = 1;
								cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, bp8_dev);
								if (bp8_dev >= 0 && bp8_dev < 64)
									bp8g_nsm_cache[bp8_dev].store(nsm, std::memory_order_relaxed);
							}
							int bps = 1;
							cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, cuda_kernel_backproject3D_bp8<false, 0, false, true>, BP8_THREADS, 0);
							resident = (unsigned)std::max(1, nsm * std::max(1, bps));
							if (bp8_dev >= 0 && bp8_dev < 64)
								bp8g_resident_cache[bp8_dev].store(resident, std::memory_order_relaxed);
						}
						if (npxb >= resident)
							ny = 1;
						else
						{
							ny = std::min(16u, (4u * resident + npxb - 1) / npxb);
							ny = std::min(ny, (unsigned)std::max(1ul, imageCount / 8));
						}
					}
					else
						ny = (unsigned)std::max(1ul, std::min(4ul, (600ul + npxb - 1) / npxb));
					if (ny > imageCount) ny = (unsigned)std::max(1ul, imageCount);
					if (ny < 1) ny = 1;
					const dim3 nblk(npxb, ny);
					const i86tab::Ctx &tc = i86tab::ctx();
					const bool tc_same = tc.T == translation_num && tc.np == (unsigned long)imgX * (unsigned long)imgY &&
							tc.src_bp == d_img_real && tc.trans_x == trans_x;
					const int e3m = e3inner::mode();
					float4 * const bp_inner = (e3m > 0 && BP.d_inner != NULL && BP.innerR > 0) ? BP.d_inner : nullptr;
					const int bp_in_r = (bp_inner != nullptr) ? BP.innerR : 0;
					const int bp_in_rep = (bp_inner != nullptr) ? BP.innerRep : 1;
					const size_t bp_in_xyz = (bp_inner != nullptr) ? BP.innerXYZ : 0;

					auto launchBp8Grad = [&](XFLOAT *dst_r, XFLOAT *dst_i, XFLOAT *dst_w, float4 *dst_in, int in_r_arg, int in_rep_arg, size_t in_xyz_arg, const bpcompact::BpCompactPlane *planes_arg)
					{
						if (translation_num > BP8_CAP_PAIRS)
						{
							for (unsigned long t0 = 0; t0 < translation_num; t0 += BP8_CAP_PAIRS)
							{
								const unsigned t_chunk = (unsigned)std::min<unsigned long>((unsigned long)BP8_CAP_PAIRS, translation_num - t0);
								if (ctf_premultiplied)
									cuda_kernel_backproject3D_bp8<true, 0, false, true><<<nblk, BP8_THREADS, 0, optStream>>>(
										d_img_real, d_img_imag, trans_x + t0, trans_y + t0,
										d_weights, d_Minvsigma2s, d_ctfs,
										t_chunk, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
										dst_r, dst_i, dst_w,
										BP.maxR2, BP.padding_factor,
										imgX, imgY, imgX * imgY,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
										nullptr, nullptr, dst_in, in_r_arg, in_rep_arg, in_xyz_arg, projector,
										(unsigned)translation_num, (unsigned)t0, planes_arg);
								else
									cuda_kernel_backproject3D_bp8<false, 0, false, true><<<nblk, BP8_THREADS, 0, optStream>>>(
										d_img_real, d_img_imag, trans_x + t0, trans_y + t0,
										d_weights, d_Minvsigma2s, d_ctfs,
										t_chunk, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
										dst_r, dst_i, dst_w,
										BP.maxR2, BP.padding_factor,
										imgX, imgY, imgX * imgY,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
										nullptr, nullptr, dst_in, in_r_arg, in_rep_arg, in_xyz_arg, projector,
										(unsigned)translation_num, (unsigned)t0, planes_arg);
							}
						}
						else if (tc.bp_col && tc_same)
						{
							const size_t colsm = (size_t)translation_num * BP8_THREADS * sizeof(float2);
							const bool pack = (i86tab::bp8Col() == 2);
							unsigned nyc = ny;
							if (bp8_split_env <= 0 && h13_policy)
							{
								static std::atomic<unsigned> col_grad_res_cache[64][2][BP8_CAP_PAIRS + 1];
								int dev = bp8_dev;
								if (dev < 0)
								{
									if (cudaGetDevice(&dev) != cudaSuccess) { dev = 0; cudaGetLastError(); }
								}
								const int p_idx = pack ? 1 : 0;
								const bool cacheable = (dev >= 0 && dev < 64 && translation_num <= BP8_CAP_PAIRS);
								unsigned res_c = cacheable ? col_grad_res_cache[dev][p_idx][translation_num].load(std::memory_order_relaxed) : 0u;
								if (res_c == 0u)
								{
									int nsm = (dev >= 0 && dev < 64) ? bp8g_nsm_cache[dev].load(std::memory_order_relaxed) : 0;
									if (nsm <= 0)
									{
										nsm = 1;
										cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
										if (dev >= 0 && dev < 64)
											bp8g_nsm_cache[dev].store(nsm, std::memory_order_relaxed);
									}
									int bps = 1;
									cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps,
											pack ? cuda_kernel_backproject3D_bp8<false, 3, true, true>
											     : cuda_kernel_backproject3D_bp8<false, 3, false, true>,
											BP8_THREADS, colsm);
									res_c = (unsigned)std::max(1, nsm * std::max(1, bps));
									if (cacheable)
										col_grad_res_cache[dev][p_idx][translation_num].store(res_c, std::memory_order_relaxed);
								}
								nyc = 1;
								if (npxb < res_c)
								{
									nyc = std::min(16u, (4u * res_c + npxb - 1) / npxb);
									nyc = std::min(nyc, (unsigned)std::max(1ul, imageCount / 8));
								}
								if (nyc > imageCount) nyc = (unsigned)std::max(1ul, imageCount);
								if (nyc < 1) nyc = 1;
							}
							const dim3 nblkc(npxb, nyc);
#define I86_BP8_GRAD_COL_LAUNCH(PREM, PACK) \
							cuda_kernel_backproject3D_bp8<PREM, 3, PACK, true><<<nblkc, BP8_THREADS, colsm, optStream>>>( \
								d_img_real, d_img_imag, trans_x, trans_y, \
								d_weights, d_Minvsigma2s, d_ctfs, \
								(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers, \
								dst_r, dst_i, dst_w, \
								BP.maxR2, BP.padding_factor, \
								imgX, imgY, imgX * imgY, \
								BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, tc.bp, tc.chk, \
								dst_in, in_r_arg, in_rep_arg, in_xyz_arg, projector, 0u, 0u, planes_arg)
							if (ctf_premultiplied) { if (pack) I86_BP8_GRAD_COL_LAUNCH(true, true); else I86_BP8_GRAD_COL_LAUNCH(true, false); }
							else                   { if (pack) I86_BP8_GRAD_COL_LAUNCH(false, true); else I86_BP8_GRAD_COL_LAUNCH(false, false); }
#undef I86_BP8_GRAD_COL_LAUNCH
						}
						else if (tc.bp != nullptr && tc_same)
						{
#define I86_BP8_GRAD_TAB_LAUNCH(PREM, TABMODE, CHK) \
							cuda_kernel_backproject3D_bp8<PREM, TABMODE, false, true><<<nblk, BP8_THREADS, 0, optStream>>>( \
								d_img_real, d_img_imag, trans_x, trans_y, \
								d_weights, d_Minvsigma2s, d_ctfs, \
								(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers, \
								dst_r, dst_i, dst_w, \
								BP.maxR2, BP.padding_factor, \
								imgX, imgY, imgX * imgY, \
								BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, tc.bp, CHK, \
								dst_in, in_r_arg, in_rep_arg, in_xyz_arg, projector, 0u, 0u, planes_arg)
							if (tc.chk != nullptr)
							{
								if (ctf_premultiplied) I86_BP8_GRAD_TAB_LAUNCH(true, 2, tc.chk);
								else                   I86_BP8_GRAD_TAB_LAUNCH(false, 2, tc.chk);
							}
							else
							{
								if (ctf_premultiplied) I86_BP8_GRAD_TAB_LAUNCH(true, 1, nullptr);
								else                   I86_BP8_GRAD_TAB_LAUNCH(false, 1, nullptr);
							}
#undef I86_BP8_GRAD_TAB_LAUNCH
						}
						else if (ctf_premultiplied)
							cuda_kernel_backproject3D_bp8<true, 0, false, true><<<nblk, BP8_THREADS, 0, optStream>>>(
								d_img_real, d_img_imag, trans_x, trans_y,
								d_weights, d_Minvsigma2s, d_ctfs,
								(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
								dst_r, dst_i, dst_w,
								BP.maxR2, BP.padding_factor,
								imgX, imgY, imgX * imgY,
								BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
								nullptr, nullptr, dst_in, in_r_arg, in_rep_arg, in_xyz_arg, projector, 0u, 0u, planes_arg);
						else
							cuda_kernel_backproject3D_bp8<false, 0, false, true><<<nblk, BP8_THREADS, 0, optStream>>>(
								d_img_real, d_img_imag, trans_x, trans_y,
								d_weights, d_Minvsigma2s, d_ctfs,
								(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
								dst_r, dst_i, dst_w,
								BP.maxR2, BP.padding_factor,
								imgX, imgY, imgX * imgY,
								BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
								nullptr, nullptr, dst_in, in_r_arg, in_rep_arg, in_xyz_arg, projector, 0u, 0u, planes_arg);
					};

					// RELION_BP8_GRAD=2 or RELION_TOMO_REFINE_OPT=2 (T > 512): live parity self-check vs cuda_kernel_backproject3D_SGD
					if ((bp8_grad_mode == 2 || (translation_num > BP8_CAP_PAIRS && tomoRefineOptMode() == 2)) && BP.mdlXYZ > 0)
					{
						static std::atomic<unsigned long long> bp8_grad_chk_ctr{0};
						const unsigned long long cidx = bp8_grad_chk_ctr.fetch_add(1, std::memory_order_relaxed);
						if (cidx < 16ULL || (cidx & 63ULL) == 0ULL)
						{
							size_t free_b = 0, total_b = 0;
							const size_t vol_b = BP.mdlXYZ * sizeof(XFLOAT);
							const size_t in_b = (bp_inner != nullptr) ? ((size_t)bp_in_rep * bp_in_xyz * sizeof(float4)) : 0;
							if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && 6 * vol_b + in_b < free_b / 2)
							{
								XFLOAT *tr = nullptr, *ti = nullptr, *tw = nullptr;
								XFLOAT *rr = nullptr, *ri = nullptr, *rw = nullptr;
								float4 *tin = nullptr;
								const bool alloc_ok =
									cudaMalloc(&tr, vol_b) == cudaSuccess && cudaMalloc(&ti, vol_b) == cudaSuccess && cudaMalloc(&tw, vol_b) == cudaSuccess &&
									cudaMalloc(&rr, vol_b) == cudaSuccess && cudaMalloc(&ri, vol_b) == cudaSuccess && cudaMalloc(&rw, vol_b) == cudaSuccess &&
									(in_b == 0 || cudaMalloc(&tin, in_b) == cudaSuccess);
								if (alloc_ok)
								{
									cudaMemsetAsync(tr, 0, vol_b, optStream); cudaMemsetAsync(ti, 0, vol_b, optStream); cudaMemsetAsync(tw, 0, vol_b, optStream);
									cudaMemsetAsync(rr, 0, vol_b, optStream); cudaMemsetAsync(ri, 0, vol_b, optStream); cudaMemsetAsync(rw, 0, vol_b, optStream);
									if (tin != nullptr) cudaMemsetAsync(tin, 0, in_b, optStream);

									launchBp8Grad(tr, ti, tw, tin, bp_in_r, bp_in_rep, bp_in_xyz, nullptr);
									if (tin != nullptr)
										e3inner::launchFlushInnerToMdl(tin, bp_in_r, bp_in_rep, bp_in_xyz, tr, ti, tw,
												(size_t)BP.mdlX, (size_t)BP.mdlX * (size_t)BP.mdlY, BP.mdlInitY, BP.mdlInitZ, optStream);

									if (ctf_premultiplied)
										cuda_kernel_backproject3D_SGD<false, true><<<imageCount, BP_REF3D_BLOCK_SIZE, 0, optStream>>>(
											projector, d_img_real, d_img_imag, trans_x, trans_y, trans_z,
											d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
											rr, ri, rw, BP.maxR, BP.maxR2, BP.padding_factor,
											imgX, imgY, imgZ, imgX * imgY * imgZ, BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
									else
										cuda_kernel_backproject3D_SGD<false, false><<<imageCount, BP_REF3D_BLOCK_SIZE, 0, optStream>>>(
											projector, d_img_real, d_img_imag, trans_x, trans_y, trans_z,
											d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
											rr, ri, rw, BP.maxR, BP.maxR2, BP.padding_factor,
											imgX, imgY, imgZ, imgX * imgY * imgZ, BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);

									std::vector<XFLOAT> htr(BP.mdlXYZ), hti(BP.mdlXYZ), htw(BP.mdlXYZ), hrr(BP.mdlXYZ), hri(BP.mdlXYZ), hrw(BP.mdlXYZ);
									cudaMemcpyAsync(htr.data(), tr, vol_b, cudaMemcpyDeviceToHost, optStream);
									cudaMemcpyAsync(hti.data(), ti, vol_b, cudaMemcpyDeviceToHost, optStream);
									cudaMemcpyAsync(htw.data(), tw, vol_b, cudaMemcpyDeviceToHost, optStream);
									cudaMemcpyAsync(hrr.data(), rr, vol_b, cudaMemcpyDeviceToHost, optStream);
									cudaMemcpyAsync(hri.data(), ri, vol_b, cudaMemcpyDeviceToHost, optStream);
									cudaMemcpyAsync(hrw.data(), rw, vol_b, cudaMemcpyDeviceToHost, optStream);
									cudaStreamSynchronize(optStream);
									double er = 0, rr2 = 0, ei = 0, ri2 = 0, ew = 0, rw2 = 0;
									for (size_t idx = 0; idx < BP.mdlXYZ; ++idx)
									{
										if (!std::isfinite((double)htr[idx]) || !std::isfinite((double)hti[idx]) || !std::isfinite((double)htw[idx]) ||
										    !std::isfinite((double)hrr[idx]) || !std::isfinite((double)hri[idx]) || !std::isfinite((double)hrw[idx]))
											REPORT_ERROR("RELION_BP8_GRAD=2 self-check non-finite value");
										const double dr = (double)htr[idx] - (double)hrr[idx]; er += dr * dr; rr2 += (double)hrr[idx] * (double)hrr[idx];
										const double di = (double)hti[idx] - (double)hri[idx]; ei += di * di; ri2 += (double)hri[idx] * (double)hri[idx];
										const double dw = (double)htw[idx] - (double)hrw[idx]; ew += dw * dw; rw2 += (double)hrw[idx] * (double)hrw[idx];
									}
									const double rel_r = (rr2 > 0) ? std::sqrt(er / rr2) : std::sqrt(er);
									const double rel_i = (ri2 > 0) ? std::sqrt(ei / ri2) : std::sqrt(ei);
									const double rel_w = (rw2 > 0) ? std::sqrt(ew / rw2) : std::sqrt(ew);
									const double tol = (translation_num > BP8_CAP_PAIRS) ? 1e-4 : 1e-5;
									if (rel_r > tol || rel_i > tol || rel_w > tol)
										REPORT_ERROR("RELION_BP8_GRAD=2 self-check mismatch vs cuda_kernel_backproject3D_SGD");
								}
								else
								{
									cudaGetLastError();
								}
								if (tr) cudaFree(tr); if (ti) cudaFree(ti); if (tw) cudaFree(tw);
								if (rr) cudaFree(rr); if (ri) cudaFree(ri); if (rw) cudaFree(rw);
								if (tin) cudaFree(tin);
							}
						}
					}

					if (BP.isCompact() && bpCompactMode() == 2)
					{
						verifyBpCompactVsDense(BP, optStream, bp_inner != nullptr, "bp8_grad",
							[&](XFLOAT *dr, XFLOAT *di, XFLOAT *dw, float4 *din, const bpcompact::BpCompactPlane *pl) {
								launchBp8Grad(dr, di, dw, din, bp_in_r, bp_in_rep, bp_in_xyz, pl);
							});
					}

					launchBp8Grad(BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight, bp_inner, bp_in_r, bp_in_rep, bp_in_xyz, bp_planes);
				}
				else
#endif
				{
#ifndef ACC_DOUBLE_PRECISION
					if (imageCount > 0 && BP.isCompact() && bpCompactMode() == 2)
					{
						verifyBpCompactVsDense(BP, optStream, false, "stock_sgd",
							[&](XFLOAT *dr, XFLOAT *di, XFLOAT *dw, float4 *, const bpcompact::BpCompactPlane *pl) {
								if (ctf_premultiplied)
									cuda_kernel_backproject3D_SGD<false, true><<<imageCount, BP_REF3D_BLOCK_SIZE, 0, optStream>>>(
										projector, d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
										dr, di, dw, BP.maxR, BP.maxR2, BP.padding_factor,
										imgX, imgY, imgZ, imgX * imgY * imgZ, BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
										nullptr, 0u, pl);
								else
									cuda_kernel_backproject3D_SGD<false, false><<<imageCount, BP_REF3D_BLOCK_SIZE, 0, optStream>>>(
										projector, d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
										dr, di, dw, BP.maxR, BP.maxR2, BP.padding_factor,
										imgX, imgY, imgZ, imgX * imgY * imgZ, BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
										nullptr, 0u, pl);
							});
					}
#endif
				if(ctf_premultiplied)
				cuda_kernel_backproject3D_SGD<false, true><<<imageCount, BP_REF3D_BLOCK_SIZE, 0, optStream>>>(
			                projector, d_img_real, d_img_imag,
			                trans_x, trans_y, trans_z,
			                d_weights, d_Minvsigma2s, d_ctfs,
			                translation_num, significant_weight, weight_norm, d_eulers,
			                BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
			                BP.maxR, BP.maxR2, BP.padding_factor,
			                imgX, imgY, imgZ, imgX * imgY * imgZ,
			                BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
			                nullptr, 0u, bp_planes);
			    else
			        cuda_kernel_backproject3D_SGD<false, false><<<imageCount, BP_REF3D_BLOCK_SIZE, 0, optStream>>>(
			                projector, d_img_real, d_img_imag,
			                trans_x, trans_y, trans_z,
			                d_weights, d_Minvsigma2s, d_ctfs,
			                translation_num, significant_weight, weight_norm, d_eulers,
			                BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
			                BP.maxR, BP.maxR2, BP.padding_factor,
			                imgX, imgY, imgZ, imgX * imgY * imgZ,
			                BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
			                nullptr, 0u, bp_planes);
				}
			}
#elif _HIP_ENABLED
		        if(ctf_premultiplied)
					hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject3D_SGD<false, true>), dim3(imageCount), dim3(BP_REF3D_BLOCK_SIZE), 0, optStream,
			                projector, d_img_real, d_img_imag,
			                trans_x, trans_y, trans_z,
			                d_weights, d_Minvsigma2s, d_ctfs,
			                translation_num, significant_weight, weight_norm, d_eulers,
			                BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
			                BP.maxR, BP.maxR2, BP.padding_factor,
			                imgX, imgY, imgZ, imgX * imgY * imgZ,
			                BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
			    else
			        hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject3D_SGD<false, false>), dim3(imageCount), dim3(BP_REF3D_BLOCK_SIZE), 0, optStream,
			                projector, d_img_real, d_img_imag,
			                trans_x, trans_y, trans_z,
			                d_weights, d_Minvsigma2s, d_ctfs,
			                translation_num, significant_weight, weight_norm, d_eulers,
			                BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
			                BP.maxR, BP.maxR2, BP.padding_factor,
			                imgX, imgY, imgZ, imgX * imgY * imgZ,
			                BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
#elif _SYCL_ENABLED
				if(ctf_premultiplied)
					syclKernels::backproject3D<false, true, true>(imageCount, BP_REF3D_BLOCK_SIZE,
						projector, d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY,  BP.mdlInitZ, BP.mdlXYZ, optStream);
				else
					syclKernels::backproject3D<false, false, true>(imageCount, BP_REF3D_BLOCK_SIZE,
						projector, d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, BP.mdlXYZ, optStream);
#else
				if(ctf_premultiplied)
					CpuKernels::backproject3D_SGD<false, true>(imageCount, BP_REF3D_BLOCK_SIZE,
						projector, d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						(unsigned)imgX, (unsigned)imgY, (unsigned)imgZ, (size_t)imgX*(size_t)imgY*(size_t)imgZ,
						(unsigned)BP.mdlX, (unsigned)BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ, BP.mutexes);
				else
					CpuKernels::backproject3D_SGD<false, false>(imageCount, BP_REF3D_BLOCK_SIZE,
						projector, d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						(unsigned)imgX, (unsigned)imgY, (unsigned)imgZ, (size_t)imgX*(size_t)imgY*(size_t)imgZ,
						(unsigned)BP.mdlX, (unsigned)BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ, BP.mutexes);
#endif
		}
		else
		{
			if(data_is_3D)
#ifdef _CUDA_ENABLED
			{
				const tomo3dact::BpActCtx &bact = tomo3dact::bpCtx();
				const bool use_3d_act = (tomoRefineOptMode() > 0 && bact.d != nullptr && bact.n > 0 &&
						bact.imgX == imgX && bact.imgY == imgY && bact.imgZ == imgZ);
				if (use_3d_act && tomoRefineOptMode() == 2 && BP.mdlXYZ > 0 && imageCount > 0)
				{
					static std::atomic<unsigned long long> bp3d_chk_ctr{0};
					const unsigned long long cidx = bp3d_chk_ctr.fetch_add(1, std::memory_order_relaxed);
					if (cidx < 8ULL || (cidx & 31ULL) == 0ULL)
					{
						size_t free_b = 0, total_b = 0;
						const size_t vol_b = BP.mdlXYZ * sizeof(XFLOAT);
						if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && 6 * vol_b < free_b / 2)
						{
							XFLOAT *tr = nullptr, *ti = nullptr, *tw = nullptr;
							XFLOAT *rr = nullptr, *ri = nullptr, *rw = nullptr;
							const bool ok =
								cudaMalloc(&tr, vol_b) == cudaSuccess && cudaMalloc(&ti, vol_b) == cudaSuccess && cudaMalloc(&tw, vol_b) == cudaSuccess &&
								cudaMalloc(&rr, vol_b) == cudaSuccess && cudaMalloc(&ri, vol_b) == cudaSuccess && cudaMalloc(&rw, vol_b) == cudaSuccess;
							if (ok)
							{
								cudaMemsetAsync(tr, 0, vol_b, optStream); cudaMemsetAsync(ti, 0, vol_b, optStream); cudaMemsetAsync(tw, 0, vol_b, optStream);
								cudaMemsetAsync(rr, 0, vol_b, optStream); cudaMemsetAsync(ri, 0, vol_b, optStream); cudaMemsetAsync(rw, 0, vol_b, optStream);
								if (ctf_premultiplied)
								{
									cuda_kernel_backproject3D<true, true><<<imageCount,BP_DATA3D_BLOCK_SIZE,0,optStream>>>(
										d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
										tr, ti, tw, BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgZ, imgX*imgY*imgZ,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, bact.d, bact.n);
									cuda_kernel_backproject3D<true, true><<<imageCount,BP_DATA3D_BLOCK_SIZE,0,optStream>>>(
										d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
										rr, ri, rw, BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgZ, imgX*imgY*imgZ,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
								}
								else
								{
									cuda_kernel_backproject3D<true, false><<<imageCount,BP_DATA3D_BLOCK_SIZE,0,optStream>>>(
										d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
										tr, ti, tw, BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgZ, imgX*imgY*imgZ,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, bact.d, bact.n);
									cuda_kernel_backproject3D<true, false><<<imageCount,BP_DATA3D_BLOCK_SIZE,0,optStream>>>(
										d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
										rr, ri, rw, BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgZ, imgX*imgY*imgZ,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
								}
								std::vector<XFLOAT> htr(BP.mdlXYZ), hti(BP.mdlXYZ), htw(BP.mdlXYZ), hrr(BP.mdlXYZ), hri(BP.mdlXYZ), hrw(BP.mdlXYZ);
								cudaMemcpyAsync(htr.data(), tr, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaMemcpyAsync(hti.data(), ti, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaMemcpyAsync(htw.data(), tw, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaMemcpyAsync(hrr.data(), rr, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaMemcpyAsync(hri.data(), ri, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaMemcpyAsync(hrw.data(), rw, vol_b, cudaMemcpyDeviceToHost, optStream);
								cudaStreamSynchronize(optStream);
								double er = 0, rr2 = 0, ei = 0, ri2 = 0, ew = 0, rw2 = 0;
								for (size_t idx = 0; idx < BP.mdlXYZ; ++idx)
								{
									if (!std::isfinite((double)htr[idx]) || !std::isfinite((double)hti[idx]) || !std::isfinite((double)htw[idx]) ||
									    !std::isfinite((double)hrr[idx]) || !std::isfinite((double)hri[idx]) || !std::isfinite((double)hrw[idx]))
										REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 I93-P1-3D backproject3D non-finite");
									const double dr = (double)htr[idx] - (double)hrr[idx]; er += dr * dr; rr2 += (double)hrr[idx] * (double)hrr[idx];
									const double di = (double)hti[idx] - (double)hri[idx]; ei += di * di; ri2 += (double)hri[idx] * (double)hri[idx];
									const double dw = (double)htw[idx] - (double)hrw[idx]; ew += dw * dw; rw2 += (double)hrw[idx] * (double)hrw[idx];
								}
								const double rel_r = (rr2 > 1e-24) ? std::sqrt(er / rr2) : std::sqrt(er);
								const double rel_i = (ri2 > 1e-24) ? std::sqrt(ei / ri2) : std::sqrt(ei);
								const double rel_w = (rw2 > 1e-24) ? std::sqrt(ew / rw2) : std::sqrt(ew);
								if (rel_r > 1e-5 || rel_i > 1e-5 || rel_w > 1e-5)
									REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 I93-P1-3D backproject3D mismatch vs full-cube");
							}
							else
								cudaGetLastError();
							if (tr) cudaFree(tr); if (ti) cudaFree(ti); if (tw) cudaFree(tw);
							if (rr) cudaFree(rr); if (ri) cudaFree(ri); if (rw) cudaFree(rw);
						}
					}
				}
				if(ctf_premultiplied)
					cuda_kernel_backproject3D<true, true><<<imageCount,BP_DATA3D_BLOCK_SIZE,0,optStream>>>(
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ,
						use_3d_act ? bact.d : nullptr, use_3d_act ? bact.n : 0u, bp_planes);
				else
					cuda_kernel_backproject3D<true, false><<<imageCount,BP_DATA3D_BLOCK_SIZE,0,optStream>>>(
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ,
						use_3d_act ? bact.d : nullptr, use_3d_act ? bact.n : 0u, bp_planes);
			}
#elif _HIP_ENABLED
				if(ctf_premultiplied)
					hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject3D<true, true>), dim3(imageCount), dim3(BP_DATA3D_BLOCK_SIZE), 0, optStream,
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ);
				else
					hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject3D<true, false>), dim3(imageCount), dim3(BP_DATA3D_BLOCK_SIZE), 0, optStream,
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ);
#elif _SYCL_ENABLED
				if(ctf_premultiplied)
					syclKernels::backproject3D<true, true, false>(imageCount,BP_DATA3D_BLOCK_SIZE,
						projector,
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, BP.mdlXYZ, optStream);
				else
					syclKernels::backproject3D<true, false, false>(imageCount,BP_DATA3D_BLOCK_SIZE,
						projector,
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, BP.mdlXYZ, optStream);
#else
			    if(ctf_premultiplied)
					CpuKernels::backproject3D<true, true>(imageCount,BP_DATA3D_BLOCK_SIZE,
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						(unsigned)imgX, (unsigned)imgY, (unsigned)imgZ, (size_t)imgX*(size_t)imgY*(size_t)imgZ,
						(unsigned)BP.mdlX, (unsigned)BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ, BP.mutexes);
			    else
					CpuKernels::backproject3D<true, false>(imageCount,BP_DATA3D_BLOCK_SIZE,
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						(unsigned)imgX, (unsigned)imgY, (unsigned)imgZ, (size_t)imgX*(size_t)imgY*(size_t)imgZ,
						(unsigned)BP.mdlX, (unsigned)BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ, BP.mutexes);

#endif
			else
#ifdef _CUDA_ENABLED
#ifndef ACC_DOUBLE_PRECISION
			// Wave 14C (D9): Separable Z-phase 3D backprojection for wide Cartesian translations (lean 1-cell + early-exit)
			if (!accUseOrigBackprojectKernel() && imageCount > 0 &&
				d9z::mode() > 0 && d9z::ctx().active && d9z::ctx().dev.T == translation_num &&
				d9z::ctx().dev.imgX == (int)imgX && d9z::ctx().dev.imgY == (int)imgY)
			{
				const d9z::Ctx &zc = d9z::ctx();
				const unsigned npxb = ((unsigned)(imgX * imgY) + d9z::kBlockThreads - 1) / d9z::kBlockThreads;
				const unsigned ny = ctf_premultiplied
					? d9z::chooseNyBp<true>(npxb, imageCount)
					: d9z::chooseNyBp<false>(npxb, imageCount);
				const dim3 zgrid(npxb, ny);
				if (d9z::mode() == 2 && BP.mdlXYZ > 0)
				{
					size_t free_b = 0, tot_b = 0;
					const size_t mdl_bytes = BP.mdlXYZ * sizeof(XFLOAT);
					if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && mdl_bytes * 6ULL < free_b / 2ULL)
					{
						XFLOAT *tr = nullptr, *ti = nullptr, *tw = nullptr;
						XFLOAT *rr = nullptr, *ri = nullptr, *rw = nullptr;
						const bool ok =
							cudaMalloc(&tr, mdl_bytes) == cudaSuccess && cudaMalloc(&ti, mdl_bytes) == cudaSuccess && cudaMalloc(&tw, mdl_bytes) == cudaSuccess &&
							cudaMalloc(&rr, mdl_bytes) == cudaSuccess && cudaMalloc(&ri, mdl_bytes) == cudaSuccess && cudaMalloc(&rw, mdl_bytes) == cudaSuccess;
						if (ok)
						{
							cudaMemsetAsync(tr, 0, mdl_bytes, optStream); cudaMemsetAsync(ti, 0, mdl_bytes, optStream); cudaMemsetAsync(tw, 0, mdl_bytes, optStream);
							cudaMemsetAsync(rr, 0, mdl_bytes, optStream); cudaMemsetAsync(ri, 0, mdl_bytes, optStream); cudaMemsetAsync(rw, 0, mdl_bytes, optStream);
							if (ctf_premultiplied)
								d9z::cuda_kernel_backproject3D_z<true><<<zgrid, d9z::kBlockThreads, 0, optStream>>>(
									d_img_real, d_img_imag, d_weights, d_Minvsigma2s, d_ctfs,
									imageCount, significant_weight, weight_norm, d_eulers,
									tr, ti, tw, BP.maxR2, BP.padding_factor,
									imgX, imgY, imgX * imgY, BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, zc.dev);
							else
								d9z::cuda_kernel_backproject3D_z<false><<<zgrid, d9z::kBlockThreads, 0, optStream>>>(
									d_img_real, d_img_imag, d_weights, d_Minvsigma2s, d_ctfs,
									imageCount, significant_weight, weight_norm, d_eulers,
									tr, ti, tw, BP.maxR2, BP.padding_factor,
									imgX, imgY, imgX * imgY, BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, zc.dev);
							if (ctf_premultiplied)
								cuda_kernel_backproject3D<false, true><<<(unsigned)imageCount, BP_REF3D_BLOCK_SIZE, 0, optStream>>>(
									d_img_real, d_img_imag, trans_x, trans_y, trans_z,
									d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
									rr, ri, rw, BP.maxR, BP.maxR2, BP.padding_factor,
									imgX, imgY, imgZ, imgX * imgY * imgZ, BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
							else
								cuda_kernel_backproject3D<false, false><<<(unsigned)imageCount, BP_REF3D_BLOCK_SIZE, 0, optStream>>>(
									d_img_real, d_img_imag, trans_x, trans_y, trans_z,
									d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
									rr, ri, rw, BP.maxR, BP.maxR2, BP.padding_factor,
									imgX, imgY, imgZ, imgX * imgY * imgZ, BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
							std::vector<XFLOAT> htr(BP.mdlXYZ), hrr(BP.mdlXYZ), htw(BP.mdlXYZ), hrw(BP.mdlXYZ);
							cudaMemcpyAsync(htr.data(), tr, mdl_bytes, cudaMemcpyDeviceToHost, optStream);
							cudaMemcpyAsync(hrr.data(), rr, mdl_bytes, cudaMemcpyDeviceToHost, optStream);
							cudaMemcpyAsync(htw.data(), tw, mdl_bytes, cudaMemcpyDeviceToHost, optStream);
							cudaMemcpyAsync(hrw.data(), rw, mdl_bytes, cudaMemcpyDeviceToHost, optStream);
							cudaStreamSynchronize(optStream);
							double er2 = 0.0, rr2 = 0.0, ew2 = 0.0, rw2 = 0.0;
							for (size_t k = 0; k < BP.mdlXYZ; k++)
							{
								const double dr = (double)htr[k] - (double)hrr[k];
								er2 += dr * dr; rr2 += (double)hrr[k] * (double)hrr[k];
								const double dw = (double)htw[k] - (double)hrw[k];
								ew2 += dw * dw; rw2 += (double)hrw[k] * (double)hrw[k];
							}
							if ((rr2 > 1e-12 && std::sqrt(er2 / rr2) > 5e-4) || (rw2 > 1e-12 && std::sqrt(ew2 / rw2) > 5e-4))
								REPORT_ERROR("RELION_D9_SUMS_Z=2 backproject3D self-check mismatch against stock kernel");
						}
						else
						{
							cudaGetLastError();
						}
						if (tr) cudaFree(tr); if (ti) cudaFree(ti); if (tw) cudaFree(tw);
						if (rr) cudaFree(rr); if (ri) cudaFree(ri); if (rw) cudaFree(rw);
					}
				}
				if (BP.isCompact() && bpCompactMode() == 2)
				{
					verifyBpCompactVsDense(BP, optStream, false, "d9z",
						[&](XFLOAT *dr, XFLOAT *di, XFLOAT *dw, float4 *, const bpcompact::BpCompactPlane *pl) {
							if (ctf_premultiplied)
								d9z::cuda_kernel_backproject3D_z<true><<<zgrid, d9z::kBlockThreads, 0, optStream>>>(
									d_img_real, d_img_imag, d_weights, d_Minvsigma2s, d_ctfs,
									imageCount, significant_weight, weight_norm, d_eulers,
									dr, di, dw, BP.maxR2, BP.padding_factor,
									imgX, imgY, imgX * imgY,
									BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, zc.dev, pl);
							else
								d9z::cuda_kernel_backproject3D_z<false><<<zgrid, d9z::kBlockThreads, 0, optStream>>>(
									d_img_real, d_img_imag, d_weights, d_Minvsigma2s, d_ctfs,
									imageCount, significant_weight, weight_norm, d_eulers,
									dr, di, dw, BP.maxR2, BP.padding_factor,
									imgX, imgY, imgX * imgY,
									BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, zc.dev, pl);
						});
				}
				if (ctf_premultiplied)
					d9z::cuda_kernel_backproject3D_z<true><<<zgrid, d9z::kBlockThreads, 0, optStream>>>(
						d_img_real, d_img_imag, d_weights, d_Minvsigma2s, d_ctfs,
						imageCount, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR2, BP.padding_factor,
						imgX, imgY, imgX * imgY,
						BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, zc.dev, bp_planes);
				else
					d9z::cuda_kernel_backproject3D_z<false><<<zgrid, d9z::kBlockThreads, 0, optStream>>>(
						d_img_real, d_img_imag, d_weights, d_Minvsigma2s, d_ctfs,
						imageCount, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR2, BP.padding_factor,
						imgX, imgY, imgX * imgY,
						BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, zc.dev, bp_planes);
			}
			else if (!accUseOrigBackprojectKernel() &&
				imageCount <= ACC_TILED_MAX_ORIENTATIONS &&
				(translation_num <= ACC_TILED_MAX_TRANSLATIONS || tomoRefineOptMode() > 0))
			{
					if (imageCount > 0)
					{
						dim3 grid(((unsigned)(imgX * imgY) + BP_TILED_BLOCK_SIZE - 1) / BP_TILED_BLOCK_SIZE, (unsigned)imageCount);
						size_t smem = 3 * translation_num * sizeof(XFLOAT);
						static const bool bb7_requested = !(std::getenv("RELION_BB7_BPAGG") != nullptr && std::getenv("RELION_BB7_BPAGG")[0] == '0');
						const int dev_major = relion_cuda::deviceComputeMajor();
						const bool bb7 = relion_cuda::allowsVoltaPaths(dev_major) && bb7_requested;
						static const bool bp8 = !(std::getenv("RELION_BP8") != nullptr && std::getenv("RELION_BP8")[0] == '0');
						static_assert(i86tab::kBp8MaxT == BP8_CAP_PAIRS, "i86tab::kBp8MaxT must equal BP8_CAP_PAIRS");
						if (bp8 && bb7 && (translation_num <= BP8_CAP_PAIRS || tomoRefineOptMode() > 0))
						{
							static const int bp8_split_env = std::getenv("RELION_BP8_SPLIT") ? std::atoi(std::getenv("RELION_BP8_SPLIT")) : 0;
							static const bool h13_policy = !(std::getenv("RELION_H13_BP8POLICY") != nullptr && std::getenv("RELION_H13_BP8POLICY")[0] == '0');
							const unsigned npxb = ((unsigned)(imgX * imgY) + BP8_THREADS - 1) / BP8_THREADS;
							static std::atomic<int> bp8_nsm_cache[64];
							int bp8_dev = 0;
							unsigned ny = 1;
							if (bp8_split_env > 0)
								ny = (unsigned)bp8_split_env;
							else if (h13_policy)
							{
								// Multi-GPU safe per-device resident block capacity cache
								static std::atomic<unsigned> resident_cache[64];
								if (cudaGetDevice(&bp8_dev) != cudaSuccess)
								{
									bp8_dev = 0;
									cudaGetLastError();
								}
								unsigned resident = (bp8_dev >= 0 && bp8_dev < 64) ? resident_cache[bp8_dev].load(std::memory_order_relaxed) : 0u;
								if (resident == 0u)
								{
									int nsm = (bp8_dev >= 0 && bp8_dev < 64) ? bp8_nsm_cache[bp8_dev].load(std::memory_order_relaxed) : 0;
									if (nsm <= 0)
									{
										nsm = 1;
										cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, bp8_dev);
										if (bp8_dev >= 0 && bp8_dev < 64)
											bp8_nsm_cache[bp8_dev].store(nsm, std::memory_order_relaxed);
									}
									int bps = 1;
									cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, cuda_kernel_backproject3D_bp8<false>, BP8_THREADS, 0);
									resident = (unsigned)std::max(1, nsm * std::max(1, bps));
									if (bp8_dev >= 0 && bp8_dev < 64)
										resident_cache[bp8_dev].store(resident, std::memory_order_relaxed);
								}
								if (npxb >= resident)
									ny = 1;
								else
								{
									ny = std::min(16u, (4u * resident + npxb - 1) / npxb);
									ny = std::min(ny, (unsigned)std::max(1ul, imageCount / 8));
								}
							}
							else
								ny = (unsigned)std::max(1ul, std::min(4ul, (600ul + npxb - 1) / npxb));
							if (ny > imageCount) ny = (unsigned)std::max(1ul, imageCount);
							if (ny < 1) ny = 1;
							const dim3 nblk(npxb, ny);
							const i86tab::Ctx &tc = i86tab::ctx();
							const bool tc_same = tc.T == translation_num && tc.np == (unsigned long)imgX * (unsigned long)imgY &&
									tc.src_bp == d_img_real && tc.trans_x == trans_x;
							const int e3m = e3inner::mode();
							float4 * const bp_inner = (e3m > 0 && BP.d_inner != NULL && BP.innerR > 0) ? BP.d_inner : nullptr;
							const int bp_in_r = (bp_inner != nullptr) ? BP.innerR : 0;
							const int bp_in_rep = (bp_inner != nullptr) ? BP.innerRep : 1;
							const size_t bp_in_xyz = (bp_inner != nullptr) ? BP.innerXYZ : 0;

							// Wave 2B: Chunked BP8 + E3 inner-sphere for Mode A 3D fine T > BP8_CAP_PAIRS (512)
							if (translation_num > BP8_CAP_PAIRS)
							{
								auto launchBp8Chunked = [&](XFLOAT *dst_r, XFLOAT *dst_i, XFLOAT *dst_w, float4 *dst_in, int in_r_arg, int in_rep_arg, size_t in_xyz_arg, const bpcompact::BpCompactPlane *planes_arg)
								{
									for (unsigned long t0 = 0; t0 < translation_num; t0 += BP8_CAP_PAIRS)
									{
										const unsigned t_chunk = (unsigned)std::min<unsigned long>((unsigned long)BP8_CAP_PAIRS, translation_num - t0);
										if (ctf_premultiplied)
											cuda_kernel_backproject3D_bp8<true><<<nblk, BP8_THREADS, 0, optStream>>>(
												d_img_real, d_img_imag, trans_x + t0, trans_y + t0,
												d_weights, d_Minvsigma2s, d_ctfs,
												t_chunk, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
												dst_r, dst_i, dst_w,
												BP.maxR2, BP.padding_factor,
												imgX, imgY, imgX * imgY,
												BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
												nullptr, nullptr, dst_in, in_r_arg, in_rep_arg, in_xyz_arg,
												AccProjectorKernel(), (unsigned)translation_num, (unsigned)t0, planes_arg);
										else
											cuda_kernel_backproject3D_bp8<false><<<nblk, BP8_THREADS, 0, optStream>>>(
												d_img_real, d_img_imag, trans_x + t0, trans_y + t0,
												d_weights, d_Minvsigma2s, d_ctfs,
												t_chunk, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
												dst_r, dst_i, dst_w,
												BP.maxR2, BP.padding_factor,
												imgX, imgY, imgX * imgY,
												BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
												nullptr, nullptr, dst_in, in_r_arg, in_rep_arg, in_xyz_arg,
												AccProjectorKernel(), (unsigned)translation_num, (unsigned)t0, planes_arg);
									}
								};
								if (tomoRefineOptMode() == 2 && BP.mdlXYZ > 0)
								{
									static std::atomic<unsigned long long> bp8_chunk_chk_ctr{0};
									const unsigned long long cidx = bp8_chunk_chk_ctr.fetch_add(1, std::memory_order_relaxed);
									if (cidx < 8ULL || (cidx & 63ULL) == 0ULL)
									{
										size_t free_b = 0, total_b = 0;
										const size_t vol_b = BP.mdlXYZ * sizeof(XFLOAT);
										const size_t in_b = (bp_inner != nullptr) ? ((size_t)bp_in_rep * bp_in_xyz * sizeof(float4)) : 0;
										if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && 6 * vol_b + in_b < free_b / 2)
										{
											XFLOAT *tr = nullptr, *ti = nullptr, *tw = nullptr;
											XFLOAT *rr = nullptr, *ri = nullptr, *rw = nullptr;
											float4 *tin = nullptr;
											const bool ok =
												cudaMalloc(&tr, vol_b) == cudaSuccess && cudaMalloc(&ti, vol_b) == cudaSuccess && cudaMalloc(&tw, vol_b) == cudaSuccess &&
												cudaMalloc(&rr, vol_b) == cudaSuccess && cudaMalloc(&ri, vol_b) == cudaSuccess && cudaMalloc(&rw, vol_b) == cudaSuccess &&
												(in_b == 0 || cudaMalloc(&tin, in_b) == cudaSuccess);
											if (ok)
											{
												cudaMemsetAsync(tr, 0, vol_b, optStream); cudaMemsetAsync(ti, 0, vol_b, optStream); cudaMemsetAsync(tw, 0, vol_b, optStream);
												cudaMemsetAsync(rr, 0, vol_b, optStream); cudaMemsetAsync(ri, 0, vol_b, optStream); cudaMemsetAsync(rw, 0, vol_b, optStream);
												if (tin != nullptr) cudaMemsetAsync(tin, 0, in_b, optStream);
												launchBp8Chunked(tr, ti, tw, tin, bp_in_r, bp_in_rep, bp_in_xyz, nullptr);
												if (tin != nullptr)
													e3inner::launchFlushInnerToMdl(tin, bp_in_r, bp_in_rep, bp_in_xyz, tr, ti, tw,
														(size_t)BP.mdlX, (size_t)BP.mdlX * (size_t)BP.mdlY, BP.mdlInitY, BP.mdlInitZ, optStream);
												if (ctf_premultiplied)
													cuda_kernel_backproject3D<false, true><<<imageCount, BP_REF3D_BLOCK_SIZE, 0, optStream>>>(
														d_img_real, d_img_imag, trans_x, trans_y, trans_z,
														d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
														rr, ri, rw, BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgZ, imgX * imgY * imgZ,
														BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
												else
													cuda_kernel_backproject3D<false, false><<<imageCount, BP_REF3D_BLOCK_SIZE, 0, optStream>>>(
														d_img_real, d_img_imag, trans_x, trans_y, trans_z,
														d_weights, d_Minvsigma2s, d_ctfs, translation_num, significant_weight, weight_norm, d_eulers,
														rr, ri, rw, BP.maxR, BP.maxR2, BP.padding_factor, imgX, imgY, imgZ, imgX * imgY * imgZ,
														BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
												std::vector<XFLOAT> htr(BP.mdlXYZ), hti(BP.mdlXYZ), htw(BP.mdlXYZ), hrr(BP.mdlXYZ), hri(BP.mdlXYZ), hrw(BP.mdlXYZ);
												cudaMemcpyAsync(htr.data(), tr, vol_b, cudaMemcpyDeviceToHost, optStream);
												cudaMemcpyAsync(hti.data(), ti, vol_b, cudaMemcpyDeviceToHost, optStream);
												cudaMemcpyAsync(htw.data(), tw, vol_b, cudaMemcpyDeviceToHost, optStream);
												cudaMemcpyAsync(hrr.data(), rr, vol_b, cudaMemcpyDeviceToHost, optStream);
												cudaMemcpyAsync(hri.data(), ri, vol_b, cudaMemcpyDeviceToHost, optStream);
												cudaMemcpyAsync(hrw.data(), rw, vol_b, cudaMemcpyDeviceToHost, optStream);
												cudaStreamSynchronize(optStream);
												double er = 0, rr2 = 0, ei = 0, ri2 = 0, ew = 0, rw2 = 0;
												for (size_t idx = 0; idx < BP.mdlXYZ; ++idx)
												{
													if (!std::isfinite((double)htr[idx]) || !std::isfinite((double)hti[idx]) || !std::isfinite((double)htw[idx]) ||
													    !std::isfinite((double)hrr[idx]) || !std::isfinite((double)hri[idx]) || !std::isfinite((double)hrw[idx]))
														REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 chunked BP8 non-finite value");
													const double dr = (double)htr[idx] - (double)hrr[idx]; er += dr * dr; rr2 += (double)hrr[idx] * (double)hrr[idx];
													const double di = (double)hti[idx] - (double)hri[idx]; ei += di * di; ri2 += (double)hri[idx] * (double)hri[idx];
													const double dw = (double)htw[idx] - (double)hrw[idx]; ew += dw * dw; rw2 += (double)hrw[idx] * (double)hrw[idx];
												}
												const double rel_r = (rr2 > 0) ? std::sqrt(er / rr2) : std::sqrt(er);
												const double rel_i = (ri2 > 0) ? std::sqrt(ei / ri2) : std::sqrt(ei);
												const double rel_w = (rw2 > 0) ? std::sqrt(ew / rw2) : std::sqrt(ew);
												if (rel_r > 1e-4 || rel_i > 1e-4 || rel_w > 1e-4)
													REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 chunked BP8 mismatch vs cuda_kernel_backproject3D");
											}
											else
												cudaGetLastError();
											if (tr) cudaFree(tr); if (ti) cudaFree(ti); if (tw) cudaFree(tw);
											if (rr) cudaFree(rr); if (ri) cudaFree(ri); if (rw) cudaFree(rw);
											if (tin) cudaFree(tin);
										}
									}
								}
								if (BP.isCompact() && bpCompactMode() == 2)
								{
									verifyBpCompactVsDense(BP, optStream, bp_inner != nullptr, "bp8_chunked",
										[&](XFLOAT *dr, XFLOAT *di, XFLOAT *dw, float4 *din, const bpcompact::BpCompactPlane *pl) {
											launchBp8Chunked(dr, di, dw, din, bp_in_r, bp_in_rep, bp_in_xyz, pl);
										});
								}
								launchBp8Chunked(BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight, bp_inner, bp_in_r, bp_in_rep, bp_in_xyz, bp_planes);
							}
							else
							{
							// Optional E3=2 isolated live self-check (once per 64 calls to keep =2 gate fast)
							if (e3m == 2 && bp_inner != nullptr && BP.mdlXYZ > 0)
							{
								static std::atomic<unsigned long long> e3_chk_counter{0};
								if ((e3_chk_counter.fetch_add(1, std::memory_order_relaxed) & 63ULL) == 0ULL)
								{
									size_t free_b = 0, total_b = 0;
									const size_t vol_b = BP.mdlXYZ * sizeof(XFLOAT);
									const size_t in_b = (size_t)bp_in_rep * bp_in_xyz * sizeof(float4);
									if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && 6 * vol_b + in_b < free_b / 2)
									{
										XFLOAT *tr = nullptr, *ti = nullptr, *tw = nullptr;
										XFLOAT *rr = nullptr, *ri = nullptr, *rw = nullptr;
										float4 *tin = nullptr;
										if (cudaMalloc(&tr, vol_b) == cudaSuccess && cudaMalloc(&ti, vol_b) == cudaSuccess && cudaMalloc(&tw, vol_b) == cudaSuccess &&
										    cudaMalloc(&rr, vol_b) == cudaSuccess && cudaMalloc(&ri, vol_b) == cudaSuccess && cudaMalloc(&rw, vol_b) == cudaSuccess &&
										    cudaMalloc(&tin, in_b) == cudaSuccess)
										{
											cudaMemsetAsync(tr, 0, vol_b, optStream); cudaMemsetAsync(ti, 0, vol_b, optStream); cudaMemsetAsync(tw, 0, vol_b, optStream);
											cudaMemsetAsync(rr, 0, vol_b, optStream); cudaMemsetAsync(ri, 0, vol_b, optStream); cudaMemsetAsync(rw, 0, vol_b, optStream);
											cudaMemsetAsync(tin, 0, in_b, optStream);
											if (ctf_premultiplied)
											{
												cuda_kernel_backproject3D_bp8<true><<<nblk,BP8_THREADS,0,optStream>>>(
													d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
													(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
													tr, ti, tw, BP.maxR2, BP.padding_factor, imgX, imgY, imgX*imgY,
													BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, nullptr, nullptr, tin, bp_in_r, bp_in_rep, bp_in_xyz);
												cuda_kernel_backproject3D_bp8<true><<<nblk,BP8_THREADS,0,optStream>>>(
													d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
													(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
													rr, ri, rw, BP.maxR2, BP.padding_factor, imgX, imgY, imgX*imgY,
													BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
											}
											else
											{
												cuda_kernel_backproject3D_bp8<false><<<nblk,BP8_THREADS,0,optStream>>>(
													d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
													(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
													tr, ti, tw, BP.maxR2, BP.padding_factor, imgX, imgY, imgX*imgY,
													BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, nullptr, nullptr, tin, bp_in_r, bp_in_rep, bp_in_xyz);
												cuda_kernel_backproject3D_bp8<false><<<nblk,BP8_THREADS,0,optStream>>>(
													d_img_real, d_img_imag, trans_x, trans_y, d_weights, d_Minvsigma2s, d_ctfs,
													(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
													rr, ri, rw, BP.maxR2, BP.padding_factor, imgX, imgY, imgX*imgY,
													BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ);
											}
											e3inner::launchFlushInnerToMdl(tin, bp_in_r, bp_in_rep, bp_in_xyz, tr, ti, tw,
													(size_t)BP.mdlX, (size_t)BP.mdlX * (size_t)BP.mdlY, BP.mdlInitY, BP.mdlInitZ, optStream);
											std::vector<XFLOAT> htr(BP.mdlXYZ), hti(BP.mdlXYZ), htw(BP.mdlXYZ), hrr(BP.mdlXYZ), hri(BP.mdlXYZ), hrw(BP.mdlXYZ);
											cudaMemcpyAsync(htr.data(), tr, vol_b, cudaMemcpyDeviceToHost, optStream);
											cudaMemcpyAsync(hti.data(), ti, vol_b, cudaMemcpyDeviceToHost, optStream);
											cudaMemcpyAsync(htw.data(), tw, vol_b, cudaMemcpyDeviceToHost, optStream);
											cudaMemcpyAsync(hrr.data(), rr, vol_b, cudaMemcpyDeviceToHost, optStream);
											cudaMemcpyAsync(hri.data(), ri, vol_b, cudaMemcpyDeviceToHost, optStream);
											cudaMemcpyAsync(hrw.data(), rw, vol_b, cudaMemcpyDeviceToHost, optStream);
											cudaStreamSynchronize(optStream);
											double er = 0, rr2 = 0, ei = 0, ri2 = 0, ew = 0, rw2 = 0;
											for (size_t idx = 0; idx < BP.mdlXYZ; ++idx)
											{
												const double dr = (double)htr[idx] - (double)hrr[idx]; er += dr*dr; rr2 += (double)hrr[idx]*(double)hrr[idx];
												const double di = (double)hti[idx] - (double)hri[idx]; ei += di*di; ri2 += (double)hri[idx]*(double)hri[idx];
												const double dw = (double)htw[idx] - (double)hrw[idx]; ew += dw*dw; rw2 += (double)hrw[idx]*(double)hrw[idx];
											}
											const double rel_r = (rr2 > 0) ? std::sqrt(er / rr2) : std::sqrt(er);
											const double rel_i = (ri2 > 0) ? std::sqrt(ei / ri2) : std::sqrt(ei);
											const double rel_w = (rw2 > 0) ? std::sqrt(ew / rw2) : std::sqrt(ew);
											if (rel_r > 1e-4 || rel_i > 1e-4 || rel_w > 1e-4)
												REPORT_ERROR("RELION_E3_BP8_INNER=2 self-check mismatch vs baseline BP8");
										}
										else
										{
											cudaGetLastError(); // clear sticky cudaErrorMemoryAllocation on partial OOM
										}
										if (tr) cudaFree(tr); if (ti) cudaFree(ti); if (tw) cudaFree(tw);
										if (rr) cudaFree(rr); if (ri) cudaFree(ri); if (rw) cudaFree(rw);
										if (tin) cudaFree(tin);
									}
								}
							}
							auto launchBp8Std = [&](XFLOAT *dst_r, XFLOAT *dst_i, XFLOAT *dst_w, float4 *dst_in, int in_r_arg, int in_rep_arg, size_t in_xyz_arg, const bpcompact::BpCompactPlane *planes_arg)
							{
								if (tc.bp_col && tc_same)
								{
									const size_t colsm = (size_t)translation_num * BP8_THREADS * sizeof(float2);
									const bool pack = (i86tab::bp8Col() == 2);
									unsigned nyc = ny;
									if (bp8_split_env <= 0 && h13_policy)
									{
										// B2-3: Static per-(device, pack, T) cache -- zero repeated driver/occupancy queries
										static std::atomic<unsigned> col_resident_cache[64][2][BP8_CAP_PAIRS + 1];
										int dev = bp8_dev;
										if (dev < 0)
										{
											if (cudaGetDevice(&dev) != cudaSuccess)
											{
												dev = 0;
												cudaGetLastError();
											}
										}
										const int p_idx = pack ? 1 : 0;
										const bool cacheable = (dev >= 0 && dev < 64 && translation_num <= BP8_CAP_PAIRS);
										unsigned res_c = cacheable ? col_resident_cache[dev][p_idx][translation_num].load(std::memory_order_relaxed) : 0u;
										if (res_c == 0u)
										{
											int nsm = (dev >= 0 && dev < 64) ? bp8_nsm_cache[dev].load(std::memory_order_relaxed) : 0;
											if (nsm <= 0)
											{
												nsm = 1;
												cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
												if (dev >= 0 && dev < 64)
													bp8_nsm_cache[dev].store(nsm, std::memory_order_relaxed);
											}
											int bps = 1;
											cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, pack ? cuda_kernel_backproject3D_bp8<false, 3, true> :
													cuda_kernel_backproject3D_bp8<false, 3, false>, BP8_THREADS, colsm);
											res_c = (unsigned)std::max(1, nsm * std::max(1, bps));
											if (cacheable)
												col_resident_cache[dev][p_idx][translation_num].store(res_c, std::memory_order_relaxed);
										}
										nyc = 1;
										if (npxb < res_c)
										{
											nyc = std::min(16u, (4u * res_c + npxb - 1) / npxb);
											nyc = std::min(nyc, (unsigned)std::max(1ul, imageCount / 8));
										}
										if (nyc > imageCount) nyc = (unsigned)std::max(1ul, imageCount);
										if (nyc < 1) nyc = 1;
									}
									const dim3 nblkc(npxb, nyc);
#define I86_BP8_COL_LAUNCH(PREM, PACK) \
									cuda_kernel_backproject3D_bp8<PREM, 3, PACK><<<nblkc,BP8_THREADS,colsm,optStream>>>( \
										d_img_real, d_img_imag, trans_x, trans_y, \
										d_weights, d_Minvsigma2s, d_ctfs, \
										(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers, \
										dst_r, dst_i, dst_w, \
										BP.maxR2, BP.padding_factor, \
										imgX, imgY, imgX*imgY, \
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, tc.bp, tc.chk, \
										dst_in, in_r_arg, in_rep_arg, in_xyz_arg, AccProjectorKernel(), 0u, 0u, planes_arg)
									if (ctf_premultiplied) { if (pack) I86_BP8_COL_LAUNCH(true, true); else I86_BP8_COL_LAUNCH(true, false); }
									else                   { if (pack) I86_BP8_COL_LAUNCH(false, true); else I86_BP8_COL_LAUNCH(false, false); }
#undef I86_BP8_COL_LAUNCH
								}
								else if (tc.bp != nullptr && tc_same)
								{
#define I86_BP8_TAB_LAUNCH(PREM, TABMODE, CHK) \
									cuda_kernel_backproject3D_bp8<PREM, TABMODE><<<nblk,BP8_THREADS,0,optStream>>>( \
										d_img_real, d_img_imag, trans_x, trans_y, \
										d_weights, d_Minvsigma2s, d_ctfs, \
										(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers, \
										dst_r, dst_i, dst_w, \
										BP.maxR2, BP.padding_factor, \
										imgX, imgY, imgX*imgY, \
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, tc.bp, CHK, \
										dst_in, in_r_arg, in_rep_arg, in_xyz_arg, AccProjectorKernel(), 0u, 0u, planes_arg)
									if (tc.chk != nullptr)
									{
										if (ctf_premultiplied) I86_BP8_TAB_LAUNCH(true, 2, tc.chk);
										else                   I86_BP8_TAB_LAUNCH(false, 2, tc.chk);
									}
									else
									{
										if (ctf_premultiplied) I86_BP8_TAB_LAUNCH(true, 1, nullptr);
										else                   I86_BP8_TAB_LAUNCH(false, 1, nullptr);
									}
#undef I86_BP8_TAB_LAUNCH
								}
								else if (ctf_premultiplied)
									cuda_kernel_backproject3D_bp8<true><<<nblk,BP8_THREADS,0,optStream>>>(
										d_img_real, d_img_imag, trans_x, trans_y,
										d_weights, d_Minvsigma2s, d_ctfs,
										(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
										dst_r, dst_i, dst_w,
										BP.maxR2, BP.padding_factor,
										imgX, imgY, imgX*imgY,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
										nullptr, nullptr, dst_in, in_r_arg, in_rep_arg, in_xyz_arg,
										AccProjectorKernel(), 0u, 0u, planes_arg);
								else
									cuda_kernel_backproject3D_bp8<false><<<nblk,BP8_THREADS,0,optStream>>>(
										d_img_real, d_img_imag, trans_x, trans_y,
										d_weights, d_Minvsigma2s, d_ctfs,
										(unsigned)translation_num, (unsigned)imageCount, significant_weight, weight_norm, d_eulers,
										dst_r, dst_i, dst_w,
										BP.maxR2, BP.padding_factor,
										imgX, imgY, imgX*imgY,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
										nullptr, nullptr, dst_in, in_r_arg, in_rep_arg, in_xyz_arg,
										AccProjectorKernel(), 0u, 0u, planes_arg);
							};
							if (BP.isCompact() && bpCompactMode() == 2)
							{
								verifyBpCompactVsDense(BP, optStream, bp_inner != nullptr, "bp8",
									[&](XFLOAT *dr, XFLOAT *di, XFLOAT *dw, float4 *din, const bpcompact::BpCompactPlane *pl) {
										launchBp8Std(dr, di, dw, din, bp_in_r, bp_in_rep, bp_in_xyz, pl);
									});
							}
							launchBp8Std(BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight, bp_inner, bp_in_r, bp_in_rep, bp_in_xyz, bp_planes);
							}
						}
						else if (translation_num > ACC_TILED_MAX_TRANSLATIONS)
						{
							if (BP.isCompact() && bpCompactMode() == 2)
							{
								verifyBpCompactVsDense(BP, optStream, false, "stock_wide_t",
									[&](XFLOAT *dr, XFLOAT *di, XFLOAT *dw, float4 *, const bpcompact::BpCompactPlane *pl) {
										if (ctf_premultiplied)
											cuda_kernel_backproject3D<false, true><<<imageCount,BP_REF3D_BLOCK_SIZE,0,optStream>>>(
												d_img_real, d_img_imag, trans_x, trans_y, trans_z,
												d_weights, d_Minvsigma2s, d_ctfs,
												translation_num, significant_weight, weight_norm, d_eulers,
												dr, di, dw, BP.maxR, BP.maxR2, BP.padding_factor,
												imgX, imgY, imgZ, imgX*imgY*imgZ,
												BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
												nullptr, 0u, pl);
										else
											cuda_kernel_backproject3D<false, false><<<imageCount,BP_REF3D_BLOCK_SIZE,0,optStream>>>(
												d_img_real, d_img_imag, trans_x, trans_y, trans_z,
												d_weights, d_Minvsigma2s, d_ctfs,
												translation_num, significant_weight, weight_norm, d_eulers,
												dr, di, dw, BP.maxR, BP.maxR2, BP.padding_factor,
												imgX, imgY, imgZ, imgX*imgY*imgZ,
												BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
												nullptr, 0u, pl);
									});
							}
							if (ctf_premultiplied)
								cuda_kernel_backproject3D<false, true><<<imageCount,BP_REF3D_BLOCK_SIZE,0,optStream>>>(
									d_img_real, d_img_imag, trans_x, trans_y, trans_z,
									d_weights, d_Minvsigma2s, d_ctfs,
									translation_num, significant_weight, weight_norm, d_eulers,
									BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
									BP.maxR, BP.maxR2, BP.padding_factor,
									imgX, imgY, imgZ, imgX*imgY*imgZ,
									BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
									nullptr, 0u, bp_planes);
							else
								cuda_kernel_backproject3D<false, false><<<imageCount,BP_REF3D_BLOCK_SIZE,0,optStream>>>(
									d_img_real, d_img_imag, trans_x, trans_y, trans_z,
									d_weights, d_Minvsigma2s, d_ctfs,
									translation_num, significant_weight, weight_norm, d_eulers,
									BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
									BP.maxR, BP.maxR2, BP.padding_factor,
									imgX, imgY, imgZ, imgX*imgY*imgZ,
									BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
									nullptr, 0u, bp_planes);
						}
						else if (bb7 && (BP_TILED_BLOCK_SIZE % 32) == 0)
						{
							if (BP.isCompact() && bpCompactMode() == 2)
							{
								verifyBpCompactVsDense(BP, optStream, false, "tiled_agg",
									[&](XFLOAT *dr, XFLOAT *di, XFLOAT *dw, float4 *, const bpcompact::BpCompactPlane *pl) {
										if (ctf_premultiplied)
											cuda_kernel_backproject3D_tiled<true, BP_TILED_BLOCK_SIZE, true><<<grid,BP_TILED_BLOCK_SIZE,smem,optStream>>>(
												d_img_real, d_img_imag, trans_x, trans_y,
												d_weights, d_Minvsigma2s, d_ctfs,
												translation_num, significant_weight, weight_norm, d_eulers,
												dr, di, dw, BP.maxR2, BP.padding_factor,
												imgX, imgY, imgX*imgY,
												BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, pl);
										else
											cuda_kernel_backproject3D_tiled<false, BP_TILED_BLOCK_SIZE, true><<<grid,BP_TILED_BLOCK_SIZE,smem,optStream>>>(
												d_img_real, d_img_imag, trans_x, trans_y,
												d_weights, d_Minvsigma2s, d_ctfs,
												translation_num, significant_weight, weight_norm, d_eulers,
												dr, di, dw, BP.maxR2, BP.padding_factor,
												imgX, imgY, imgX*imgY,
												BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, pl);
									});
							}
							if (ctf_premultiplied)
								cuda_kernel_backproject3D_tiled<true, BP_TILED_BLOCK_SIZE, true><<<grid,BP_TILED_BLOCK_SIZE,smem,optStream>>>(
									d_img_real, d_img_imag, trans_x, trans_y,
									d_weights, d_Minvsigma2s, d_ctfs,
									translation_num, significant_weight, weight_norm, d_eulers,
									BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
									BP.maxR2, BP.padding_factor,
									imgX, imgY, imgX*imgY,
									BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, bp_planes);
							else
								cuda_kernel_backproject3D_tiled<false, BP_TILED_BLOCK_SIZE, true><<<grid,BP_TILED_BLOCK_SIZE,smem,optStream>>>(
									d_img_real, d_img_imag, trans_x, trans_y,
									d_weights, d_Minvsigma2s, d_ctfs,
									translation_num, significant_weight, weight_norm, d_eulers,
									BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
									BP.maxR2, BP.padding_factor,
									imgX, imgY, imgX*imgY,
									BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, bp_planes);
						}
						else
						{
							if (BP.isCompact() && bpCompactMode() == 2)
							{
								verifyBpCompactVsDense(BP, optStream, false, "tiled",
									[&](XFLOAT *dr, XFLOAT *di, XFLOAT *dw, float4 *, const bpcompact::BpCompactPlane *pl) {
										if (ctf_premultiplied)
											cuda_kernel_backproject3D_tiled<true, BP_TILED_BLOCK_SIZE><<<grid,BP_TILED_BLOCK_SIZE,smem,optStream>>>(
												d_img_real, d_img_imag, trans_x, trans_y,
												d_weights, d_Minvsigma2s, d_ctfs,
												translation_num, significant_weight, weight_norm, d_eulers,
												dr, di, dw, BP.maxR2, BP.padding_factor,
												imgX, imgY, imgX*imgY,
												BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, pl);
										else
											cuda_kernel_backproject3D_tiled<false, BP_TILED_BLOCK_SIZE><<<grid,BP_TILED_BLOCK_SIZE,smem,optStream>>>(
												d_img_real, d_img_imag, trans_x, trans_y,
												d_weights, d_Minvsigma2s, d_ctfs,
												translation_num, significant_weight, weight_norm, d_eulers,
												dr, di, dw, BP.maxR2, BP.padding_factor,
												imgX, imgY, imgX*imgY,
												BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, pl);
									});
							}
							if (ctf_premultiplied)
								cuda_kernel_backproject3D_tiled<true, BP_TILED_BLOCK_SIZE><<<grid,BP_TILED_BLOCK_SIZE,smem,optStream>>>(
									d_img_real, d_img_imag, trans_x, trans_y,
									d_weights, d_Minvsigma2s, d_ctfs,
									translation_num, significant_weight, weight_norm, d_eulers,
									BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
									BP.maxR2, BP.padding_factor,
									imgX, imgY, imgX*imgY,
									BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, bp_planes);
							else
								cuda_kernel_backproject3D_tiled<false, BP_TILED_BLOCK_SIZE><<<grid,BP_TILED_BLOCK_SIZE,smem,optStream>>>(
									d_img_real, d_img_imag, trans_x, trans_y,
									d_weights, d_Minvsigma2s, d_ctfs,
									translation_num, significant_weight, weight_norm, d_eulers,
									BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
									BP.maxR2, BP.padding_factor,
									imgX, imgY, imgX*imgY,
									BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, bp_planes);
						}
					}
				}
			    else
#endif /* !ACC_DOUBLE_PRECISION */
			    {
#ifndef ACC_DOUBLE_PRECISION
					if (imageCount > 0 && BP.isCompact() && bpCompactMode() == 2)
					{
						verifyBpCompactVsDense(BP, optStream, false, "stock",
							[&](XFLOAT *dr, XFLOAT *di, XFLOAT *dw, float4 *, const bpcompact::BpCompactPlane *pl) {
								if (ctf_premultiplied)
									cuda_kernel_backproject3D<false, true><<<imageCount,BP_REF3D_BLOCK_SIZE,0,optStream>>>(
										d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs,
										translation_num, significant_weight, weight_norm, d_eulers,
										dr, di, dw, BP.maxR, BP.maxR2, BP.padding_factor,
										imgX, imgY, imgZ, imgX*imgY*imgZ,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
										nullptr, 0u, pl);
								else
									cuda_kernel_backproject3D<false, false><<<imageCount,BP_REF3D_BLOCK_SIZE,0,optStream>>>(
										d_img_real, d_img_imag, trans_x, trans_y, trans_z,
										d_weights, d_Minvsigma2s, d_ctfs,
										translation_num, significant_weight, weight_norm, d_eulers,
										dr, di, dw, BP.maxR, BP.maxR2, BP.padding_factor,
										imgX, imgY, imgZ, imgX*imgY*imgZ,
										BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ,
										nullptr, 0u, pl);
							});
					}
#endif
			    if(ctf_premultiplied)
					cuda_kernel_backproject3D<false, true><<<imageCount,BP_REF3D_BLOCK_SIZE,0,optStream>>>(
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ,
						nullptr, 0u, bp_planes);
			    else
					cuda_kernel_backproject3D<false, false><<<imageCount,BP_REF3D_BLOCK_SIZE,0,optStream>>>(
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ,
						nullptr, 0u, bp_planes);
			    }
#elif _HIP_ENABLED
			    if(ctf_premultiplied)
					hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject3D<false, true>), dim3(imageCount), dim3(BP_REF3D_BLOCK_SIZE), 0, optStream,
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ);
			    else
					hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_backproject3D<false, false>), dim3(imageCount), dim3(BP_REF3D_BLOCK_SIZE), 0, optStream,
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ);
#elif _SYCL_ENABLED
				if(ctf_premultiplied)
					syclKernels::backproject3D<false, true, false>(imageCount, BP_REF3D_BLOCK_SIZE,
						projector,
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, BP.mdlXYZ, optStream);
				else
					syclKernels::backproject3D<false, false, false>(imageCount, BP_REF3D_BLOCK_SIZE,
						projector,
						d_img_real, d_img_imag,
						trans_x, trans_y, trans_z,
						d_weights, d_Minvsigma2s, d_ctfs,
						translation_num, significant_weight, weight_norm, d_eulers,
						BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
						BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
						imgX, imgY, imgZ, imgX*imgY*imgZ,
						BP.mdlX, BP.mdlY, BP.mdlInitY, BP.mdlInitZ, BP.mdlXYZ, optStream);
#else
			if(ctf_premultiplied)
				CpuKernels::backprojectRef3D<true>(imageCount,
					d_img_real, d_img_imag,
					trans_x, trans_y,
					d_weights, d_Minvsigma2s, d_ctfs,
					translation_num, significant_weight, weight_norm, d_eulers,
					BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
					BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
					(unsigned)imgX, (unsigned)imgY, (unsigned)imgZ, (size_t)imgX*(size_t)imgY*(size_t)imgZ,
					(unsigned)BP.mdlX, (unsigned)BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ, BP.mutexes);
			else
				CpuKernels::backprojectRef3D<false>(imageCount,
					d_img_real, d_img_imag,
					trans_x, trans_y,
					d_weights, d_Minvsigma2s, d_ctfs,
					translation_num, significant_weight, weight_norm, d_eulers,
					BP.d_mdlReal, BP.d_mdlImag, BP.d_mdlWeight,
					BP.maxR, BP.maxR2, (XFLOAT)BP.padding_factor,
					(unsigned)imgX, (unsigned)imgY, (unsigned)imgZ, (size_t)imgX*(size_t)imgY*(size_t)imgZ,
					(unsigned)BP.mdlX, (unsigned)BP.mdlY, BP.mdlInitY, 	BP.mdlInitZ, BP.mutexes);
#endif
		} // do_grad is false
	#ifdef _CUDA_ENABLED
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
	#elif _HIP_ENABLED
		LAUNCH_HANDLE_ERROR(hipGetLastError());
	#endif
	}
}

#define WEIGHT_MAP_BLOCK_SIZE 512

void mapAllWeightsToMweights(
		unsigned long * d_iorient, //projectorPlan.iorientclasses
		XFLOAT * d_allweights, //allWeights
		XFLOAT * d_mweights, //Mweight
		unsigned long orientation_num, //projectorPlan.orientation_num
		unsigned long translation_num, //translation_num
		deviceStream_t stream
		)
{
	size_t combinations = orientation_num*translation_num;
	int grid_size = ceil((float)(combinations)/(float)WEIGHT_MAP_BLOCK_SIZE);
#ifdef _CUDA_ENABLED
	cuda_kernel_allweights_to_mweights<<< grid_size, WEIGHT_MAP_BLOCK_SIZE, 0, stream >>>(
			d_iorient,
			d_allweights,
			d_mweights,
			orientation_num,
			translation_num,
			WEIGHT_MAP_BLOCK_SIZE);
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
#elif _HIP_ENABLED
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_allweights_to_mweights), dim3(grid_size), dim3(WEIGHT_MAP_BLOCK_SIZE), 0, stream,
			d_iorient,
			d_allweights,
			d_mweights,
			orientation_num,
			translation_num,
			WEIGHT_MAP_BLOCK_SIZE);
	LAUNCH_HANDLE_ERROR(hipGetLastError());
#elif defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
	syclGpuKernels::sycl_kernel_allweights_to_mweights(
			d_iorient,
			d_allweights,
			d_mweights,
			orientation_num,
			translation_num,
			WEIGHT_MAP_BLOCK_SIZE, stream);
#else
	for (size_t i=0; i < combinations; i++)
		d_mweights[d_iorient[i/translation_num] * translation_num + i%translation_num] =
			d_allweights[i/translation_num * translation_num + i%translation_num];
			// TODO - isn't this just d_allweights[idx + idx%translation_num]?   Really?
#endif
}

void runDiff2KernelCoarse(
		AccProjectorKernel &projector,
		XFLOAT *trans_x,
		XFLOAT *trans_y,
		XFLOAT *trans_z,
		XFLOAT *corr_img,
		XFLOAT *Fimg_real,
		XFLOAT *Fimg_imag,
		XFLOAT *d_eulers,
		XFLOAT *diff2s,
		XFLOAT local_sqrtXi2,
		long unsigned orientation_num,
		long unsigned translation_num,
		long unsigned image_size,
		deviceStream_t stream,
		bool do_CC,
		bool data_is_3D,
		XFLOAT *d2c_scratch,
		const unsigned *act_list,
		int act_n)
{
	const long unsigned blocks3D = (data_is_3D? D2C_BLOCK_SIZE_DATA3D : D2C_BLOCK_SIZE_REF3D);

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	// K1/A3 register-tiled coarse kernel (3D reference, 2D data). RELION_D2C_IMPL=0 selects original kernel.
	if (!do_CC && projector.mdlZ != 0 && !data_is_3D && d2c_scratch != nullptr && d2c_tiled::impl() > 0)
	{
		XFLOAT *d_check = nullptr;
		size_t ncheck = (size_t)orientation_num * translation_num;
		if (d2c_tiled::dbgMode())
		{
			XFLOAT *d_tmp = nullptr;
			HANDLE_ERROR(cudaMalloc((void**)&d_tmp, ncheck * sizeof(XFLOAT)));
			d2c_tiled::run(d2c_scratch, projector, trans_x, trans_y, corr_img, Fimg_real, Fimg_imag, d_eulers, d_tmp,
				orientation_num, translation_num, image_size, stream);
			HANDLE_ERROR(cudaStreamSynchronize(stream));
			HANDLE_ERROR(cudaFree(d_tmp));
			runDiff2KernelCoarse(projector, trans_x, trans_y, trans_z, corr_img, Fimg_real, Fimg_imag, d_eulers,
					diff2s, local_sqrtXi2, orientation_num, translation_num, image_size, stream, do_CC, data_is_3D, nullptr);
			return;
		}
		if (d2c_tiled::checkMode())
		{
			DEBUG_HANDLE_ERROR(cudaMalloc((void**)&d_check, ncheck * sizeof(XFLOAT)));
			DEBUG_HANDLE_ERROR(cudaMemcpyAsync(d_check, diff2s, ncheck * sizeof(XFLOAT), cudaMemcpyDeviceToDevice, stream));
			runDiff2KernelCoarse(projector, trans_x, trans_y, trans_z, corr_img, Fimg_real, Fimg_imag, d_eulers,
					d_check, local_sqrtXi2, orientation_num, translation_num, image_size, stream, do_CC, data_is_3D, nullptr);
		}
		XFLOAT *d_i93 = nullptr;
		if (act_list != nullptr && i93act::d2cMode() == 2 && d_check == nullptr)
		{
			DEBUG_HANDLE_ERROR(cudaMalloc((void**)&d_i93, 2 * ncheck * sizeof(XFLOAT)));
			DEBUG_HANDLE_ERROR(cudaMemcpyAsync(d_i93, diff2s, ncheck * sizeof(XFLOAT), cudaMemcpyDeviceToDevice, stream));
			DEBUG_HANDLE_ERROR(cudaMemcpyAsync(d_i93 + ncheck, diff2s, ncheck * sizeof(XFLOAT), cudaMemcpyDeviceToDevice, stream));
			d2c_tiled::run(d2c_scratch, projector, trans_x, trans_y, corr_img, Fimg_real, Fimg_imag, d_eulers, d_i93,
					orientation_num, translation_num, image_size, stream);
			d2c_tiled::run(d2c_scratch, projector, trans_x, trans_y, corr_img, Fimg_real, Fimg_imag, d_eulers, d_i93 + ncheck,
					orientation_num, translation_num, image_size, stream);
		}
		if (d2c_tiled::run(d2c_scratch, projector, trans_x, trans_y, corr_img, Fimg_real, Fimg_imag, d_eulers, diff2s,
				orientation_num, translation_num, image_size, stream, act_list, act_n))
		{
			LAUNCH_HANDLE_ERROR(cudaGetLastError());
			if (d_check)
			{
				d2c_tiled::compare(d_check, diff2s, ncheck, stream);
				DEBUG_HANDLE_ERROR(cudaFree(d_check));
			}
			if (d_i93)
			{
				i93act::compare(d_i93, diff2s, ncheck, stream);
				i93act::compare(d_i93, d_i93 + ncheck, ncheck, stream, true);
				DEBUG_HANDLE_ERROR(cudaFree(d_i93));
			}
			return;
		}
		if (d_i93)
			DEBUG_HANDLE_ERROR(cudaFree(d_i93));
		if (d_check)
			DEBUG_HANDLE_ERROR(cudaFree(d_check));
	}
#endif

#ifdef _CUDA_ENABLED
	// Wave 2B (I93-P1-3D): 3D active-voxel sphere compaction for Mode B coarse diff2 (data_is_3D == true)
	if (!do_CC && projector.mdlZ != 0 && data_is_3D && act_list != nullptr && act_n > 0 && tomoRefineOptMode() > 0)
	{
#ifdef ACC_DOUBLE_PRECISION
		if (translation_num > blocks3D * 4)
			CRITICAL(ERR_TRANSLIM);
#else
		if (translation_num > blocks3D * 8)
			CRITICAL(ERR_TRANSLIM);
#endif
		const long unsigned eulersPerBlock3D = (unsigned long)D2C_EULERS_PER_BLOCK_DATA3D;
		const long unsigned rest = orientation_num % eulersPerBlock3D;
		const long unsigned even_orientation_num = orientation_num - rest;

		auto launch3DCoarse = [&](XFLOAT *dst, const unsigned *a_ptr, int a_n)
		{
			if (translation_num <= blocks3D)
			{
				if (even_orientation_num != 0)
					cuda_kernel_diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D, D2C_EULERS_PER_BLOCK_DATA3D, 4>
						<<<even_orientation_num / eulersPerBlock3D, D2C_BLOCK_SIZE_DATA3D, 0, stream>>>(
							d_eulers, trans_x, trans_y, trans_z, Fimg_real, Fimg_imag, projector, corr_img, dst,
							(int)translation_num, (int)image_size, a_ptr, a_n);
				if (rest != 0)
					cuda_kernel_diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D, 1, 4>
						<<<rest, D2C_BLOCK_SIZE_DATA3D, 0, stream>>>(
							&d_eulers[9 * even_orientation_num], trans_x, trans_y, trans_z, Fimg_real, Fimg_imag, projector, corr_img,
							&dst[translation_num * even_orientation_num], (int)translation_num, (int)image_size, a_ptr, a_n);
			}
			else if (translation_num <= blocks3D * 2)
			{
				if (even_orientation_num != 0)
					cuda_kernel_diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D * 2, D2C_EULERS_PER_BLOCK_DATA3D, 4>
						<<<even_orientation_num / eulersPerBlock3D, D2C_BLOCK_SIZE_DATA3D * 2, 0, stream>>>(
							d_eulers, trans_x, trans_y, trans_z, Fimg_real, Fimg_imag, projector, corr_img, dst,
							(int)translation_num, (int)image_size, a_ptr, a_n);
				if (rest != 0)
					cuda_kernel_diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D * 2, 1, 4>
						<<<rest, D2C_BLOCK_SIZE_DATA3D * 2, 0, stream>>>(
							&d_eulers[9 * even_orientation_num], trans_x, trans_y, trans_z, Fimg_real, Fimg_imag, projector, corr_img,
							&dst[translation_num * even_orientation_num], (int)translation_num, (int)image_size, a_ptr, a_n);
			}
			else if (translation_num <= blocks3D * 4)
			{
				if (even_orientation_num != 0)
					cuda_kernel_diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D * 4, D2C_EULERS_PER_BLOCK_DATA3D, 4>
						<<<even_orientation_num / eulersPerBlock3D, D2C_BLOCK_SIZE_DATA3D * 4, 0, stream>>>(
							d_eulers, trans_x, trans_y, trans_z, Fimg_real, Fimg_imag, projector, corr_img, dst,
							(int)translation_num, (int)image_size, a_ptr, a_n);
				if (rest != 0)
					cuda_kernel_diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D * 4, 1, 4>
						<<<rest, D2C_BLOCK_SIZE_DATA3D * 4, 0, stream>>>(
							&d_eulers[9 * even_orientation_num], trans_x, trans_y, trans_z, Fimg_real, Fimg_imag, projector, corr_img,
							&dst[translation_num * even_orientation_num], (int)translation_num, (int)image_size, a_ptr, a_n);
			}
#ifndef ACC_DOUBLE_PRECISION
			else
			{
				if (even_orientation_num != 0)
					cuda_kernel_diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D * 8, D2C_EULERS_PER_BLOCK_DATA3D, 4>
						<<<even_orientation_num / eulersPerBlock3D, D2C_BLOCK_SIZE_DATA3D * 8, 0, stream>>>(
							d_eulers, trans_x, trans_y, trans_z, Fimg_real, Fimg_imag, projector, corr_img, dst,
							(int)translation_num, (int)image_size, a_ptr, a_n);
				if (rest != 0)
					cuda_kernel_diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D * 8, 1, 4>
						<<<rest, D2C_BLOCK_SIZE_DATA3D * 8, 0, stream>>>(
							&d_eulers[9 * even_orientation_num], trans_x, trans_y, trans_z, Fimg_real, Fimg_imag, projector, corr_img,
							&dst[translation_num * even_orientation_num], (int)translation_num, (int)image_size, a_ptr, a_n);
			}
#endif
		};

		if (tomoRefineOptMode() == 2 && orientation_num > 0 && translation_num > 0)
		{
			static std::atomic<unsigned long long> d2c3d_chk_ctr{0};
			const unsigned long long cidx = d2c3d_chk_ctr.fetch_add(1, std::memory_order_relaxed);
			if (cidx < 8ULL || (cidx & 31ULL) == 0ULL)
			{
				const size_t nchk = (size_t)orientation_num * (size_t)translation_num;
				XFLOAT *d_ref = nullptr;
				if (cudaMalloc(&d_ref, nchk * sizeof(XFLOAT)) == cudaSuccess)
				{
					cudaMemcpyAsync(d_ref, diff2s, nchk * sizeof(XFLOAT), cudaMemcpyDeviceToDevice, stream);
					launch3DCoarse(diff2s, act_list, act_n);
					launch3DCoarse(d_ref, nullptr, 0);
					std::vector<XFLOAT> h_got(nchk), h_ref(nchk);
					cudaMemcpyAsync(h_got.data(), diff2s, nchk * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream);
					cudaMemcpyAsync(h_ref.data(), d_ref, nchk * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream);
					cudaStreamSynchronize(stream);
					cudaFree(d_ref);
					double max_rel = 0.0;
					for (size_t i = 0; i < nchk; i++)
					{
						const double a = (double)h_got[i], b = (double)h_ref[i];
						if (!std::isfinite(a) || !std::isfinite(b))
							REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 I93-P1-3D diff2_coarse non-finite");
						const double rel = std::abs(a - b) / std::max(1.0, std::abs(b));
						if (rel > max_rel) max_rel = rel;
					}
					if (max_rel > 1e-5)
						REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 I93-P1-3D diff2_coarse mismatch vs full-cube: max_rel=" + std::to_string(max_rel));
					LAUNCH_HANDLE_ERROR(cudaGetLastError());
					return;
				}
				else
					cudaGetLastError();
			}
		}
		launch3DCoarse(diff2s, act_list, act_n);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		return;
	}
#endif

	if(!do_CC)
	{
		if(projector.mdlZ!=0)
		{
#ifdef _SYCL_ENABLED
			assert(translation_num <= blocks3D);

			const long unsigned eulersPerBlock3D = (data_is_3D ? (unsigned long)D2C_EULERS_PER_BLOCK_DATA3D : (unsigned long)D2C_EULERS_PER_BLOCK_REF3D);
			long unsigned rest = orientation_num % eulersPerBlock3D;
			long unsigned even_orientation_num = orientation_num - rest;

			if (even_orientation_num)
			{
				if (data_is_3D)
				{
					unsigned long grid_size = (D2C_EULERS_PER_BLOCK_DATA3D == 1) ? orientation_num : even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_DATA3D;
					AccUtilities::diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D, D2C_EULERS_PER_BLOCK_DATA3D, PREFETCH_FRACTION_3D>(
						grid_size,
						D2C_BLOCK_SIZE_DATA3D,
						d_eulers,
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						diff2s,
						translation_num,
						image_size,
						stream);
				}
				else
				{
					unsigned long grid_size = (D2C_EULERS_PER_BLOCK_REF3D == 1) ? orientation_num : even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_REF3D;
					AccUtilities::diff2_coarse<true,false, D2C_BLOCK_SIZE_REF3D, D2C_EULERS_PER_BLOCK_REF3D, PREFETCH_FRACTION_3D>(
						grid_size,
						D2C_BLOCK_SIZE_REF3D,
						d_eulers,
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						diff2s,
						translation_num,
						image_size,
						stream);
				}
			}

			if (rest)
			{
				if (data_is_3D && D2C_EULERS_PER_BLOCK_DATA3D != 1)
					AccUtilities::diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D, 1, PREFETCH_FRACTION_3D>(
						rest,
						D2C_BLOCK_SIZE_DATA3D,
						&d_eulers[9*even_orientation_num],
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						&diff2s[translation_num*even_orientation_num],
						translation_num,
						image_size,
						stream);
				else if (!data_is_3D && D2C_EULERS_PER_BLOCK_REF3D != 1)
					AccUtilities::diff2_coarse<true,false, D2C_BLOCK_SIZE_REF3D, 1, PREFETCH_FRACTION_3D>(
						rest,
						D2C_BLOCK_SIZE_REF3D,
						&d_eulers[9*even_orientation_num],
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						&diff2s[translation_num*even_orientation_num],
						translation_num,
						image_size,
						stream);
			}
#else
#ifdef ACC_DOUBLE_PRECISION
			if (translation_num > blocks3D*4)
				CRITICAL(ERR_TRANSLIM);
#else
			if (translation_num > blocks3D*8)
				CRITICAL(ERR_TRANSLIM);
#endif

			const long unsigned eulersPerBlock3D = (data_is_3D ? (unsigned long)D2C_EULERS_PER_BLOCK_DATA3D : (unsigned long)D2C_EULERS_PER_BLOCK_REF3D);
			long unsigned rest = orientation_num % eulersPerBlock3D;
			long unsigned even_orientation_num = orientation_num - rest;
// TODO - find a more compact way to represent these combinations resulting in
// a single call to diff2_course?
			if (translation_num <= blocks3D)
			{
				if (even_orientation_num != 0)
				{
					if(data_is_3D)
						AccUtilities::diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D, D2C_EULERS_PER_BLOCK_DATA3D, 4>(
							even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_DATA3D,
							D2C_BLOCK_SIZE_DATA3D,
							d_eulers,
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							diff2s,
							translation_num,
							image_size,
							stream);
					else
						AccUtilities::diff2_coarse<true,false, D2C_BLOCK_SIZE_REF3D, D2C_EULERS_PER_BLOCK_REF3D, 4>(
							even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_REF3D,
							D2C_BLOCK_SIZE_REF3D,
							d_eulers,
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							diff2s,
							translation_num,
							image_size,
							stream);
				}

				if (rest != 0)
				{
					if(data_is_3D)
						AccUtilities::diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D, 1, 4>(
							rest,
							D2C_BLOCK_SIZE_DATA3D,
							&d_eulers[9*even_orientation_num],
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							&diff2s[translation_num*even_orientation_num],
							translation_num,
							image_size,
							stream);
					else
						AccUtilities::diff2_coarse<true,false, D2C_BLOCK_SIZE_REF3D, 1, 4>(
							rest,
							D2C_BLOCK_SIZE_REF3D,
							&d_eulers[9*even_orientation_num],
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							&diff2s[translation_num*even_orientation_num],
							translation_num,
							image_size,
							stream);
				}
			}
			else if (translation_num <= blocks3D*2)
			{
				if (even_orientation_num != 0)
				{
					if(data_is_3D)
						AccUtilities::diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D*2, D2C_EULERS_PER_BLOCK_DATA3D, 4>(
							even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_DATA3D,
							D2C_BLOCK_SIZE_DATA3D*2,
							d_eulers,
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							diff2s,
							translation_num,
							image_size,
							stream);
					else
						AccUtilities::diff2_coarse<true,false, D2C_BLOCK_SIZE_REF3D*2, D2C_EULERS_PER_BLOCK_REF3D, 4>(
							even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_REF3D,
							D2C_BLOCK_SIZE_REF3D*2,
							d_eulers,
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							diff2s,
							translation_num,
							image_size,
							stream);

				}

				if (rest != 0)
				{
					if(data_is_3D)
						AccUtilities::diff2_coarse<true, true, D2C_BLOCK_SIZE_DATA3D*2, 1, 4>(
							rest,
							D2C_BLOCK_SIZE_DATA3D*2,
							&d_eulers[9*even_orientation_num],
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							&diff2s[translation_num*even_orientation_num],
							translation_num,
							image_size,
							stream);
					else
						AccUtilities::diff2_coarse<true,false, D2C_BLOCK_SIZE_REF3D*2, 1, 4>(
							rest,
							D2C_BLOCK_SIZE_REF3D*2,
							&d_eulers[9*even_orientation_num],
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							&diff2s[translation_num*even_orientation_num],
							translation_num,
							image_size,
							stream);
				}
			}
			else if (translation_num <= blocks3D*4)
			{
				if (even_orientation_num != 0)
				{
					if(data_is_3D)
						AccUtilities::diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D*4, D2C_EULERS_PER_BLOCK_DATA3D, 4>(
							even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_DATA3D,
							D2C_BLOCK_SIZE_DATA3D*4,
							d_eulers,
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							diff2s,
							translation_num,
							image_size,
							stream);
					else
						AccUtilities::diff2_coarse<true,false, D2C_BLOCK_SIZE_REF3D*4, D2C_EULERS_PER_BLOCK_REF3D, 4>(
							even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_REF3D,
							D2C_BLOCK_SIZE_REF3D*4,
							d_eulers,
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							diff2s,
							translation_num,
							image_size,
							stream);
				}

				if (rest != 0)
				{
					if(data_is_3D)
						AccUtilities::diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D*4, 1, 4>(
							rest,
							D2C_BLOCK_SIZE_DATA3D*4,
							&d_eulers[9*even_orientation_num],
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							&diff2s[translation_num*even_orientation_num],
							translation_num,
							image_size,
							stream);
					else
						AccUtilities::diff2_coarse<true,false, D2C_BLOCK_SIZE_REF3D*4, 1, 4>(
							rest,
							D2C_BLOCK_SIZE_REF3D*4,
							&d_eulers[9*even_orientation_num],
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							&diff2s[translation_num*even_orientation_num],
							translation_num,
							image_size,
							stream);
				}
			}
#ifndef ACC_DOUBLE_PRECISION
			else
			{
				if (even_orientation_num != 0)
				{
					if(data_is_3D)
						AccUtilities::diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D*8, D2C_EULERS_PER_BLOCK_DATA3D, 4>(
							even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_DATA3D,
							D2C_BLOCK_SIZE_DATA3D*8,
							d_eulers,
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							diff2s,
							translation_num,
							image_size,
							stream);
					else
						AccUtilities::diff2_coarse<true,false, D2C_BLOCK_SIZE_REF3D*8, D2C_EULERS_PER_BLOCK_REF3D, 4>(
							even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_REF3D,
							D2C_BLOCK_SIZE_REF3D*8,
							d_eulers,
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							diff2s,
							translation_num,
							image_size,
							stream);
				}

				if (rest != 0)
				{
					if(data_is_3D)
						AccUtilities::diff2_coarse<true,true, D2C_BLOCK_SIZE_DATA3D*8, 1, 4>(
							rest,
							D2C_BLOCK_SIZE_DATA3D*8,
							&d_eulers[9*even_orientation_num],
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							&diff2s[translation_num*even_orientation_num],
							translation_num,
							image_size,
							stream);
					else
						AccUtilities::diff2_coarse<true,false, D2C_BLOCK_SIZE_REF3D*8, 1, 4>(
							rest,
							D2C_BLOCK_SIZE_REF3D*8,
							&d_eulers[9*even_orientation_num],
							trans_x,
							trans_y,
							trans_z,
							Fimg_real,
							Fimg_imag,
							projector,
							corr_img,
							&diff2s[translation_num*even_orientation_num],
							translation_num,
							image_size,
							stream);
				}
			}
#endif
#endif  // End of non-SYCL code
		}  // projector.mdlZ!=0
		else
		{
#ifdef _SYCL_ENABLED
			assert(translation_num <= D2C_BLOCK_SIZE_2D);

			long unsigned rest = orientation_num % (unsigned long)D2C_EULERS_PER_BLOCK_2D;
			long unsigned even_orientation_num = orientation_num - rest;
			long unsigned grid_size = (D2C_EULERS_PER_BLOCK_2D == 1) ? orientation_num : even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_2D;

			if (even_orientation_num)
			{
				if(data_is_3D)
					AccUtilities::diff2_coarse<false,true, D2C_BLOCK_SIZE_2D, D2C_EULERS_PER_BLOCK_2D, PREFETCH_FRACTION_2D>(
						grid_size,
						D2C_BLOCK_SIZE_2D,
						d_eulers,
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						diff2s,
						translation_num,
						image_size,
						stream);
				else
					AccUtilities::diff2_coarse<false,false, D2C_BLOCK_SIZE_2D, D2C_EULERS_PER_BLOCK_2D, PREFETCH_FRACTION_2D>(
						grid_size,
						D2C_BLOCK_SIZE_2D,
						d_eulers,
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						diff2s,
						translation_num,
						image_size,
						stream);
			}

			if (rest && D2C_EULERS_PER_BLOCK_2D != 1)
			{
				if (data_is_3D)
					AccUtilities::diff2_coarse<false,true, D2C_BLOCK_SIZE_2D, 1, PREFETCH_FRACTION_2D>(
						rest,
						D2C_BLOCK_SIZE_2D,
						&d_eulers[9*even_orientation_num],
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						&diff2s[translation_num*even_orientation_num],
						translation_num,
						image_size,
						stream);
				else
					AccUtilities::diff2_coarse<false,false, D2C_BLOCK_SIZE_2D, 1, PREFETCH_FRACTION_2D>(
						rest,
						D2C_BLOCK_SIZE_2D,
						&d_eulers[9*even_orientation_num],
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						&diff2s[translation_num*even_orientation_num],
						translation_num,
						image_size,
						stream);
			}
#else
			if (translation_num > D2C_BLOCK_SIZE_2D)
			{
				printf("Number of coarse translations larger than %d on the GPU not supported.\n", D2C_BLOCK_SIZE_2D);
				fflush(stdout);
				exit(1);
			}


			long unsigned rest = orientation_num % (unsigned long)D2C_EULERS_PER_BLOCK_2D;
			long unsigned even_orientation_num = orientation_num - rest;

			if (even_orientation_num != 0)
			{
				if(data_is_3D)
					AccUtilities::diff2_coarse<false,true, D2C_BLOCK_SIZE_2D, D2C_EULERS_PER_BLOCK_2D, 2>(
						even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_2D,
						D2C_BLOCK_SIZE_2D,
						d_eulers,
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						diff2s,
						translation_num,
						image_size,
						stream);
				else
					AccUtilities::diff2_coarse<false,false, D2C_BLOCK_SIZE_2D, D2C_EULERS_PER_BLOCK_2D, 2>(
						even_orientation_num/(unsigned long)D2C_EULERS_PER_BLOCK_2D,
						D2C_BLOCK_SIZE_2D,
						d_eulers,
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						diff2s,
						translation_num,
						image_size,
						stream);
				#ifdef _CUDA_ENABLED
				LAUNCH_HANDLE_ERROR(cudaGetLastError());
				#elif _HIP_ENABLED
				LAUNCH_HANDLE_ERROR(hipGetLastError());
				#endif
			}

			if (rest != 0)
			{
				if(data_is_3D)
					AccUtilities::diff2_coarse<false,true, D2C_BLOCK_SIZE_2D, 1, 2>(
						rest,
						D2C_BLOCK_SIZE_2D,
						&d_eulers[9*even_orientation_num],
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						&diff2s[translation_num*even_orientation_num],
						translation_num,
						image_size,
						stream);
				else
					AccUtilities::diff2_coarse<false,false, D2C_BLOCK_SIZE_2D, 1, 2>(
						rest,
						D2C_BLOCK_SIZE_2D,
						&d_eulers[9*even_orientation_num],
						trans_x,
						trans_y,
						trans_z,
						Fimg_real,
						Fimg_imag,
						projector,
						corr_img,
						&diff2s[translation_num*even_orientation_num],
						translation_num,
						image_size,
						stream);
				#ifdef _CUDA_ENABLED
				LAUNCH_HANDLE_ERROR(cudaGetLastError());
				#elif _HIP_ENABLED
				LAUNCH_HANDLE_ERROR(hipGetLastError());
				#endif
			}
#endif  // End of non-SYCL code
		}  // projector.mdlZ==0
	}  // !do_CC
	else
	{  // do_CC
// TODO - find a more compact way to represent these combinations resulting in
// a single call to diff2_CC_course?
		// dim3 CCblocks(orientation_num,translation_num);
		if(data_is_3D)
#if defined ALTCPU || defined _SYCL_ENABLED
			AccUtilities::diff2_CC_coarse<true,true,D2C_CC_BLOCK_SIZE_DATA3D>(
#else
			AccUtilities::diff2_CC_coarse<true,true,D2C_BLOCK_SIZE_DATA3D>(
#endif
				orientation_num,
				D2C_BLOCK_SIZE_DATA3D,
				d_eulers,
				Fimg_real,
				Fimg_imag,
				trans_x,
				trans_y,
				trans_z,
				projector,
				corr_img,
				diff2s,
				translation_num,
				image_size,
				local_sqrtXi2,
				stream);
		else if(projector.mdlZ!=0)
#if defined ALTCPU || defined _SYCL_ENABLED
			AccUtilities::diff2_CC_coarse<true,false,D2C_CC_BLOCK_SIZE_REF3D>(
#else
			AccUtilities::diff2_CC_coarse<true,false,D2C_BLOCK_SIZE_REF3D>(
#endif
				orientation_num,
				D2C_BLOCK_SIZE_REF3D,
				d_eulers,
				Fimg_real,
				Fimg_imag,
				trans_x,
				trans_y,
				trans_z,
				projector,
				corr_img,
				diff2s,
				translation_num,
				image_size,
				local_sqrtXi2,
				stream);
		else
#if defined ALTCPU || defined _SYCL_ENABLED
			AccUtilities::diff2_CC_coarse<false,false,D2C_CC_BLOCK_SIZE_2D>(
#else
			AccUtilities::diff2_CC_coarse<false,false,D2C_BLOCK_SIZE_2D>(
#endif
				orientation_num,
				D2C_BLOCK_SIZE_2D,
				d_eulers,
				Fimg_real,
				Fimg_imag,
				trans_x,
				trans_y,
				trans_z,
				projector,
				corr_img,
				diff2s,
				translation_num,
				image_size,
				local_sqrtXi2,
				stream);
		#ifdef _CUDA_ENABLED
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		#elif _HIP_ENABLED
		LAUNCH_HANDLE_ERROR(hipGetLastError());
		#endif
	} // do_CC
}


#ifdef _CUDA_ENABLED
template<bool elidePassBarriers>
static inline void launchFinePre(long unsigned jobs, cudaStream_t stream, int fd3_chunk,
		XFLOAT *eulers, const XFLOAT *shifted, const AccProjectorKernel &projector,
		XFLOAT *corr, XFLOAT *scores, unsigned pixels, XFLOAT seed, long unsigned *rot,
		long unsigned *translations, long unsigned *jobOrigin, long unsigned *jobCount)
{
	constexpr int block = D2F_BLOCK_SIZE_REF3D;
#ifndef ACC_DOUBLE_PRECISION
	if (fd3_chunk > 16)
		cuda_kernel_diff2_fine_pre_g<block,32,elidePassBarriers><<<jobs,block,0,stream>>>(
			eulers, shifted, projector, corr, scores, pixels, seed, rot, translations, jobOrigin, jobCount);
	else
#endif
	if (fd3_chunk > 0)
		cuda_kernel_diff2_fine_pre_g<block,16,elidePassBarriers><<<jobs,block,0,stream>>>(
			eulers, shifted, projector, corr, scores, pixels, seed, rot, translations, jobOrigin, jobCount);
	else
		cuda_kernel_diff2_fine_pre<block,D2F_CHUNK_REF3D,elidePassBarriers><<<jobs,block,0,stream>>>(
			eulers, shifted, projector, corr, scores, pixels, seed, rot, translations, jobOrigin, jobCount);
}
#endif

void runDiff2KernelFine(
		AccProjectorKernel &projector,
		XFLOAT *corr_img,
		XFLOAT *Fimgs_real,
		XFLOAT *Fimgs_imag,
		XFLOAT *trans_x,
		XFLOAT *trans_y,
		XFLOAT *trans_z,
		XFLOAT *eulers,
		long unsigned *rot_id,
		long unsigned *rot_idx,
		long unsigned *trans_idx,
		long unsigned *job_idx,
		long unsigned *job_num,
		XFLOAT *diff2s,
		OptimisationParamters &op,
		MlOptimiser *baseMLO,
		long unsigned orientation_num,
		long unsigned translation_num,
		long unsigned significant_num,
		unsigned long image_size,
		int img_id,
		int exp_iclass,
		deviceStream_t stream,
		long unsigned job_num_count,
		bool do_CC,
		bool data_is_3D,
		XFLOAT *shifted,
		int fd3_chunk
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		, const Fd2FineV2Args *fd2_v2
#endif
		)
{
    long unsigned block_dim = job_num_count;

    if(!do_CC)
    {
// TODO - find a more compact way to represent these combinations resulting in
// a single call to diff2_fine?
			if(data_is_3D)
			{
#ifdef _CUDA_ENABLED
				const tomo3dact::List *al3 = (tomoRefineOptMode() > 0)
					? tomo3dact::minvList(op.local_Minvsigma2.data, (size_t)image_size, projector.imgX, projector.imgY, projector.imgZ)
					: nullptr;
				if (al3 != nullptr && al3->d != nullptr && al3->n > 0)
				{
					const XFLOAT seed3d = (XFLOAT)(op.highres_Xi2_img[img_id] / 2.);
					if (tomoRefineOptMode() == 2 && significant_num > 0 && block_dim > 0)
					{
						static std::atomic<unsigned long long> d2f3d_chk_ctr{0};
						const unsigned long long cidx = d2f3d_chk_ctr.fetch_add(1, std::memory_order_relaxed);
						if (cidx < 8ULL || (cidx & 31ULL) == 0ULL)
						{
							XFLOAT *d_ref = nullptr;
							if (cudaMalloc(&d_ref, significant_num * sizeof(XFLOAT)) == cudaSuccess)
							{
								cudaMemcpyAsync(d_ref, diff2s, significant_num * sizeof(XFLOAT), cudaMemcpyDeviceToDevice, stream);
								cuda_kernel_diff2_fine<true,true, D2F_BLOCK_SIZE_DATA3D, D2F_CHUNK_DATA3D><<<block_dim, D2F_BLOCK_SIZE_DATA3D, 0, stream>>>(
									eulers, Fimgs_real, Fimgs_imag, trans_x, trans_y, trans_z, projector, corr_img, diff2s,
									(unsigned)image_size, seed3d, orientation_num, translation_num, job_num_count,
									rot_idx, trans_idx, job_idx, job_num, al3->d, al3->n);
								cuda_kernel_diff2_fine<true,true, D2F_BLOCK_SIZE_DATA3D, D2F_CHUNK_DATA3D><<<block_dim, D2F_BLOCK_SIZE_DATA3D, 0, stream>>>(
									eulers, Fimgs_real, Fimgs_imag, trans_x, trans_y, trans_z, projector, corr_img, d_ref,
									(unsigned)image_size, seed3d, orientation_num, translation_num, job_num_count,
									rot_idx, trans_idx, job_idx, job_num);
								std::vector<XFLOAT> h_got(significant_num), h_ref(significant_num);
								cudaMemcpyAsync(h_got.data(), diff2s, significant_num * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream);
								cudaMemcpyAsync(h_ref.data(), d_ref, significant_num * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream);
								cudaStreamSynchronize(stream);
								cudaFree(d_ref);
								double max_rel = 0.0;
								for (size_t i = 0; i < significant_num; i++)
								{
									const double a = (double)h_got[i], b = (double)h_ref[i];
									if (!std::isfinite(a) || !std::isfinite(b))
										REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 I93-P1-3D diff2_fine non-finite");
									const double rel = std::abs(a - b) / std::max(1.0, std::abs(b));
									if (rel > max_rel) max_rel = rel;
								}
								if (max_rel > 1e-5)
									REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 I93-P1-3D diff2_fine mismatch vs full-cube: max_rel=" + std::to_string(max_rel));
								LAUNCH_HANDLE_ERROR(cudaGetLastError());
								return;
							}
							else
								cudaGetLastError();
						}
					}
					cuda_kernel_diff2_fine<true,true, D2F_BLOCK_SIZE_DATA3D, D2F_CHUNK_DATA3D><<<block_dim, D2F_BLOCK_SIZE_DATA3D, 0, stream>>>(
						eulers, Fimgs_real, Fimgs_imag, trans_x, trans_y, trans_z, projector, corr_img, diff2s,
						(unsigned)image_size, seed3d, orientation_num, translation_num, job_num_count,
						rot_idx, trans_idx, job_idx, job_num, al3->d, al3->n);
				}
				else
#endif
				AccUtilities::diff2_fine<true,true, D2F_BLOCK_SIZE_DATA3D, D2F_CHUNK_DATA3D>(
					block_dim,
					D2F_BLOCK_SIZE_DATA3D,
					eulers,
					Fimgs_real,
					Fimgs_imag,
					trans_x,
					trans_y,
					trans_z,
					projector,
					corr_img,    // in these non-CC kernels this is effectively an adjusted MinvSigma2
					diff2s,
					image_size,
					op.highres_Xi2_img[img_id] / 2.,
					orientation_num,
					translation_num,
					job_num_count, //significant_num,
					rot_idx,
					trans_idx,
					job_idx,
					job_num,
					stream);
			}
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			else if (projector.mdlZ != 0 && fd2_v2 != nullptr && fd2_v2->d_shifted_compact != nullptr)
			{
				const float seed = (float)(op.highres_Xi2_img[img_id] / 2.);
				const bool ran_v2 = fd2fine::launchDiff2FineV2(
					projector,
					eulers,
					fd2_v2->d_shifted_compact,
					corr_img,
					fd2_v2->d_act,
					fd2_v2->d_pxy,
					fd2_v2->d_corr_half_act,
					diff2s,
					(unsigned)image_size,
					fd2_v2->act_n,
					seed,
					fd2_v2->h_rot_idx,
					fd2_v2->h_trans_idx,
					fd2_v2->h_job_idx,
					fd2_v2->h_job_num,
					job_num_count,
					fd2_v2->h_orig_to_compact,
					translation_num,
					do_CC,
					stream,
					static_cast<fd2fine::Workspace *>(fd2_v2->ws));
				if (!ran_v2)
				{
					// Wave 2B P1(b) guard: when chunked T > 256 mode is active (0xFFFEu skip-sentinels in map),
					// never fall back to full-T launchFinePre inside one chunk (would double-count diff2s or OOM).
					bool is_chunked_fd2 = false;
					if (fd2_v2->h_orig_to_compact != nullptr)
					{
						for (unsigned long ti = 0; ti < translation_num; ti++)
						{
							if (fd2_v2->h_orig_to_compact[ti] == (uint16_t)0xFFFEu)
							{
								is_chunked_fd2 = true;
								break;
							}
						}
					}
					if (is_chunked_fd2)
					{
						REPORT_ERROR("B2-2 chunked fd2fine launch failed for T > 256 (refusing unsafe full-T fallback)");
					}
					static const bool elide = [] {
						const char *flag = std::getenv("RELION_H7_FINE_ELIDE_BARRIERS");
						return flag == nullptr || flag[0] == '\0' || flag[0] == '1';
					}();
					if (shifted != nullptr)
					{
						if (elide)
							launchFinePre<true>(block_dim, stream, fd3_chunk, eulers, shifted, projector, corr_img,
								diff2s, (unsigned)image_size, seed, rot_idx, trans_idx, job_idx, job_num);
						else
							launchFinePre<false>(block_dim, stream, fd3_chunk, eulers, shifted, projector, corr_img,
								diff2s, (unsigned)image_size, seed, rot_idx, trans_idx, job_idx, job_num);
					}
					else
					{
						// Safe on-demand fallback when legacy shifted buffer was skipped and fd3_chunk > D2F_CHUNK_REF3D
						float *tmp_shifted = nullptr;
						const size_t sh_bytes = (size_t)translation_num * (size_t)image_size * 2 * sizeof(float);
						if (cudaMalloc(&tmp_shifted, sh_bytes) == cudaSuccess)
						{
							dim3 sgrid(((unsigned)image_size + 127u) / 128u, (unsigned)translation_num);
							cuda_kernel_shift_images_2d<<<sgrid, 128, 0, stream>>>(
								Fimgs_real, Fimgs_imag, trans_x, trans_y,
								tmp_shifted, (unsigned)image_size, (unsigned)translation_num,
								projector.imgX, projector.imgY, projector.maxR);
							if (elide)
								launchFinePre<true>(block_dim, stream, fd3_chunk, eulers, tmp_shifted, projector, corr_img,
									diff2s, (unsigned)image_size, seed, rot_idx, trans_idx, job_idx, job_num);
							else
								launchFinePre<false>(block_dim, stream, fd3_chunk, eulers, tmp_shifted, projector, corr_img,
									diff2s, (unsigned)image_size, seed, rot_idx, trans_idx, job_idx, job_num);
							cudaStreamSynchronize(stream);
							cudaFree(tmp_shifted);
						}
						else
						{
							cudaGetLastError();
							REPORT_ERROR("B2-2 fd2fine fallback failed: unable to allocate fallback shifted buffer");
						}
					}
				}
			}
#endif
#ifdef _CUDA_ENABLED
			else if (projector.mdlZ != 0 && shifted != nullptr)
			{
				static const bool elide = [] {
					const char *flag = std::getenv("RELION_H7_FINE_ELIDE_BARRIERS");
					return flag == nullptr || flag[0] == '\0' || flag[0] == '1';
				}();
				const XFLOAT seed = (XFLOAT)(op.highres_Xi2_img[img_id] / 2.);
				if (elide)
					launchFinePre<true>(block_dim, stream, fd3_chunk, eulers, shifted, projector, corr_img,
						diff2s, (unsigned)image_size, seed, rot_idx, trans_idx, job_idx, job_num);
				else
					launchFinePre<false>(block_dim, stream, fd3_chunk, eulers, shifted, projector, corr_img,
						diff2s, (unsigned)image_size, seed, rot_idx, trans_idx, job_idx, job_num);
			}
#endif
			else if(projector.mdlZ!=0)
				AccUtilities::diff2_fine<true,false,D2F_BLOCK_SIZE_REF3D,D2F_CHUNK_REF3D>(
					block_dim,
					D2F_BLOCK_SIZE_REF3D,
					eulers,
					Fimgs_real,
					Fimgs_imag,
					trans_x,
					trans_y,
					trans_z,
					projector,
					corr_img,    // in these non-CC kernels this is effectively an adjusted MinvSigma2
					diff2s,
					image_size,
					op.highres_Xi2_img[img_id] / 2.,
					orientation_num,
					translation_num,
					job_num_count, //significant_num,
					rot_idx,
					trans_idx,
					job_idx,
					job_num,
					stream);
			else
				AccUtilities::diff2_fine<false,false,D2F_BLOCK_SIZE_2D,D2F_CHUNK_2D>(
					block_dim,
					D2F_BLOCK_SIZE_2D,
					eulers,
					Fimgs_real,
					Fimgs_imag,
					trans_x,
					trans_y,
					trans_z,
					projector,
					corr_img,    // in these non-CC kernels this is effectively an adjusted MinvSigma2
					diff2s,
					image_size,
					op.highres_Xi2_img[img_id] / 2.,
					orientation_num,
					translation_num,
					job_num_count, //significant_num,
					rot_idx,
					trans_idx,
					job_idx,
					job_num,
					stream);
		#ifdef _CUDA_ENABLED
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		#elif _HIP_ENABLED
		LAUNCH_HANDLE_ERROR(hipGetLastError());
		#endif
    }
    else
    {
// TODO - find a more compact way to represent these combinations resulting in
// a single call to diff2_CC_fine?
    	if(data_is_3D)
			AccUtilities::diff2_CC_fine<true,true,D2F_BLOCK_SIZE_DATA3D,D2F_CHUNK_DATA3D>(
				block_dim,
				D2F_BLOCK_SIZE_DATA3D,
				eulers,
				Fimgs_real,
				Fimgs_imag,
				trans_x,
				trans_y,
				trans_z,
				projector,
				corr_img,
				diff2s,
				image_size,
				op.highres_Xi2_img[img_id] / 2.,
				(XFLOAT) op.local_sqrtXi2[img_id],
				orientation_num,
				translation_num,
				job_num_count, //significant_num,
				rot_idx,
				trans_idx,
				job_idx,
				job_num,
				stream);
    	else if(projector.mdlZ!=0)
			AccUtilities::diff2_CC_fine<true,false,D2F_BLOCK_SIZE_REF3D,D2F_CHUNK_REF3D>(
				block_dim,
				D2F_BLOCK_SIZE_REF3D,
				eulers,
				Fimgs_real,
				Fimgs_imag,
				trans_x,
				trans_y,
				trans_z,
				projector,
				corr_img,
				diff2s,
				image_size,
				op.highres_Xi2_img[img_id] / 2.,
				(XFLOAT) op.local_sqrtXi2[img_id],
				orientation_num,
				translation_num,
				job_num_count, //significant_num,
				rot_idx,
				trans_idx,
				job_idx,
				job_num,
				stream);
		else
			AccUtilities::diff2_CC_fine<false,false,D2F_BLOCK_SIZE_2D,D2F_CHUNK_2D>(
				block_dim,
				D2F_BLOCK_SIZE_2D,
				eulers,
				Fimgs_real,
				Fimgs_imag,
				trans_x,
				trans_y,
				trans_z,
				projector,
				corr_img,
				diff2s,
				image_size,
				op.highres_Xi2_img[img_id] / 2.,
				(XFLOAT) op.local_sqrtXi2[img_id],
				orientation_num,
				translation_num,
				job_num_count, //significant_num,
				rot_idx,
				trans_idx,
				job_idx,
				job_num,
				stream);
		#ifdef _CUDA_ENABLED
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		#elif _HIP_ENABLED
		LAUNCH_HANDLE_ERROR(hipGetLastError());
		#endif
    }

}

void runCollect2jobs(	int grid_dim,
						XFLOAT * oo_otrans_x,          // otrans-size -> make const
						XFLOAT * oo_otrans_y,          // otrans-size -> make const
						XFLOAT * oo_otrans_z,          // otrans-size -> make const
						XFLOAT * myp_oo_otrans_x2y2z2, // otrans-size -> make const
						XFLOAT * weights,
						XFLOAT significant_weight,
						XFLOAT sum_weight,
						unsigned long nr_trans,
						unsigned long nr_oversampled_trans,
						unsigned long nr_oversampled_rot,
						unsigned long oversamples,
						bool skip_rots,
						XFLOAT * p_weights,
						XFLOAT * p_thr_wsum_prior_offsetx_class,
						XFLOAT * p_thr_wsum_prior_offsety_class,
						XFLOAT * p_thr_wsum_prior_offsetz_class,
						XFLOAT * p_thr_wsum_sigma2_offset,
						size_t * rot_idx,
						size_t * trans_idx,
						size_t * jobOrigin,
						size_t * jobExtent,
						bool data_is_3D,
						deviceStream_t stream)
{
	if (data_is_3D) {
#ifdef _CUDA_ENABLED
	dim3 numblocks(grid_dim);
	cuda_kernel_collect2jobs<true><<<numblocks,SUMW_BLOCK_SIZE,0,stream>>>(
			oo_otrans_x,          // otrans-size -> make const
			oo_otrans_y,          // otrans-size -> make const
			oo_otrans_z,          // otrans-size -> make const
			myp_oo_otrans_x2y2z2, // otrans-size -> make const
			weights,
			significant_weight,
			sum_weight,
			nr_trans,
			nr_oversampled_trans,
			nr_oversampled_rot,
			oversamples,
			skip_rots,
			p_weights,
			p_thr_wsum_prior_offsetx_class,
			p_thr_wsum_prior_offsety_class,
			p_thr_wsum_prior_offsetz_class,
			p_thr_wsum_sigma2_offset,
			rot_idx,
			trans_idx,
			jobOrigin,
			jobExtent);
#elif _HIP_ENABLED
	dim3 numblocks(grid_dim);
	size_t shared_buffer = sizeof(XFLOAT)*SUMW_BLOCK_SIZE*5; // x+y+z+myp+weights
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_collect2jobs<true>), numblocks, dim3(SUMW_BLOCK_SIZE), shared_buffer, stream,
			oo_otrans_x,          // otrans-size -> make const
			oo_otrans_y,          // otrans-size -> make const
			oo_otrans_z,          // otrans-size -> make const
			myp_oo_otrans_x2y2z2, // otrans-size -> make const
			weights,
			significant_weight,
			sum_weight,
			nr_trans,
			nr_oversampled_trans,
			nr_oversampled_rot,
			oversamples,
			skip_rots,
			p_weights,
			p_thr_wsum_prior_offsetx_class,
			p_thr_wsum_prior_offsety_class,
			p_thr_wsum_prior_offsetz_class,
			p_thr_wsum_sigma2_offset,
			rot_idx,
			trans_idx,
			jobOrigin,
			jobExtent);
#elif _SYCL_ENABLED
	syclKernels::collect2jobs<true>(grid_dim, SUMW_BLOCK_SIZE,
				oo_otrans_x,          // otrans-size -> make const
				oo_otrans_y,          // otrans-size -> make const
				oo_otrans_z,          // otrans-size -> make const
				myp_oo_otrans_x2y2z2, // otrans-size -> make const
				weights,
				significant_weight,
				sum_weight,
				nr_trans,
				nr_oversampled_trans,
				nr_oversampled_rot,
				oversamples,
				skip_rots,
				p_weights,
				p_thr_wsum_prior_offsetx_class,
				p_thr_wsum_prior_offsety_class,
				p_thr_wsum_prior_offsetz_class,
				p_thr_wsum_sigma2_offset,
				rot_idx,
				trans_idx,
				jobOrigin,
				jobExtent);
#else
		CpuKernels::collect2jobs<true>(grid_dim, SUMW_BLOCK_SIZE,
				oo_otrans_x,          // otrans-size -> make const
				oo_otrans_y,          // otrans-size -> make const
				oo_otrans_z,          // otrans-size -> make const
				myp_oo_otrans_x2y2z2, // otrans-size -> make const
				weights,
				significant_weight,
				sum_weight,
				nr_trans,
				nr_oversampled_trans,
				nr_oversampled_rot,
				oversamples,
				skip_rots,
				p_weights,
				p_thr_wsum_prior_offsetx_class,
				p_thr_wsum_prior_offsety_class,
				p_thr_wsum_prior_offsetz_class,
				p_thr_wsum_sigma2_offset,
				rot_idx,
				trans_idx,
				jobOrigin,
				jobExtent);
#endif
	}
	else
	{
#ifdef _CUDA_ENABLED
	dim3 numblocks(grid_dim);
	cuda_kernel_collect2jobs<false><<<numblocks,SUMW_BLOCK_SIZE,0,stream>>>(
			oo_otrans_x,          // otrans-size -> make const
			oo_otrans_y,          // otrans-size -> make const
			oo_otrans_z,          // otrans-size -> make const
			myp_oo_otrans_x2y2z2, // otrans-size -> make const
			weights,
			significant_weight,
			sum_weight,
			nr_trans,
			nr_oversampled_trans,
			nr_oversampled_rot,
			oversamples,
			skip_rots,
			p_weights,
			p_thr_wsum_prior_offsetx_class,
			p_thr_wsum_prior_offsety_class,
			p_thr_wsum_prior_offsetz_class,
			p_thr_wsum_sigma2_offset,
			rot_idx,
			trans_idx,
			jobOrigin,
			jobExtent);
#elif _HIP_ENABLED
	dim3 numblocks(grid_dim);
	size_t shared_buffer = sizeof(XFLOAT)*SUMW_BLOCK_SIZE*4; // x+y+myp+weights
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_collect2jobs<false>), numblocks, dim3(SUMW_BLOCK_SIZE), shared_buffer, stream,
			oo_otrans_x,          // otrans-size -> make const
			oo_otrans_y,          // otrans-size -> make const
			oo_otrans_z,          // otrans-size -> make const
			myp_oo_otrans_x2y2z2, // otrans-size -> make const
			weights,
			significant_weight,
			sum_weight,
			nr_trans,
			nr_oversampled_trans,
			nr_oversampled_rot,
			oversamples,
			skip_rots,
			p_weights,
			p_thr_wsum_prior_offsetx_class,
			p_thr_wsum_prior_offsety_class,
			p_thr_wsum_prior_offsetz_class,
			p_thr_wsum_sigma2_offset,
			rot_idx,
			trans_idx,
			jobOrigin,
			jobExtent);
#elif _SYCL_ENABLED
	syclKernels::collect2jobs<false>(grid_dim, SUMW_BLOCK_SIZE,
			oo_otrans_x,          // otrans-size -> make const
			oo_otrans_y,          // otrans-size -> make const
			oo_otrans_z,          // otrans-size -> make const
			myp_oo_otrans_x2y2z2, // otrans-size -> make const
			weights,
			significant_weight,
			sum_weight,
			nr_trans,
			nr_oversampled_trans,
			nr_oversampled_rot,
			oversamples,
			skip_rots,
			p_weights,
			p_thr_wsum_prior_offsetx_class,
			p_thr_wsum_prior_offsety_class,
			p_thr_wsum_prior_offsetz_class,
			p_thr_wsum_sigma2_offset,
			rot_idx,
			trans_idx,
			jobOrigin,
			jobExtent);
#else
	CpuKernels::collect2jobs<false>(grid_dim, SUMW_BLOCK_SIZE,
			oo_otrans_x,          // otrans-size -> make const
			oo_otrans_y,          // otrans-size -> make const
			oo_otrans_z,          // otrans-size -> make const
			myp_oo_otrans_x2y2z2, // otrans-size -> make const
			weights,
			significant_weight,
			sum_weight,
			nr_trans,
			nr_oversampled_trans,
			nr_oversampled_rot,
			oversamples,
			skip_rots,
			p_weights,
			p_thr_wsum_prior_offsetx_class,
			p_thr_wsum_prior_offsety_class,
			p_thr_wsum_prior_offsetz_class,
			p_thr_wsum_sigma2_offset,
			rot_idx,
			trans_idx,
			jobOrigin,
			jobExtent);
#endif
	}
}

#define WINDOW_FT_BLOCK_SIZE 128

void windowFourierTransform2(
		AccPtr<ACCCOMPLEX > &d_in,
		AccPtr<ACCCOMPLEX > &d_out,
		size_t iX, size_t iY, size_t iZ, //Input dimensions
		size_t oX, size_t oY, size_t oZ,  //Output dimensions
		size_t Npsi,
		size_t pos,
		deviceStream_t stream)
{
	if (iX > 1 && iY/2 + 1 != iX)
		REPORT_ERROR("windowFourierTransform ERROR: the Fourier transform should be of an image with equal sizes in all dimensions!");

//	if (oX == iX)
//		REPORT_ERROR("windowFourierTransform ERROR: there is a one-to-one map between input and output!");


	if (oX > iX)
		deviceInitComplexValue<ACCCOMPLEX>(d_out, (XFLOAT)0.);
#ifdef _CUDA_ENABLED
	if (d_in.getStream() != d_out.getStream())
		HANDLE_ERROR(cudaStreamSynchronize(d_in.getStream()));
#elif _HIP_ENABLED
	HANDLE_ERROR(hipStreamSynchronize(d_out.getStream()));
#endif
	if(oX==iX)
	{
#ifdef _CUDA_ENABLED
		cudaCpyDeviceToDevice(&d_in(pos), ~d_out, oX*oY*oZ*Npsi, d_out.getStream() );
#elif _HIP_ENABLED
		HANDLE_ERROR(hipStreamSynchronize(d_in.getStream()));
		hipCpyDeviceToDevice(&d_in(pos), ~d_out, oX*oY*oZ*Npsi, d_out.getStream() );
#else
		memcpy(&d_out[0], &d_in[0], oX*oY*oZ*Npsi*sizeof(ACCCOMPLEX));
#endif
		return;
	}

	if (oX > iX)
	{
		long int max_r2 = (iX - 1) * (iX - 1);

#ifdef _CUDA_ENABLED
		dim3 grid_dim(ceil((float)(iX*iY*iZ) / (float) WINDOW_FT_BLOCK_SIZE),Npsi);
		cuda_kernel_window_fourier_transform<true><<< grid_dim, WINDOW_FT_BLOCK_SIZE, 0, d_out.getStream() >>>(
				&d_in(pos),
				~d_out,
				iX, iY, iZ, iX * iY, //Input dimensions
				oX, oY, oZ, oX * oY, //Output dimensions
				iX*iY*iZ,
				WINDOW_FT_BLOCK_SIZE,
				max_r2);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
#elif _HIP_ENABLED
		dim3 grid_dim(ceil((float)(iX*iY*iZ) / (float) WINDOW_FT_BLOCK_SIZE),Npsi);
		hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_window_fourier_transform<true>), grid_dim, dim3(WINDOW_FT_BLOCK_SIZE), 0, d_out.getStream(),
				&d_in(pos),
				~d_out,
				iX, iY, iZ, iX * iY, //Input dimensions
				oX, oY, oZ, oX * oY, //Output dimensions
				iX*iY*iZ,
				WINDOW_FT_BLOCK_SIZE,
				max_r2);
		LAUNCH_HANDLE_ERROR(hipGetLastError());
#elif _SYCL_ENABLED
		size_t grid_dim = (size_t)( ceil((float)(iX*iY*iZ) / (float) WINDOW_FT_BLOCK_SIZE));
		syclKernels::window_fourier_transform<true>(
				grid_dim,
				Npsi,
				WINDOW_FT_BLOCK_SIZE,
				&d_in[pos],
				&d_out[0],
				iX, iY, iZ, iX * iY, //Input dimensions
				oX, oY, oZ, oX * oY, //Output dimensions
				iX*iY*iZ,
				max_r2);
#else
		size_t grid_dim = (size_t)( ceil((float)(iX*iY*iZ) / (float) WINDOW_FT_BLOCK_SIZE));
		CpuKernels::window_fourier_transform<true>(
				grid_dim,
				Npsi,
				WINDOW_FT_BLOCK_SIZE,
				&d_in[pos],
				&d_out[0],
				iX, iY, iZ, iX * iY, //Input dimensions
				oX, oY, oZ, oX * oY, //Output dimensions
				iX*iY*iZ,
				max_r2);
#endif
	}
	else
	{
#ifdef _CUDA_ENABLED
		dim3 grid_dim(ceil((float)(oX*oY*oZ) / (float) WINDOW_FT_BLOCK_SIZE),Npsi);
		cuda_kernel_window_fourier_transform<false><<< grid_dim, WINDOW_FT_BLOCK_SIZE, 0, d_out.getStream() >>>(
				&d_in(pos),
				~d_out,
				iX, iY, iZ, iX * iY, //Input dimensions
				oX, oY, oZ, oX * oY, //Output dimensions
				oX*oY*oZ,
				WINDOW_FT_BLOCK_SIZE);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
#elif _HIP_ENABLED
		dim3 grid_dim(ceil((float)(oX*oY*oZ) / (float) WINDOW_FT_BLOCK_SIZE),Npsi);
		hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_window_fourier_transform<false>), grid_dim, dim3(WINDOW_FT_BLOCK_SIZE), 0, d_out.getStream(),
				&d_in(pos),
				~d_out,
				iX, iY, iZ, iX * iY, //Input dimensions
				oX, oY, oZ, oX * oY, //Output dimensions
				oX*oY*oZ,
				WINDOW_FT_BLOCK_SIZE);
		LAUNCH_HANDLE_ERROR(hipGetLastError());
#elif _SYCL_ENABLED
		int grid_dim = (int)( ceil((float)(oX*oY*oZ) / (float) WINDOW_FT_BLOCK_SIZE));
		syclKernels::window_fourier_transform<false>(
				grid_dim,
				Npsi,
				WINDOW_FT_BLOCK_SIZE,
				&d_in[pos],
				&d_out[0],
				iX, iY, iZ, iX * iY, //Input dimensions
				oX, oY, oZ, oX * oY, //Output dimensions
				oX*oY*oZ
				);
#else
		int grid_dim = (int)( ceil((float)(oX*oY*oZ) / (float) WINDOW_FT_BLOCK_SIZE));
		CpuKernels::window_fourier_transform<false>(
				grid_dim,
				Npsi,
				WINDOW_FT_BLOCK_SIZE,
				&d_in[pos],
				&d_out[0],
				iX, iY, iZ, iX * iY, //Input dimensions
				oX, oY, oZ, oX * oY, //Output dimensions
				oX*oY*oZ
				);
#endif
	}
}

void run_calcPowerSpectrum(Complex *dFaux, int padoridim, Complex *ddata, int data_sz, RFLOAT *dpower_spectrum, RFLOAT *dcounter,
											  int max_r2, int min_r2, RFLOAT normfft, RFLOAT padding_factor, RFLOAT weight,
											  RFLOAT *dfourier_mask, int fx, int fy, int fz, bool do_fourier_mask, bool if3D)
{
#ifdef _CUDA_ENABLED
	dim3 bs(32,4);
	dim3 gs(ceil((padoridim/2+1)/(float)bs.x), ceil(padoridim/(float)bs.y));
	if(if3D)
	{
		bs.z = 2;
		gs.z = ceil(padoridim/(float)bs.z);
	}
	if(sizeof(RFLOAT) == sizeof(double))
		cuda_kernel_calcPowerSpectrum<<<gs,bs>>>((double2*)dFaux,padoridim,(double2*)ddata,data_sz,dpower_spectrum,dcounter,
												  max_r2,min_r2,normfft,padding_factor,weight,dfourier_mask,fx,fy,fz,do_fourier_mask);
	else
		cuda_kernel_calcPowerSpectrum<<<gs,bs>>>((float2*)dFaux,padoridim,(float2*)ddata,data_sz,dpower_spectrum,dcounter,
												  max_r2,min_r2,normfft,padding_factor,weight,dfourier_mask,fx,fy,fz,do_fourier_mask);
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
#elif _HIP_ENABLED
	dim3 bs(32,4);
	dim3 gs(ceil((padoridim/2+1)/(float)bs.x), ceil(padoridim/(float)bs.y));
	if(if3D)
	{
		bs.z = 2;
		gs.z = ceil(padoridim/(float)bs.z);
	}
	if(sizeof(RFLOAT) == sizeof(double))
		hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_calcPowerSpectrum), gs, bs, 0, 0, (double2*)dFaux,padoridim,(double2*)ddata,data_sz,dpower_spectrum,dcounter,
												  max_r2,min_r2,normfft,padding_factor,weight,dfourier_mask,fx,fy,fz,do_fourier_mask);
	else
		hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_calcPowerSpectrum), gs, bs, 0, 0, (float2*)dFaux,padoridim,(float2*)ddata,data_sz,dpower_spectrum,dcounter,
												  max_r2,min_r2,normfft,padding_factor,weight,dfourier_mask,fx,fy,fz,do_fourier_mask);
	LAUNCH_HANDLE_ERROR(hipGetLastError());
#endif
}

void run_calcPowerSpectrumFused(const Complex *dFaux, int padoridim, Complex *ddata, int data_sz,
								RFLOAT *dpower_spectrum, RFLOAT *dcounter, int spec_sz,
								int max_r2, int min_r2, RFLOAT combined_scale, RFLOAT padding_factor,
								const RFLOAT *dfourier_mask, int fx, int fy, int fz,
								bool do_fourier_mask, bool if3D)
{
#ifdef _CUDA_ENABLED
	const int threads = 256;
	const bool use_smem = (spec_sz > 0 && spec_sz <= 1024);
	const size_t smem_bytes = use_smem ? (2ULL * static_cast<size_t>(spec_sz) * sizeof(RFLOAT)) : 0ULL;
	const int blocks = if3D ? 512 : 64;
	if (sizeof(RFLOAT) == sizeof(double))
		cuda_kernel_calcPowerSpectrumFused<<<blocks, threads, smem_bytes>>>(
			(const double2*)dFaux, padoridim, (double2*)ddata, data_sz,
			dpower_spectrum, dcounter, spec_sz, max_r2, min_r2,
			combined_scale, padding_factor, dfourier_mask, fx, fy, fz,
			do_fourier_mask, if3D, use_smem);
	else
		cuda_kernel_calcPowerSpectrumFused<<<blocks, threads, smem_bytes>>>(
			(const float2*)dFaux, padoridim, (float2*)ddata, data_sz,
			dpower_spectrum, dcounter, spec_sz, max_r2, min_r2,
			combined_scale, padding_factor, dfourier_mask, fx, fy, fz,
			do_fourier_mask, if3D, use_smem);
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
#else
	(void)dFaux; (void)padoridim; (void)ddata; (void)data_sz;
	(void)dpower_spectrum; (void)dcounter; (void)spec_sz;
	(void)max_r2; (void)min_r2; (void)combined_scale; (void)padding_factor;
	(void)dfourier_mask; (void)fx; (void)fy; (void)fz;
	(void)do_fourier_mask; (void)if3D;
#endif
}

void run_updatePowerSpectrum(RFLOAT *dcounter, int sz, RFLOAT *dpower_spectrum)
{
#ifdef _CUDA_ENABLED
	cuda_kernel_updatePowerSpectrum<<<ceil(sz/(float)256),256>>>(dcounter, dpower_spectrum, sz);
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
#elif _HIP_ENABLED
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_updatePowerSpectrum), dim3(ceil(sz/(float)256)), dim3(256), 0, 0, dcounter, dpower_spectrum, sz);
	LAUNCH_HANDLE_ERROR(hipGetLastError());
#endif
}

void scale(RFLOAT *img, size_t sz, RFLOAT val, deviceStream_t stream)
{
	int block_size = 256;
	int MultiBsize = ceil(sz/(float)block_size);
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	AccUtilities::multiply(MultiBsize,block_size, stream, img, val, (size_t)sz);
#endif
}

void selfApplyBeamTilt2(MultidimArray<Complex > &Fimg, RFLOAT beamtilt_x, RFLOAT beamtilt_y,
		RFLOAT wavelength, RFLOAT Cs, RFLOAT angpix, int ori_size)
{
	if (Fimg.getDim() != 2)
		REPORT_ERROR("applyBeamTilt can only be done on 2D Fourier Transforms!");

	RFLOAT boxsize = angpix * ori_size;
	RFLOAT factor = 0.360 * Cs * 10000000 * wavelength * wavelength / (boxsize * boxsize * boxsize);

	for (unsigned n = 0 ; n < Fimg.yxdim; n ++)
	{
		unsigned i = n / Fimg.xdim;
		unsigned j = n % Fimg.xdim;
		unsigned jp = j;
		int ip = i < Fimg.xdim ? i : i - Fimg.ydim;

		RFLOAT delta_phase = factor * (ip * ip + jp * jp) * (ip * beamtilt_y + jp * beamtilt_x);
		RFLOAT realval = Fimg.data[i*Fimg.xdim+j].real;
		RFLOAT imagval = Fimg.data[i*Fimg.xdim+j].imag;
		RFLOAT mag = sqrt(realval * realval + imagval * imagval);
		RFLOAT phas = atan2(imagval, realval) + DEG2RAD(delta_phase); // apply phase shift!
		realval = mag * cos(phas);
		imagval = mag * sin(phas);
		Fimg.data[i*Fimg.xdim+j] = Complex(realval, imagval);

	}

}
