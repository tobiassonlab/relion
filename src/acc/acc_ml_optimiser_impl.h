static omp_lock_t global_mutex;
#include <memory>
#include <stdint.h>
#include <atomic>
#include <cstring>
#include "src/acc/acc_ctf_cache_job.h"

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
#include "src/acc/cuda/cuda_kernels/diff2_coarse_tiled.cuh"
#include "src/acc/cuda/i93_act.cuh"
#include "src/acc/cuda/h7s10.cuh"
#include "src/acc/cuda/h14_wdiff.cuh"
#include "src/acc/cuda/i72_obody.cuh"
#include "src/acc/cuda/d8_hist_thresh.cuh"
#include "src/acc/cuda/cuda_kernels/d9_sums_z.cuh"
#include "src/acc/cuda/d10_sparse_cand.cuh"
#include "src/acc/cuda/cuda_kernels/diff2_fine_2d.cuh"
#include "src/acc/cuda/cuda_kernels/bp8_2d.cuh"

// Wave 14C (D10): Eligibility predicate and shared coarse-prior builder for sparse coarse->fine candidates
template <class MlClass>
static inline bool d10Eligible(MlOptimiser *baseMLO, MlClass *accMLO, OptimisationParamters &op, SamplingParameters &sp, int ibody)
{
	if (d10cand::mode() <= 0 || sizeof(XFLOAT) != sizeof(float) || sizeof(RFLOAT) != sizeof(double))
		return false;
	if (baseMLO->adaptive_oversampling <= 0 || baseMLO->adaptive_fraction >= 1.0)
		return false;
	if ((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc)
		return false;
	if (baseMLO->do_skip_align)
		return false;
	if (sp.nr_images != 1 && !(op.is_tomo && tomoRefineOptMode() > 0))
		return false;
	if (baseMLO->mymodel.nr_bodies != 1 && getMultibodyGpuOptMode() <= 0)
		return false;
	if (baseMLO->mymodel.nr_bodies == 1 && ibody != 0)
		return false;
	if (sp.itrans_min != 0)
		return false;
	if ((accMLO->dataIs3D || op.is_tomo) && tomoRefineOptMode() <= 0)
		return false;
	if (baseMLO->mymodel.ref_dim == 2 && !d10_2d::enabled())
		return false;
#ifdef RELION_PPS_EXP
	if (baseMLO->shouldUseDeepJointPPS())
		return false;
#endif
	// Disable D10 when I82=2 self-check is active so I82 compares against dense Mcoarse_significant
	static const int i82_mode = []() {
		const char *e = std::getenv("RELION_I82_FINE_JOBS");
		return (e && *e) ? std::atoi(e) : 1;
	}();
	if (i82_mode == 2)
		return false;
	return true;
}

template <class MlClass>
static inline void d10BuildCoarsePriors(
		OptimisationParamters &op,
		SamplingParameters &sp,
		MlOptimiser *baseMLO,
		MlClass *accMLO,
		AccPtrFactory &ptrFactory,
		AccPtr<XFLOAT> &pdf_orientation,
		AccPtr<bool>   &pdf_orientation_zeros,
		AccPtr<XFLOAT> &pdf_offset,
		AccPtr<bool>   &pdf_offset_zeros,
		int ibody = 0)
{
	const size_t n_ori = (size_t)(sp.iclass_max - sp.iclass_min + 1) * (size_t)sp.nr_dir * (size_t)sp.nr_psi;
	const size_t n_off = (size_t)(sp.iclass_max - sp.iclass_min + 1) * (size_t)sp.nr_trans;
	pdf_orientation = ptrFactory.make<XFLOAT>(n_ori);
	pdf_orientation_zeros = ptrFactory.make<bool>(n_ori);
	pdf_offset = ptrFactory.make<XFLOAT>(n_off);
	pdf_offset_zeros = ptrFactory.make<bool>(n_off);
	pdf_orientation.accAlloc();
	pdf_orientation_zeros.accAlloc();
	pdf_offset.allAlloc();
	pdf_offset_zeros.allAlloc();

	bool a2pc_done = false;
	if (A2PriorCache::enabled() && !(baseMLO->do_skip_align || baseMLO->do_skip_rotate) &&
	    baseMLO->mymodel.orientational_prior_mode == NOPRIOR)
	{
		A2PriorCache &pc = accMLO->priorCache;
		const unsigned long key[6] = {sp.iclass_min, sp.iclass_max, sp.idir_min, sp.idir_max, sp.ipsi_min, sp.ipsi_max};
		const size_t ndir = sp.idir_max - sp.idir_min + 1;
		bool same = pc.valid && pc.device == accMLO->device_id &&
		            std::memcmp(key, pc.key, sizeof(key)) == 0 && pc.n == pdf_orientation.getSize() &&
		            pc.pdfdir.size() == (sp.iclass_max - sp.iclass_min + 1) * ndir;
		for (unsigned long c = sp.iclass_min; same && c <= sp.iclass_max; c++)
			same = std::memcmp(&pc.pdfdir[(c - sp.iclass_min) * ndir],
			                   &DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[c], sp.idir_min), ndir * sizeof(double)) == 0;
		if (!same)
		{
			AccPtr<RFLOAT> pdfs = ptrFactory.make<RFLOAT>(n_ori);
			pdfs.allAlloc();
			for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
				for (unsigned long idir = sp.idir_min, ioc = (exp_iclass - sp.iclass_min) * sp.nr_dir * sp.nr_psi; idir <= sp.idir_max; idir++)
					for (unsigned long ipsi = sp.ipsi_min; ipsi <= sp.ipsi_max; ipsi++, ioc++)
						pdfs[ioc] = DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[exp_iclass], idir);
			pdfs.cpToDevice();
			AccUtilities::initOrientations(pdfs, pdf_orientation, pdf_orientation_zeros);
			if (n_ori > pc.cap || pc.device != accMLO->device_id)
			{
				pc.release();
				HANDLE_ERROR(cudaMalloc((void **)&pc.d_orient, n_ori * sizeof(float)));
				HANDLE_ERROR(cudaMalloc((void **)&pc.d_zeros, n_ori * sizeof(bool)));
				pc.cap = n_ori;
				pc.device = accMLO->device_id;
			}
			HANDLE_ERROR(cudaMemcpyAsync(pc.d_orient, ~pdf_orientation, n_ori * sizeof(float), cudaMemcpyDeviceToDevice, pdf_orientation.getStream()));
			HANDLE_ERROR(cudaMemcpyAsync(pc.d_zeros, ~pdf_orientation_zeros, n_ori * sizeof(bool), cudaMemcpyDeviceToDevice, pdf_orientation.getStream()));
			std::memcpy(pc.key, key, sizeof(key));
			pc.n = n_ori;
			pc.pdfdir.resize((sp.iclass_max - sp.iclass_min + 1) * ndir);
			for (unsigned long c = sp.iclass_min; c <= sp.iclass_max; c++)
				std::memcpy(&pc.pdfdir[(c - sp.iclass_min) * ndir],
				            &DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[c], sp.idir_min), ndir * sizeof(double));
			pc.valid = true;
			pc.builds++;
		}
		else
		{
			HANDLE_ERROR(cudaMemcpyAsync(~pdf_orientation, pc.d_orient, pc.n * sizeof(float), cudaMemcpyDeviceToDevice, pdf_orientation.getStream()));
			HANDLE_ERROR(cudaMemcpyAsync(~pdf_orientation_zeros, pc.d_zeros, pc.n * sizeof(bool), cudaMemcpyDeviceToDevice, pdf_orientation.getStream()));
			pc.hits++;
		}
		a2pc_done = true;
	}
	if (!a2pc_done)
	{
		AccPtr<RFLOAT> pdfs = ptrFactory.make<RFLOAT>(n_ori);
		pdfs.allAlloc();
		for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
			for (unsigned long idir = sp.idir_min, ioc = (exp_iclass - sp.iclass_min) * sp.nr_dir * sp.nr_psi; idir <= sp.idir_max; idir++)
				for (unsigned long ipsi = sp.ipsi_min; ipsi <= sp.ipsi_max; ipsi++, ioc++)
				{
					RFLOAT pdf(0);
					if (baseMLO->do_skip_align || baseMLO->do_skip_rotate)
						pdf = baseMLO->mymodel.pdf_class[exp_iclass];
					else if (baseMLO->mymodel.orientational_prior_mode == NOPRIOR)
						pdf = DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[exp_iclass], idir);
					else
						pdf = op.directions_prior[idir] * op.psi_prior[ipsi];
					pdfs[ioc] = pdf;
				}
		pdfs.cpToDevice();
		AccUtilities::initOrientations(pdfs, pdf_orientation, pdf_orientation_zeros);
	}

	const RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(op.part_id);
	RFLOAT my_sigma2_offset_x, my_sigma2_offset_y, my_sigma2_offset_z;
	if (baseMLO->offset_range_x > 0.) // after initialise() this implies also y/z ranges are > 0
	{
		my_sigma2_offset_x = (baseMLO->offset_range_x * baseMLO->offset_range_x) / 9.;
		my_sigma2_offset_y = (baseMLO->offset_range_y * baseMLO->offset_range_y) / 9.;
		my_sigma2_offset_z = (baseMLO->offset_range_z * baseMLO->offset_range_z) / 9.;
	}
	else
	{
		my_sigma2_offset_x = my_sigma2_offset_y = my_sigma2_offset_z = (baseMLO->mymodel.nr_bodies > 1) ?
			baseMLO->mymodel.sigma_offset_bodies[ibody] * baseMLO->mymodel.sigma_offset_bodies[ibody] : baseMLO->mymodel.sigma2_offset;
	}
	const RFLOAT old_offset_x = (baseMLO->mymodel.nr_bodies > 1) ? (RFLOAT)0. : XX(op.old_offset);
	const RFLOAT old_offset_y = (baseMLO->mymodel.nr_bodies > 1) ? (RFLOAT)0. : YY(op.old_offset);
	const RFLOAT old_offset_z = (baseMLO->mymodel.nr_bodies > 1) ? (RFLOAT)0. : (accMLO->shiftsIs3D ? ZZ(op.old_offset) : (RFLOAT)0.);
	for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
	{
		RFLOAT myprior_x(0.), myprior_y(0.), myprior_z(0.);
		if (baseMLO->mymodel.nr_bodies > 1)
		{
			myprior_x = myprior_y = myprior_z = 0.;
		}
		else if (baseMLO->mymodel.ref_dim == 2 && !baseMLO->do_helical_refine)
		{
			myprior_x = XX(baseMLO->mymodel.prior_offset_class[exp_iclass]);
			myprior_y = YY(baseMLO->mymodel.prior_offset_class[exp_iclass]);
		}
		else
		{
			myprior_x = XX(op.prior);
			myprior_y = YY(op.prior);
			if (accMLO->shiftsIs3D) myprior_z = ZZ(op.prior);
		}
		for (unsigned long itrans = sp.itrans_min; itrans <= sp.itrans_max; itrans++)
		{
			if (baseMLO->do_helical_refine && !baseMLO->ignore_helical_symmetry)
			{
				RFLOAT mypriors_len2 = myprior_x * myprior_x + myprior_y * myprior_y + (accMLO->shiftsIs3D ? myprior_z * myprior_z : 0.);
				if (mypriors_len2 > 0.00001)
				{
					RFLOAT rot_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
					RFLOAT tilt_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
					RFLOAT psi_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
					transformCartesianAndHelicalCoords(myprior_x, myprior_y, myprior_z, myprior_x, myprior_y, myprior_z,
							rot_deg, tilt_deg, psi_deg, accMLO->shiftsIs3D ? 3 : 2, CART_TO_HELICAL_COORDS);
				}
			}
			const RFLOAT offset_x = old_offset_x + baseMLO->sampling.translations_x[itrans];
			const RFLOAT offset_y = old_offset_y + baseMLO->sampling.translations_y[itrans];
			double tdiff2 = 0.;
			if (!baseMLO->do_helical_refine || baseMLO->ignore_helical_symmetry)
				tdiff2 += (offset_x - myprior_x) * (offset_x - myprior_x) / (-2. * my_sigma2_offset_x);
			tdiff2 += (offset_y - myprior_y) * (offset_y - myprior_y) / (-2. * my_sigma2_offset_y);
			if (accMLO->shiftsIs3D)
			{
				const RFLOAT offset_z = old_offset_z + baseMLO->sampling.translations_z[itrans];
				if (!baseMLO->do_helical_refine || baseMLO->ignore_helical_symmetry)
					tdiff2 += (offset_z - myprior_z) * (offset_z - myprior_z) / (-2. * my_sigma2_offset_z);
			}
			tdiff2 *= my_pixel_size * my_pixel_size;
			double pdf = 0., pdf_zeros = 0.;
			if (my_sigma2_offset_x < 0.0001)
			{
				pdf_zeros = tdiff2 > 0.;
				pdf = pdf_zeros ? 0. : 1.;
			}
			else
			{
				pdf_zeros = false;
				pdf = tdiff2;
			}
			pdf_offset_zeros[(exp_iclass - sp.iclass_min) * sp.nr_trans + itrans] = (bool)pdf_zeros;
			pdf_offset[(exp_iclass - sp.iclass_min) * sp.nr_trans + itrans] = (XFLOAT)pdf;
		}
	}
	pdf_offset_zeros.cpToDevice();
	pdf_offset.cpToDevice();
}

// H7-S10 (adapted from genisvalentin/relion): device-resident per-particle transforms & CTF.
// Strictly excludes Neon --focused_mask subtraction and deep joint PPS (RELION_PPS_EXP).
template <class MlClass>
static inline bool h7s10Eligible(MlOptimiser *baseMLO, MlClass *accMLO, OptimisationParamters &op, SamplingParameters &sp)
{
	if (!h7s10::enabled() || sizeof(XFLOAT) != sizeof(float) || sizeof(RFLOAT) != sizeof(double))
		return false;
	if (baseMLO->do_focused_subtract && baseMLO->has_PPref_subtract)
		return false;
#ifdef RELION_PPS_EXP
	if (baseMLO->shouldUseDeepJointPPS())
		return false;
#endif
	return !accMLO->dataIs3D && sp.nr_images == 1 && !op.is_tomo &&
		(baseMLO->mymodel.nr_bodies == 1 || getMultibodyGpuOptMode() > 0) &&
		!baseMLO->do_helical_refine && !((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc) &&
		!baseMLO->mydata.obsModel.hasOddZernike && !baseMLO->mydata.obsModel.hasMultipleMtfs &&
		!(baseMLO->has_converged && baseMLO->do_use_reconstruct_images) && baseMLO->do_map;
}

struct S10PerIterCache
{
	h7s10::MinvCache minv;
	struct MresolEntry
	{
		int group = -1;
		size_t size = 0;
		int ydim = 0;
		int xdim = 0;
		std::unique_ptr<AccPtr<int> > d;
	};
	std::vector<MresolEntry> mresol;
	int *findMresol(int group, size_t size, int ydim, int xdim)
	{
		for (MresolEntry &x : mresol)
			if (x.group == group && x.size == size && x.ydim == ydim && x.xdim == xdim)
				return ~(*x.d);
		return NULL;
	}
};

template <class MlClass>
static inline S10PerIterCache *s10PerIterCache(MlClass *accMLO)
{
	if (!accMLO->s10minv)
		accMLO->s10minv = std::shared_ptr<void>(new S10PerIterCache(), [](void *p) { delete static_cast<S10PerIterCache *>(p); });
	return static_cast<S10PerIterCache *>(accMLO->s10minv.get());
}

template <class MlClass, class F>
static inline XFLOAT *h7s10Minv(MlClass *accMLO, OptimisationParamters &op, int group, size_t n, int kind, F &f)
{
	h7s10::MinvCache *c = &s10PerIterCache(accMLO)->minv;
	XFLOAT *d = c->find(group, n, kind);
	if (d != NULL)
		return d;
	if ((size_t) op.local_Minvsigma2.nzyxdim != n)
		return NULL;
	h7s10::MinvCache::Entry e;
	e.group = group;
	e.size = n;
	e.kind = kind;
	e.d.reset(new AccPtr<XFLOAT>(f.template make<XFLOAT>(n)));
	e.d->allAlloc();
	for (size_t i = 0; i < n; i++)
		(*e.d)[i] = *(op.local_Minvsigma2.data + i);
	e.d->cpToDevice();
	c->e.push_back(std::move(e));
	return ~(*c->e.back().d);
}

template <class MlClass, class F>
static inline int *tomoS10MresolFine(MlClass *accMLO, int group, const MultidimArray<int> &mresol, F &f)
{
	const size_t n = (size_t)mresol.nzyxdim;
	const int ydim = (int)mresol.ydim;
	const int xdim = (int)mresol.xdim;
	if (n == 0 || mresol.data == NULL)
		return NULL;
	S10PerIterCache *cache = s10PerIterCache(accMLO);
	int *d = cache->findMresol(group, n, ydim, xdim);
	if (d != NULL)
		return d;
	S10PerIterCache::MresolEntry e;
	e.group = group;
	e.size = n;
	e.ydim = ydim;
	e.xdim = xdim;
	e.d.reset(new AccPtr<int>(f.template make<int>(n)));
	e.d->setStream(cudaStreamPerThread);
	e.d->allAlloc();
	std::memcpy(e.d->getHostPtr(), mresol.data, n * sizeof(int));
	e.d->cpToDevice();
	for (S10PerIterCache::MresolEntry &existing : cache->mresol)
	{
		if (existing.group == group)
		{
			existing = std::move(e);
			return ~(*existing.d);
		}
	}
	cache->mresol.push_back(std::move(e));
	return ~(*cache->mresol.back().d);
}

static inline void h7s10EnsureHost(OptimisationParamters &op)
{
	if (op.is_tomo)
		return;
	h7s10::ParticleData *pd = h7s10::get(op.s10);
	if (pd == NULL || pd->hostValid)
		return;
	AccPtr<ACCCOMPLEX> *src[2] = { pd->fimg.get(), pd->fimgNomask.get() };
	MultidimArray<Complex > *dst[2] = { &op.Fimg.at(0), &op.Fimg_nomask.at(0) };
	for (int k = 0; k < 2; k++)
	{
		if (src[k]->getHostPtr() == NULL)
			src[k]->hostAlloc();
		src[k]->cpToHost();
		src[k]->streamSync();
		MultidimArray<Complex > &o = *dst[k];
		for (unsigned long i = 0; i < o.nzyxdim; i++)
		{
			o.data[i].real = (RFLOAT) (*src[k])[i].x;
			o.data[i].imag = (RFLOAT) (*src[k])[i].y;
		}
	}
	pd->hostValid = true;
}

template <class MlClass, class F>
static inline XFLOAT *h7s10PassMinv(MlClass *accMLO, OptimisationParamters &op, F &f, size_t image_size,
		int pass_size, int optics_group)
{
	if (op.is_tomo)
		return NULL;
	h7s10::ParticleData *pd = h7s10::get(op.s10);
	if (pd == NULL || !pd->ready())
		return NULL;
	const int np = pass_size, nph = pass_size / 2 + 1;
	if ((size_t) np * nph != image_size || np > pd->cy || nph > pd->cx)
		return NULL;
	return h7s10Minv(accMLO, op, optics_group, image_size, 0, f);
}

template <class MlClass>
static inline void h7s10PassLaunch(MlOptimiser *baseMLO, MlClass *accMLO, OptimisationParamters &op, XFLOAT *minv,
		AccPtr<XFLOAT> &Fimg_, AccPtr<XFLOAT> &corr_img, size_t image_size, int pass_size, long int group_id,
		XFLOAT scale_correction)
{
	h7s10::ParticleData *pd = h7s10::get(op.s10);
	const int np = pass_size, nph = pass_size / 2 + 1;
	const bool identity = (np == pd->cy && nph == pd->cx);
	const XFLOAT myscale = baseMLO->mymodel.scale_correction[group_id];
	const int nb = (int) ((image_size + 255) / 256);
	h7s10::cuda_kernel_s10_pass<<<nb, 256, 0, Fimg_.getStream()>>>(
			(const float2 *) ~(*pd->fimg), ~(*pd->fctf), minv,
			~Fimg_, (~Fimg_) + image_size, ~corr_img,
			np, nph, pd->cy, pd->cx, identity ? 1 : 0,
			scale_correction, baseMLO->do_ctf_correction ? 1 : 0, baseMLO->refs_are_ctf_corrected ? 1 : 0,
			baseMLO->do_scale_correction ? 1 : 0, myscale);
	LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
	if (h7s10::checking())
	{
		h7s10::checkEqual(~Fimg_, Fimg_.getHostPtr(), 2 * image_size, Fimg_.getStream(), "pass Fimg_", (long) op.part_id);
		h7s10::checkEqual(~corr_img, corr_img.getHostPtr(), image_size, corr_img.getStream(), "pass corr_img", (long) op.part_id);
	}
}

// Wave 2B (STA Mode A): VRAM-budgeted multi-image H7-S10 device cache for 2D tilt stacks.
// Stored in op.s10 strictly when op.is_tomo == true (disjoint from single-image h7s10::ParticleData).
struct TomoS10Data
{
	std::unique_ptr<AccPtr<ACCCOMPLEX> > fimg;       // contiguous [nr_images * nF]
	std::unique_ptr<AccPtr<ACCCOMPLEX> > fimgNomask; // contiguous [nr_images * nF]
	std::unique_ptr<AccPtr<double> > fctf;           // contiguous [nr_images * nF]
	int nr_images = 0;
	int cy = 0, cx = 0;
	size_t nF = 0;
	bool hostValid = true;
	bool ctfHostValid = true;
	bool ready() const { return fimg && fimgNomask && fctf && cy > 0 && cx > 0 && nr_images > 0 && nF > 0; }
};

static inline TomoS10Data *tomoS10Get(const OptimisationParamters &op)
{
	return op.is_tomo ? static_cast<TomoS10Data *>(op.s10.get()) : nullptr;
}

template <class MlClass>
static inline bool tomoS10Eligible(MlOptimiser *baseMLO, MlClass *accMLO, OptimisationParamters &op, SamplingParameters &sp)
{
	if (tomoRefineOptMode() <= 0 || !h7s10::enabled() || sizeof(XFLOAT) != sizeof(float) || sizeof(RFLOAT) != sizeof(double))
		return false;
	if (!op.is_tomo || accMLO->dataIs3D || sp.nr_images <= 1)
		return false;
	if (baseMLO->do_focused_subtract && baseMLO->has_PPref_subtract)
		return false;
#ifdef RELION_PPS_EXP
	if (baseMLO->shouldUseDeepJointPPS())
		return false;
#endif
	return (baseMLO->mymodel.nr_bodies == 1) &&
		!baseMLO->do_helical_refine &&
		!((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc) &&
		!baseMLO->mydata.obsModel.hasOddZernike &&
		!baseMLO->mydata.obsModel.hasMultipleMtfs &&
		!(baseMLO->has_converged && baseMLO->do_use_reconstruct_images) &&
		baseMLO->do_map;
}

static inline void tomoS10EnsureHost(OptimisationParamters &op)
{
	TomoS10Data *ts = tomoS10Get(op);
	if (ts == nullptr || !ts->ready())
		return;
	if (!ts->hostValid)
	{
		AccPtr<ACCCOMPLEX> *src[2] = { ts->fimg.get(), ts->fimgNomask.get() };
		std::vector<MultidimArray<Complex > > *dst[2] = { &op.Fimg, &op.Fimg_nomask };
		for (int k = 0; k < 2; k++)
		{
			if (src[k]->getHostPtr() == NULL)
				src[k]->hostAlloc();
			src[k]->cpToHost();
			src[k]->streamSync();
			for (int t = 0; t < ts->nr_images; t++)
			{
				MultidimArray<Complex > &o = dst[k]->at(t);
				if ((size_t)o.nzyxdim != ts->nF)
					o.resize(1, ts->cy, ts->cx);
				const ACCCOMPLEX *p = src[k]->getHostPtr() + (size_t)t * ts->nF;
				for (size_t i = 0; i < ts->nF; i++)
				{
					o.data[i].real = (RFLOAT)p[i].x;
					o.data[i].imag = (RFLOAT)p[i].y;
				}
			}
		}
		ts->hostValid = true;
	}
	if (!ts->ctfHostValid)
	{
		if (ts->fctf->getHostPtr() == NULL)
			ts->fctf->hostAlloc();
		ts->fctf->cpToHost();
		ts->fctf->streamSync();
		for (int t = 0; t < ts->nr_images; t++)
		{
			MultidimArray<RFLOAT> &o = op.Fctf.at(t);
			if ((size_t)o.nzyxdim != ts->nF)
				o.resize(1, ts->cy, ts->cx);
			const double *p = ts->fctf->getHostPtr() + (size_t)t * ts->nF;
			std::memcpy(o.data, p, ts->nF * sizeof(double));
		}
		ts->ctfHostValid = true;
	}
}

static inline void tomoFillLocalMinvsigma2(
		MlOptimiser *baseMLO,
		OptimisationParamters &op,
		const SamplingParameters &sp,
		int optics_group,
		int pass_size)
{
	const long int f_y = (long int)pass_size;
	const long int f_x = (long int)(pass_size / 2 + 1);
	const bool coarse_grid = (pass_size == baseMLO->image_coarse_size[optics_group]);
	const MultidimArray<int> &resol = coarse_grid ? baseMLO->Mresol_coarse[optics_group] : baseMLO->Mresol_fine[optics_group];
	const int my_image_size = baseMLO->mydata.getOpticsImageSize(optics_group);
	const RFLOAT my_pixel_size = baseMLO->mydata.getOpticsPixelSize(optics_group);
	const RFLOAT remap_image_sizes = (baseMLO->mymodel.ori_size * baseMLO->mymodel.pixel_size) / (my_image_size * my_pixel_size);

	op.local_sqrtXi2.assign(sp.nr_images, (RFLOAT)0.);
	op.local_Minvsigma2.initZeros(f_y, f_x);
	const int *myMresol = resol.data;
	const size_t n_tot = (size_t)op.local_Minvsigma2.nzyxdim;
	const long int max_s2 = XSIZE(baseMLO->mymodel.sigma2_noise[optics_group]);
	for (size_t n = 0; n < n_tot; n++)
	{
		const int ires = myMresol[n];
		const int ires_remapped = ROUND(remap_image_sizes * ires);
		if (ires > 0 && ires_remapped < max_s2)
			op.local_Minvsigma2.data[n] = (RFLOAT)1.0 / (baseMLO->sigma2_fudge * DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[optics_group], ires_remapped));
	}
}

template <class MlClass, class F>
static inline XFLOAT *tomoS10PassMinv(MlClass *accMLO, OptimisationParamters &op, F &f, size_t image_size,
		int pass_size, int optics_group, int kind = 0)
{
	TomoS10Data *ts = tomoS10Get(op);
	if (ts == nullptr || !ts->ready())
		return NULL;
	const int np = pass_size, nph = pass_size / 2 + 1;
	if ((size_t)np * nph != image_size || np > ts->cy || nph > ts->cx)
		return NULL;
	return h7s10Minv(accMLO, op, optics_group, image_size, kind, f);
}

template <class MlClass>
static inline void tomoS10PassLaunch(MlOptimiser *baseMLO, MlClass *accMLO, OptimisationParamters &op,
		unsigned long img_id, XFLOAT *minv, AccPtr<XFLOAT> &Fimg_, AccPtr<XFLOAT> &corr_img,
		size_t image_size, int pass_size, long int group_id, XFLOAT scale_correction)
{
	TomoS10Data *ts = tomoS10Get(op);
	const int np = pass_size, nph = pass_size / 2 + 1;
	const bool identity = (np == ts->cy && nph == ts->cx);
	const XFLOAT myscale = baseMLO->mymodel.scale_correction[group_id];
	const int nb = (int)((image_size + 255) / 256);
	const size_t t_off = (size_t)img_id * ts->nF;
	h7s10::cuda_kernel_s10_pass<<<nb, 256, 0, Fimg_.getStream()>>>(
			((const float2 *)~(*ts->fimg)) + t_off,
			(~(*ts->fctf)) + t_off,
			minv,
			~Fimg_, (~Fimg_) + image_size, ~corr_img,
			np, nph, ts->cy, ts->cx, identity ? 1 : 0,
			scale_correction, baseMLO->do_ctf_correction ? 1 : 0, baseMLO->refs_are_ctf_corrected ? 1 : 0,
			baseMLO->do_scale_correction ? 1 : 0, myscale);
	LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
	if (h7s10::checking() || tomoRefineOptMode() == 2)
	{
		h7s10::checkEqual(~Fimg_, Fimg_.getHostPtr(), 2 * image_size, Fimg_.getStream(), "tomo_s10 pass Fimg_", (long)op.part_id);
		h7s10::checkEqual(~corr_img, corr_img.getHostPtr(), image_size, corr_img.getStream(), "tomo_s10 pass corr_img", (long)op.part_id);
	}
}

template <class MlClass>
static inline void tomoS10PassLaunchBatched(
		MlOptimiser *baseMLO, MlClass *accMLO, OptimisationParamters &op,
		unsigned long t0, int T_chunk, const XFLOAT *minv,
		AccPtr<XFLOAT> &Fimg_batch, AccPtr<XFLOAT> &corr_batch,
		size_t image_size, int pass_size, long int group_id, XFLOAT scale_correction)
{
	TomoS10Data *ts = tomoS10Get(op);
	const int np = pass_size, nph = pass_size / 2 + 1;
	const bool identity = (np == ts->cy && nph == ts->cx);
	const XFLOAT myscale = baseMLO->mymodel.scale_correction[group_id];
	const size_t t_off = (size_t)t0 * ts->nF;
	(void)image_size;
	cudaError_t err = tomo_d2c_fused::launchS10PassBatched(
			((const float2 *)~(*ts->fimg)) + t_off,
			(~(*ts->fctf)) + t_off,
			minv,
			~Fimg_batch, ~corr_batch,
			ts->nF, T_chunk,
			np, nph, ts->cy, ts->cx, identity ? 1 : 0,
			scale_correction, baseMLO->do_ctf_correction ? 1 : 0,
			baseMLO->refs_are_ctf_corrected ? 1 : 0,
			baseMLO->do_scale_correction ? 1 : 0, myscale,
			Fimg_batch.getStream());
	LAUNCH_PRIVATE_ERROR(err, accMLO->errorStatus);
}
#endif

#ifdef _CUDA_ENABLED
template<typename T>
static inline void cudaLaunchReduceMaxOnDevice(
		const T *d_in,
		size_t n,
		T *d_out,
		AccPtrFactory &ptrFactory,
		cudaStream_t stream)
{
	if (n == 0)
		return;
	if (n <= 4096ULL)
	{
		cuda_kernel_reduce_max_1block<T><<<1, 256, 0, stream>>>(d_in, d_out, n);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
	}
	else
	{
		const size_t num_blocks = std::min<size_t>(256ULL, (n + 255ULL) / 256ULL);
		AccPtr<T> block_max = ptrFactory.make<T>(num_blocks);
		block_max.deviceAlloc();
		cuda_kernel_reduce_max_stage1<T><<<(unsigned)num_blocks, 256, 0, stream>>>(d_in, ~block_max, n);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		cuda_kernel_reduce_max_1block<T><<<1, 256, 0, stream>>>(~block_max, d_out, num_blocks);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
	}
}
#endif

#ifdef _SYCL_ENABLED
#include "src/acc/sycl/sycl_virtual_dev.h"
using deviceStream_t = virtualSYCL*;
#endif

struct MultibodyParticleCache
{
	bool enabled = false;
	bool has_img = false;
	FileName fn_img;
	MultidimArray<RFLOAT> raw_img;
	MultidimArray<RFLOAT> raw_rec_img;
	bool has_aori = false;
	Matrix2D<RFLOAT> Aori;
	Matrix1D<RFLOAT> my_old_offset_ori;
	bool has_ctf = false;
	MultidimArray<RFLOAT> Fctf;
	bool has_random = false;
	std::unique_ptr<AccDataTypes::Image<XFLOAT> > random_img;
	struct CachedSlice
	{
		bool valid = false;
		RFLOAT A[9];
		MultidimArray<Complex> FTo;
	};
	std::vector<CachedSlice> slices;
};

// ----------------------------------------------------------------------------
// -------------------- getFourierTransformsAndCtfs ---------------------------
// ----------------------------------------------------------------------------
template <class MlClass>
void getFourierTransformsAndCtfs(long int part_id,
		OptimisationParamters &op,
		SamplingParameters &sp,
		MlOptimiser *baseMLO,
		MlClass *accMLO,
		AccPtrFactory ptrFactory,
		int ibody = 0,
		MultibodyParticleCache *mb_cache = NULL
		)
{
		GTIC(accMLO->timer,"getFourierTransformsAndCtfs");
#ifdef TIMING
	if (part_id == baseMLO->exp_my_first_part_id)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_FT);
#endif

	CUSTOM_ALLOCATOR_REGION_NAME("GFTCTF");
	const bool use_mb_cache = (mb_cache != NULL && mb_cache->enabled);
    Matrix2D<RFLOAT> Aori;
    int shiftdim = (accMLO->shiftsIs3D) ? 3 : 2 ;
    Matrix1D<RFLOAT> my_projected_com(shiftdim), my_refined_ibody_offset(shiftdim);

    // Get the norm_correction
    RFLOAT normcorr = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NORM);

    // Safeguard against gold-standard separation
    if (baseMLO->do_split_random_halves)
    {
        int halfset = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NR_SIGN);
        if (halfset != baseMLO->my_halfset)
        {
            std::cerr << "BUG!!! halfset= " << halfset << " my_halfset= " << baseMLO->my_halfset << " part_id= " << part_id << std::endl;
            REPORT_ERROR("BUG! Mixing gold-standard separation!!!!");
        }

    }

    // Get the optimal origin offsets from the previous iteration
    // Sjors 5mar18: it is very important that my_old_offset has baseMLO->mymodel.data_dim and not just (3), as transformCartesianAndHelicalCoords will give different results!!!
    Matrix1D<RFLOAT> my_old_offset(shiftdim), my_prior(shiftdim), my_old_offset_ori;
    int icol_rot, icol_tilt, icol_psi, icol_xoff, icol_yoff, icol_zoff;
    XX(my_old_offset) = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_XOFF);
    YY(my_old_offset) = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_YOFF);
    XX(my_prior)      = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_XOFF_PRIOR);
    YY(my_prior)      = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_YOFF_PRIOR);
    // Uninitialised priors were set to 999.
    if (XX(my_prior) > 998.99 && XX(my_prior) < 999.01)
        XX(my_prior) = 0.;
    if (YY(my_prior) > 998.99 && YY(my_prior) < 999.01)
        YY(my_prior) = 0.;

    if (accMLO->shiftsIs3D)
    {
        ZZ(my_old_offset) = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ZOFF);
        ZZ(my_prior)      = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ZOFF_PRIOR);
        // Unitialised priors were set to 999.
        if (ZZ(my_prior) > 998.99 && ZZ(my_prior) < 999.01)
            ZZ(my_prior) = 0.;
    }

    if (baseMLO->mymodel.nr_bodies > 1)
    {

        // 17May2017: Shift image to the projected COM for this body!
        // Aori is the original transformation matrix of the consensus refinement
        if (use_mb_cache && mb_cache->has_aori)
        {
            Aori = mb_cache->Aori;
            my_old_offset_ori = mb_cache->my_old_offset_ori;
        }
        else
        {
            Euler_angles2matrix(DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT),
                                DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT),
                                DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI), Aori, false);
            my_old_offset_ori = my_old_offset;
            if (use_mb_cache)
            {
                mb_cache->Aori = Aori;
                mb_cache->my_old_offset_ori = my_old_offset_ori;
                mb_cache->has_aori = true;
            }
        }
        my_projected_com = Aori * baseMLO->mymodel.com_bodies[ibody];
        // This will have made my_projected_com of size 3 again! resize to shiftdim
        int shiftdim = (accMLO->shiftsIs3D) ? 3 : 2 ;
        my_projected_com.resize(shiftdim);

        // Subtract the projected COM offset, to position this body in the center
        // Also keep the my_old_offset in my_old_offset_ori
        my_old_offset -= my_projected_com;

        // Also get refined offset for this body
        icol_xoff = 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_yoff = 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_zoff = 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        XX(my_refined_ibody_offset) = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_xoff);
        YY(my_refined_ibody_offset) = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_yoff);
        if (accMLO->shiftsIs3D)
            ZZ(my_refined_ibody_offset) = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_zoff);

        // For multi-body refinement: set the priors of the translations to zero (i.e. everything centred around consensus offset)
        my_prior.initZeros();
    }

    // Focused COM center pivot (box -> pivot): shift BOTH my_old_offset AND my_prior by -p_com(A_old)
    if (baseMLO->do_focused_center_pivot)
    {
        RFLOAT pcom_x = 0., pcom_y = 0.;
        baseMLO->computeFocusedComShift2D(
            DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT),
            DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT),
            DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI),
            baseMLO->mydata.getImagePixelSize(part_id), pcom_x, pcom_y);
        XX(my_old_offset) -= pcom_x;
        YY(my_old_offset) -= pcom_y;
        XX(my_prior) -= pcom_x;
        YY(my_prior) -= pcom_y;
    }

    // Store priors on translations
    op.prior = my_prior;

    CTOC(accMLO->timer,"init");

    CTIC(accMLO->timer,"nonZeroProb");
    // Orientational priors
    if (baseMLO->mymodel.nr_bodies > 1 )
    {

        // Centre local searches around the orientation from the previous iteration, this one goes with overall sigma2_ang
        // On top of that, apply prior on the deviation from (0,0,0) with mymodel.sigma_tilt_bodies[ibody] and mymodel.sigma_psi_bodies[ibody]
        icol_rot  = 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_tilt = 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        icol_psi  = 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
        RFLOAT prior_rot  = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_rot);
        RFLOAT prior_tilt = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_tilt);
        RFLOAT prior_psi =  DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_psi);
        baseMLO->sampling.selectOrientationsWithNonZeroPriorProbability(
                prior_rot, prior_tilt, prior_psi,
                sqrt(baseMLO->mymodel.sigma2_rot),
                sqrt(baseMLO->mymodel.sigma2_tilt),
                sqrt(baseMLO->mymodel.sigma2_psi),
                op.pointer_dir_nonzeroprior, op.directions_prior,
                op.pointer_psi_nonzeroprior, op.psi_prior, false, 3.,
                baseMLO->mymodel.sigma_tilt_bodies[ibody],
                baseMLO->mymodel.sigma_psi_bodies[ibody]);

    }
    else if (baseMLO->mymodel.orientational_prior_mode != NOPRIOR && !(baseMLO->do_skip_align ||baseMLO-> do_skip_rotate))
    {
        // First try if there are some fixed prior angles
        // For multi-body refinements, ignore the original priors and get the refined residual angles from the previous iteration
        RFLOAT prior_rot = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT_PRIOR);
        RFLOAT prior_tilt = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT_PRIOR);
        RFLOAT prior_psi = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI_PRIOR);
        RFLOAT prior_psi_flip_ratio = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI_PRIOR_FLIP_RATIO);

        bool do_auto_refine_local_searches = (baseMLO->do_auto_refine) && (baseMLO->sampling.healpix_order >= baseMLO->autosampling_hporder_local_searches);
        bool do_classification_local_searches = (! baseMLO->do_auto_refine) && (baseMLO->mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI)
                                                && (baseMLO->mymodel.sigma2_rot > 0.) && (baseMLO->mymodel.sigma2_tilt > 0.) && (baseMLO->mymodel.sigma2_psi > 0.);
        bool do_local_angular_searches = (do_auto_refine_local_searches) || (do_classification_local_searches);

        // If there were no defined priors (i.e. their values were 999.), then use the "normal" angles
        // Also do this for local angular searches when not doing helical refinement (e.g. for subtomograms picked on certain geometries)
        // Note that helical refinement deals with priors in a special manner... So leave that untouched...
        if (prior_rot > 998.99 && prior_rot < 999.01 || (!baseMLO->do_helical_refine && do_local_angular_searches && !baseMLO->keep_angular_priors_fixed ) )
            prior_rot = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
        if (prior_tilt > 998.99 && prior_tilt < 999.01 || (!baseMLO->do_helical_refine && do_local_angular_searches && !baseMLO->keep_angular_priors_fixed ) )
            prior_tilt = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
        if (prior_psi > 998.99 && prior_psi < 999.01 || (!baseMLO->do_helical_refine && do_local_angular_searches && !baseMLO->keep_angular_priors_fixed ) )
            prior_psi = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
        if (prior_psi_flip_ratio > 998.99 && prior_psi_flip_ratio < 999.01)
            prior_psi_flip_ratio = 0.5;

        ////////// How does this work now: each particle has a different sampling object?!!!
        // Select only those orientations that have non-zero prior probability

        if (baseMLO->do_helical_refine && baseMLO->mymodel.ref_dim == 3)
        {
            baseMLO->sampling.selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction(prior_rot, prior_tilt, prior_psi,
                                                                                                      sqrt(baseMLO->mymodel.sigma2_rot), sqrt(baseMLO->mymodel.sigma2_tilt), sqrt(baseMLO->mymodel.sigma2_psi),
                                                                                                      op.pointer_dir_nonzeroprior, op.directions_prior, op.pointer_psi_nonzeroprior, op.psi_prior,
                                                                                                      do_local_angular_searches, prior_psi_flip_ratio);
        }
        else
        {
            baseMLO->sampling.selectOrientationsWithNonZeroPriorProbability(prior_rot, prior_tilt, prior_psi,
                                                                            sqrt(baseMLO->mymodel.sigma2_rot), sqrt(baseMLO->mymodel.sigma2_tilt), sqrt(baseMLO->mymodel.sigma2_psi),
                                                                            op.pointer_dir_nonzeroprior, op.directions_prior, op.pointer_psi_nonzeroprior, op.psi_prior);
        }

        long int nr_orients = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior) * baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
        if (nr_orients == 0)
        {
            std::cerr << " sampling.NrDirections()= " << baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior)
                      << " sampling.NrPsiSamplings()= " << baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior) << std::endl;
            REPORT_ERROR("Zero orientations fall within the local angular search. Increase the sigma-value(s) on the orientations!");
        }

    }
    CTOC(accMLO->timer,"nonZeroProb");

    // Helical reconstruction: calculate old_offset in the system of coordinates of the helix, i.e. parallel & perpendicular, depending on psi-angle!
    // For helices do NOT apply old_offset along the direction of the helix (i.e. X-axis) !!
    Matrix1D<RFLOAT> my_old_offset_helix_coords;
    RFLOAT rot_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
    RFLOAT tilt_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
    RFLOAT psi_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
    if ( (baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry) )
    {
        // Calculate my_old_offset_helix_coords from my_old_offset and psi angle
        transformCartesianAndHelicalCoords(my_old_offset, my_old_offset_helix_coords, rot_deg, tilt_deg, psi_deg, CART_TO_HELICAL_COORDS);
        // We do NOT want to accumulate the offsets in the direction along the helix (which is X in the helical coordinate system!)
        // However, when doing helical local searches, we accumulate offsets
        // Do NOT accumulate offsets in 3D classification of helices
        if ( (! baseMLO->do_skip_align) && (! baseMLO->do_skip_rotate) )
        {
            // TODO: check whether the following lines make sense
            bool do_auto_refine_local_searches = (baseMLO->do_auto_refine) && (baseMLO->sampling.healpix_order >= baseMLO->autosampling_hporder_local_searches);
            bool do_classification_local_searches = (! baseMLO->do_auto_refine) && (baseMLO->mymodel.orientational_prior_mode == PRIOR_ROTTILT_PSI)
                                                    && (baseMLO->mymodel.sigma2_rot > 0.) && (baseMLO->mymodel.sigma2_tilt > 0.) && (baseMLO->mymodel.sigma2_psi > 0.);
            bool do_local_angular_searches = (do_auto_refine_local_searches) || (do_classification_local_searches);
            if (!do_local_angular_searches)
            {
                XX(my_old_offset_helix_coords) = 0.;
            }
        }
        // TODO: Now re-calculate the my_old_offset in the real (or image) system of coordinate (rotate -psi angle)
        transformCartesianAndHelicalCoords(my_old_offset_helix_coords, my_old_offset, rot_deg, tilt_deg, psi_deg, HELICAL_TO_CART_COORDS);
    }
    CTOC(accMLO->timer,"HelicalPrep");

    // ------------------------------------------------------------------------------------------

    my_old_offset.selfROUND(); // Below, this rounded my_old_offset will be applied to the actual images

    // ------------------------------------------------------------------------------------------

    if ( (baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry) )
    {
        // Transform rounded Cartesian offsets to corresponding helical ones
        transformCartesianAndHelicalCoords(my_old_offset, my_old_offset_helix_coords, rot_deg, tilt_deg, psi_deg, CART_TO_HELICAL_COORDS);
        op.old_offset = my_old_offset_helix_coords;
    }
    else
    {
        // For multi-bodies: store only the old refined offset, not the constant consensus offset or the projected COM of this body
        if (baseMLO->mymodel.nr_bodies > 1)
            op.old_offset = my_refined_ibody_offset;
        else
            op.old_offset = my_old_offset;  // Not doing helical refinement. Rounded Cartesian offsets are stored.
    }

    // Which group do I belong?
    int group_id =baseMLO->mydata.getGroupId(part_id);
    RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(part_id);
    // What is my optics group?
    int optics_group = baseMLO->mydata.getOpticsGroup(part_id);
    bool ctf_premultiplied = baseMLO->mydata.obsModel.getCtfPremultiplied(optics_group);

    FileName fn_img;
    Image<RFLOAT> img, rec_img;
    if (use_mb_cache && mb_cache->has_img)
    {
        fn_img = mb_cache->fn_img;
        sp.current_img = fn_img;
    }
    else
    {
    if (!baseMLO->mydata.getImageNameOnScratch(part_id, fn_img))
    {
        if (op.metadata_offset < (int)baseMLO->exp_fn_img_vec.size())
        {
            fn_img = baseMLO->exp_fn_img_vec[op.metadata_offset];
        }
        else
        {
            std::istringstream split(baseMLO->exp_fn_img);
            for (int i = 0; i <= op.metadata_offset; i++)
                getline(split, fn_img);
        }
    }
    sp.current_img = fn_img;

    CTIC(accMLO->timer,"readData");
    // Get the image and recimg data
    if (baseMLO->do_parallel_disc_io)
    {

        // If all followers had preread images into RAM: get those now
        if (baseMLO->do_preread_images)
        {

            img().reshape(baseMLO->mydata.particles[part_id].img);
            CTIC(accMLO->timer,"ParaReadPrereadImages");
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(baseMLO->mydata.particles[part_id].img)
            {
                DIRECT_MULTIDIM_ELEM(img(), n) = (RFLOAT)DIRECT_MULTIDIM_ELEM(baseMLO->mydata.particles[part_id].img, n);
            }
            CTOC(accMLO->timer,"ParaReadPrereadImages");
        }
        else
        {
            if (accMLO->dataIs3D)
            {
                CTIC(accMLO->timer,"ParaRead3DImages");
                img.read(fn_img);
                img().setXmippOrigin();
                CTOC(accMLO->timer,"ParaRead3DImages");
            }
            else
            {
                CTIC(accMLO->timer,"ParaRead2DImages");
#ifdef _CUDA_ENABLED
                if (!(op.is_tomo && !accMLO->dataIs3D && tomoRefineOptMode() > 0 && !use_mb_cache &&
                      baseMLO->exp_imgs[op.metadata_offset].ndim >= sp.nr_images &&
                      baseMLO->exp_imgs[op.metadata_offset].zdim == 1 &&
                      baseMLO->exp_imgs[op.metadata_offset].xdim > 0 &&
                      baseMLO->exp_imgs[op.metadata_offset].ydim > 0))
#endif
                    img() = baseMLO->exp_imgs[op.metadata_offset];
                CTOC(accMLO->timer,"ParaRead2DImages");
            }
        }
        if (baseMLO->has_converged && baseMLO->do_use_reconstruct_images)
        {
            FileName fn_recimg;
            if (op.metadata_offset < (int)baseMLO->exp_fn_recimg_vec.size())
            {
                fn_recimg = baseMLO->exp_fn_recimg_vec[op.metadata_offset];
            }
            else
            {
                std::istringstream split2(baseMLO->exp_fn_recimg);
                // Get the right line in the exp_fn_img string
                for (int i = 0; i <= op.metadata_offset; i++)
                    getline(split2, fn_recimg);
            }
            rec_img.read(fn_recimg);
            rec_img().setXmippOrigin();
        }
    }
    else
    {
        // Unpack the image from the imagedata
        if (accMLO->dataIs3D || op.is_tomo) REPORT_ERROR("BUG: STA should always use parallel disc IO");

        CTIC(accMLO->timer,"Read2DImages");
        img().resize(baseMLO->image_full_size[optics_group], baseMLO->image_full_size[optics_group]);
        FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(img())
            {
                DIRECT_A2D_ELEM(img(), i, j) = DIRECT_A3D_ELEM(baseMLO->exp_imagedata, op.metadata_offset, i, j);
            }
        img().setXmippOrigin();
        if (baseMLO->has_converged && baseMLO->do_use_reconstruct_images)
        {

            /// TODO: this will be WRONG for multi-image particles, but I guess that's not going to happen anyway...
            int my_nr_particles = baseMLO->exp_my_last_part_id - baseMLO->exp_my_first_part_id + 1;
            if (op.is_tomo) REPORT_ERROR("ERROR: you can not use reconstruct images for 2Dstack-subtomograms!");

            rec_img().resize(baseMLO->image_full_size[optics_group], baseMLO->image_full_size[optics_group]);
            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(rec_img())
                {
                    DIRECT_A2D_ELEM(rec_img(), i, j) = DIRECT_A3D_ELEM(baseMLO->exp_imagedata, my_nr_particles + op.metadata_offset, i, j);
                }
            rec_img().setXmippOrigin();
        }
        CTOC(accMLO->timer,"Read2DImages");

    }
    CTOC(accMLO->timer,"readData");
    if (use_mb_cache)
    {
        mb_cache->fn_img = fn_img;
        mb_cache->raw_img.moveFrom(img.data);
        if (baseMLO->has_converged && baseMLO->do_use_reconstruct_images)
            mb_cache->raw_rec_img.moveFrom(rec_img.data);
        mb_cache->has_img = true;
    }
    }

    // Read-only views to the raw particle image (never mutated; prevents corrupting mb_cache->raw_img across bodies)
    const MultidimArray<RFLOAT> &img_src = use_mb_cache ? mb_cache->raw_img : img.data;
    const MultidimArray<RFLOAT> &rec_img_src = use_mb_cache ? mb_cache->raw_rec_img : rec_img.data;

    const bool use_tomo_direct_stack =
#ifdef _CUDA_ENABLED
        (op.is_tomo && !accMLO->dataIs3D && tomoRefineOptMode() > 0 &&
         baseMLO->do_parallel_disc_io && !baseMLO->do_preread_images && !use_mb_cache &&
         baseMLO->exp_imgs[op.metadata_offset].ndim >= sp.nr_images &&
         baseMLO->exp_imgs[op.metadata_offset].zdim == 1 &&
         baseMLO->exp_imgs[op.metadata_offset].xdim > 0 &&
         baseMLO->exp_imgs[op.metadata_offset].ydim > 0);
#else
        false;
#endif
    const MultidimArray<RFLOAT> *tomo_stack_ptr = use_tomo_direct_stack ? &baseMLO->exp_imgs[op.metadata_offset] : NULL;

    MultidimArray<RFLOAT> wholestack;
    if (op.is_tomo && !use_tomo_direct_stack) wholestack=img();

    const bool is_helical_segment = (baseMLO->do_helical_refine) || ((baseMLO->mymodel.ref_dim == 2) && (baseMLO->helical_tube_outer_diameter > 0.));

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
    op.s10.reset();
    TomoS10Data *ts10 = nullptr;
    const size_t tomo_cur_x = baseMLO->image_current_size[optics_group] / 2 + 1;
    const size_t tomo_cur_y = baseMLO->image_current_size[optics_group];
    const size_t tomo_nF = tomo_cur_x * tomo_cur_y;
    if (tomoS10Eligible(baseMLO, accMLO, op, sp) && tomo_nF > 0)
    {
        // Guard total contiguous multi-image cache <= 256 MiB per thread (fimg + fimgNomask + fctf = 24 B/elem)
        const size_t cache_bytes = (size_t)sp.nr_images * tomo_nF * (2 * sizeof(ACCCOMPLEX) + sizeof(double));
        size_t free_b = 0, total_b = 0;
        bool vram_ok = (cache_bytes <= (256ULL << 20));
        if (vram_ok && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            vram_ok = (cache_bytes < free_b / 4);
        if (vram_ok)
        {
            ts10 = new TomoS10Data();
            op.s10 = std::shared_ptr<void>(ts10, [](void *p) { delete static_cast<TomoS10Data *>(p); });
            const size_t total_elems = (size_t)sp.nr_images * tomo_nF;
            ts10->fimg.reset(new AccPtr<ACCCOMPLEX>(ptrFactory.make<ACCCOMPLEX>(total_elems)));
            ts10->fimgNomask.reset(new AccPtr<ACCCOMPLEX>(ptrFactory.make<ACCCOMPLEX>(total_elems)));
            ts10->fctf.reset(new AccPtr<double>(ptrFactory.make<double>(total_elems)));
            ts10->fimg->deviceAlloc();
            ts10->fimgNomask->deviceAlloc();
            ts10->fctf->deviceAlloc();
            ts10->nr_images = (int)sp.nr_images;
            ts10->cy = (int)tomo_cur_y;
            ts10->cx = (int)tomo_cur_x;
            ts10->nF = tomo_nF;
            const bool skip_h = h7s10::skipHost() && (tomoRefineOptMode() == 1);
            ts10->hostValid = !skip_h;
            ts10->ctfHostValid = !skip_h;
        }
    }
#endif

#ifdef _CUDA_ENABLED
    // Wave 2B (Mode A): Batched GPU 2D CTF evaluation across all tilts of this subtomogram
    bool tomo_gpu_ctf_ready = false;
    AccPtr<double> tomo_gpu_ctf_tmp = ptrFactory.make<double>();
    AccPtr<TomoCtf2DParams> ctf_params = ptrFactory.make<TomoCtf2DParams>();
    if (op.is_tomo && !accMLO->dataIs3D && tomoRefineOptMode() > 0 &&
        baseMLO->do_ctf_correction && !baseMLO->do_ctf_padding &&
        !baseMLO->mydata.obsModel.hasEvenZernike && sizeof(RFLOAT) == sizeof(double) &&
        !(use_mb_cache && mb_cache->has_ctf))
    {
        const size_t nF_ctf = (size_t)(baseMLO->image_current_size[optics_group] / 2 + 1) *
                              (size_t)baseMLO->image_current_size[optics_group];
        const size_t ctf_bytes = (size_t)sp.nr_images * nF_ctf * sizeof(double);
        double *d_ctf_dst = nullptr;
        cudaStream_t ctf_stream = cudaStreamPerThread;
#ifndef ACC_DOUBLE_PRECISION
        if (ts10 != nullptr && ts10->ready() && ts10->nF == nF_ctf)
        {
            d_ctf_dst = ~(*ts10->fctf);
            ctf_stream = ts10->fctf->getStream();
        }
        else
#endif
        if (ctf_bytes <= (256ULL << 20))
        {
            tomo_gpu_ctf_tmp.setSize((size_t)sp.nr_images * nF_ctf);
            tomo_gpu_ctf_tmp.allAlloc();
            d_ctf_dst = ~tomo_gpu_ctf_tmp;
            ctf_stream = tomo_gpu_ctf_tmp.getStream();
        }
        if (d_ctf_dst != nullptr && nF_ctf > 0)
        {
            ctf_params.setSize((size_t)sp.nr_images);
            ctf_params.setStream(ctf_stream);
            ctf_params.allAlloc();
            std::vector<CTF> chk_ctfs;
            bool do_ctf_chk = false;
            if (tomoRefineOptMode() == 2)
            {
                static std::atomic<unsigned long long> tomo_ctf_chk_ctr{0};
                const unsigned long long cidx = tomo_ctf_chk_ctr.fetch_add(1, std::memory_order_relaxed);
                if (cidx < 8ULL || (cidx & 31ULL) == 0ULL)
                {
                    do_ctf_chk = true;
                    chk_ctfs.resize(sp.nr_images);
                }
            }
            bool hasMag = false;
            RFLOAT M00 = 1.0, M01 = 0.0, M10 = 0.0, M11 = 1.0;
            for (int t = 0; t < (int)sp.nr_images; t++)
            {
                CTF ctf;
                ctf.setValuesByGroup(
                    &(baseMLO->mydata).obsModel, optics_group,
                    baseMLO->mydata.particles[part_id].images[t].defU,
                    baseMLO->mydata.particles[part_id].images[t].defV,
                    baseMLO->mydata.particles[part_id].images[t].defAngle,
                    baseMLO->mydata.particles[part_id].images[t].bfactor,
                    baseMLO->mydata.particles[part_id].images[t].scale,
                    baseMLO->mydata.particles[part_id].images[t].phase_shift,
                    baseMLO->mydata.particles[part_id].images[t].dose);
                if (t == 0)
                    ctf.getMagMatrixCoeffs(hasMag, M00, M01, M10, M11);
                TomoCtf2DParams &tp = ctf_params[t];
                tp.K1_Axx = (double)(ctf.getK1() * ctf.getAxx());
                tp.K1_2Axy = (double)(ctf.getK1() * 2.0 * ctf.getAxy());
                tp.K1_Ayy = (double)(ctf.getK1() * ctf.getAyy());
                tp.K2 = (double)ctf.getK2();
                tp.K4 = (double)ctf.getK4();
                tp.gamma_const = (double)(-ctf.getK5() - ctf.getK3());
                tp.scale = (double)ctf.scale;
                tp.dose = (double)ctf.dose;
                if (do_ctf_chk)
                    chk_ctfs[t] = ctf;
            }
            ctf_params.cpToDevice();
            const int rxdim = (int)(baseMLO->image_current_size[optics_group] / 2 + 1);
            const int rydim = (int)baseMLO->image_current_size[optics_group];
            const double inv_s = 1.0 / ((double)baseMLO->image_full_size[optics_group] * (double)my_pixel_size);
            const dim3 cgrid((unsigned)((nF_ctf + 255) / 256), (unsigned)sp.nr_images);
            cuda_kernel_get_ctf_2d_tomo<<<cgrid, 256, 0, ctf_stream>>>(
                ~ctf_params, d_ctf_dst, (int)sp.nr_images, rxdim, rydim,
                inv_s, inv_s, hasMag ? 1 : 0, (double)M00, (double)M01, (double)M10, (double)M11,
                baseMLO->ctf_phase_flipped ? 1 : 0,
                baseMLO->only_flip_phases ? 1 : 0,
                baseMLO->intact_ctf_first_peak ? 1 : 0,
                ctf_premultiplied ? 1 : 0);
            LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

            bool need_host_ctf = true;
#ifndef ACC_DOUBLE_PRECISION
            if (ts10 != nullptr && ts10->ready() && d_ctf_dst == ~(*ts10->fctf))
                need_host_ctf = ts10->ctfHostValid || do_ctf_chk;
#endif
            if (need_host_ctf)
            {
                const double *h_all_ctf = nullptr;
#ifndef ACC_DOUBLE_PRECISION
                if (ts10 != nullptr && ts10->ready() && d_ctf_dst == ~(*ts10->fctf))
                {
                    if (ts10->fctf->getHostPtr() == NULL)
                        ts10->fctf->hostAlloc();
                    ts10->fctf->cpToHost();
                    ts10->fctf->streamSync();
                    h_all_ctf = ts10->fctf->getHostPtr();
                }
                else
#endif
                {
                    tomo_gpu_ctf_tmp.cpToHost();
                    tomo_gpu_ctf_tmp.streamSync();
                    h_all_ctf = tomo_gpu_ctf_tmp.getHostPtr();
                }
                for (int t = 0; t < (int)sp.nr_images; t++)
                {
                    op.Fctf.at(t).resize(1, rydim, rxdim);
                    std::memcpy(op.Fctf.at(t).data, h_all_ctf + (size_t)t * nF_ctf, nF_ctf * sizeof(double));
                }
                if (do_ctf_chk)
                {
                    double max_abs_err = 0.0;
                    MultidimArray<RFLOAT> ref_ctf(1, rydim, rxdim);
                    for (int t = 0; t < (int)sp.nr_images; t++)
                    {
                        chk_ctfs[t].getFftwImage(ref_ctf, baseMLO->image_full_size[optics_group],
                            baseMLO->image_full_size[optics_group], my_pixel_size,
                            baseMLO->ctf_phase_flipped, baseMLO->only_flip_phases,
                            baseMLO->intact_ctf_first_peak, true, false);
                        if (ctf_premultiplied)
                            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(ref_ctf)
                                DIRECT_MULTIDIM_ELEM(ref_ctf, n) *= DIRECT_MULTIDIM_ELEM(ref_ctf, n);
                        const double *gp = h_all_ctf + (size_t)t * nF_ctf;
                        for (size_t n = 0; n < nF_ctf; n++)
                        {
                            const double gv = gp[n], rv = (double)ref_ctf.data[n];
                            if (!std::isfinite(gv) || !std::isfinite(rv))
                                REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 GPU 2D CTF self-check non-finite");
                            const double ad = std::fabs(gv - rv);
                            if (ad > max_abs_err) max_abs_err = ad;
                        }
                    }
                    if (max_abs_err > 1e-5)
                        REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 GPU 2D CTF self-check mismatch vs CPU getFftwImage: max_abs_err=" + std::to_string(max_abs_err));
                }
            }
            tomo_gpu_ctf_ready = true;
        }
    }
#ifndef ACC_DOUBLE_PRECISION
    else if (ts10 != nullptr && ts10->ready() && !baseMLO->do_ctf_correction)
    {
        deviceInitValue<double>(*ts10->fctf, 1.0);
        if (ts10->ctfHostValid)
        {
            for (int t = 0; t < (int)sp.nr_images; t++)
            {
                op.Fctf.at(t).resize(1, ts10->cy, ts10->cx);
                op.Fctf.at(t).initConstant(1.0);
            }
        }
        tomo_gpu_ctf_ready = true;
    }
#endif
#endif

    for (int img_id = 0; img_id < sp.nr_images; img_id++)
	{
		CTIC(accMLO->timer,"init");
		MultidimArray<Complex > Fimg;
		MultidimArray<Complex > Faux;
		MultidimArray<RFLOAT> Fctf, FstMulti;

        // For 2D stacks in subtomogram averaging:
        if (op.is_tomo && !use_tomo_direct_stack)
        {
            MultidimArray<RFLOAT> my_img;
            wholestack.getImage(img_id, my_img);
            img() = my_img;
        }

		// ------------------------------------------------------------------------------------------

		const long int slice_xdim = use_tomo_direct_stack ? tomo_stack_ptr->xdim : img_src.xdim;
		const long int slice_ydim = use_tomo_direct_stack ? tomo_stack_ptr->ydim : img_src.ydim;
		const long int slice_zdim = use_tomo_direct_stack ? tomo_stack_ptr->zdim : img_src.zdim;
		const size_t slice_nzyx = (size_t)slice_xdim * (size_t)slice_ydim * (size_t)slice_zdim;
		const RFLOAT *slice_data = use_tomo_direct_stack
			? (tomo_stack_ptr->data + (size_t)img_id * slice_nzyx)
			: img_src.data;

		size_t current_size_x = baseMLO->image_current_size[optics_group] / 2 + 1;
		size_t current_size_y = baseMLO->image_current_size[optics_group];
		size_t current_size_z = (accMLO->dataIs3D) ? baseMLO->image_current_size[optics_group] : 1;
		accMLO->transformer1.setSize(slice_xdim, slice_ydim, slice_zdim);
		Fimg.initZeros(current_size_z, current_size_y, current_size_x);

		// ------------------------------------------------------------------------------------------
#ifdef _HIP_ENABLED
        CTIC(hipMLO->timer,"makeNoiseMask");
#else
		CTIC(cudaMLO->timer,"makeNoiseMask");
#endif
        // Either mask with zeros or noise. Here, make a noise-image that will be optional in the softMask-kernel.
        const bool cache_random_img =
#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
                (use_mb_cache && !baseMLO->do_zero_mask && !is_helical_segment && !accMLO->dataIs3D);
#else
                false;
#endif
        AccDataTypes::Image<XFLOAT> RandomImage((int)slice_xdim, (int)slice_ydim, (int)slice_zdim, ptrFactory);

        if (!baseMLO->do_zero_mask) // prepare a acc-side Random image
        {
            if (cache_random_img)
            {
                if (!mb_cache->has_random)
                {
                    mb_cache->random_img.reset(new AccDataTypes::Image<XFLOAT>((int)slice_xdim, (int)slice_ydim, (int)slice_zdim, ptrFactory));
                    mb_cache->random_img->accAlloc();

                    XFLOAT temp_sigmaFudgeFactor = baseMLO->sigma2_fudge;
                    MultidimArray<RFLOAT > remapped_sigma2_noise;
                    remapped_sigma2_noise.initZeros(slice_xdim/2+1);
                    RFLOAT remap_image_sizes = (baseMLO->image_full_size[optics_group] * my_pixel_size) / (baseMLO->mymodel.ori_size * baseMLO->mymodel.pixel_size);
                    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(baseMLO->mymodel.sigma2_noise[optics_group])
                    {
                        int i_remap = ROUND(remap_image_sizes * i);
                        if (i_remap < XSIZE(remapped_sigma2_noise))
                            DIRECT_A1D_ELEM(remapped_sigma2_noise, i_remap) = DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[optics_group], i);
                    }
#ifdef _HIP_ENABLED
                    LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
#else
                    LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
#endif
                    AccUtilities::makeNoiseImage<MlClass>(temp_sigmaFudgeFactor,
                                                          remapped_sigma2_noise,
                                                          baseMLO->random_seed,
                                                          part_id,
                                                          accMLO,
                                                          *mb_cache->random_img,
                                                          false);
#ifdef _HIP_ENABLED
                    LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
#else
                    LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
#endif
                    mb_cache->has_random = true;
                }
                // Non-owning device pointer view (doFreeDevice == false -> no double-free)
                RandomImage.setDevicePtr(~(*mb_cache->random_img));
            }
            else
            {
        		if(RandomImage.is3D())
        				CRITICAL("Noise-masking not supported with acceleration and 3D input: Noise-kernel(s) is hard-coded 2D");

                // Make a F-space image to hold generate and modulate noise
                RandomImage.accAlloc();

                // Set up scalar adjustment factor and random seed
                XFLOAT temp_sigmaFudgeFactor = baseMLO->sigma2_fudge;


    			// Remap mymodel.sigma2_noise[optics_group] onto remapped_sigma2_noise for this images's size and angpix
    			MultidimArray<RFLOAT > remapped_sigma2_noise;
    			remapped_sigma2_noise.initZeros(slice_xdim/2+1);
    			RFLOAT remap_image_sizes = (baseMLO->image_full_size[optics_group] * my_pixel_size) / (baseMLO->mymodel.ori_size * baseMLO->mymodel.pixel_size);
    			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(baseMLO->mymodel.sigma2_noise[optics_group])
    			{
    				int i_remap = ROUND(remap_image_sizes * i);
    				if (i_remap < XSIZE(remapped_sigma2_noise))
    					DIRECT_A1D_ELEM(remapped_sigma2_noise, i_remap) = DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[optics_group], i);
    			}

#ifdef _HIP_ENABLED
            LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
#else
            LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
#endif
                // construct the noise-image
                AccUtilities::makeNoiseImage<MlClass>(	temp_sigmaFudgeFactor,
                								remapped_sigma2_noise,
												baseMLO->random_seed,
												part_id,
												accMLO,
												RandomImage,
												RandomImage.is3D());
#ifdef _HIP_ENABLED
            LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
#else
            LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
#endif
            }
        }
#ifdef _HIP_ENABLED
        CTOC(hipMLO->timer,"makeNoiseMask");
#else
        CTOC(cudaMLO->timer,"makeNoiseMask");
#endif

		// ------------------------------------------------------------------------------------------

		CTIC(accMLO->timer,"HelicalPrep");

		/* FIXME :  For some reason the device-allocation inside "selfTranslate" takes a much longer time than expected.
		 * 			I tried moving it up and placing the size under a bunch of if()-cases, but this simply transferred the
		 * 			allocation-cost to that region. /BjoernF,160129
		 */

		// ------------------------------------------------------------------------------------------

		CTIC(accMLO->timer,"TranslateAndNormCorrect");

		AccDataTypes::Image<XFLOAT> d_img((int)slice_xdim, (int)slice_ydim, (int)slice_zdim, ptrFactory);
		AccDataTypes::Image<XFLOAT> d_rec_img((int)slice_xdim, (int)slice_ydim, (int)slice_zdim, ptrFactory);

		d_img.allAlloc();
		if (!op.is_tomo)
			d_img.allInit(0);

        // TODO!: think about applying 3D offsets as 2D shifts to the 2D STA stacks here...
        if (!op.is_tomo)
        {
            XFLOAT normcorr_val = baseMLO->do_norm_correction ? (XFLOAT)(baseMLO->mymodel.avg_norm_correction / normcorr) : 1;
            AccUtilities::TranslateAndNormCorrect(	const_cast<MultidimArray<RFLOAT>&>(img_src),	// input   	host-side 	MultidimArray (read-only)
                                                    d_img,		// output  	acc-side  	Array
                                                    normcorr_val,
                                                    XX(my_old_offset),
                                                    YY(my_old_offset),
                                                    (accMLO->shiftsIs3D) ? ZZ(my_old_offset) : 0.,
                                                    accMLO->dataIs3D);
#ifdef _HIP_ENABLED
            LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
#else
            LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
#endif

            CTOC(accMLO->timer,"TranslateAndNormCorrect");

            // Set up the UNMASKED image to use for reconstruction, which may be a separate image altogether (rec_img)
            //
            //			d_img has the image information which will be masked
            //
            if(baseMLO->has_converged && baseMLO->do_use_reconstruct_images)
            {
                CTIC(accMLO->timer, "TranslateAndNormCorrect_recImg");
                d_rec_img.allAlloc();
                d_rec_img.allInit(0);
                AccUtilities::TranslateAndNormCorrect(const_cast<MultidimArray<RFLOAT>&>(rec_img_src),    // input   	host-side 	MultidimArray (read-only)
                                                      d_rec_img,        // output  	acc-side  	Array
                                                      normcorr_val,
                                                      XX(my_old_offset),
                                                      YY(my_old_offset),
                                                      (accMLO->shiftsIs3D) ? ZZ(my_old_offset) : 0.,
                                                      accMLO->dataIs3D);
#ifdef _HIP_ENABLED
                LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
#else
                LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
#endif
                CTOC(accMLO->timer, "TranslateAndNormCorrect_recImg");
            }
        }
        else
        {
            // If op.is_tomo: don't translate, nor normalise: copy directly from slice_data into d_img
            for (unsigned long i = 0; i < slice_nzyx; i++)
                d_img[i] = (XFLOAT) slice_data[i];
            d_img.cpToDevice();

            if(baseMLO->has_converged && baseMLO->do_use_reconstruct_images)
            {
                d_rec_img.allAlloc();
                for (unsigned long i = 0; i < rec_img_src.nzyxdim; i++)
                    d_rec_img[i] = (XFLOAT) rec_img_src.data[i];
                d_rec_img.cpToDevice();
            }
        }

        if(baseMLO->has_converged && baseMLO->do_use_reconstruct_images)
        {

#ifdef _HIP_ENABLED
            CTIC(hipMLO->timer,"normalizeAndTransform_recImg");
#else
            CTIC(cudaMLO->timer,"normalizeAndTransform_recImg");
#endif
            // The image used to reconstruct is not masked, so we transform and beam-tilt it
            AccUtilities::normalizeAndTransformImage<MlClass>(d_rec_img,		// input  acc-side  Array
                                                              Fimg,			// output host-side MultidimArray
                                                              accMLO,
                                                              current_size_x,
                                                              current_size_y,
                                                              current_size_z);
#ifdef _HIP_ENABLED
            LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
            CTOC(hipMLO->timer,"normalizeAndTransform_recImg");
#else
            LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
            CTOC(cudaMLO->timer,"normalizeAndTransform_recImg");
#endif

        }
        else // if we don't have special images, just use the same as for alignment. But do it here, *before masking*
        {
#ifdef _HIP_ENABLED
            CTIC(hipMLO->timer,"normalizeAndTransform_recImg");
#else
            CTIC(cudaMLO->timer,"normalizeAndTransform_recImg");
#endif
            // The image used to reconstruct is not masked, so we transform and beam-tilt it
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
            // H7-S10: keep the device transforms of eligible particles (unmasked here, masked below)
            h7s10::ParticleData *s10pd = NULL;
            if (img_id == 0 && !op.is_tomo && h7s10Eligible(baseMLO, accMLO, op, sp))
            {
                s10pd = new h7s10::ParticleData();
                op.s10 = std::shared_ptr<void>(s10pd, [](void *p) { delete (h7s10::ParticleData *) p; });
                const size_t nF = current_size_x * current_size_y * current_size_z;
                s10pd->fimgNomask.reset(new AccPtr<ACCCOMPLEX>(d_img.make<ACCCOMPLEX>(nF)));
                s10pd->fimg.reset(new AccPtr<ACCCOMPLEX>(d_img.make<ACCCOMPLEX>(nF)));
                s10pd->cy = (int) current_size_y;
                s10pd->cx = (int) current_size_x;
                s10pd->hostValid = !h7s10::skipHost();
            }
            AccPtr<ACCCOMPLEX> ts10_tmp_nomask = d_img.make<ACCCOMPLEX>(
                (ts10 != nullptr && ts10->ready() && current_size_x * current_size_y * current_size_z == ts10->nF) ? ts10->nF : (size_t)0);
            const bool use_ts10_nomask = (ts10 != nullptr && ts10->ready() && ts10_tmp_nomask.getSize() == ts10->nF);
#endif
            AccUtilities::normalizeAndTransformImage<MlClass>(	 d_img,		// input  acc-side  Array
                                                                 Fimg,		// output host-side MultidimArray
                                                                 accMLO,
                                                                 current_size_x,
                                                                 current_size_y,
                                                                 current_size_z
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                                                                 , use_ts10_nomask ? &ts10_tmp_nomask : (s10pd ? s10pd->fimgNomask.get() : NULL),
                                                                 use_ts10_nomask ? (!ts10->hostValid) : (s10pd != NULL && h7s10::skipHost())
#endif
                                                                 );
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
            if (use_ts10_nomask)
            {
                HANDLE_ERROR(cudaMemcpyAsync(
                    (~(*ts10->fimgNomask)) + (size_t)img_id * ts10->nF,
                    ~ts10_tmp_nomask,
                    ts10->nF * sizeof(ACCCOMPLEX),
                    cudaMemcpyDeviceToDevice,
                    ts10_tmp_nomask.getStream()));
            }
#endif
#ifdef _HIP_ENABLED
            LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
            CTOC(hipMLO->timer,"normalizeAndTransform_recImg");
#else
            LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
            CTOC(cudaMLO->timer,"normalizeAndTransform_recImg");
#endif
        }

        // ------------------------------------------------------------------------------------------

        CTIC(accMLO->timer,"selfApplyBeamTilt");
        baseMLO->mydata.obsModel.demodulatePhase(optics_group, Fimg);
        baseMLO->mydata.obsModel.divideByMtf(optics_group, Fimg);
        CTOC(accMLO->timer,"selfApplyBeamTilt");

        op.Fimg_nomask.at(img_id) = Fimg;

        // ------------------------------------------------------------------------------------------

        MultidimArray<RFLOAT> Mnoise;

        // For multibodies: have the mask radius equal to maximum radius within body mask plus the translational offset search range
        // For focused COM pivot: tighten circular mask radius around the pivoted focused region
        RFLOAT my_mask_radius = (baseMLO->mymodel.nr_bodies > 1 )
            ? (baseMLO->mymodel.max_radius_mask_bodies[ibody] + baseMLO->sampling.offset_range) / my_pixel_size
            : (baseMLO->do_focused_center_pivot
                ? XMIPP_MIN((baseMLO->focused_radius + baseMLO->sampling.offset_range) / my_pixel_size,
                            (RFLOAT)0.5 * (RFLOAT)baseMLO->image_full_size[optics_group])
                : (baseMLO->particle_diameter / (2. * my_pixel_size)));

        // ------------------------------------------------------------------------------------------
        
        // We are now done with the unmasked image used for reconstruction.
        // Now make the masked image used for alignment and classification.

        if (is_helical_segment)
        {
            CTIC(accMLO->timer,"applyHelicalMask");
            
            // download into scratch buffer so mb_cache->raw_img is never mutated
            MultidimArray<RFLOAT> helical_img;
            if (use_tomo_direct_stack)
            {
                helical_img.resize(1, slice_zdim, slice_ydim, slice_xdim);
                STARTINGX(helical_img) = STARTINGX(*tomo_stack_ptr);
                STARTINGY(helical_img) = STARTINGY(*tomo_stack_ptr);
                STARTINGZ(helical_img) = STARTINGZ(*tomo_stack_ptr);
            }
            else
                helical_img.reshape(img_src);
            d_img.cpToHost();
            d_img.streamSync();
            d_img.getHost(helical_img);

            RFLOAT myrot_deg, mytilt_deg, mypsi_deg;
            if (op.is_tomo)
            {
                Matrix2D<RFLOAT> A;
                Euler_angles2matrix(0, tilt_deg, psi_deg, A, false);
                A = baseMLO->mydata.getRotationMatrix(part_id, img_id) * A;
                Euler_matrix2angles(A, myrot_deg, mytilt_deg, mypsi_deg);
            }
            else
            {
                mypsi_deg = psi_deg;
                mytilt_deg = tilt_deg;
            }

            // ...modify helical_img...
            if(baseMLO->do_zero_mask)
            {
                softMaskOutsideMapForHelix(helical_img, mypsi_deg, mytilt_deg, my_mask_radius,
                                           (baseMLO->helical_tube_outer_diameter / (2. * my_pixel_size)),
                                           baseMLO->width_mask_edge);
            }
            else
            {
                MultidimArray<RFLOAT> Mnoise;
                RandomImage.hostAlloc();
                RandomImage.cpToHost();
                RandomImage.streamSync();
                Mnoise.resize(helical_img);
                RandomImage.getHost(Mnoise);
                softMaskOutsideMapForHelix(helical_img, mypsi_deg, mytilt_deg, my_mask_radius,
                                           (baseMLO->helical_tube_outer_diameter / (2. * my_pixel_size)),
                                           baseMLO->width_mask_edge,
                                           &Mnoise);
            }

            // ... and re-upload img
            d_img.setHost(helical_img);
            d_img.cpToDevice();
            CTOC(accMLO->timer,"applyHelicalMask");
        }
        else // this is not a helical segment
        {
            CTIC(accMLO->timer,"applyMask");

            // Shared parameters for noise/zero masking
            XFLOAT cosine_width = baseMLO->width_mask_edge;
            XFLOAT radius = (XFLOAT) my_mask_radius;
            if (radius < 0)
                radius = ((RFLOAT)slice_xdim)/2.;
            XFLOAT radius_p = radius + cosine_width;

            // For zero-masking, we need the background-value
            XFLOAT bg_val(0.);
            if(baseMLO->do_zero_mask)
            {
#if defined(_SYCL_ENABLED) || defined(_CUDA_ENABLED)
				AccPtr<XFLOAT> softMaskSum    = ptrFactory.make<XFLOAT>((size_t)SOFTMASK_BLOCK_SIZE);
				AccPtr<XFLOAT> softMaskSum_bg = ptrFactory.make<XFLOAT>((size_t)SOFTMASK_BLOCK_SIZE);
#else
                AccPtr<XFLOAT> softMaskSum    = ptrFactory.make<XFLOAT>((size_t)SOFTMASK_BLOCK_SIZE, 0);
                AccPtr<XFLOAT> softMaskSum_bg = ptrFactory.make<XFLOAT>((size_t)SOFTMASK_BLOCK_SIZE, 0);
#endif
                softMaskSum.accAlloc();
                softMaskSum_bg.accAlloc();
                softMaskSum.accInit(0);
                softMaskSum_bg.accInit(0);

                // Calculate the background value
                AccUtilities::softMaskBackgroundValue(
                    d_img,
                    radius,
                    radius_p,
                    cosine_width,
                    softMaskSum,
                    softMaskSum_bg);

#ifdef _HIP_ENABLED
                LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
                softMaskSum.streamSync();
#else
            	LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
#ifndef _CUDA_ENABLED
                softMaskSum.streamSync();
#endif
#endif

#ifdef _CUDA_ENABLED
                const int pipe_opt_mode = getVdamPipeOptMode();
                if (pipe_opt_mode > 0)
                {
                    if (pipe_opt_mode == 2)
                    {
                        static std::atomic<int> bg_checked(0);
                        const int cidx = bg_checked.fetch_add(1, std::memory_order_relaxed);
                        if (cidx < 8)
                        {
                            // End-to-end live self-check: compare actual masked d_img output of
                            // cuda_kernel_cosineFilterFromSums against reference cosineFilter(bg_ref)
                            const XFLOAT s_ref  = AccUtilities::getSumOnDevice<XFLOAT>(softMaskSum);
                            const XFLOAT sb_ref = AccUtilities::getSumOnDevice<XFLOAT>(softMaskSum_bg);
                            const RFLOAT bg_ref = (s_ref > (XFLOAT)0.0) ? ((RFLOAT)sb_ref / (RFLOAT)s_ref) : (RFLOAT)0.0;

                            AccDataTypes::Image<XFLOAT> ref_img(d_img.getx(), d_img.gety(), d_img.getz(), ptrFactory);
                            ref_img.setStream(d_img.getStream());
                            ref_img.allAlloc();
                            HANDLE_ERROR(cudaMemcpyAsync(~ref_img, ~d_img, d_img.getxyz() * sizeof(XFLOAT),
                                                         cudaMemcpyDeviceToDevice, d_img.getStream()));

                            if (baseMLO->do_zero_mask)
                                RandomImage.setAccPtr(d_img);
                            AccUtilities::cosineFilter(
                                ref_img,
                                baseMLO->do_zero_mask,
                                RandomImage,
                                radius,
                                radius_p,
                                cosine_width,
                                bg_ref);

                            AccUtilities::cosineFilterFromSums(
                                d_img,
                                baseMLO->do_zero_mask,
                                RandomImage,
                                radius,
                                radius_p,
                                cosine_width,
                                softMaskSum,
                                softMaskSum_bg);

                            LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
                            if (d_img.getHostPtr() == NULL)
                                d_img.hostAlloc();
                            d_img.cpToHost();
                            ref_img.cpToHost();
                            d_img.streamSync();

                            double max_abs = 0.0, max_ref = 1.0;
                            const size_t nvox = d_img.getxyz();
                            for (size_t vi = 0; vi < nvox; vi++)
                            {
                                const double gv = (double)d_img[vi];
                                const double rv = (double)ref_img[vi];
                                const double ad = std::fabs(gv - rv);
                                if (std::fabs(rv) > max_ref) max_ref = std::fabs(rv);
                                if (ad > max_abs) max_abs = ad;
                                if (!std::isfinite(ad))
                                {
                                    REPORT_ERROR("RELION_VDAM_PIPE_OPT=2 self-check FAILED: non-finite diff in cosineFilterFromSums");
                                }
                            }
                            if (max_abs > 1e-4 * max_ref)
                            {
                                REPORT_ERROR("RELION_VDAM_PIPE_OPT=2 self-check FAILED in cosineFilterFromSums: max_abs="
                                    + std::to_string(max_abs) + " max_ref=" + std::to_string(max_ref));
                            }
                            if (cidx == 7)
                                std::cout << " [RELION_VDAM_PIPE_OPT=2] PASS: verified 8 end-to-end cosineFilterFromSums images (max_rel_err="
                                          << (max_abs / max_ref) << ")" << std::endl;

                            CTOC(accMLO->timer,"applyMask");
                            goto after_apply_mask;
                        }
                    }

                    //avoid kernel-calls warning about null-pointer for RandomImage
                    if (baseMLO->do_zero_mask)
                        RandomImage.setAccPtr(d_img);

                    AccUtilities::cosineFilterFromSums(
                        d_img,
                        baseMLO->do_zero_mask,
                        RandomImage,
                        radius,
                        radius_p,
                        cosine_width,
                        softMaskSum,
                        softMaskSum_bg);

                    LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
                    CTOC(accMLO->timer,"applyMask");
                    goto after_apply_mask;
                }
#endif
                // Finalize the background value
                bg_val = (RFLOAT) AccUtilities::getSumOnDevice<XFLOAT>(softMaskSum_bg) /
                    (RFLOAT) AccUtilities::getSumOnDevice<XFLOAT>(softMaskSum);
#ifndef _CUDA_ENABLED
                softMaskSum.streamSync();
#endif
            }

            //avoid kernel-calls warning about null-pointer for RandomImage
            if (baseMLO->do_zero_mask)
                RandomImage.setAccPtr(d_img);

            // Apply a cosine-softened mask, using either the background value or the noise-image outside of the radius
            AccUtilities::cosineFilter(
                d_img,
                baseMLO->do_zero_mask,
                RandomImage,
                radius,
                radius_p,
                cosine_width,
                bg_val);

#ifdef _HIP_ENABLED
            LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
            DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
#else
            LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
#ifndef _CUDA_ENABLED
            DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
#endif
#endif

            CTOC(accMLO->timer,"applyMask");
#ifdef _CUDA_ENABLED
            after_apply_mask:;
#endif
        }

        // ------------------------------------------------------------------------------------------

#ifdef _HIP_ENABLED
        CTIC(hipMLO->timer,"normalizeAndTransform");
#else
        CTIC(cudaMLO->timer,"normalizeAndTransform");
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
        AccPtr<ACCCOMPLEX> ts10_tmp_fimg = d_img.make<ACCCOMPLEX>(
            (ts10 != nullptr && ts10->ready() && current_size_x * current_size_y * current_size_z == ts10->nF) ? ts10->nF : (size_t)0);
        const bool use_ts10_fimg = (ts10 != nullptr && ts10->ready() && ts10_tmp_fimg.getSize() == ts10->nF);
#endif
        AccUtilities::normalizeAndTransformImage<MlClass>(	 d_img,		// input
                                                                 Fimg,		// output
                                                                 accMLO,
                                                                 current_size_x,
                                                                 current_size_y,
                                                                 current_size_z
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                                                                 , use_ts10_fimg ? &ts10_tmp_fimg : ((img_id == 0 && !op.is_tomo && h7s10::get(op.s10) != NULL) ? h7s10::get(op.s10)->fimg.get() : NULL),
                                                                 use_ts10_fimg ? (!ts10->hostValid) : (img_id == 0 && !op.is_tomo && h7s10::get(op.s10) != NULL && h7s10::skipHost())
#endif
                                                                 );
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
        if (use_ts10_fimg)
        {
            HANDLE_ERROR(cudaMemcpyAsync(
                (~(*ts10->fimg)) + (size_t)img_id * ts10->nF,
                ~ts10_tmp_fimg,
                ts10->nF * sizeof(ACCCOMPLEX),
                cudaMemcpyDeviceToDevice,
                ts10_tmp_fimg.getStream()));
        }
#endif
#ifdef _HIP_ENABLED
        LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
        CTOC(hipMLO->timer,"normalizeAndTransform");
#else
        LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
        CTOC(cudaMLO->timer,"normalizeAndTransform");
#endif

        // ------------------------------------------------------------------------------------------

        CTIC(accMLO->timer,"powerClass");
        // Store the power_class spectrum of the whole image (to fill sigma2_noise between current_size and full_size
        if (baseMLO->image_current_size[optics_group] < baseMLO->image_full_size[optics_group])
        {
#if defined(_SYCL_ENABLED) || defined(_CUDA_ENABLED)
			AccPtr<XFLOAT> spectrumAndXi2 = ptrFactory.make<XFLOAT>((size_t)((baseMLO->image_full_size[optics_group]/2+1)+1));
#else
            AccPtr<XFLOAT> spectrumAndXi2 = ptrFactory.make<XFLOAT>((size_t)((baseMLO->image_full_size[optics_group]/2+1)+1), 0); // last +1 is the Xi2, to remove an expensive memcpy
#endif
            spectrumAndXi2.allAlloc();
            spectrumAndXi2.accInit(0);
#ifndef _CUDA_ENABLED
            spectrumAndXi2.streamSync();
#endif

            int gridSize = CEIL((float)(accMLO->transformer1.fouriers.getSize()) / (float)POWERCLASS_BLOCK_SIZE);
            if(accMLO->dataIs3D)
                AccUtilities::powerClass<true>(gridSize,POWERCLASS_BLOCK_SIZE,
                                               ~accMLO->transformer1.fouriers,
                                               ~spectrumAndXi2,
                                               accMLO->transformer1.fouriers.getSize(),
                                               spectrumAndXi2.getSize()-1,
                                               accMLO->transformer1.xFSize,
                                               accMLO->transformer1.yFSize,
                                               accMLO->transformer1.zFSize,
                                               (baseMLO->image_current_size[optics_group]/2)+1, // note: NOT baseMLO->image_full_size[optics_group]/2+1
                                               &(~spectrumAndXi2)[spectrumAndXi2.getSize()-1],
#ifdef _HIP_ENABLED
                                               hipStreamPerThread); // last element is the hihgres_Xi2
#else
                                               cudaStreamPerThread); // last element is the hihgres_Xi2
#endif
        else
            AccUtilities::powerClass<false>(gridSize,POWERCLASS_BLOCK_SIZE,
                                            ~accMLO->transformer1.fouriers,
                                            ~spectrumAndXi2,
                                            accMLO->transformer1.fouriers.getSize(),
                                            spectrumAndXi2.getSize()-1,
                                            accMLO->transformer1.xFSize,
                                            accMLO->transformer1.yFSize,
                                            accMLO->transformer1.zFSize,
                                            (baseMLO->image_current_size[optics_group]/2)+1, // note: NOT baseMLO->image_full_size[optics_group]/2+1
                                            &(~spectrumAndXi2)[spectrumAndXi2.getSize()-1], // last element is the hihgres_Xi2
#ifdef _HIP_ENABLED
                                            hipStreamPerThread); // last element is the hihgres_Xi2
#else
                                            cudaStreamPerThread); // last element is the hihgres_Xi2
#endif

#ifdef _CUDA_ENABLED
    LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
#elif _HIP_ENABLED
    LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
#endif

#ifndef _CUDA_ENABLED
			spectrumAndXi2.streamSync();
#endif
			spectrumAndXi2.cpToHost();
			spectrumAndXi2.streamSync();

			op.power_img.at(img_id).resize(baseMLO->image_full_size[optics_group]/2 + 1);

			for (int i = 0; i<(spectrumAndXi2.getSize()-1); i ++)
				op.power_img.at(img_id).data[i] = spectrumAndXi2[i];
			op.highres_Xi2_img.at(img_id) = spectrumAndXi2[spectrumAndXi2.getSize()-1];
		}
		else
		{
			op.highres_Xi2_img.at(img_id) = 0.;
		}
		CTOC(accMLO->timer,"powerClass");

		if (use_mb_cache && mb_cache->has_ctf)
		{
			// Reuse particle-invariant Fctf computed for ibody == 0
		}
#ifdef _CUDA_ENABLED
		else if (tomo_gpu_ctf_ready)
		{
			// Already computed on GPU in one batched launch across all tilts
		}
#endif
		else
		{
		Fctf.resize(Fimg);
		auto *ctf_cache = acc_ctf_cache::active();
		if (ctf_cache)
		{
			const auto &obs = baseMLO->mydata.obsModel;
			using acc_ctf_cache_key::Scope;
			const auto reason = acc_ctf_cache_key::scope(baseMLO->do_ctf_correction, accMLO->dataIs3D,
				op.is_tomo, sp.nr_images == 1, baseMLO->do_ctf_padding, ctf_premultiplied,
				obs.hasEvenZernike, obs.hasMagMatrices, ZSIZE(Fctf) == 1 && NSIZE(Fctf) == 1 &&
				XSIZE(Fctf) > 0 && YSIZE(Fctf) > 0);
			if (reason != Scope::eligible)
			{
				ctf_cache->exclude(reason);
				ctf_cache = nullptr;
			}
		}
		// Now calculate the actual CTF
		if (baseMLO->do_ctf_correction)
		{
			if (accMLO->dataIs3D)
			{
				Image<RFLOAT> Ictf;
				if (baseMLO->do_parallel_disc_io)
				{
					CTIC(accMLO->timer,"CTFRead3D_disk");
					// Read CTF-image from disc
					FileName fn_ctf;
					if (!baseMLO->mydata.getImageNameOnScratch(part_id, fn_ctf, true))
					{
						if (op.metadata_offset < baseMLO->exp_fn_ctf_vec.size())
							fn_ctf = baseMLO->exp_fn_ctf_vec[op.metadata_offset];
						else
						{
							std::istringstream split(baseMLO->exp_fn_ctf);
							for (int i = 0; i <= op.metadata_offset; i++)
								getline(split, fn_ctf);
						}
					}
					Ictf.read(fn_ctf);
					CTOC(accMLO->timer,"CTFRead3D_disk");
				}
				else
				{
					CTIC(accMLO->timer,"CTFRead3D_array");
					// Unpack the CTF-image from the exp_imagedata array
					Ictf().resize(baseMLO->image_full_size[optics_group], baseMLO->image_full_size[optics_group], baseMLO->image_full_size[optics_group]);
					FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(Ictf())
					{
						DIRECT_A3D_ELEM(Ictf(), k, i, j) = DIRECT_A3D_ELEM(baseMLO->exp_imagedata, baseMLO->image_full_size[optics_group] + k, i, j);
					}
					CTOC(accMLO->timer,"CTFRead3D_array");
				}
				// Set the CTF-image in Fctf
				CTIC(accMLO->timer,"CTFSet3D_array");
				baseMLO->get3DCTFAndMulti(Ictf(), Fctf, FstMulti, ctf_premultiplied);
				CTOC(accMLO->timer,"CTFSet3D_array");
			}
			else
			{
				CTIC(accMLO->timer,"CTFRead2D");
				CTF ctf;

                if (op.is_tomo)
                    ctf.setValuesByGroup(
                        &(baseMLO->mydata).obsModel, optics_group,
                        baseMLO->mydata.particles[part_id].images[img_id].defU,
                        baseMLO->mydata.particles[part_id].images[img_id].defV,
                        baseMLO->mydata.particles[part_id].images[img_id].defAngle,
                        baseMLO->mydata.particles[part_id].images[img_id].bfactor,
                        baseMLO->mydata.particles[part_id].images[img_id].scale,
                        baseMLO->mydata.particles[part_id].images[img_id].phase_shift,
                        baseMLO->mydata.particles[part_id].images[img_id].dose);
                else
                {
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
                    const RFLOAT kfac_ctf = baseMLO->shouldUseDeepJointPPS()
                        ? (RFLOAT)1.0
                        : DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_KFACTOR);
#else
                    const RFLOAT kfac_ctf = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_KFACTOR);
#endif
                    ctf.setValuesByGroup(
                        &(baseMLO->mydata).obsModel, optics_group,
                        DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_DEFOCUS_U),
                        DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_DEFOCUS_V),
                        DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_DEFOCUS_ANGLE),
                        DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_BFACTOR),
                        kfac_ctf,
                        DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_PHASE_SHIFT),
                        -1.);
                }

				auto produce_ctf = [&] {
					ctf.getFftwImage(Fctf, baseMLO->image_full_size[optics_group], baseMLO->image_full_size[optics_group], my_pixel_size,
						baseMLO->ctf_phase_flipped, baseMLO->only_flip_phases, baseMLO->intact_ctf_first_peak, true, baseMLO->do_ctf_padding);
				};
				if (ctf_cache)
				{
					const auto box = uint64_t(baseMLO->image_full_size[optics_group]);
					using namespace acc_ctf_cache_key;
					const auto flags = DAMPING |
						(baseMLO->ctf_phase_flipped ? PHASE_FLIPPED : 0u) |
						(baseMLO->only_flip_phases ? ONLY_FLIP_PHASES : 0u) |
						(baseMLO->intact_ctf_first_peak ? INTACT_FIRST_PEAK : 0u);
					const acc_ctf_cache_key::Key key{
						box, box, uint64_t(XSIZE(Fctf)), uint64_t(YSIZE(Fctf)), uint64_t(ZSIZE(Fctf)), uint64_t(NSIZE(Fctf)),
						uint64_t(optics_group), uint64_t(group_id), flags, acc_ctf_cache_key::value_bits(my_pixel_size),
						acc_ctf_cache_key::value_bits(ctf.DeltafU), acc_ctf_cache_key::value_bits(ctf.DeltafV), acc_ctf_cache_key::value_bits(ctf.azimuthal_angle),
						acc_ctf_cache_key::value_bits(ctf.Bfac), acc_ctf_cache_key::value_bits(ctf.scale), acc_ctf_cache_key::value_bits(ctf.phase_shift),
						acc_ctf_cache_key::value_bits(ctf.kV), acc_ctf_cache_key::value_bits(ctf.Cs), acc_ctf_cache_key::value_bits(ctf.Q0), acc_ctf_cache_key::value_bits(ctf.dose)};
					const size_t bytes = size_t(NZYXSIZE(Fctf)) * sizeof(RFLOAT);
					ctf_cache->fill(key, MULTIDIM_ARRAY(Fctf), bytes, produce_ctf);
				}
				else
					produce_ctf();

                                // SHWS 13feb2020: when using CTF-premultiplied, from now on use the normal kernels, but replace ctf by ctf^2
				if (ctf_premultiplied)
				{
					FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
					{
						DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
					}
				}

                                CTOC(accMLO->timer,"CTFRead2D");
			}
		}
		else
		{
			Fctf.initConstant(1.);
		}
		if (use_mb_cache)
		{
			mb_cache->Fctf.moveFrom(Fctf);
			mb_cache->has_ctf = true;
		}
		}
		const MultidimArray<RFLOAT> &Fctf_ref = use_mb_cache ? mb_cache->Fctf : Fctf;
		CTOC(accMLO->timer,"ctfCorr");

		CTIC(accMLO->timer,"selfApplyBeamTilt");
		baseMLO->mydata.obsModel.demodulatePhase(optics_group, Fimg);
		baseMLO->mydata.obsModel.divideByMtf(optics_group, Fimg);
		CTOC(accMLO->timer,"selfApplyBeamTilt");

		// Store Fimg and Fctf
		op.Fimg.at(img_id) = Fimg;
#ifdef _CUDA_ENABLED
		if (!tomo_gpu_ctf_ready)
#endif
			op.Fctf.at(img_id) = Fctf_ref;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		if (ts10 != nullptr && ts10->ready() && !tomo_gpu_ctf_ready)
		{
			if ((size_t)NZYXSIZE(op.Fctf.at(img_id)) == ts10->nF && YSIZE(op.Fctf.at(img_id)) == ts10->cy)
			{
				HANDLE_ERROR(cudaMemcpyAsync(
					(~(*ts10->fctf)) + (size_t)img_id * ts10->nF,
					(const double *)MULTIDIM_ARRAY(op.Fctf.at(img_id)),
					ts10->nF * sizeof(double),
					cudaMemcpyHostToDevice,
					ts10->fctf->getStream()));
				if (img_id == (int)sp.nr_images - 1)
					ts10->ctfHostValid = true;
			}
			else
			{
				tomoS10EnsureHost(op);
				op.s10.reset();
				ts10 = nullptr;
			}
		}
		else if (img_id == 0 && !op.is_tomo && h7s10::get(op.s10) != NULL)
		{
			h7s10::ParticleData *pd = h7s10::get(op.s10);
			if ((size_t) NZYXSIZE(op.Fctf.at(0)) == (size_t) pd->cy * pd->cx && YSIZE(op.Fctf.at(0)) == pd->cy)
			{
				pd->fctf.reset(new AccPtr<double>(ptrFactory.make<double>((size_t) NZYXSIZE(op.Fctf.at(0)))));
				pd->fctf->deviceAlloc();
				pd->fctf->cpToDevice((double *) MULTIDIM_ARRAY(op.Fctf.at(0)));
				pd->fimg->setStream(pd->fctf->getStream());
				pd->fimgNomask->setStream(pd->fctf->getStream());
			}
			else
			{
				h7s10EnsureHost(op);
				op.s10.reset();
			}
		}
#endif

		// Correct images and CTFs by Multiplicity, if required, and store it
		if ( NZYXSIZE(FstMulti) > 0 )
		{
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (ts10 != nullptr)
			{
				tomoS10EnsureHost(op);
				op.s10.reset();
				ts10 = nullptr;
			}
			else if (!op.is_tomo && h7s10::get(op.s10) != NULL)
			{
				h7s10EnsureHost(op);
				op.s10.reset();
			}
#endif
			baseMLO->applySubtomoCorrection(op.Fimg.at(img_id), op.Fimg_nomask.at(img_id), op.Fctf.at(img_id), FstMulti);
			op.FstMulti = FstMulti;
		}

		// If we're doing multibody refinement, now subtract projections of the other bodies from both the masked and the unmasked particle
		if (baseMLO->mymodel.nr_bodies > 1)
		{
			MultidimArray<Complex> Fsum_obody;
			if (use_mb_cache && mb_cache->slices.size() < baseMLO->mymodel.PPref.size())
				mb_cache->slices.resize(baseMLO->mymodel.PPref.size());

			// I72-G1 (adapted from genisvalentin/relion): GPU other-body projection sum using
			// Neon's zero-VRAM mdlComplexPoint texture when all needed projectors are on GPU.
			// v5.0.4 RELION_MULTIBODY_GPU_OPT: when eligible, keep the entire obody_sum -> CTF ->
			// window-up -> cuFFT -> zero-sync cosineFilterFromSums -> cuFFT -> window-down ->
			// subtract -> FP64 shift pipeline resident in a persistent per-(thread, device) workspace
			// with a single stream sync at the end.
			bool i72g_done = false;
			bool mb_fused_done = false;
			bool mb_do_self_check = false;
			int i72g_mode = 0;
			MultidimArray<Complex> i72g_gpu;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION) && !defined(PROJECTOR_NO_TEXTURES) && defined(RELION_CUDA_FLOAT2_TEX)
			const int mb_opt_mode = getMultibodyGpuOptMode();
			MultidimArray<Complex> mb_chk_orig_Fimg, mb_chk_orig_Fimg_nomask;
			MultidimArray<Complex> mb_chk_gpu_Fimg, mb_chk_gpu_Fimg_nomask;
			i72g_mode = i72g::mode();
			if (i72g_mode != 0 && !op.is_tomo && !accMLO->shiftsIs3D && Fimg.getDim() == 2 && sizeof(RFLOAT) == sizeof(double))
			{
				i72g::Bodies B;
				B.n = 0;
				bool ok = true;
				for (int obody = 0; ok && obody < baseMLO->mymodel.nr_bodies; obody++)
				{
					if (obody == ibody)
						continue;
					int ocol_rot  = 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
					int ocol_tilt = 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
					int ocol_psi  = 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
					int ocol_xoff = 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
					int ocol_yoff = 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;
					Matrix2D<RFLOAT> Aresi, Abody;
					Euler_angles2matrix(DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_rot),
										DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_tilt),
										DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_psi), Aresi, false);
					Abody = Aori * (baseMLO->mymodel.orient_bodies[obody]).transpose() * baseMLO->A_rot90 * Aresi * baseMLO->mymodel.orient_bodies[obody];
					Abody = baseMLO->mydata.obsModel.applyAnisoMag(Abody, optics_group);
					Abody = baseMLO->mydata.obsModel.applyScaleDifference(Abody, optics_group, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);
					int oobody = DIRECT_A2D_ELEM(baseMLO->mymodel.pointer_body_overlap, ibody, obody);
					if (B.n >= i72g::MAXB || oobody < 0 ||
					    oobody >= (int)baseMLO->mymodel.PPref.size())
					{
						ok = false;
						break;
					}
					const Projector &P = baseMLO->mymodel.PPref[oobody];
					if (P.interpolator != TRILINEAR || P.data_dim != 2 || P.ref_dim != 3)
					{
						ok = false;
						break;
					}
					// The projector is on the device either as a texture (body projectors; overlap variants when
					// RELION_I103_OVERLAP_UPLOAD=2/3) or as an I103 compact copy (overlap variants, default).
					cudaTextureObject_t tex = 0;
					if (oobody < (int)accMLO->bundle->projectors.size())
					{
						const AccProjector &D = accMLO->bundle->projectors[oobody];
						if (D.i72CplxTex() != 0 && D.i72X() == (int)XSIZE(P.data) && D.i72Y() == (int)YSIZE(P.data) &&
						    D.i72Z() == (int)ZSIZE(P.data) && D.i72InitY() == (int)STARTINGY(P.data) &&
						    D.i72InitZ() == (int)STARTINGZ(P.data))
							tex = D.i72CplxTex();
					}
					const MlDeviceBundle::I103Packed *pk = accMLO->bundle->i103Packed(oobody);
					if (pk != NULL && (pk->xdim != (int)XSIZE(P.data) || pk->ydim != (int)YSIZE(P.data) ||
					                   pk->zdim != (int)ZSIZE(P.data) || pk->yinit != (int)STARTINGY(P.data) ||
					                   pk->zinit != (int)STARTINGZ(P.data)))
						pk = NULL;
					if (tex == 0 && pk == NULL)
					{
						ok = false;
						break;
					}
					i72g::Body &b = B.b[B.n++];
					b.cplx = tex;
					b.pk = (pk != NULL) ? pk->d : NULL;
					b.pkOff = (pk != NULL) ? pk->off : NULL;
					b.pkLen = (pk != NULL) ? pk->len : NULL;
					if (MAT_XSIZE(Abody) == 3 && MAT_YSIZE(Abody) == 3)
					{
						// Match Projector::computeScaledAinv3x2 bit-for-bit
						const RFLOAT m00 = MAT_ELEM(Abody, 0, 0), m01 = MAT_ELEM(Abody, 0, 1), m02 = MAT_ELEM(Abody, 0, 2);
						const RFLOAT m10 = MAT_ELEM(Abody, 1, 0), m11 = MAT_ELEM(Abody, 1, 1), m12 = MAT_ELEM(Abody, 1, 2);
						const RFLOAT m20 = MAT_ELEM(Abody, 2, 0), m21 = MAT_ELEM(Abody, 2, 1), m22 = MAT_ELEM(Abody, 2, 2);
						const RFLOAT c00 =   m22 * m11 - m21 * m12;
						const RFLOAT c01 = -(m22 * m01 - m21 * m02);
						const RFLOAT c02 =   m12 * m01 - m11 * m02;
						const RFLOAT c10 = -(m22 * m10 - m20 * m12);
						const RFLOAT c11 =   m22 * m00 - m20 * m02;
						const RFLOAT c20 =   m21 * m10 - m20 * m11;
						const RFLOAT c21 = -(m21 * m00 - m20 * m01);
						const RFLOAT det = m00 * c00 + m10 * c01 + m20 * c02;
						const RFLOAT sc = (RFLOAT)P.padding_factor;
						b.a00 = (c00 / det) * sc; b.a01 = (c01 / det) * sc;
						b.a10 = (c10 / det) * sc; b.a11 = (c11 / det) * sc;
						b.a20 = (c20 / det) * sc; b.a21 = (c21 / det) * sc;
					}
					else
					{
						Matrix2D<RFLOAT> Ainv = Abody.inv();
						Ainv *= (RFLOAT)P.padding_factor;
						b.a00 = Ainv(0,0); b.a01 = Ainv(0,1);
						b.a10 = Ainv(1,0); b.a11 = Ainv(1,1);
						b.a20 = Ainv(2,0); b.a21 = Ainv(2,1);
					}
					const int r_max_ref = P.r_max * P.padding_factor;
					b.rmax2 = (double)(r_max_ref * r_max_ref);
					b.re = 0;
					b.im = 0;
					b.xdim = XSIZE(P.data); b.ydim = YSIZE(P.data); b.zdim = ZSIZE(P.data);
					b.yinit = STARTINGY(P.data); b.zinit = STARTINGZ(P.data);
					Matrix1D<RFLOAT> other_projected_com(2);
					other_projected_com = Aori * (baseMLO->mymodel.com_bodies[obody]);
					other_projected_com.resize(2);
					other_projected_com -= my_old_offset_ori;
					XX(other_projected_com) -= DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_xoff);
					YY(other_projected_com) -= DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_yoff);
					other_projected_com += my_old_offset;
					RFLOAT xshift = XX(other_projected_com), yshift = YY(other_projected_com);
					const RFLOAT oridim = (RFLOAT)baseMLO->image_full_size[optics_group];
					xshift /= -oridim;
					yshift /= -oridim;
					b.xs = xshift;
					b.ys = yshift;
					b.noshift = (ABS(xshift) < XMIPP_EQUAL_ACCURACY && ABS(yshift) < XMIPP_EQUAL_ACCURACY) ? 1 : 0;
				}
				if (ok)
				{
					const int Y = (int)YSIZE(Fimg), X = (int)XSIZE(Fimg);
					const long int full_size_mb_f = (long int)baseMLO->image_full_size[optics_group];
					const bool no_aberr_mtf = !baseMLO->do_ctf_correction ||
						(!baseMLO->mydata.obsModel.hasOddZernikeForGroup(optics_group) &&
						 !baseMLO->mydata.obsModel.hasMultipleMtfs);
					h7s10::ParticleData *mb_s10 = (img_id == 0 && !op.is_tomo) ? h7s10::get(op.s10) : NULL;
					const bool mb_use_s10 = (mb_s10 != NULL && mb_s10->ready() &&
					                         mb_s10->cy == Y && mb_s10->cx == X);
					// RELION_I103_OVERLAP_UPLOAD=3 runs the non-fused sum so the I103 bit-check below can compare it
					const bool can_fuse = (mb_opt_mode > 0 && i72g_mode == 1 && MlDeviceBundle::i103Mode() != 3 &&
					                       !accMLO->dataIs3D &&
					                       (full_size_mb_f % 2 == 0) && (Y % 2 == 0) &&
					                       (Y <= full_size_mb_f) && (X == Y / 2 + 1) &&
					                       (full_size_mb_f == (long int)accMLO->transformer1.xSize) &&
					                       (full_size_mb_f == (long int)accMLO->transformer1.ySize) &&
					                       (std::getenv("RELION_CPU_MB_MASK") == NULL) &&
					                       no_aberr_mtf &&
					                       (mb_use_s10 ||
					                        ((size_t)NZYXSIZE(op.Fimg.at(img_id)) == (size_t)Y * (size_t)X &&
					                         (size_t)NZYXSIZE(op.Fimg_nomask.at(img_id)) == (size_t)Y * (size_t)X &&
					                         (!baseMLO->do_ctf_correction || (size_t)NZYXSIZE(Fctf_ref) == (size_t)Y * (size_t)X))));
					i72g::MbSubWorkspace *ws = can_fuse
						? i72g::mbSubWorkspace(accMLO->device_id, (size_t)Y * (size_t)X, SOFTMASK_BLOCK_SIZE)
						: NULL;
					if (ws != NULL)
					{
						if (mb_opt_mode == 2)
						{
							static std::atomic<int> mb_chk_cnt(0);
							if (mb_chk_cnt.fetch_add(1) < 16)
							{
								mb_do_self_check = true;
								if (mb_use_s10)
									h7s10EnsureHost(op);
								mb_chk_orig_Fimg = op.Fimg.at(img_id);
								mb_chk_orig_Fimg_nomask = op.Fimg_nomask.at(img_id);
							}
						}
						const cudaStream_t mb_stream = accMLO->transformer1.fouriers.getStream();
						const size_t nyx = (size_t)Y * (size_t)X;
						const int nthr = 128;
						const int nblk = (int)((nyx + (size_t)nthr - 1) / (size_t)nthr);
						const int Xf = (int)accMLO->transformer1.xFSize;
						const int Yf = (int)accMLO->transformer1.yFSize;

						if (mb_use_s10)
						{
							if (mb_s10->fctf->getStream() != mb_stream)
								HANDLE_ERROR(cudaStreamSynchronize(mb_s10->fctf->getStream()));
							if (mb_s10->fimg->getStream() != mb_stream)
								HANDLE_ERROR(cudaStreamSynchronize(mb_s10->fimg->getStream()));
							if (mb_s10->fimgNomask->getStream() != mb_stream)
								HANDLE_ERROR(cudaStreamSynchronize(mb_s10->fimgNomask->getStream()));
						}

						i72g::obody_sum<<<nblk, nthr, 0, mb_stream>>>(ws->d_Fsum, Y, X, B);
						LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

						if (!mb_use_s10)
						{
							if (baseMLO->do_ctf_correction)
							{
								HANDLE_ERROR(cudaMemcpyAsync(ws->d_Fctf, (const double *)MULTIDIM_ARRAY(Fctf_ref),
								                             nyx * sizeof(double), cudaMemcpyHostToDevice, mb_stream));
							}
							HANDLE_ERROR(cudaMemcpyAsync(ws->d_Fimg, (const double *)MULTIDIM_ARRAY(op.Fimg.at(img_id)),
							                             2 * nyx * sizeof(double), cudaMemcpyHostToDevice, mb_stream));
							HANDLE_ERROR(cudaMemcpyAsync(ws->d_Fimg_nomask, (const double *)MULTIDIM_ARRAY(op.Fimg_nomask.at(img_id)),
							                             2 * nyx * sizeof(double), cudaMemcpyHostToDevice, mb_stream));
						}

						if (Xf > X)
						{
							HANDLE_ERROR(cudaMemsetAsync(~accMLO->transformer1.fouriers, 0,
							                             accMLO->transformer1.fouriers.getSize() * sizeof(ACCCOMPLEX), mb_stream));
						}
						const double *d_ctf_ptr = baseMLO->do_ctf_correction
							? (mb_use_s10 ? (const double *)~(*mb_s10->fctf) : (const double *)ws->d_Fctf)
							: NULL;
						i72g::k_mbCtfSignWindowUp<<<nblk, nthr, 0, mb_stream>>>(
								ws->d_Fsum,
								d_ctf_ptr,
								(float2 *)~accMLO->transformer1.fouriers,
								Y, X, Yf, Xf);
						LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

						accMLO->transformer1.backward();

						AccDataTypes::Image<XFLOAT> d_sub_img((int)full_size_mb_f, (int)full_size_mb_f, ptrFactory);
						d_sub_img.setDevicePtr(~accMLO->transformer1.reals);
						d_sub_img.setStream(mb_stream);

						XFLOAT sub_cw = (XFLOAT)baseMLO->width_mask_edge;
						XFLOAT sub_radius = (XFLOAT)my_mask_radius;
						if (sub_radius < (XFLOAT)0.)
							sub_radius = (XFLOAT)full_size_mb_f / (XFLOAT)2.;
						XFLOAT sub_radius_p = sub_radius + sub_cw;

						AccPtr<XFLOAT> subSum = ptrFactory.make<XFLOAT>((size_t)SOFTMASK_BLOCK_SIZE);
						AccPtr<XFLOAT> subSumBg = ptrFactory.make<XFLOAT>((size_t)SOFTMASK_BLOCK_SIZE);
						subSum.setDevicePtr(ws->d_subSum);
						subSumBg.setDevicePtr(ws->d_subSumBg);
						subSum.setStream(mb_stream);
						subSumBg.setStream(mb_stream);
						HANDLE_ERROR(cudaMemsetAsync(ws->d_subSum, 0, (size_t)SOFTMASK_BLOCK_SIZE * sizeof(float), mb_stream));
						HANDLE_ERROR(cudaMemsetAsync(ws->d_subSumBg, 0, (size_t)SOFTMASK_BLOCK_SIZE * sizeof(float), mb_stream));

						AccUtilities::softMaskBackgroundValue(d_sub_img, sub_radius, sub_radius_p, sub_cw, subSum, subSumBg);
						LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

						AccUtilities::cosineFilterFromSums(d_sub_img, true, d_sub_img, sub_radius, sub_radius_p, sub_cw, subSum, subSumBg);
						LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

						accMLO->transformer1.forward();

						const double oridim_s = (double)full_size_mb_f;
						const double xs_ib = (double)XX(my_refined_ibody_offset) / (-oridim_s);
						const double ys_ib = (double)YY(my_refined_ibody_offset) / (-oridim_s);
						const int noshift_ib = (ABS(xs_ib) < XMIPP_EQUAL_ACCURACY && ABS(ys_ib) < XMIPP_EQUAL_ACCURACY) ? 1 : 0;
						const float inv_real_size = (float)(1.0 / (double)accMLO->transformer1.reals.getSize());

						if (mb_use_s10)
						{
							i72g::k_mbWindowDownSubShiftF32<<<nblk, nthr, 0, mb_stream>>>(
									(const float2 *)~accMLO->transformer1.fouriers,
									Yf, Xf, inv_real_size,
									ws->d_Fsum,
									(float2 *)~(*mb_s10->fimg),
									(float2 *)~(*mb_s10->fimgNomask),
									Y, X,
									baseMLO->do_reconstruct_subtracted_bodies ? 1 : 0,
									xs_ib, ys_ib, noshift_ib);
							LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
							mb_s10->fimg->setStream(mb_stream);
							mb_s10->fimgNomask->setStream(mb_stream);
							mb_s10->fctf->setStream(mb_stream);
							mb_s10->hostValid = false;
							// Zero D2H and zero streamSync on normal fast path!
							if (mb_do_self_check)
							{
								h7s10EnsureHost(op);
								mb_chk_gpu_Fimg = op.Fimg.at(img_id);
								mb_chk_gpu_Fimg_nomask = op.Fimg_nomask.at(img_id);
								op.Fimg.at(img_id) = mb_chk_orig_Fimg;
								op.Fimg_nomask.at(img_id) = mb_chk_orig_Fimg_nomask;
							}
						}
						else
						{
							i72g::k_mbWindowDownSubShift<<<nblk, nthr, 0, mb_stream>>>(
									(const float2 *)~accMLO->transformer1.fouriers,
									Yf, Xf, inv_real_size,
									ws->d_Fsum, ws->d_Fimg, ws->d_Fimg_nomask,
									Y, X,
									baseMLO->do_reconstruct_subtracted_bodies ? 1 : 0,
									xs_ib, ys_ib, noshift_ib);
							LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

							HANDLE_ERROR(cudaMemcpyAsync((double *)MULTIDIM_ARRAY(op.Fimg.at(img_id)), ws->d_Fimg,
							                             2 * nyx * sizeof(double), cudaMemcpyDeviceToHost, mb_stream));
							HANDLE_ERROR(cudaMemcpyAsync((double *)MULTIDIM_ARRAY(op.Fimg_nomask.at(img_id)), ws->d_Fimg_nomask,
							                             2 * nyx * sizeof(double), cudaMemcpyDeviceToHost, mb_stream));
							HANDLE_ERROR(cudaStreamSynchronize(mb_stream));
							if (mb_do_self_check)
							{
								mb_chk_gpu_Fimg = op.Fimg.at(img_id);
								mb_chk_gpu_Fimg_nomask = op.Fimg_nomask.at(img_id);
								op.Fimg.at(img_id) = mb_chk_orig_Fimg;
								op.Fimg_nomask.at(img_id) = mb_chk_orig_Fimg_nomask;
							}
						}

						i72g_done = true;
						mb_fused_done = true;
					}
					else
					{
						Fsum_obody.initZeros(Fimg);
						MultidimArray<Complex> &dst = (i72g_mode >= 2) ? i72g_gpu : Fsum_obody;
						if (i72g_mode >= 2)
							i72g_gpu.initZeros(Fimg);
						AccPtr<double> d = ptrFactory.make<double>((size_t)2 * Y * X);
						d.setHostPtr((double *)MULTIDIM_ARRAY(dst));
						d.deviceAlloc();
						const int nthr = 128;
						i72g::obody_sum<<<(Y * X + nthr - 1) / nthr, nthr, 0, d.getStream()>>>(~d, Y, X, B);
						LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
						d.cpToHost();
						d.streamSync();
						// I103 diagnostic (RELION_I103_OVERLAP_UPLOAD=3): the same sum from the texture copies of the
						// overlap projectors, compared bit for bit with the compact-copy sum used above.
						if (MlDeviceBundle::i103Mode() == 3)
						{
							i72g::Bodies Bt = B;
							bool both = false;
							for (int k = 0; k < Bt.n; k++)
								if (Bt.b[k].pk != NULL && Bt.b[k].cplx != 0)
								{
									Bt.b[k].pk = NULL;
									both = true;
								}
							if (both)
							{
								std::vector<double> ht((size_t)2 * Y * X);
								AccPtr<double> dt = ptrFactory.make<double>((size_t)2 * Y * X);
								dt.setHostPtr(ht.data());
								dt.deviceAlloc();
								i72g::obody_sum<<<(Y * X + nthr - 1) / nthr, nthr, 0, dt.getStream()>>>(~dt, Y, X, Bt);
								LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
								dt.cpToHost();
								dt.streamSync();
								MlDeviceBundle::i103CheckCount(std::memcmp(ht.data(), MULTIDIM_ARRAY(dst), ht.size() * sizeof(double)) == 0);
							}
						}
						i72g_done = true;
					}
				}
				i72g::count(i72g_done);
			}
#endif

			if (!mb_fused_done
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION) && !defined(PROJECTOR_NO_TEXTURES) && defined(RELION_CUDA_FLOAT2_TEX)
			    || mb_do_self_check
#endif
			   )
			{
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (!mb_fused_done && !op.is_tomo && h7s10::get(op.s10) != NULL)
			{
				h7s10EnsureHost(op);
				op.s10.reset();
			}
#endif
			if (NZYXSIZE(Fsum_obody) != NZYXSIZE(Fimg))
				Fsum_obody.initZeros(Fimg);
			if (!i72g_done || i72g_mode >= 2
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION) && !defined(PROJECTOR_NO_TEXTURES) && defined(RELION_CUDA_FLOAT2_TEX)
			    || mb_do_self_check
#endif
			   )
			for (int obody = 0; obody < baseMLO->mymodel.nr_bodies; obody++)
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
					//int ocol_norm = 6 + METADATA_LINE_LENGTH_BEFORE_BODIES + (obody) * METADATA_NR_BODY_PARAMS;

					Matrix2D<RFLOAT> Aresi,  Abody;
					// Aresi is the residual orientation for this obody
					Euler_angles2matrix(DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_rot),
										DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_tilt),
										DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_psi), Aresi, false);
					// The real orientation to be applied is the obody transformation applied and the original one
					Abody = Aori * (baseMLO->mymodel.orient_bodies[obody]).transpose() * baseMLO->A_rot90 * Aresi * baseMLO->mymodel.orient_bodies[obody];

					// Apply anisotropic mag and scaling
                    if (op.is_tomo) Abody = baseMLO->mydata.getRotationMatrix(part_id, img_id) * Abody;
					Abody = baseMLO->mydata.obsModel.applyAnisoMag(Abody, optics_group);
					Abody = baseMLO->mydata.obsModel.applyScaleDifference(Abody, optics_group, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);

                    // TODO! The translation below will now work for 2D stacks in 2D, just like selfTranslate() didn't work upwards; Also need to apply per-image rotations, Aproj!
                    if (op.is_tomo) REPORT_ERROR("ERROR: multibody for STA not implemented yet!");

					// 17May2017: Body is centered at its own COM
					// move it back to its place in the original particle image
                    int shiftdim = (accMLO->shiftsIs3D) ? 3 : 2 ;
                    Matrix1D<RFLOAT> other_projected_com(shiftdim);

					// Projected COM for this body (using Aori, just like above for ibody and my_projected_com!!!)
					other_projected_com = Aori * (baseMLO->mymodel.com_bodies[obody]);
					// This will have made other_projected_com of size 3 again! resize to shiftdim
                    other_projected_com.resize(shiftdim);

					// Do the exact same as was done for the ibody, but DONT selfROUND here, as later phaseShift applied to ibody below!!!
					other_projected_com -= my_old_offset_ori;

					// Subtract refined obody-displacement
					XX(other_projected_com) -= DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_xoff);
					YY(other_projected_com) -= DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_yoff);
					if (accMLO->shiftsIs3D)
						ZZ(other_projected_com) -= DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, ocol_zoff);

					// Add the my_old_offset=selfRound(my_old_offset_ori - my_projected_com) already applied to this image for ibody
					other_projected_com += my_old_offset;

					// The following line gets the correct pointer to account for overlap in the bodies
					int oobody = DIRECT_A2D_ELEM(baseMLO->mymodel.pointer_body_overlap, ibody, obody);
					Projector &proj_oob = baseMLO->mymodel.PPref[oobody];
					if (MULTIDIM_SIZE(proj_oob.data) == 0) // I102: entries read here are never released early
						REPORT_ERROR("BUG: host projector " + integerToString(oobody) + " was released but is needed for the other-body subtraction");
					const RFLOAT oridim_f = (RFLOAT)baseMLO->image_full_size[optics_group];

					if (use_mb_cache && !accMLO->shiftsIs3D && !accMLO->dataIs3D &&
					    proj_oob.ref_dim == 3 && proj_oob.data_dim == 2 && proj_oob.interpolator == TRILINEAR)
					{
						MultibodyParticleCache::CachedSlice &cs = mb_cache->slices[oobody];
						bool cache_hit = false;
						if (cs.valid)
						{
							cache_hit =
								(cs.A[0] == Abody(0,0) && cs.A[1] == Abody(0,1) && cs.A[2] == Abody(0,2) &&
								 cs.A[3] == Abody(1,0) && cs.A[4] == Abody(1,1) && cs.A[5] == Abody(1,2) &&
								 cs.A[6] == Abody(2,0) && cs.A[7] == Abody(2,1) && cs.A[8] == Abody(2,2));
						}
						if (cache_hit)
						{
							Projector::phaseShiftAdd2D(cs.FTo, Fsum_obody, oridim_f,
							                           XX(other_projected_com), YY(other_projected_com));
						}
						else
						{
							// Cache slice only if a future active body ib2 > ibody will reuse the same (oobody, Abody)
							bool will_reuse_future = false;
							for (int ib2 = ibody + 1; ib2 < baseMLO->mymodel.nr_bodies; ib2++)
							{
								if (ib2 != obody && baseMLO->mymodel.keep_fixed_bodies[ib2] == 0 &&
								    DIRECT_A2D_ELEM(baseMLO->mymodel.pointer_body_overlap, ib2, obody) == oobody &&
								    (obody < ibody || ib2 < obody || baseMLO->mymodel.keep_fixed_bodies[obody] > 0))
								{
									will_reuse_future = true;
									break;
								}
							}
							if (will_reuse_future)
							{
								cs.FTo.initZeros(Fimg);
								proj_oob.get2DFourierTransform(cs.FTo, Abody);
								cs.A[0] = Abody(0,0); cs.A[1] = Abody(0,1); cs.A[2] = Abody(0,2);
								cs.A[3] = Abody(1,0); cs.A[4] = Abody(1,1); cs.A[5] = Abody(1,2);
								cs.A[6] = Abody(2,0); cs.A[7] = Abody(2,1); cs.A[8] = Abody(2,2);
								cs.valid = true;
								Projector::phaseShiftAdd2D(cs.FTo, Fsum_obody, oridim_f,
								                           XX(other_projected_com), YY(other_projected_com));
							}
							else
							{
								proj_oob.projectAndPhaseShiftAdd(Fsum_obody, Abody, oridim_f,
								                                 XX(other_projected_com), YY(other_projected_com));
							}
						}
					}
					else
					{
						// Get the FT of the projection in the right direction
						MultidimArray<Complex> FTo;
						FTo.initZeros(Fimg);
						proj_oob.get2DFourierTransform(FTo, Abody);

						shiftImageInFourierTransform(FTo, Faux, oridim_f,
								XX(other_projected_com), YY(other_projected_com),
								(accMLO->shiftsIs3D) ? ZZ(other_projected_com) : 0.);

						// Sum the Fourier transforms of all the obodies
						Fsum_obody += Faux;
					}

				} // end if obody != ibody
			} // end for obody
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION) && !defined(PROJECTOR_NO_TEXTURES) && defined(RELION_CUDA_FLOAT2_TEX)
			if (i72g_done && i72g_mode >= 2)
			{
				i72g::compare((const double *)MULTIDIM_ARRAY(Fsum_obody), (const double *)MULTIDIM_ARRAY(i72g_gpu),
				              (int)YSIZE(Fsum_obody), (int)XSIZE(Fsum_obody));
				Fsum_obody = i72g_gpu;
			}
#endif

			// Now that we have all the summed projections of the obodies, apply CTF, masks etc
			// Apply the CTF to this reference projection
			if (baseMLO->do_ctf_correction)
			{
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsum_obody)
				{
					DIRECT_MULTIDIM_ELEM(Fsum_obody, n) *= DIRECT_MULTIDIM_ELEM(Fctf_ref, n);
				}

				// Also do phase modulation, for beam tilt correction and other asymmetric aberrations
				baseMLO->mydata.obsModel.demodulatePhase(optics_group, Fsum_obody, true); // true means do_modulate_instead
				baseMLO->mydata.obsModel.divideByMtf(optics_group, Fsum_obody, true); // true means do_multiply_instead

			}

			// Subtract the other-body FT from the current image FT
			// First the unmasked one, which will be used for reconstruction
			// Only do this if the flag below is true. Otherwise, use the original particles for reconstruction
			if (baseMLO->do_reconstruct_subtracted_bodies)
				op.Fimg_nomask.at(img_id) -= Fsum_obody;

			// For the masked one, have to mask outside the circular mask to prevent negative values outside the mask in the subtracted image!
			const long int full_size_mb = (long int)baseMLO->image_full_size[optics_group];
			bool done_gpu_mb_mask = false;
#ifdef _CUDA_ENABLED
			if (!accMLO->dataIs3D &&
			    (full_size_mb % 2 == 0) && (current_size_y % 2 == 0) &&
			    (full_size_mb == (long int)accMLO->transformer1.xSize) &&
			    (full_size_mb == (long int)accMLO->transformer1.ySize) &&
			    (std::getenv("RELION_CPU_MB_MASK") == NULL))
			{
				AccPtr<ACCCOMPLEX> d_Fsub = ptrFactory.make<ACCCOMPLEX>(current_size_y * current_size_x);
				d_Fsub.allAlloc();
				for (size_t iy = 0; iy < current_size_y; iy++)
				{
					const Complex *src_row = &DIRECT_A2D_ELEM(Fsum_obody, iy, 0);
					ACCCOMPLEX *dst_row = &d_Fsub[iy * current_size_x];
					for (size_t ix = 0; ix < current_size_x; ix++)
					{
						const RFLOAT sgn = ((iy ^ ix) & 1) ? (RFLOAT)-1.0 : (RFLOAT)1.0;
						dst_row[ix].x = (XFLOAT)(src_row[ix].real * sgn);
						dst_row[ix].y = (XFLOAT)(src_row[ix].imag * sgn);
					}
				}
				d_Fsub.cpToDevice();

				windowFourierTransform2(
						d_Fsub,
						accMLO->transformer1.fouriers,
						current_size_x, current_size_y, 1,
						accMLO->transformer1.xFSize, accMLO->transformer1.yFSize, 1);

				accMLO->transformer1.backward();

				// Non-owning view over transformer1.reals (doFreeDevice == false -> no double-free)
				AccDataTypes::Image<XFLOAT> d_sub_img((int)full_size_mb, (int)full_size_mb, ptrFactory);
				d_sub_img.setDevicePtr(~accMLO->transformer1.reals);

				XFLOAT sub_cw = (XFLOAT)baseMLO->width_mask_edge;
				XFLOAT sub_radius = (XFLOAT)my_mask_radius;
				if (sub_radius < (XFLOAT)0.)
					sub_radius = (XFLOAT)full_size_mb / (XFLOAT)2.;
				XFLOAT sub_radius_p = sub_radius + sub_cw;

				AccPtr<XFLOAT> subSum    = ptrFactory.make<XFLOAT>((size_t)SOFTMASK_BLOCK_SIZE);
				AccPtr<XFLOAT> subSumBg  = ptrFactory.make<XFLOAT>((size_t)SOFTMASK_BLOCK_SIZE);
				subSum.accAlloc();
				subSumBg.accAlloc();
				subSum.accInit(0);
				subSumBg.accInit(0);

				AccUtilities::softMaskBackgroundValue(d_sub_img, sub_radius, sub_radius_p, sub_cw, subSum, subSumBg);
				LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

				if (getMultibodyGpuOptMode() > 0 && !mb_do_self_check)
				{
					AccUtilities::cosineFilterFromSums(d_sub_img, true, d_sub_img, sub_radius, sub_radius_p, sub_cw, subSum, subSumBg);
				}
				else
				{
					const XFLOAT sub_sum_w = AccUtilities::getSumOnDevice<XFLOAT>(subSum);
					const XFLOAT sub_bg = (sub_sum_w > (XFLOAT)0.)
							? (AccUtilities::getSumOnDevice<XFLOAT>(subSumBg) / sub_sum_w)
							: (XFLOAT)0.;

					AccUtilities::cosineFilter(d_sub_img, true, d_sub_img, sub_radius, sub_radius_p, sub_cw, sub_bg);
				}
				LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

				accMLO->transformer1.forward();

				const size_t FMultiBsize = (size_t)ceilf((float)(accMLO->transformer1.fouriers.getSize() * 2) / (float)BLOCK_SIZE);
				AccUtilities::multiply<XFLOAT>(FMultiBsize, BLOCK_SIZE, accMLO->transformer1.fouriers.getStream(),
						(XFLOAT*)~accMLO->transformer1.fouriers,
						(XFLOAT)1. / (XFLOAT)(accMLO->transformer1.reals.getSize()),
						accMLO->transformer1.fouriers.getSize() * 2);

				windowFourierTransform2(
						accMLO->transformer1.fouriers,
						d_Fsub,
						accMLO->transformer1.xFSize, accMLO->transformer1.yFSize, 1,
						current_size_x, current_size_y, 1);

				d_Fsub.cpToHost();
				d_Fsub.streamSync();

				MultidimArray<Complex> &dst_Fimg = op.Fimg.at(img_id);
				for (size_t iy = 0; iy < current_size_y; iy++)
				{
					Complex *dst_row = &DIRECT_A2D_ELEM(dst_Fimg, iy, 0);
					const ACCCOMPLEX *src_row = &d_Fsub[iy * current_size_x];
					for (size_t ix = 0; ix < current_size_x; ix++)
					{
						const RFLOAT sgn = ((iy ^ ix) & 1) ? (RFLOAT)-1.0 : (RFLOAT)1.0;
						dst_row[ix].real -= (RFLOAT)src_row[ix].x * sgn;
						dst_row[ix].imag -= (RFLOAT)src_row[ix].y * sgn;
					}
				}
				done_gpu_mb_mask = true;
			}
#endif
			if (!done_gpu_mb_mask)
			{
				MultidimArray<RFLOAT> sub_img_scratch;
				sub_img_scratch.resize(img_src.zdim, img_src.ydim, img_src.xdim);
				CenterFFTbySign(Fsum_obody);
				windowFourierTransform(Fsum_obody, Faux, baseMLO->image_full_size[optics_group]);
				accMLO->transformer.inverseFourierTransform(Faux, sub_img_scratch);

				softMaskOutsideMap(sub_img_scratch, my_mask_radius, (RFLOAT)baseMLO->width_mask_edge);

				// And back to Fourier space now
				accMLO->transformer.FourierTransform(sub_img_scratch, Faux);
				windowFourierTransform(Faux, Fsum_obody, baseMLO->image_current_size[optics_group]);
				CenterFFTbySign(Fsum_obody);

				// Subtract the other-body FT from the masked exp_Fimgs
				op.Fimg.at(img_id) -= Fsum_obody;
			}

			// 23jul17: NEW: as we haven't applied the (nonROUNDED!!)  my_refined_ibody_offset yet, do this now in the FourierTransform
			// shiftImageInFourierTransform explicitly supports in-place (&out == &in), avoiding two full-array copies
			shiftImageInFourierTransform(op.Fimg.at(img_id), op.Fimg.at(img_id), (RFLOAT)baseMLO->image_full_size[optics_group],
					XX(my_refined_ibody_offset), YY(my_refined_ibody_offset),
                    (accMLO->shiftsIs3D) ? ZZ(my_refined_ibody_offset) : 0);
			shiftImageInFourierTransform(op.Fimg_nomask.at(img_id), op.Fimg_nomask.at(img_id), (RFLOAT)baseMLO->image_full_size[optics_group],
					XX(my_refined_ibody_offset), YY(my_refined_ibody_offset),
                    (accMLO->shiftsIs3D) ? ZZ(my_refined_ibody_offset) : 0);
			} // end if (!mb_fused_done || mb_do_self_check)
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION) && !defined(PROJECTOR_NO_TEXTURES) && defined(RELION_CUDA_FLOAT2_TEX)
			if (mb_do_self_check)
			{
				const size_t n_el = (size_t)NZYXSIZE(op.Fimg.at(img_id));
				const Complex *ref_m = MULTIDIM_ARRAY(op.Fimg.at(img_id));
				const Complex *gpu_m = MULTIDIM_ARRAY(mb_chk_gpu_Fimg);
				const Complex *ref_u = MULTIDIM_ARRAY(op.Fimg_nomask.at(img_id));
				const Complex *gpu_u = MULTIDIM_ARRAY(mb_chk_gpu_Fimg_nomask);
				double max_ref_m = 0., max_diff_m = 0., max_ref_u = 0., max_diff_u = 0.;
				bool all_finite = true;
				for (size_t k = 0; k < n_el; k++)
				{
					if (!std::isfinite((double)gpu_m[k].real) || !std::isfinite((double)gpu_m[k].imag) ||
					    !std::isfinite((double)gpu_u[k].real) || !std::isfinite((double)gpu_u[k].imag))
					{
						all_finite = false;
						break;
					}
					max_ref_m  = std::fmax(max_ref_m,  std::fmax(std::fabs((double)ref_m[k].real), std::fabs((double)ref_m[k].imag)));
					max_diff_m = std::fmax(max_diff_m, std::fmax(std::fabs((double)gpu_m[k].real - (double)ref_m[k].real),
					                                             std::fabs((double)gpu_m[k].imag - (double)ref_m[k].imag)));
					max_ref_u  = std::fmax(max_ref_u,  std::fmax(std::fabs((double)ref_u[k].real), std::fabs((double)ref_u[k].imag)));
					max_diff_u = std::fmax(max_diff_u, std::fmax(std::fabs((double)gpu_u[k].real - (double)ref_u[k].real),
					                                             std::fabs((double)gpu_u[k].imag - (double)ref_u[k].imag)));
				}
				const double rel_m = (max_ref_m > 0.) ? (max_diff_m / max_ref_m) : max_diff_m;
				const double rel_u = (max_ref_u > 0.) ? (max_diff_u / max_ref_u) : max_diff_u;
				const bool ok_chk = all_finite && (rel_m < 5e-4) && (rel_u < 5e-4);
				std::fprintf(stderr, "[RELION_MULTIBODY_GPU_OPT=2] part=%ld body=%d rel_masked=%.3e rel_unmasked=%.3e %s\n",
				             (long)part_id, ibody, rel_m, rel_u, ok_chk ? "PASS" : "FAIL");
				if (!ok_chk)
					REPORT_ERROR("RELION_MULTIBODY_GPU_OPT=2 self-check failed!");
				op.Fimg.at(img_id) = mb_chk_gpu_Fimg;
				op.Fimg_nomask.at(img_id) = mb_chk_gpu_Fimg_nomask;
				if (!op.is_tomo && h7s10::get(op.s10) != NULL)
					h7s10::get(op.s10)->hostValid = true;
			}
#endif
		} // end if mymodel.nr_bodies > 1

		// True focused refinement/classification: on-the-fly in-memory subtraction of (1 - focused_mask) * consensus_ref
		if (baseMLO->do_focused_subtract && baseMLO->has_PPref_subtract)
		{
			if (part_id < 0 || (size_t)part_id >= baseMLO->focused_consensus_poses.size())
				REPORT_ERROR("BUG: focused_consensus_poses index out of bounds!");
			const FocusedConsensusPose &cp = baseMLO->focused_consensus_poses[(size_t)part_id];
			Matrix2D<RFLOAT> Asub;
			Euler_angles2matrix((RFLOAT)cp.rot, (RFLOAT)cp.tilt, (RFLOAT)cp.psi, Asub, false);
			Asub = baseMLO->mydata.obsModel.applyAnisoMag(Asub, optics_group);
			Asub = baseMLO->mydata.obsModel.applyScaleDifference(Asub, optics_group, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);

			MultidimArray<Complex> Fsub;
			Fsub.initZeros(Fimg);
			const RFLOAT shift_x = XX(my_old_offset) - (RFLOAT)cp.xoff_A / my_pixel_size;
			const RFLOAT shift_y = YY(my_old_offset) - (RFLOAT)cp.yoff_A / my_pixel_size;
			const RFLOAT oridim_f = (RFLOAT)baseMLO->image_full_size[optics_group];
			Projector &proj_sub = baseMLO->PPref_subtract;
			if (proj_sub.ref_dim == 3 && proj_sub.data_dim == 2 && proj_sub.interpolator == TRILINEAR)
			{
				proj_sub.projectAndPhaseShiftAdd(Fsub, Asub, oridim_f, shift_x, shift_y);
			}
			else
			{
				MultidimArray<Complex> FTo;
				FTo.initZeros(Fimg);
				proj_sub.get2DFourierTransform(FTo, Asub);
				shiftImageInFourierTransform(FTo, Fsub, oridim_f, shift_x, shift_y);
			}

			// Multiply by Fctf_ref (and METADATA_CTF_KFACTOR when deep joint PPS omitted it from Fctf).
			// NO demodulatePhase or divideByMtf: op.Fimg / op.Fimg_nomask are already demodulated & MTF-divided!
			RFLOAT pps_kfac = (RFLOAT)1.0;
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
			if (baseMLO->shouldUseDeepJointPPS())
			{
				const RFLOAT ktmp = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_KFACTOR);
				if (std::isfinite((double)ktmp) && ktmp > (RFLOAT)0.)
					pps_kfac = ktmp;
			}
#endif
			if (baseMLO->do_ctf_correction || pps_kfac != (RFLOAT)1.0)
			{
				const long int nsz = (long int)MULTIDIM_SIZE(Fsub);
				Complex *sub_p = MULTIDIM_ARRAY(Fsub);
				const RFLOAT *ctf_p = MULTIDIM_ARRAY(Fctf_ref);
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

			// Subtract unmasked Fsub from op.Fimg_nomask (for reconstruction)
			op.Fimg_nomask.at(img_id) -= Fsub;

			// Subtract circularly soft-masked Fsub from op.Fimg (for alignment / classification)
			const long int full_size_foc = (long int)baseMLO->image_full_size[optics_group];
			bool done_gpu_foc_mask = false;
#ifdef _CUDA_ENABLED
			if (!accMLO->dataIs3D &&
			    (full_size_foc % 2 == 0) && (current_size_y % 2 == 0) &&
			    (full_size_foc == (long int)accMLO->transformer1.xSize) &&
			    (full_size_foc == (long int)accMLO->transformer1.ySize) &&
			    (std::getenv("RELION_CPU_MB_MASK") == NULL))
			{
				AccPtr<ACCCOMPLEX> d_Fsub = ptrFactory.make<ACCCOMPLEX>(current_size_y * current_size_x);
				d_Fsub.allAlloc();
				for (size_t iy = 0; iy < current_size_y; iy++)
				{
					const Complex *src_row = &DIRECT_A2D_ELEM(Fsub, iy, 0);
					ACCCOMPLEX *dst_row = &d_Fsub[iy * current_size_x];
					for (size_t ix = 0; ix < current_size_x; ix++)
					{
						const RFLOAT sgn = ((iy ^ ix) & 1) ? (RFLOAT)-1.0 : (RFLOAT)1.0;
						dst_row[ix].x = (XFLOAT)(src_row[ix].real * sgn);
						dst_row[ix].y = (XFLOAT)(src_row[ix].imag * sgn);
					}
				}
				d_Fsub.cpToDevice();

				windowFourierTransform2(
						d_Fsub,
						accMLO->transformer1.fouriers,
						current_size_x, current_size_y, 1,
						accMLO->transformer1.xFSize, accMLO->transformer1.yFSize, 1);

				accMLO->transformer1.backward();

				AccDataTypes::Image<XFLOAT> d_sub_img((int)full_size_foc, (int)full_size_foc, ptrFactory);
				d_sub_img.setDevicePtr(~accMLO->transformer1.reals);

				XFLOAT sub_cw = (XFLOAT)baseMLO->width_mask_edge;
				XFLOAT sub_radius = (XFLOAT)my_mask_radius;
				if (sub_radius < (XFLOAT)0.)
					sub_radius = (XFLOAT)full_size_foc / (XFLOAT)2.;
				XFLOAT sub_radius_p = sub_radius + sub_cw;

				XFLOAT sub_bg = (XFLOAT)0.;
				if (baseMLO->do_zero_mask)
				{
					AccPtr<XFLOAT> subSum   = ptrFactory.make<XFLOAT>((size_t)SOFTMASK_BLOCK_SIZE);
					AccPtr<XFLOAT> subSumBg = ptrFactory.make<XFLOAT>((size_t)SOFTMASK_BLOCK_SIZE);
					subSum.accAlloc();
					subSumBg.accAlloc();
					subSum.accInit(0);
					subSumBg.accInit(0);

					AccUtilities::softMaskBackgroundValue(d_sub_img, sub_radius, sub_radius_p, sub_cw, subSum, subSumBg);
					LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

					const XFLOAT sub_sum_w = AccUtilities::getSumOnDevice<XFLOAT>(subSum);
					sub_bg = (sub_sum_w > (XFLOAT)0.)
							? (AccUtilities::getSumOnDevice<XFLOAT>(subSumBg) / sub_sum_w)
							: (XFLOAT)0.;
				}

				AccUtilities::cosineFilter(d_sub_img, true, d_sub_img, sub_radius, sub_radius_p, sub_cw, sub_bg);
				LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

				accMLO->transformer1.forward();

				const size_t FMultiBsize = (size_t)ceilf((float)(accMLO->transformer1.fouriers.getSize() * 2) / (float)BLOCK_SIZE);
				AccUtilities::multiply<XFLOAT>(FMultiBsize, BLOCK_SIZE, accMLO->transformer1.fouriers.getStream(),
						(XFLOAT*)~accMLO->transformer1.fouriers,
						(XFLOAT)1. / (XFLOAT)(accMLO->transformer1.reals.getSize()),
						accMLO->transformer1.fouriers.getSize() * 2);

				windowFourierTransform2(
						accMLO->transformer1.fouriers,
						d_Fsub,
						accMLO->transformer1.xFSize, accMLO->transformer1.yFSize, 1,
						current_size_x, current_size_y, 1);

				d_Fsub.cpToHost();
				d_Fsub.streamSync();

				MultidimArray<Complex> &dst_Fimg = op.Fimg.at(img_id);
				for (size_t iy = 0; iy < current_size_y; iy++)
				{
					Complex *dst_row = &DIRECT_A2D_ELEM(dst_Fimg, iy, 0);
					const ACCCOMPLEX *src_row = &d_Fsub[iy * current_size_x];
					for (size_t ix = 0; ix < current_size_x; ix++)
					{
						const RFLOAT sgn = ((iy ^ ix) & 1) ? (RFLOAT)-1.0 : (RFLOAT)1.0;
						dst_row[ix].real -= (RFLOAT)src_row[ix].x * sgn;
						dst_row[ix].imag -= (RFLOAT)src_row[ix].y * sgn;
					}
				}
				done_gpu_foc_mask = true;
			}
#endif
			if (!done_gpu_foc_mask)
			{
				MultidimArray<RFLOAT> sub_img_scratch;
				sub_img_scratch.resize(img_src.ydim, img_src.xdim);
				windowFourierTransform(Fsub, Faux, baseMLO->image_full_size[optics_group]);
				accMLO->transformer.inverseFourierTransform(Faux, sub_img_scratch);
				CenterFFT(sub_img_scratch, false);

				if (baseMLO->do_zero_mask)
					softMaskOutsideMap(sub_img_scratch, my_mask_radius, (RFLOAT)baseMLO->width_mask_edge);
				else
					MlOptimiser::softMaskOutsideMapZeroBg(sub_img_scratch, my_mask_radius, (RFLOAT)baseMLO->width_mask_edge);

				accMLO->transformer.FourierTransform(sub_img_scratch, Faux);
				windowFourierTransform(Faux, Fsub, baseMLO->image_current_size[optics_group]);
				CenterFFTbySign(Fsub);
				op.Fimg.at(img_id) -= Fsub;
			}
		}


	} // end loop img_id
	//accMLO->transformer.clear();
#ifdef TIMING
	if (part_id == baseMLO->exp_my_first_part_id)
		baseMLO->timer.toc(baseMLO->TIMING_ESP_FT);
#endif
	GTOC(accMLO->timer,"getFourierTransformsAndCtfs");
	GATHERGPUTIMINGS(accMLO->timer);
}

// ----------------------------------------------------------------------------
// ------------------ getAllSquaredDifferencesCoarse --------------------------
// ----------------------------------------------------------------------------
template <class MlClass>
void getAllSquaredDifferencesCoarse(
		unsigned exp_ipass,
		OptimisationParamters &op,
		SamplingParameters &sp,
		MlOptimiser *baseMLO,
		MlClass *accMLO,
	 	AccPtr<XFLOAT> &Mweight,
	 	AccPtrFactory ptrFactory,
	 	int ibody = 0
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		, d10cand::SparseCoarseResult *d10_out = nullptr
#endif
		)
{

#ifdef TIMING
	if (op.part_id == baseMLO->exp_my_first_part_id)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF1);
#endif

	CUSTOM_ALLOCATOR_REGION_NAME("DIFF_COARSE");

	CTIC(accMLO->timer,"diff_pre_gpu");

	int optics_group_pre = baseMLO->mydata.getOpticsGroup(op.part_id);
	bool do_CC_pre = (baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc;
	bool skipped_precalc_coarse = false;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	{
		TomoS10Data *ts10_pre = tomoS10Get(op);
		const int pass_sz_pre = (baseMLO->strict_highres_exp > 0. || baseMLO->adaptive_oversampling > 0)
			? baseMLO->image_coarse_size[optics_group_pre] : baseMLO->image_current_size[optics_group_pre];
		if (ts10_pre != nullptr && ts10_pre->ready() && !do_CC_pre && YSIZE(op.FstMulti) <= 1 &&
		    !h7s10::checking() && tomoRefineOptMode() == 1 &&
		    pass_sz_pre <= ts10_pre->cy && (pass_sz_pre / 2 + 1) <= ts10_pre->cx)
		{
			tomoFillLocalMinvsigma2(baseMLO, op, sp, optics_group_pre, pass_sz_pre);
			skipped_precalc_coarse = true;
		}
		else if (ts10_pre != nullptr && (!ts10_pre->hostValid || !ts10_pre->ctfHostValid))
		{
			tomoS10EnsureHost(op);
		}
	}
#endif
	if (!skipped_precalc_coarse)
	{
		std::vector<MultidimArray<Complex > > dummy;
		std::vector<std::vector<MultidimArray<Complex > > > dummy2;
		MultidimArray<RFLOAT> dummyRF;
		baseMLO->precalculateShiftedImagesCtfsAndInvSigma2s(false, false, op.part_id, sp.current_oversampling, op.metadata_offset, // inserted SHWS 12112015
				sp.itrans_min, sp.itrans_max, op.Fimg, dummy, op.Fctf, op.old_offset, dummy2, dummy2,
				op.local_Fctf, op.local_sqrtXi2, op.local_Minvsigma2, op.FstMulti, dummyRF);
	}

	CTOC(accMLO->timer,"diff_pre_gpu");
#ifdef _SYCL_ENABLED
	deviceStream_t devAcc = accMLO->getSyclDevice();
#endif
#ifdef _HIP_ENABLED
    std::vector< AccProjectorPlan > projectorPlans(0, (HipCustomAllocator *)accMLO->getAllocator());
#else
    std::vector< AccProjectorPlan > projectorPlans(0, (CudaCustomAllocator *)accMLO->getAllocator());
#endif

    int optics_group = baseMLO->mydata.getOpticsGroup(op.part_id); // get optics group of first image for this particle...
    long int group_id = baseMLO->mydata.getGroupId(op.part_id);
    RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(op.part_id);

    //If particle specific sampling plan required
	if (accMLO->generateProjectionPlanOnTheFly)
	{
		CTIC(accMLO->timer,"generateProjectionSetupCoarse");
#ifdef _HIP_ENABLED
        projectorPlans.resize(baseMLO->mymodel.nr_classes * sp.nr_images, (HipCustomAllocator *)accMLO->getAllocator());
#else
        projectorPlans.resize(baseMLO->mymodel.nr_classes * sp.nr_images, (CudaCustomAllocator *)accMLO->getAllocator());
#endif

		const bool always_same_mask = (baseMLO->do_skip_align || baseMLO->do_skip_rotate ||
		                               baseMLO->mymodel.orientational_prior_mode != NOPRIOR);
		std::vector<unsigned long> built_classes;

		for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
		{
			if (baseMLO->mymodel.pdf_class[iclass] > 0.)
			{
				long int match_class = -1;
				if (!built_classes.empty())
				{
					if (always_same_mask)
					{
						match_class = (long int)built_classes[0];
					}
					else
					{
						for (size_t b = 0; b < built_classes.size(); b++)
						{
							unsigned long rc = built_classes[b];
							const MultidimArray<RFLOAT> &pdA = baseMLO->mymodel.pdf_direction[rc];
							const MultidimArray<RFLOAT> &pdB = baseMLO->mymodel.pdf_direction[iclass];
							if (pdA.nzyxdim > sp.idir_max && pdB.nzyxdim > sp.idir_max)
							{
								bool same_mask = true;
								for (long unsigned idir = sp.idir_min; idir <= sp.idir_max; idir++)
								{
									if ((pdA.data[idir] > 0.) != (pdB.data[idir] > 0.))
									{
										same_mask = false;
										break;
									}
								}
								if (same_mask)
								{
									match_class = (long int)rc;
									break;
								}
							}
						}
					}
				}

				if (match_class >= 0)
				{
					const unsigned long offset_io = (iclass - (unsigned long)match_class) * sp.nr_dir * sp.nr_psi;
					for (unsigned long img_id = 0; img_id < sp.nr_images; img_id++)
					{
						projectorPlans[iclass*sp.nr_images + img_id].setupSharingEulers(
							projectorPlans[(unsigned long)match_class * sp.nr_images + img_id],
							offset_io);
					}
					continue;
				}

                for (unsigned long img_id = 0; img_id < sp.nr_images; img_id++)
		        {

                    Matrix2D<RFLOAT> MBL, MBR, Aori;

                    if (baseMLO->mymodel.nr_bodies > 1)
                    {
                        RFLOAT rot_ori = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
                        RFLOAT tilt_ori = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
                        RFLOAT psi_ori = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
                        Euler_angles2matrix(rot_ori, tilt_ori, psi_ori, Aori, false);

                        MBL = Aori * (baseMLO->mymodel.orient_bodies[ibody]).transpose() * baseMLO->A_rot90;
                        MBR = baseMLO->mymodel.orient_bodies[ibody];
                    }

                    Matrix2D<RFLOAT> mag;
                    if (op.is_tomo)
                    {
                        mag = baseMLO->mydata.getRotationMatrix(op.part_id, img_id);
                    }
                    else
                    {
                        mag.initIdentity(3);
                    }

                    mag = baseMLO->mydata.obsModel.applyAnisoMag(mag, optics_group);
                    mag = baseMLO->mydata.obsModel.applyScaleDifference(mag, optics_group, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);
                    if (!mag.isIdentity())
                    {
                        if (MBL.mdimx == 3 && MBL.mdimx ==3) MBL = mag * MBL;
                        else MBL = mag;
                    }

#ifdef _SYCL_ENABLED
					projectorPlans[iclass*sp.nr_images + img_id].setSyclDevice(devAcc);
#endif
                    projectorPlans[iclass*sp.nr_images + img_id].setup(
                            baseMLO->sampling,
                            op.directions_prior,
                            op.psi_prior,
                            op.pointer_dir_nonzeroprior,
                            op.pointer_psi_nonzeroprior,
                            NULL, //Mcoarse_significant
                            baseMLO->mymodel.pdf_class,
                            baseMLO->mymodel.pdf_direction,
                            sp.nr_dir,
                            sp.nr_psi,
                            sp.idir_min,
                            sp.idir_max,
                            sp.ipsi_min,
                            sp.ipsi_max,
                            sp.itrans_min,
                            sp.itrans_max,
                            0, //current_oversampling
                            1, //nr_oversampled_rot
                            iclass,
                            true, //coarse
                            !IS_NOT_INV,
                            baseMLO->do_skip_align,
                            baseMLO->do_skip_rotate,
                            baseMLO->mymodel.orientational_prior_mode,
                            MBL,
                            MBR
                            );
                }
				built_classes.push_back(iclass);
			}
		}
		CTOC(accMLO->timer,"generateProjectionSetupCoarse");
	}
	else
        projectorPlans = accMLO->bundle->coarseProjectionPlans;

	bool do_CC = (baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc;
	long unsigned translation_num((sp.itrans_max - sp.itrans_min + 1) * sp.nr_oversampled_trans);
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
	const bool use_pps_coarse = baseMLO->shouldUseDeepJointPPS() &&
	    (baseMLO->do_pps_exp_coarse || baseMLO->adaptive_oversampling == 0) &&
	    !do_CC && sp.nr_images == 1 && !accMLO->dataIs3D;
#else
	const bool use_pps_coarse = false;
#endif

	// Check Phase B multi-class layered 2D coarse fast path (single launch across all active 2D classes)
	bool use_layered_2d_multiclass = false;
	std::vector<int> active_classes_2d;
	unsigned long shared_orient_num_2d = 0;
	int base_class_2d = -1;
#if defined(_CUDA_ENABLED) && defined(RELION_CUDA_FLOAT2_TEX)
	if (baseMLO->mymodel.ref_dim == 2 &&
	    baseMLO->mymodel.nr_classes > 1 &&
	    accMLO->bundle->layered2DValid &&
	    !do_CC &&
	    !use_pps_coarse &&
	    sp.nr_images == 1 &&
	    baseMLO->mymodel.nr_bodies == 1 &&
	    baseMLO->mymodel.orientational_prior_mode == NOPRIOR &&
	    !accMLO->generateProjectionPlanOnTheFly &&
	    !accMLO->dataIs3D &&
	    translation_num > 0 &&
	    translation_num <= D2C_BLOCK_SIZE_2D &&
	    sp.iclass_max < (unsigned long)accMLO->bundle->layered2DLayers)
	{
		bool uniform_plans = true;
		XFLOAT *shared_eulers_ptr = NULL;
		active_classes_2d.reserve((size_t)(sp.iclass_max - sp.iclass_min + 1));
		for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
		{
			const unsigned long onum = projectorPlans[iclass].orientation_num;
			if (onum > 0)
			{
				if (base_class_2d < 0)
				{
					base_class_2d = (int)iclass;
					shared_orient_num_2d = onum;
					shared_eulers_ptr = ~projectorPlans[iclass].eulers;
				}
				else if (onum != shared_orient_num_2d || ~projectorPlans[iclass].eulers != shared_eulers_ptr)
				{
					uniform_plans = false;
					break;
				}
				active_classes_2d.push_back((int)iclass);
			}
		}
		if (uniform_plans && active_classes_2d.size() > 1 && shared_orient_num_2d > 0)
			use_layered_2d_multiclass = true;
	}
#endif

	// Loop only from sp.iclass_min to sp.iclass_max to deal with seed generation in first iteration
	size_t allWeights_size(0);
	const bool layered_2d_for_d10 =
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION) && defined(RELION_CUDA_FLOAT2_TEX)
		(use_layered_2d_multiclass && d10_out != nullptr);
#else
		false;
#endif
	if (!use_layered_2d_multiclass || layered_2d_for_d10)
	{
		for (int exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
			allWeights_size += projectorPlans[exp_iclass*sp.nr_images + 0].orientation_num * sp.nr_trans*sp.nr_oversampled_trans;
	}

	unsigned long image_size = op.local_Minvsigma2.nzyxdim;

	// here we introduce offsets for the trans_ and img_ in an array as it is more efficient to
	// copy one big array to/from GPU rather than four small arrays
	size_t trans_x_offset = 0*(size_t)translation_num;
	size_t trans_y_offset = 1*(size_t)translation_num;
	size_t trans_z_offset = 2*(size_t)translation_num;
	size_t img_re_offset = 0*(size_t)image_size;
	size_t img_im_offset = 1*(size_t)image_size;

	int exp_current_image_size_coarse = (baseMLO->strict_highres_exp > 0.|| baseMLO->adaptive_oversampling > 0) ?
			baseMLO->image_coarse_size[optics_group] : baseMLO->image_current_size[optics_group];
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	TomoS10Data *ts10_coarse = tomoS10Get(op);
	XFLOAT *ts10_minv_coarse = (ts10_coarse != nullptr && ts10_coarse->ready() && !use_pps_coarse && !do_CC)
			? tomoS10PassMinv(accMLO, op, ptrFactory, image_size, exp_current_image_size_coarse, optics_group, 0) : NULL;
	const bool tomo_s10_nohost_coarse = (ts10_minv_coarse != NULL && !h7s10::checking() && tomoRefineOptMode() == 1);
	const bool tomo_batch_trans_coarse = (tomo_s10_nohost_coarse && !baseMLO->do_helical_refine && sp.nr_images > 1 &&
			(size_t)sp.nr_images * (size_t)translation_num * 3 * sizeof(XFLOAT) <= (32ULL << 20));

	// STA-1b (Option B2): Mode A (--stack2d) within-particle cross-tilt fusion eligibility
	struct TomoFusedClassInfo
	{
		unsigned long iclass;
		int iproj;
		unsigned long onum;
		size_t aw_pos;
		size_t c_idx;
	};
	std::vector<TomoFusedClassInfo> tomo_fused_classes;
	bool use_tomo_fused_d2c = false;
	unsigned long tomo_fused_T_chunk = 0;
	const unsigned *tomo_fused_act = nullptr;
	int tomo_fused_P = (int)image_size;
	double tomo_fused_total_xi2 = 0.0;
	bool do_tomo_fused_self_check = false;
	unsigned long long tomo_fused_chk_id = 0;
	if (tomoRefineOptMode() >= 1 &&
	    op.is_tomo && !accMLO->dataIs3D && accMLO->refIs3D && !baseMLO->do_helical_refine &&
	    sp.nr_images > 1 &&
	    ts10_coarse != nullptr && ts10_coarse->ready() && ts10_minv_coarse != NULL &&
	    !do_CC && !use_pps_coarse && !use_layered_2d_multiclass &&
	    !h7s10::checking() &&
	    d2c_tiled::impl() > 0 && !d2c_tiled::dbgMode() && !d2c_tiled::checkMode() &&
	    i93act::d2cMode() != 2 &&
	    allWeights_size > 0 && translation_num > 0 && image_size > 0 &&
	    op.local_Minvsigma2.xdim > 0 && op.local_Minvsigma2.ydim > 0)
	{
		bool fused_plans_ok = true;
		size_t aw_scan = 0;
		for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
		{
			const unsigned long onum0 = projectorPlans[iclass * sp.nr_images + 0].orientation_num;
			if (onum0 == 0)
			{
				for (unsigned long t = 1; t < sp.nr_images; t++)
				{
					if (projectorPlans[iclass * sp.nr_images + t].orientation_num != 0)
					{
						fused_plans_ok = false;
						break;
					}
				}
				if (!fused_plans_ok) break;
				continue;
			}
			const int iproj = (baseMLO->mymodel.nr_bodies > 1) ? ibody : (int)iclass;
			if (accMLO->bundle->projectors[iproj].getMdlZ() == 0)
			{
				fused_plans_ok = false;
				break;
			}
			for (unsigned long t = 0; t < sp.nr_images; t++)
			{
				AccProjectorPlan &pl = projectorPlans[iclass * sp.nr_images + t];
				if (pl.orientation_num != onum0 || ~pl.eulers == NULL)
				{
					fused_plans_ok = false;
					break;
				}
			}
			if (!fused_plans_ok) break;
			const size_t c_idx = tomo_fused_classes.size();
			tomo_fused_classes.push_back(TomoFusedClassInfo{iclass, iproj, onum0, aw_scan, c_idx});
			aw_scan += (size_t)onum0 * (size_t)translation_num;
		}
		if (fused_plans_ok && !tomo_fused_classes.empty() && aw_scan == allWeights_size)
		{
			const i93act::List *al = i93act::coarseList(
					op.local_Minvsigma2.data, (size_t)image_size, (size_t)op.local_Minvsigma2.xdim);
			if (al != nullptr && al->d != nullptr && al->n > 0 && (unsigned long)al->n < image_size)
			{
				tomo_fused_act = al->d;
				tomo_fused_P = al->n;
			}
			const size_t kTomoFusedVramCap = 64ULL << 20;
			const size_t fixed_bytes =
					((size_t)tomo_fused_P * 2ULL + 16ULL) * sizeof(XFLOAT) +
					tomo_fused_classes.size() * (size_t)sp.nr_images * sizeof(uintptr_t);
			const size_t bytes_per_tilt =
					((size_t)image_size * 3ULL +
					 (size_t)tomo_fused_P * ((size_t)translation_num * 2ULL + 1ULL) +
					 (size_t)translation_num * 2ULL) * sizeof(XFLOAT);
			if (fixed_bytes < kTomoFusedVramCap && bytes_per_tilt > 0)
			{
				size_t max_t = (kTomoFusedVramCap - fixed_bytes) / bytes_per_tilt;
				if (max_t > 65535ULL) max_t = 65535ULL;
				if (max_t > (size_t)sp.nr_images) max_t = (size_t)sp.nr_images;
				if (max_t >= 2ULL)
				{
					use_tomo_fused_d2c = true;
					tomo_fused_T_chunk = (unsigned long)max_t;
					for (unsigned long t = 0; t < sp.nr_images; t++)
						tomo_fused_total_xi2 += 0.5 * (double)op.highres_Xi2_img[t];
					if (tomoRefineOptMode() == 2)
					{
						static std::atomic<unsigned long long> fused_chk_ctr{0};
						tomo_fused_chk_id = fused_chk_ctr.fetch_add(1, std::memory_order_relaxed) + 1ULL;
						do_tomo_fused_self_check =
								(tomo_fused_chk_id <= 8ULL) ||
								((tomo_fused_chk_id & (tomo_fused_chk_id - 1ULL)) == 0ULL) ||
								((tomo_fused_chk_id % 64ULL) == 0ULL);
					}
				}
			}
		}
	}
	const bool skip_serial_coarse_loop = (use_tomo_fused_d2c && !do_tomo_fused_self_check);
#else
	const bool tomo_s10_nohost_coarse = false;
	const bool tomo_batch_trans_coarse = false;
	const bool skip_serial_coarse_loop = false;
#endif

	AccPtr<XFLOAT> allWeights = ptrFactory.make<XFLOAT>(allWeights_size);

	if (!use_layered_2d_multiclass || layered_2d_for_d10)
	{
#ifdef _SYCL_ENABLED
		allWeights.setStreamAccType(devAcc);
 #ifdef USE_ONEDPL
		allWeights.accAlloc();
 #else
		allWeights.allAlloc();
 #endif
#else
		allWeights.accAlloc();
#endif
		if (!layered_2d_for_d10)
		{
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (skip_serial_coarse_loop)
				deviceInitValue<XFLOAT>(allWeights, (XFLOAT)tomo_fused_total_xi2);
			else
#endif
				deviceInitValue<XFLOAT>(allWeights, 0);  // Make sure entire array initialized
		}
	}

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	auto runTomoFusedCoarse = [&](AccPtr<XFLOAT> &dstWeights, bool do_map_to_mweight)
	{
		const unsigned long T_chunk = tomo_fused_T_chunk;
		const size_t P_act = (size_t)tomo_fused_P;
		const size_t T_tr = (size_t)translation_num;
		const XFLOAT scale_correction = baseMLO->do_scale_correction ? baseMLO->mymodel.scale_correction[group_id] : (XFLOAT)1.0;

		AccPtr<XFLOAT> fimg_batch = ptrFactory.make<XFLOAT>((size_t)T_chunk * (size_t)image_size * 2ULL);
		AccPtr<XFLOAT> corr_batch = ptrFactory.make<XFLOAT>((size_t)T_chunk * (size_t)image_size);
		fimg_batch.deviceAlloc();
		corr_batch.deviceAlloc();

		const size_t img_t_floats = (size_t)T_chunk * P_act * T_tr * 2ULL;
		const size_t pxy_off = (img_t_floats + 3ULL) & ~size_t(3ULL);
		const size_t fp_off = (pxy_off + P_act * 2ULL + 3ULL) & ~size_t(3ULL);
		const size_t prep_floats = fp_off + (size_t)T_chunk * P_act;
		AccPtr<XFLOAT> prep_buf = ptrFactory.make<XFLOAT>(prep_floats);
		prep_buf.deviceAlloc();

		float2 *img_t_ptr = reinterpret_cast<float2 *>(~prep_buf);
		float2 *pxy_ptr = reinterpret_cast<float2 *>(~prep_buf + pxy_off);
		float *fp_ptr = ~prep_buf + fp_off;

		// Upload all active classes' Euler device pointers in one single tiny H2D copy.
		const size_t n_eptr = tomo_fused_classes.size() * (size_t)sp.nr_images;
		AccPtr<uintptr_t> d_eulers_addrs = ptrFactory.make<uintptr_t>(n_eptr);
		d_eulers_addrs.allAlloc();
		for (const auto &ci : tomo_fused_classes)
		{
			const size_t row = ci.c_idx * (size_t)sp.nr_images;
			for (unsigned long t = 0; t < sp.nr_images; t++)
				d_eulers_addrs[row + (size_t)t] = reinterpret_cast<uintptr_t>(~projectorPlans[ci.iclass * sp.nr_images + t].eulers);
		}
		d_eulers_addrs.cpToDevice();

		// Precompute base 3D/2D translation offsets once, then project per tilt bit-for-bit.
		std::vector<RFLOAT> base_x(T_tr), base_y(T_tr), base_z(T_tr);
		{
			std::vector<RFLOAT> ov_tx, ov_ty, ov_tz;
			const bool do_hel = (baseMLO->do_helical_refine) && (!baseMLO->ignore_helical_symmetry);
			for (long int itrans = 0; itrans < (long int)T_tr; itrans++)
			{
				baseMLO->sampling.getTranslationsInPixel(itrans, 0, my_pixel_size, ov_tx, ov_ty, ov_tz, do_hel);
				base_x[(size_t)itrans] = ov_tx[0] + XX(op.old_offset);
				base_y[(size_t)itrans] = ov_ty[0] + YY(op.old_offset);
				base_z[(size_t)itrans] = (accMLO->shiftsIs3D ? ov_tz[0] : (RFLOAT)0.) + ZZ(op.old_offset);
			}
		}

		const bool upload_all_trans = ((size_t)sp.nr_images * T_tr * 2ULL * sizeof(XFLOAT) <= (16ULL << 20));
		AccPtr<XFLOAT> trans_batch = ptrFactory.make<XFLOAT>((upload_all_trans ? (size_t)sp.nr_images : (size_t)T_chunk) * T_tr * 2ULL);
		trans_batch.allAlloc();
		const double full_size_d = (double)baseMLO->image_full_size[optics_group];
		auto fillAndUploadTrans = [&](unsigned long t_start, unsigned long t_count)
		{
			for (unsigned long t_rel = 0; t_rel < t_count; t_rel++)
			{
				const unsigned long t_img = t_start + t_rel;
				const size_t t_base = (size_t)t_rel * T_tr * 2ULL;
				for (size_t itrans = 0; itrans < T_tr; itrans++)
				{
					RFLOAT xshift = base_x[itrans];
					RFLOAT yshift = base_y[itrans];
					RFLOAT zshift = base_z[itrans];
					baseMLO->mydata.getTranslationInTiltSeries(op.part_id, t_img, xshift, yshift, zshift, xshift, yshift, zshift);
					trans_batch[t_base + itrans] = (XFLOAT)(-2 * PI * xshift / full_size_d);
					trans_batch[t_base + T_tr + itrans] = (XFLOAT)(-2 * PI * yshift / full_size_d);
				}
			}
			trans_batch.cpToDevice();
		};
		if (upload_all_trans)
			fillAndUploadTrans(0, sp.nr_images);

		const unsigned n_cstreams = (unsigned)accMLO->classStreams.size();
		const int imgX = (int)op.local_Minvsigma2.xdim;
		const int imgY = (int)op.local_Minvsigma2.ydim;
		const int maxR = imgX - 1;

		for (unsigned long t0 = 0; t0 < sp.nr_images; t0 += T_chunk)
		{
			const unsigned long t_cur_ul = std::min<unsigned long>(T_chunk, sp.nr_images - t0);
			const int T_cur = (int)t_cur_ul;
			const bool is_last_chunk = (t0 + t_cur_ul == sp.nr_images);

			if (!upload_all_trans)
			{
				if (t0 > 0)
					DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
				fillAndUploadTrans(t0, t_cur_ul);
			}
			const XFLOAT *d_trans_cur = upload_all_trans ? (~trans_batch + (size_t)t0 * T_tr * 2ULL) : ~trans_batch;

			tomoS10PassLaunchBatched(
					baseMLO, accMLO, op, t0, T_cur, ts10_minv_coarse,
					fimg_batch, corr_batch, image_size,
					exp_current_image_size_coarse, group_id, scale_correction);

			cudaError_t prep_err = tomo_d2c_fused::launchPrepMultitilt(
					d_trans_cur, ~fimg_batch, ~corr_batch,
					img_t_ptr, fp_ptr, pxy_ptr,
					(int)T_tr, tomo_fused_P, (int)image_size, T_cur,
					imgX, imgY, maxR, tomo_fused_act, cudaStreamPerThread);
			LAUNCH_PRIVATE_ERROR(prep_err, accMLO->errorStatus);

			DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->mainEvent, cudaStreamPerThread));
			uint32_t touched_mask = 0;

			for (const auto &ci : tomo_fused_classes)
			{
				const unsigned sidx = (unsigned)(ci.iclass % n_cstreams);
				if (!(touched_mask & (1u << sidx)))
				{
					DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(accMLO->classStreams[sidx], accMLO->mainEvent, 0));
					touched_mask |= (1u << sidx);
				}
				AccProjectorKernel projKernel = AccProjectorKernel::makeKernel(
						accMLO->bundle->projectors[ci.iproj],
						op.local_Minvsigma2.xdim,
						op.local_Minvsigma2.ydim,
						op.local_Minvsigma2.zdim,
						op.local_Minvsigma2.xdim - 1);

				cudaError_t d2c_err = tomo_d2c_fused::launchDiff2CoarseMultitilt(
						projKernel,
						~d_eulers_addrs + ci.c_idx * (size_t)sp.nr_images + (size_t)t0,
						img_t_ptr, fp_ptr, pxy_ptr,
						&(~dstWeights)[ci.aw_pos],
						(int)ci.onum, (int)T_tr, tomo_fused_P, T_cur,
						accMLO->classStreams[sidx]);
				LAUNCH_PRIVATE_ERROR(d2c_err, accMLO->errorStatus);

				if (is_last_chunk && do_map_to_mweight)
				{
					mapAllWeightsToMweights(
							~projectorPlans[ci.iclass * sp.nr_images + (sp.nr_images - 1)].iorientclasses,
							&(~dstWeights)[ci.aw_pos],
							&(~Mweight)[0],
							ci.onum,
							translation_num,
							accMLO->classStreams[sidx]);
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
		}
	};

	if (skip_serial_coarse_loop)
	{
		const bool d10_defer_map_fused = (d10_out != nullptr && !use_layered_2d_multiclass && !use_pps_coarse && !do_CC);
		runTomoFusedCoarse(allWeights, !d10_defer_map_fused);
	}
#endif

	if (!skip_serial_coarse_loop)
	{
	AccPtr<XFLOAT> Fimg_ = ptrFactory.make<XFLOAT>((size_t)image_size*2);
	AccPtr<XFLOAT> trans_xyz = ptrFactory.make<XFLOAT>(tomo_batch_trans_coarse ? ((size_t)sp.nr_images * (size_t)translation_num * 3) : ((size_t)translation_num*3));
	AccPtr<XFLOAT> corr_img = ptrFactory.make<XFLOAT>((size_t)image_size);

#ifdef _SYCL_ENABLED
	Fimg_.setStreamAccType(devAcc);
	trans_xyz.setStreamAccType(devAcc);
	corr_img.setStreamAccType(devAcc);
#endif
	if (tomo_s10_nohost_coarse)
	{
		Fimg_.deviceAlloc();
		corr_img.deviceAlloc();
	}
	else
	{
		Fimg_.allAlloc();
		corr_img.allAlloc();
	}
	trans_xyz.allAlloc();

	if (tomo_batch_trans_coarse)
	{
		std::vector<RFLOAT> ov_tx, ov_ty, ov_tz;
		const double inv_box_rad = -2.0 * PI / (double)baseMLO->image_full_size[optics_group];
		for (unsigned long t_img = 0; t_img < sp.nr_images; t_img++)
		{
			const size_t t_base = (size_t)t_img * (size_t)translation_num * 3;
			for (long int itrans = 0; itrans < (long int)translation_num; itrans++)
			{
				baseMLO->sampling.getTranslationsInPixel(itrans, 0, my_pixel_size, ov_tx, ov_ty, ov_tz,
						(baseMLO->do_helical_refine) && (!baseMLO->ignore_helical_symmetry));
				RFLOAT xshift = ov_tx[0] + XX(op.old_offset);
				RFLOAT yshift = ov_ty[0] + YY(op.old_offset);
				RFLOAT zshift = (accMLO->shiftsIs3D ? ov_tz[0] : (RFLOAT)0.) + ZZ(op.old_offset);
				baseMLO->mydata.getTranslationInTiltSeries(op.part_id, t_img, xshift, yshift, zshift, xshift, yshift, zshift);
				trans_xyz[t_base + trans_x_offset + itrans] = (XFLOAT)(xshift * inv_box_rad);
				trans_xyz[t_base + trans_y_offset + itrans] = (XFLOAT)(yshift * inv_box_rad);
				trans_xyz[t_base + trans_z_offset + itrans] = (XFLOAT)(zshift * inv_box_rad);
			}
		}
		trans_xyz.cpToDevice();
	}

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	// K1/A3 register-tiled coarse diff2 scratch: capped to min(nr_active_classes, n_cstreams) slices
	// because Neon maps class iclass to classStreams[iclass % n_cstreams] sequentially per stream.
	const size_t n_cstreams_alloc = std::max<size_t>(1, accMLO->classStreams.size());
	const size_t nr_cls_alloc = (size_t)(sp.iclass_max - sp.iclass_min + 1);
	const size_t d2c_slices = std::min(nr_cls_alloc, n_cstreams_alloc);
	size_t d2c_per_class = 0;
	AccPtr<XFLOAT> d2c_scratch = ptrFactory.make<XFLOAT>();
	XFLOAT *d2c_scratch_ptr = nullptr;
	if (!do_CC && !use_pps_coarse && !use_layered_2d_multiclass && accMLO->refIs3D && !accMLO->dataIs3D && d2c_tiled::impl() > 0)
	{
		d2c_per_class = d2c_tiled::scratchFloats(translation_num, image_size);
		if (d2c_per_class > 0 && d2c_slices > 0)
		{
			d2c_scratch.setSize(d2c_per_class * d2c_slices);
			d2c_scratch.deviceAlloc();
			d2c_scratch_ptr = ~d2c_scratch;
		}
	}
#endif

    for (unsigned long img_id = 0; img_id < sp.nr_images; img_id++)
	{

		/*====================================
				Generate Translations
		======================================*/

		CTIC(accMLO->timer,"translation_1");

		const size_t t_slice_base = tomo_batch_trans_coarse ? ((size_t)img_id * (size_t)translation_num * 3) : (size_t)0;
		if (!tomo_batch_trans_coarse)
		{
		std::vector<RFLOAT> oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;

		for (long int itrans = 0; itrans < translation_num; itrans++)
		{
			baseMLO->sampling.getTranslationsInPixel(itrans, 0, my_pixel_size, oversampled_translations_x,
					oversampled_translations_y, oversampled_translations_z,
					(baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry));

			RFLOAT xshift = 0., yshift = 0., zshift = 0.;

			xshift = oversampled_translations_x[0];
			yshift = oversampled_translations_y[0];
			if (accMLO->shiftsIs3D)
				zshift = oversampled_translations_z[0];

            if (op.is_tomo)
            {
                // op.old_offset was not yet applied for subtomos!
                // For helices: op.old_offset is in HELICAL COORDS, not CART_COORDS!
                xshift += XX(op.old_offset);
                yshift += YY(op.old_offset);
                zshift += ZZ(op.old_offset);
            }

            if ( (baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry) )
			{
				RFLOAT rot_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
				RFLOAT tilt_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
				RFLOAT psi_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata,op.metadata_offset, METADATA_PSI);
				transformCartesianAndHelicalCoords(xshift, yshift, zshift, xshift, yshift, zshift, rot_deg, tilt_deg, psi_deg,
                                                   (accMLO->shiftsIs3D) ? (3) : (2), HELICAL_TO_CART_COORDS);
			}

            if (op.is_tomo)
            {
                baseMLO->mydata.getTranslationInTiltSeries(op.part_id, img_id,
                                                           xshift, yshift, zshift,
                                                           xshift, yshift, zshift);
            }

			trans_xyz[trans_x_offset+itrans] = -2 * PI * xshift / (double)baseMLO->image_full_size[optics_group];
			trans_xyz[trans_y_offset+itrans] = -2 * PI * yshift / (double)baseMLO->image_full_size[optics_group];
			trans_xyz[trans_z_offset+itrans] = -2 * PI * zshift / (double)baseMLO->image_full_size[optics_group];
		}
		}

		XFLOAT scale_correction = baseMLO->do_scale_correction ? baseMLO->mymodel.scale_correction[group_id] : 1;

		int exp_current_image_size = exp_current_image_size_coarse;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		XFLOAT *s10minv = (!op.is_tomo && img_id == 0 && !use_pps_coarse)
				? h7s10PassMinv(accMLO, op, ptrFactory, image_size, exp_current_image_size, optics_group) : NULL;
		const bool use_ts10_c = (ts10_minv_coarse != NULL);
		const bool s10host = use_ts10_c
				? (h7s10::checking() || tomoRefineOptMode() == 2)
				: ((s10minv == NULL) || h7s10::checking());
		if (s10host)
		{
			if (op.is_tomo) tomoS10EnsureHost(op);
			else            h7s10EnsureHost(op);
		}
#else
		const bool s10host = true;
#endif
		MultidimArray<Complex > Fimg;
		if (s10host)
			windowFourierTransform(op.Fimg[img_id], Fimg, exp_current_image_size);

#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
		if (use_pps_coarse)
		{
			// Algebraic 3-buffer pre-multiplication (zero division by CTF, zero extra shared memory)
			for (unsigned long i = 0; i < image_size; i++)
			{
				const double c0 = (double)op.local_Fctf[img_id].data[i];
				const double invs2 = (double)op.local_Minvsigma2.data[i];
				const double w = c0 * invs2;
				Fimg_[img_re_offset + i] = (XFLOAT)((double)Fimg.data[i].real * w);
				Fimg_[img_im_offset + i] = (XFLOAT)((double)Fimg.data[i].imag * w);
				corr_img[i]              = (XFLOAT)(c0 * w);
			}
			trans_xyz.cpToDevice();
			Fimg_.cpToDevice();
			corr_img.cpToDevice();
			CTOC(accMLO->timer,"translation_1");
		}
		else
#endif
		{
			for (unsigned long i = 0; s10host && i < image_size; i ++)
			{
				XFLOAT pixel_correction = 1.0/scale_correction;
				if (baseMLO->do_ctf_correction && fabs(op.local_Fctf[img_id].data[i]) > 1e-8)
				{
					// if ctf[i]==0, pix_corr[i] becomes NaN.
					// However, corr_img[i]==0, so pix-diff in kernel==0.
					// This is ok since originally, pix-diff==Img.real^2 + Img.imag^2,
					// which is ori-indep, and we subtract min_diff form ALL orients.

					if (baseMLO->refs_are_ctf_corrected)
					{
						pixel_correction /= op.local_Fctf[img_id].data[i];
					}
				}
				Fimg_[img_re_offset+i] = Fimg.data[i].real * pixel_correction;
				Fimg_[img_im_offset+i] = Fimg.data[i].imag * pixel_correction;
			}

			if (!tomo_batch_trans_coarse)
				trans_xyz.cpToDevice();

			CTOC(accMLO->timer,"translation_1");

			// To speed up calculation, several image-corrections are grouped into a single pixel-wise "filter", or image-correciton

			if (s10host)
			{
#ifdef _SYCL_ENABLED
			corr_img.setAccType(accCPU);
#endif
			buildCorrImage(baseMLO,op,corr_img,img_id,group_id);
#ifdef _SYCL_ENABLED
			corr_img.setAccType(accSYCL);
#endif
			}
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (use_ts10_c)
				tomoS10PassLaunch(baseMLO, accMLO, op, img_id, ts10_minv_coarse, Fimg_, corr_img, image_size,
						exp_current_image_size, group_id, scale_correction);
			else if (s10minv != NULL)
				h7s10PassLaunch(baseMLO, accMLO, op, s10minv, Fimg_, corr_img, image_size, exp_current_image_size,
						group_id, scale_correction);
			else
#endif
			{
				Fimg_.cpToDevice();
				corr_img.cpToDevice();
			}
		}

#if defined(_CUDA_ENABLED) && defined(RELION_CUDA_FLOAT2_TEX)
		if (use_layered_2d_multiclass)
		{
			const int num_active = (int)active_classes_2d.size();
			const int num_orient_blocks = (int)((shared_orient_num_2d + (unsigned long)D2C_EULERS_PER_BLOCK_2D - 1ULL) / (unsigned long)D2C_EULERS_PER_BLOCK_2D);
			const int total_blocks = num_orient_blocks * num_active;
			const int imgMaxR = op.local_Minvsigma2.xdim - 1;
			const int maxR = (accMLO->bundle->layered2DMaxR >= imgMaxR) ? imgMaxR : accMLO->bundle->layered2DMaxR;
			const XFLOAT pf = accMLO->bundle->layered2DPadFactor;
			const int maxR2_padded = (int)((XFLOAT)(maxR * maxR) * pf * pf);

			AccPtr<int> d_active_classes = ptrFactory.make<int>((size_t)num_active);
			d_active_classes.allAlloc();
			for (int i = 0; i < num_active; i++)
				d_active_classes[i] = active_classes_2d[i];
			d_active_classes.cpToDevice();

			dim3 grid_mc((unsigned)num_orient_blocks, (unsigned)num_active);
#ifndef ACC_DOUBLE_PRECISION
			if (layered_2d_for_d10)
			{
				fine2d::cuda_kernel_diff2_coarse_2d_multiclass_compact<D2C_BLOCK_SIZE_2D, D2C_EULERS_PER_BLOCK_2D, 4>
					<<<grid_mc, D2C_BLOCK_SIZE_2D, 0, cudaStreamPerThread>>>(
						~projectorPlans[base_class_2d].eulers,
						&(~trans_xyz)[trans_x_offset],
						&(~trans_xyz)[trans_y_offset],
						&(~Fimg_)[img_re_offset],
						&(~Fimg_)[img_im_offset],
						accMLO->bundle->layered2DTex,
						op.local_Minvsigma2.xdim,
						op.local_Minvsigma2.ydim,
						accMLO->bundle->layered2DInitY,
						maxR,
						maxR2_padded,
						pf,
						~corr_img,
						~allWeights,
						~d_active_classes,
						(int)shared_orient_num_2d,
						(int)translation_num,
						(int)image_size,
						(XFLOAT)(op.highres_Xi2_img[0] / 2.));
				LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
				continue;
			}
#endif
			AccPtr<XFLOAT> d_block_mins = ptrFactory.make<XFLOAT>((size_t)total_blocks);
			d_block_mins.deviceAlloc();
			AccPtr<XFLOAT> d_min_out = ptrFactory.make<XFLOAT>(1);
			d_min_out.allAlloc();

			cuda_kernel_diff2_coarse_2d_multiclass<D2C_BLOCK_SIZE_2D, D2C_EULERS_PER_BLOCK_2D, 4>
				<<<grid_mc, D2C_BLOCK_SIZE_2D, 0, cudaStreamPerThread>>>(
					~projectorPlans[base_class_2d].eulers,
					&(~trans_xyz)[trans_x_offset],
					&(~trans_xyz)[trans_y_offset],
					&(~Fimg_)[img_re_offset],
					&(~Fimg_)[img_im_offset],
					accMLO->bundle->layered2DTex,
					op.local_Minvsigma2.xdim,
					op.local_Minvsigma2.ydim,
					accMLO->bundle->layered2DInitY,
					maxR,
					maxR2_padded,
					pf,
					~corr_img,
					&(~Mweight)[0],
					~d_block_mins,
					~d_active_classes,
					~projectorPlans[base_class_2d].iorientclasses,
					base_class_2d,
					sp.nr_dir * sp.nr_psi,
					(int)shared_orient_num_2d,
					(int)translation_num,
					(int)image_size,
					(XFLOAT)(op.highres_Xi2_img[0] / 2.));
			LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

			cuda_kernel_reduce_min_1block<XFLOAT><<<1, 256, 0, cudaStreamPerThread>>>(
					~d_block_mins, ~d_min_out, total_blocks);
			LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);

			d_min_out.cpToHost();
			DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
			op.min_diff2 = (RFLOAT)d_min_out[0];
			continue;
		}
#endif

        // do_CC does not seem Xi2 in the input allWeights!
        // Under deep joint PPS coarse pass, skip highres_Xi2 addition to avoid FP32 cancellation.
        if (!do_CC && !use_pps_coarse)
        {
            AccUtilities::add<XFLOAT>(
                BLOCK_SIZE,
                allWeights.getStream(),
                (XFLOAT*)~allWeights,
                (XFLOAT) (op.highres_Xi2_img[img_id] / 2.),
                allWeights.getSize()
            );
        }

	#ifdef _HIP_ENABLED
		for (int exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
			DEBUG_HANDLE_ERROR(hipStreamSynchronize(accMLO->classStreams[exp_iclass]));
		DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
    #elif _CUDA_ENABLED
		// GPU-side event dependency: capped classStreams wait on uploads/init on cudaStreamPerThread without host stall
		DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->mainEvent, cudaStreamPerThread));
		const unsigned n_cstreams = (unsigned)accMLO->classStreams.size();
		uint16_t touched_mask = 0;
	#elif _SYCL_ENABLED
		if (accMLO->useStream())
			for (int exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
				(accMLO->classStreams[exp_iclass])->waitAll();
		devAcc->waitAll();
    #endif

		// I93-P1: active pixels of this pass (Minvsigma2 != 0) for the tiled 2D coarse kernel
		// and I93-P1-3D active-voxel sphere compaction for Mode B (dataIs3D == true)
		const unsigned *d2c_act = nullptr;
		int d2c_act_n = 0;
#ifdef _CUDA_ENABLED
		if (accMLO->dataIs3D && !do_CC && tomoRefineOptMode() > 0)
		{
			const tomo3dact::List *al3 = tomo3dact::minvList(
				op.local_Minvsigma2.data, (size_t)image_size,
				(int)op.local_Minvsigma2.xdim, (int)op.local_Minvsigma2.ydim, (int)op.local_Minvsigma2.zdim);
			if (al3 != nullptr)
			{
				d2c_act = al3->d;
				d2c_act_n = al3->n;
			}
		}
#ifndef ACC_DOUBLE_PRECISION
		else if (d2c_scratch_ptr != nullptr)
		{
			const i93act::List *al = i93act::coarseList(op.local_Minvsigma2.data, (size_t) image_size,
					(size_t) op.local_Minvsigma2.xdim);
			if (al != nullptr)
			{
				d2c_act = al->d;
				d2c_act_n = al->n;
			}
		}
#endif
#endif

		for (unsigned long iclass = sp.iclass_min, allWeights_pos=0; iclass <= sp.iclass_max; iclass++)
		{
			int iproj;
			if (baseMLO->mymodel.nr_bodies > 1) iproj = ibody;
			else                                iproj = iclass;

			if ( projectorPlans[iclass*sp.nr_images + img_id].orientation_num > 0 )
			{
#ifdef _CUDA_ENABLED
				const unsigned sidx = (unsigned)(iclass % n_cstreams);
				if (!(touched_mask & (1u << sidx)))
				{
					DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(accMLO->classStreams[sidx], accMLO->mainEvent, 0));
					touched_mask |= (uint16_t)(1u << sidx);
				}
#else
				const unsigned sidx = (unsigned)iclass;
#endif
				AccProjectorKernel projKernel = AccProjectorKernel::makeKernel(
						accMLO->bundle->projectors[iproj],
						op.local_Minvsigma2.xdim,
						op.local_Minvsigma2.ydim,
						op.local_Minvsigma2.zdim,
						op.local_Minvsigma2.xdim-1);

#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
                if (use_pps_coarse)
                {
                    runDiff2KernelCoarsePpsExp(
                        projKernel,
                        &(~trans_xyz)[trans_x_offset],
                        &(~trans_xyz)[trans_y_offset],
                        ~corr_img,
                        &(~Fimg_)[img_re_offset],
                        &(~Fimg_)[img_im_offset],
                        ~projectorPlans[iclass*sp.nr_images + img_id].eulers,
                        &(~allWeights)[allWeights_pos],
                        projectorPlans[iclass*sp.nr_images + img_id].orientation_num,
                        translation_num,
                        image_size,
                        (double)baseMLO->per_particle_scale_min,
                        (double)baseMLO->per_particle_scale_max,
                        (baseMLO->per_particle_scale_prior > 0.) ? (double)baseMLO->per_particle_scale_prior : 0.0,
                        baseMLO->do_pps_exp_laplace,
                        accMLO->classStreams[sidx]);
                }
                else
#endif
                runDiff2KernelCoarse(
						projKernel,
						&(~trans_xyz)[t_slice_base + trans_x_offset], //~trans_x,
						&(~trans_xyz)[t_slice_base + trans_y_offset], //~trans_y,
						&(~trans_xyz)[t_slice_base + trans_z_offset], //~trans_z,
						~corr_img,
						&(~Fimg_)[img_re_offset], //~Fimg_real,
						&(~Fimg_)[img_im_offset], //~Fimg_imag,
						~projectorPlans[iclass*sp.nr_images + img_id].eulers,
						&(~allWeights)[allWeights_pos],
						(XFLOAT) op.local_sqrtXi2[img_id],
						projectorPlans[iclass*sp.nr_images + img_id].orientation_num,
						translation_num,
						image_size,
						accMLO->classStreams[sidx],
						do_CC,
						accMLO->dataIs3D
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
						, d2c_scratch_ptr ? d2c_scratch_ptr + d2c_per_class * ((nr_cls_alloc < n_cstreams_alloc) ? (size_t)(iclass - sp.iclass_min) : (size_t)sidx) : nullptr
						, d2c_act, d2c_act_n
#elif defined(_CUDA_ENABLED)
						, nullptr, d2c_act, d2c_act_n
#endif
						);
#if !defined(_SYCL_ENABLED) || defined(USE_ONEDPL)
				bool d10_defer_map = false;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
				d10_defer_map = (d10_out != nullptr && !use_layered_2d_multiclass && !use_pps_coarse && !do_CC);
#endif
				if (img_id == sp.nr_images - 1 && !d10_defer_map)
                    mapAllWeightsToMweights(
						~projectorPlans[iclass*sp.nr_images + img_id].iorientclasses,
						&(~allWeights)[allWeights_pos],
						&(~Mweight)[0],
						projectorPlans[iclass*sp.nr_images + img_id].orientation_num,
						translation_num,
						accMLO->classStreams[sidx]
						);
#endif
				/*====================================
				    	   Retrieve Results
				======================================*/
				allWeights_pos += projectorPlans[iclass*sp.nr_images + img_id].orientation_num*translation_num;
            }


		} // end loop iclass

	#ifdef _HIP_ENABLED
        for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
			DEBUG_HANDLE_ERROR(hipStreamSynchronize(accMLO->classStreams[exp_iclass]));
		DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread)); // does not appear to be NEEDED FOR NON-BLOCKING CLASS STREAMS in tests, but should be to sync against classStreams
    #elif _CUDA_ENABLED
		for (unsigned s = 0; s < n_cstreams; s++)
		{
			if (touched_mask & (1u << s))
			{
				DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->classEvents[s], accMLO->classStreams[s]));
				DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(cudaStreamPerThread, accMLO->classEvents[s], 0));
			}
		}
		// For multi-image tomo particles, wait before next img_id overwrites host staging buffers
		// (elided when tomo_batch_trans_coarse + device-resident TomoS10Data eliminate all per-tilt host staging)
		if (img_id + 1 < sp.nr_images && !tomo_batch_trans_coarse)
			DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
	#elif _SYCL_ENABLED
		if (accMLO->useStream())
			for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
				(accMLO->classStreams[exp_iclass])->waitAll();
	 #ifdef USE_ONEDPL
		devAcc->waitAll();
	 #else
		allWeights.cpToHost();
		allWeights.streamSync();

		for (unsigned long iclass = sp.iclass_min, allWeights_pos = 0; iclass <= sp.iclass_max; iclass++)
		{
			if ( projectorPlans[iclass*sp.nr_images + img_id].orientation_num > 0 && img_id == sp.nr_images - 1)
			{
				mapAllWeightsToMweights(
					~projectorPlans[iclass*sp.nr_images + img_id].iorientclasses,
					&allWeights[allWeights_pos],
					&(~Mweight)[0],
					projectorPlans[iclass*sp.nr_images + img_id].orientation_num,
					translation_num,
					accMLO->classStreams[iclass]
					);
				allWeights_pos += projectorPlans[iclass*sp.nr_images + img_id].orientation_num*translation_num;
			}
		}
	 #endif
	#endif

	} // end loop img_id
	} // end if (!skip_serial_coarse_loop)

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	if (do_tomo_fused_self_check)
	{
		AccPtr<XFLOAT> allWeights_fused = ptrFactory.make<XFLOAT>(allWeights_size);
		allWeights_fused.accAlloc();
		deviceInitValue<XFLOAT>(allWeights_fused, (XFLOAT)tomo_fused_total_xi2);
		runTomoFusedCoarse(allWeights_fused, false);

		std::vector<XFLOAT> h_ref(allWeights_size), h_fused(allWeights_size);
		HANDLE_ERROR(cudaMemcpyAsync(h_ref.data(), ~allWeights, allWeights_size * sizeof(XFLOAT), cudaMemcpyDeviceToHost, cudaStreamPerThread));
		HANDLE_ERROR(cudaMemcpyAsync(h_fused.data(), ~allWeights_fused, allWeights_size * sizeof(XFLOAT), cudaMemcpyDeviceToHost, cudaStreamPerThread));
		HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));

		double max_abs = 0.0, max_rel = 0.0;
		const double tol = (sizeof(XFLOAT) == sizeof(double)) ? 1e-11 : 1e-5;
		for (size_t i = 0; i < allWeights_size; i++)
		{
			const double vr = (double)h_ref[i];
			const double vf = (double)h_fused[i];
			if (!std::isfinite(vr) || !std::isfinite(vf))
			{
				REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 [TOMO_D2C_FUSED_CHECK] non-finite value at idx=" +
				             std::to_string(i) + " ref=" + std::to_string(vr) + " fused=" + std::to_string(vf));
			}
			const double ad = std::fabs(vf - vr);
			const double rel = ad / std::max(1.0, std::fabs(vr));
			if (ad > max_abs) max_abs = ad;
			if (rel > max_rel) max_rel = rel;
		}
		std::fprintf(stderr,
				"[TOMO_D2C_FUSED_CHECK] part=%ld chk=%llu tilts=%lu T_chunk=%lu n=%zu max_abs=%.3e max_rel=%.3e %s\n",
				(long)op.part_id, tomo_fused_chk_id, sp.nr_images, tomo_fused_T_chunk, allWeights_size,
				max_abs, max_rel, (max_rel <= tol) ? "PASS" : "FAIL");
		std::fflush(stderr);
		if (max_rel > tol)
		{
			REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 [TOMO_D2C_FUSED_CHECK] mismatch vs serial coarse diff2: max_rel=" +
			             std::to_string(max_rel) + " tol=" + std::to_string(tol));
		}
	}
#endif

#if defined(_SYCL_ENABLED) && ! defined(USE_ONEDPL)
	allWeights.setAccType(accCPU);
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	if (d10_out != nullptr && (!use_layered_2d_multiclass || layered_2d_for_d10) && !use_pps_coarse && !do_CC)
	{
		std::vector<d10cand::ClassSlice> d10_slices;
		size_t aw_pos = 0;
		for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
		{
			const size_t onum = projectorPlans[iclass * sp.nr_images + 0].orientation_num;
			if (onum > 0)
			{
				d10_slices.push_back({
					~projectorPlans[iclass * sp.nr_images + 0].iorientclasses,
					&(~allWeights)[aw_pos],
					onum,
					(uint32_t)iclass
				});
				aw_pos += onum * translation_num;
			}
		}
		AccPtr<XFLOAT> d10_pdf_ori, d10_pdf_off;
		AccPtr<bool>   d10_pdf_ori_z, d10_pdf_off_z;
		d10BuildCoarsePriors(op, sp, baseMLO, accMLO, ptrFactory, d10_pdf_ori, d10_pdf_ori_z, d10_pdf_off, d10_pdf_off_z, ibody);
		*d10_out = d10cand::runCoarseSparse(
			d10_slices, (size_t)sp.nr_dir, (size_t)sp.nr_psi, (size_t)sp.nr_trans,
			(uint32_t)sp.iclass_min, d10_pdf_ori, d10_pdf_ori_z, d10_pdf_off, d10_pdf_off_z,
			(double)baseMLO->adaptive_fraction, baseMLO->maximum_significants, ptrFactory);
		const bool d10_self_chk = (d10cand::mode() == 2) ||
		                          (baseMLO->mymodel.ref_dim == 2 && d10_2d::checking()) ||
		                          (baseMLO->mymodel.nr_bodies > 1 && getMultibodyGpuOptMode() == 2) ||
		                          ((op.is_tomo || accMLO->dataIs3D) && tomoRefineOptMode() == 2);
		if (d10_out->ok && !d10_self_chk)
		{
			op.min_diff2 = (RFLOAT)d10_out->min_diff2;
#ifdef TIMING
			if (op.part_id == baseMLO->exp_my_first_part_id)
				baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF1);
#endif
			return;
		}
		// Fallback to dense Mweight (overflow, tail-mass guard, or mode==2 self-check)
		if (Mweight.getDevicePtr() == nullptr)
		{
			const unsigned long weightsPerPart = baseMLO->mymodel.nr_classes * sp.nr_dir * sp.nr_psi * sp.nr_trans * sp.nr_oversampled_rot * sp.nr_oversampled_trans;
			Mweight.setSize(weightsPerPart);
			Mweight.deviceAlloc();
			deviceInitValue<XFLOAT>(Mweight, std::numeric_limits<XFLOAT>::lowest());
		}
		size_t map_pos = 0;
		for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
		{
			const size_t onum = projectorPlans[iclass * sp.nr_images + 0].orientation_num;
			if (onum > 0)
			{
				mapAllWeightsToMweights(
					~projectorPlans[iclass * sp.nr_images + 0].iorientclasses,
					&(~allWeights)[map_pos],
					&(~Mweight)[0],
					onum,
					translation_num,
					cudaStreamPerThread);
				map_pos += onum * translation_num;
			}
		}
	}
#endif
	if (!use_layered_2d_multiclass || layered_2d_for_d10)
		op.min_diff2 = AccUtilities::getMinOnDevice<XFLOAT>(allWeights);
    //std::cerr << " min_diff2 coarse= " << op.min_diff2 << std::endl;

#ifdef TIMING
	if (op.part_id == baseMLO->exp_my_first_part_id)
		baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF1);
#endif
}

// ----------------------------------------------------------------------------
// -------------------- getAllSquaredDifferencesFine --------------------------
// ----------------------------------------------------------------------------
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
struct PpsFineBuffers
{
	AccPtr<XFLOAT> d_pps_xa;
	AccPtr<XFLOAT> d_pps_aa;
	double pps_XX_fine;
	bool active;

	PpsFineBuffers(AccPtrFactory &pf)
		: d_pps_xa(pf.make<XFLOAT>()),
		  d_pps_aa(pf.make<XFLOAT>()),
		  pps_XX_fine(0.0),
		  active(false)
	{}
};
#endif

template <class MlClass>
void getAllSquaredDifferencesFine(
		unsigned exp_ipass,
	OptimisationParamters &op,
	SamplingParameters &sp,
	MlOptimiser *baseMLO,
	MlClass *accMLO,
	IndexedDataArray &FinePassWeights,
	std::vector< IndexedDataArrayMask > &FPCMasks,
	ProjectionParams &FineProjectionData,
	AccPtrFactory ptrFactory,
	int ibody,
	AccPtrBundle *savedAllEulers = NULL,
	std::vector<size_t> *savedEulerOffsets = NULL,
	bool *haveSavedEulers = NULL
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
	, PpsFineBuffers *ppsFineBufs = NULL
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	, const std::vector<d10cand::CandPair> *d10_sig_pairs = nullptr
	, bool skip_min_diff2_sync = false
#endif
	)
{
#ifdef TIMING
	if (op.part_id == baseMLO->exp_my_first_part_id)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2);
#endif

    // Make sure entire array initialized, as loop over img_id now sums to old value...
    deviceInitValue<XFLOAT>(FinePassWeights.weights, 0);
#ifndef _CUDA_ENABLED
	FinePassWeights.weights.streamSync();
#endif

    CUSTOM_ALLOCATOR_REGION_NAME("DIFF_FINE");
	CTIC(accMLO->timer,"diff_pre_gpu");

	CTIC(accMLO->timer,"precalculateShiftedImagesCtfsAndInvSigma2s");
	int optics_group_fpre = baseMLO->mydata.getOpticsGroup(op.part_id);
	bool do_CC_fpre = (baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc;
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
	const bool use_pps_fine_pre = (ppsFineBufs != NULL && ppsFineBufs->active);
#else
	const bool use_pps_fine_pre = false;
#endif
	bool skipped_precalc_fine = false;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	{
		TomoS10Data *ts10_fpre = tomoS10Get(op);
		const int pass_sz_fpre = (baseMLO->strict_highres_exp > 0.)
			? baseMLO->image_coarse_size[optics_group_fpre] : baseMLO->image_current_size[optics_group_fpre];
		if (ts10_fpre != nullptr && ts10_fpre->ready() && !do_CC_fpre && !use_pps_fine_pre && YSIZE(op.FstMulti) <= 1 &&
		    !h7s10::checking() && tomoRefineOptMode() == 1 &&
		    pass_sz_fpre <= ts10_fpre->cy && (pass_sz_fpre / 2 + 1) <= ts10_fpre->cx)
		{
			tomoFillLocalMinvsigma2(baseMLO, op, sp, optics_group_fpre, pass_sz_fpre);
			skipped_precalc_fine = true;
		}
		else if (ts10_fpre != nullptr && (!ts10_fpre->hostValid || !ts10_fpre->ctfHostValid))
		{
			tomoS10EnsureHost(op);
		}
	}
#endif
	if (!skipped_precalc_fine)
	{
		std::vector<MultidimArray<Complex > > dummy;
		std::vector<std::vector<MultidimArray<Complex > > > dummy2;
		MultidimArray<RFLOAT> dummyRF;
		baseMLO->precalculateShiftedImagesCtfsAndInvSigma2s(false, false, op.part_id, sp.current_oversampling, op.metadata_offset, // inserted SHWS 12112015
				sp.itrans_min, sp.itrans_max, op.Fimg, dummy, op.Fctf, op.old_offset, dummy2, dummy2,
				op.local_Fctf, op.local_sqrtXi2, op.local_Minvsigma2, op.FstMulti, dummyRF);
	}
	CTOC(accMLO->timer,"precalculateShiftedImagesCtfsAndInvSigma2s");


	CTOC(accMLO->timer,"diff_pre_gpu");

#ifdef _SYCL_ENABLED
	deviceStream_t devAcc = accMLO->getSyclDevice();
#endif
	/*=======================================================================================
										  Particle Iteration
	=========================================================================================*/
    unsigned long newDataSize(0);

    long int group_id = baseMLO->mydata.getGroupId(op.part_id);
    RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(op.part_id);
    int optics_group = baseMLO->mydata.getOpticsGroup(op.part_id);
    unsigned long image_size = op.local_Minvsigma2.nzyxdim;
	long unsigned translation_num((sp.itrans_max - sp.itrans_min + 1) * sp.nr_oversampled_trans);
	// here we introduce offsets for the trans_ and img_ in an array as it is more efficient to
	// copy one big array to/from GPU rather than four small arrays
	size_t trans_x_offset = 0*(size_t)translation_num;
	size_t trans_y_offset = 1*(size_t)translation_num;
	size_t trans_z_offset = 2*(size_t)translation_num;
	size_t img_re_offset = 0*(size_t)image_size;
	size_t img_im_offset = 1*(size_t)image_size;

	int exp_current_image_size_fine = (baseMLO->strict_highres_exp > 0.) ? baseMLO->image_coarse_size[optics_group] : baseMLO->image_current_size[optics_group];
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
	const bool use_pps_fine = (ppsFineBufs != NULL && ppsFineBufs->active);
#else
	const bool use_pps_fine = false;
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	TomoS10Data *ts10_fine = tomoS10Get(op);
	XFLOAT *ts10_minv_fine = (ts10_fine != nullptr && ts10_fine->ready() && !use_pps_fine && !do_CC_fpre)
			? tomoS10PassMinv(accMLO, op, ptrFactory, image_size, exp_current_image_size_fine, optics_group, 0) : NULL;
	const bool tomo_s10_nohost_fine = (ts10_minv_fine != NULL && !h7s10::checking() && tomoRefineOptMode() == 1);
	const bool tomo_batch_trans_fine = (tomo_s10_nohost_fine && sp.nr_images > 1 &&
			(size_t)sp.nr_images * (size_t)translation_num * 3 * sizeof(XFLOAT) <= (32ULL << 20));
#else
	const bool tomo_s10_nohost_fine = false;
	const bool tomo_batch_trans_fine = false;
#endif

	AccPtr<XFLOAT> Fimg_     = ptrFactory.make<XFLOAT>((size_t)image_size*2);
	AccPtr<XFLOAT> trans_xyz = ptrFactory.make<XFLOAT>(tomo_batch_trans_fine ? ((size_t)sp.nr_images * (size_t)translation_num * 3) : ((size_t)translation_num*3));
	AccPtr<XFLOAT> corr_img = ptrFactory.make<XFLOAT>((size_t)image_size);

#ifdef _SYCL_ENABLED
	Fimg_.setStreamAccType(devAcc);
	trans_xyz.setStreamAccType(devAcc);
	corr_img.setStreamAccType(devAcc);
#endif
	if (tomo_s10_nohost_fine)
	{
		Fimg_.deviceAlloc();
		corr_img.deviceAlloc();
	}
	else
	{
		Fimg_.allAlloc();
		corr_img.allAlloc();
	}
	trans_xyz.allAlloc();

	if (tomo_batch_trans_fine)
	{
		std::vector<RFLOAT> ov_tx, ov_ty, ov_tz;
		const double inv_box_rad = -2.0 * PI / (double)baseMLO->image_full_size[optics_group];
		for (unsigned long t_img = 0; t_img < sp.nr_images; t_img++)
		{
			const size_t t_base = (size_t)t_img * (size_t)translation_num * 3;
			int jj = 0;
			for (long int itrans = 0; itrans < (sp.itrans_max - sp.itrans_min + 1); itrans++)
			{
				baseMLO->sampling.getTranslationsInPixel(itrans, baseMLO->adaptive_oversampling, my_pixel_size, ov_tx, ov_ty, ov_tz,
						(baseMLO->do_helical_refine) && (!baseMLO->ignore_helical_symmetry));
				for (long int iover_trans = 0; iover_trans < (long int)ov_tx.size(); iover_trans++)
				{
					RFLOAT xshift = ov_tx[iover_trans] + XX(op.old_offset);
					RFLOAT yshift = ov_ty[iover_trans] + YY(op.old_offset);
					RFLOAT zshift = (accMLO->shiftsIs3D ? ov_tz[iover_trans] : (RFLOAT)0.) + ZZ(op.old_offset);
					baseMLO->mydata.getTranslationInTiltSeries(op.part_id, t_img, xshift, yshift, zshift, xshift, yshift, zshift);
					trans_xyz[t_base + trans_x_offset + jj] = (XFLOAT)(xshift * inv_box_rad);
					trans_xyz[t_base + trans_y_offset + jj] = (XFLOAT)(yshift * inv_box_rad);
					trans_xyz[t_base + trans_z_offset + jj] = (XFLOAT)(zshift * inv_box_rad);
					jj++;
				}
			}
		}
		trans_xyz.cpToDevice();
	}

#ifdef _CUDA_ENABLED
	static const bool fd1_top = !(std::getenv("RELION_FD1") != nullptr && std::getenv("RELION_FD1")[0] == '0');
	static const int fd3_mode_top = [] { const char *e = std::getenv("RELION_H13_FD3"); return (e && *e) ? std::atoi(e) : 1; }();
#ifndef ACC_DOUBLE_PRECISION
	const int fd2_mode_top = fd2fine::mode();
#else
	const int fd2_mode_top = 0;
#endif
	const bool tomo_reuse_jobs_fine = (op.is_tomo && sp.nr_images > 1 && tomoRefineOptMode() > 0 &&
			!use_pps_fine && !(fd1_top && fd3_mode_top == 2));
	const size_t per_img_eulers_bytes_fine = 9 * FineProjectionData.orientationNumAllClasses * sizeof(XFLOAT);
	const bool tomo_batch_eulers_fine = (tomo_batch_trans_fine && tomo_reuse_jobs_fine &&
			per_img_eulers_bytes_fine > 0 &&
			(size_t)sp.nr_images * per_img_eulers_bytes_fine <= (32ULL << 20));
	AccPtrBundle tomoAllEulersFine = ptrFactory.makeBundle();
	if (tomo_batch_eulers_fine)
	{
		tomoAllEulersFine.setSize((size_t)sp.nr_images * per_img_eulers_bytes_fine);
		tomoAllEulersFine.allAlloc();
	}
	const bool tomo_no_inter_tilt_sync_fine = (tomo_batch_trans_fine && tomo_batch_eulers_fine &&
			fd2_mode_top != 2 && fd3_mode_top != 2 && tomoRefineOptMode() == 1);
#ifndef ACC_DOUBLE_PRECISION
	std::vector<uint16_t> tomo_cached_shift_ids;
	std::vector<uint16_t> tomo_cached_orig_to_compact;
	AccPtr<uint16_t> tomo_cached_d_shift_ids = ptrFactory.make<uint16_t>();
	const unsigned *tomo_cached_d2f_act = nullptr;
	unsigned tomo_cached_d2f_act_n = (unsigned)image_size;
	unsigned tomo_cached_sl_n = 0;
	bool tomo_cached_fd2_valid = false;
#endif
#else
	const bool tomo_reuse_jobs_fine = false;
	const bool tomo_batch_eulers_fine = false;
	const bool tomo_no_inter_tilt_sync_fine = false;
#endif

    for (unsigned long img_id = 0; img_id < sp.nr_images; img_id++)
	{

		// Reset size without de-allocating: we will append everything significant within
		// the current allocation and then re-allocate the then determined (smaller) volume


		MultidimArray<Complex > Fref;
		if (!tomo_s10_nohost_fine)
			Fref.resize(op.local_Minvsigma2);

		/*====================================
				Generate Translations
		======================================*/

		CTIC(accMLO->timer,"translation_2");

		const size_t t_slice_base_f = tomo_batch_trans_fine ? ((size_t)img_id * (size_t)translation_num * 3) : (size_t)0;
		if (!tomo_batch_trans_fine)
		{
		std::vector<RFLOAT> oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;

		int j = 0;
		for (long int itrans = 0; itrans < (sp.itrans_max - sp.itrans_min + 1); itrans++)
		{
			baseMLO->sampling.getTranslationsInPixel(itrans, baseMLO->adaptive_oversampling, my_pixel_size, oversampled_translations_x,
					oversampled_translations_y, oversampled_translations_z,
					(baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry));

			for (long int iover_trans = 0; iover_trans < oversampled_translations_x.size(); iover_trans++)
			{
				RFLOAT xshift = 0., yshift = 0., zshift = 0.;

				xshift = oversampled_translations_x[iover_trans];
				yshift = oversampled_translations_y[iover_trans];
				if (accMLO->shiftsIs3D)
					zshift = oversampled_translations_z[iover_trans];

                if (op.is_tomo)
                {
                    // op.old_offset was not yet applied for subtomos!
                    // For helices: op.old_offset is in HELICAL COORDS, not CART_COORDS!
                    xshift += XX(op.old_offset);
                    yshift += YY(op.old_offset);
                    zshift += ZZ(op.old_offset);
                }

                if ( (baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry) )
				{
                    RFLOAT rot_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
					RFLOAT tilt_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
					RFLOAT psi_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
					transformCartesianAndHelicalCoords(xshift, yshift, zshift, xshift, yshift, zshift, rot_deg, tilt_deg, psi_deg,
                                                       (accMLO->shiftsIs3D) ? (3) : (2), HELICAL_TO_CART_COORDS);
				}

                if (op.is_tomo)
                {
                    baseMLO->mydata.getTranslationInTiltSeries(op.part_id, img_id,
                                                               xshift, yshift, zshift,
                                                               xshift, yshift, zshift);
                }

				trans_xyz[trans_x_offset+j] = -2 * PI * xshift / (double)baseMLO->image_full_size[optics_group];
				trans_xyz[trans_y_offset+j] = -2 * PI * yshift / (double)baseMLO->image_full_size[optics_group];
				trans_xyz[trans_z_offset+j] = -2 * PI * zshift / (double)baseMLO->image_full_size[optics_group];
				j ++;
			}
		}
		}

		XFLOAT scale_correction = baseMLO->do_scale_correction ? baseMLO->mymodel.scale_correction[group_id] : 1;

		int exp_current_image_size = exp_current_image_size_fine;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		XFLOAT *s10minv = (!op.is_tomo && img_id == 0 && !use_pps_fine)
				? h7s10PassMinv(accMLO, op, ptrFactory, image_size, exp_current_image_size, optics_group) : NULL;
		const bool use_ts10_f = (ts10_minv_fine != NULL);
		const bool s10host = use_ts10_f
				? (h7s10::checking() || tomoRefineOptMode() == 2)
				: ((s10minv == NULL) || h7s10::checking());
		if (s10host)
		{
			if (op.is_tomo) tomoS10EnsureHost(op);
			else            h7s10EnsureHost(op);
		}
#else
		const bool s10host = true;
#endif
		MultidimArray<Complex > Fimg, Fimg_nomask;
		if (s10host)
			windowFourierTransform(op.Fimg[img_id], Fimg, exp_current_image_size);

#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
		if (use_pps_fine)
		{
			double xx_fine = 0.0;
			for (unsigned long i = 0; i < image_size; i++)
			{
				const double xr = (double)Fimg.data[i].real;
				const double xi = (double)Fimg.data[i].imag;
				const double c0 = (double)op.local_Fctf[img_id].data[i];
				const double invs2 = (double)op.local_Minvsigma2.data[i];
				const double w = c0 * invs2;
				xx_fine += (xr * xr + xi * xi) * invs2;
				Fimg_[img_re_offset + i] = (XFLOAT)(xr * w);
				Fimg_[img_im_offset + i] = (XFLOAT)(xi * w);
				corr_img[i]              = (XFLOAT)(c0 * w);
			}
			ppsFineBufs->pps_XX_fine = xx_fine;
			CTOC(accMLO->timer,"translation_2");
			CTIC(accMLO->timer,"kernel_init_1");
			trans_xyz.cpToDevice();
			Fimg_.cpToDevice();
			corr_img.cpToDevice();
			CTOC(accMLO->timer,"kernel_init_1");
		}
		else
#endif
		{
			for (unsigned long i = 0; s10host && i < image_size; i ++)
			{
				XFLOAT pixel_correction = 1.0/scale_correction;
				if (baseMLO->do_ctf_correction && fabs(op.local_Fctf[img_id].data[i]) > 1e-8)
				{
					// if ctf[i]==0, pix_corr[i] becomes NaN.
					// However, corr_img[i]==0, so pix-diff in kernel==0.
					// This is ok since originally, pix-diff==Img.real^2 + Img.imag^2,
					// which is ori-indep, and we subtract min_diff form ALL orients.

					if (baseMLO->refs_are_ctf_corrected)
					{
						pixel_correction /= op.local_Fctf[img_id].data[i];
					}
				}

				Fimg_[img_re_offset+i] = Fimg.data[i].real * pixel_correction;
				Fimg_[img_im_offset+i] = Fimg.data[i].imag * pixel_correction;
			}

			CTOC(accMLO->timer,"translation_2");


			CTIC(accMLO->timer,"kernel_init_1");

			if (s10host)
			{
#ifdef _SYCL_ENABLED
			corr_img.setAccType(accCPU);
#endif
			buildCorrImage(baseMLO,op,corr_img,img_id,group_id);
#ifdef _SYCL_ENABLED
			corr_img.setAccType(accSYCL);
#endif
			}

			if (!tomo_batch_trans_fine)
				trans_xyz.cpToDevice();

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (use_ts10_f)
				tomoS10PassLaunch(baseMLO, accMLO, op, img_id, ts10_minv_fine, Fimg_, corr_img, image_size,
						exp_current_image_size, group_id, scale_correction);
			else if (s10minv != NULL)
				h7s10PassLaunch(baseMLO, accMLO, op, s10minv, Fimg_, corr_img, image_size, exp_current_image_size,
						group_id, scale_correction);
			else
#endif
			{
				Fimg_.cpToDevice();
				corr_img.cpToDevice();
			}

			CTOC(accMLO->timer,"kernel_init_1");
		}

		// FD1 + H13-S4 + H13-FD3 + Wave 2B (B2-2 fd2fine + Mode A T > 256 OOM fix & compact/chunked fd2_v2):
		// Strictly disabled when use_pps_fine is active (diff2_pps_exp requires contiguous trans_idx).
#ifdef _CUDA_ENABLED
		static const bool fd1 = !(std::getenv("RELION_FD1") != nullptr && std::getenv("RELION_FD1")[0] == '0');
		static const int fd3_mode = [] { const char *e = std::getenv("RELION_H13_FD3"); return (e && *e) ? std::atoi(e) : 1; }();
		static const int fd3_chunk_env = [] { const char *e = std::getenv("RELION_H13_FD3_CHUNK"); return (e && *e) ? std::atoi(e) : 16; }();
#ifdef ACC_DOUBLE_PRECISION
		const int fd2_mode = 0;
		const bool tomo_large_t_fd2 = false;
		const bool use_fd1 = fd1 && !use_pps_fine && accMLO->refIs3D && !accMLO->dataIs3D &&
				!((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc) &&
				!(tomoRefineOptMode() > 0 && translation_num > 256);
		const bool use_fd3 = use_fd1 && fd3_mode != 0;
		const int fd3_chunk = use_fd3 ? 16 : 0;
		const bool use_fd2_v2 = false;
#else
		const int fd2_mode = fd2fine::mode();
		const bool tomo_large_t_fd2 = (tomoRefineOptMode() > 0 && translation_num > 256 &&
				translation_num < 0xFFFEu && fd2_mode > 0 && image_size > 0 &&
				(fd3_mode != 2 || fd2_mode == 2));
		const bool use_fd1 = fd1 && !use_pps_fine && accMLO->refIs3D && !accMLO->dataIs3D &&
				!((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc) &&
				!(tomoRefineOptMode() > 0 && translation_num > 256 && !tomo_large_t_fd2);
		bool use_fd3 = use_fd1 && fd3_mode != 0;
		int fd3_chunk = use_fd3 ? (fd3_chunk_env > 16 ? 32 : 16) : 0;
		bool use_fd2_v2 = (fd2_mode > 0) && use_fd1 && (translation_num <= 256 || tomo_large_t_fd2) && image_size > 0 &&
				(fd3_mode != 2 || fd2_mode == 2);
#endif
		const bool need_legacy_shifted = use_fd1 && !tomo_large_t_fd2 &&
				(!use_fd2_v2 || fd2_mode == 2 || (use_fd3 && fd3_mode == 2));
		AccPtr<XFLOAT> shifted = ptrFactory.make<XFLOAT>(need_legacy_shifted ? (size_t)translation_num * image_size * 2 : (size_t)0);
		static const bool h13_shiftlist = !(std::getenv("RELION_H13_SHIFTLIST") != nullptr && std::getenv("RELION_H13_SHIFTLIST")[0] == '0');
		const bool use_shiftlist = need_legacy_shifted && h13_shiftlist && translation_num <= H13_SHIFT_LIST_MAX;
		if (need_legacy_shifted)
			shifted.deviceAlloc();
		if (need_legacy_shifted && !use_shiftlist)
		{
			dim3 sgrid((image_size + 127) / 128, translation_num);
			cuda_kernel_shift_images_2d<<<sgrid, 128, 0, cudaStreamPerThread>>>(
				&(~Fimg_)[img_re_offset], &(~Fimg_)[img_im_offset],
				&(~trans_xyz)[t_slice_base_f + trans_x_offset], &(~trans_xyz)[t_slice_base_f + trans_y_offset],
				~shifted, (unsigned)image_size, (unsigned)translation_num,
				(int)op.local_Minvsigma2.xdim, (int)op.local_Minvsigma2.ydim, (int)op.local_Minvsigma2.xdim - 1);
			LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
		}
		const size_t n_cls_fd3 = (size_t)(sp.iclass_max - sp.iclass_min + 1);
		std::vector< AccPtr<size_t> > fd3_ref_origin(use_fd3 && fd3_mode == 2 ? n_cls_fd3 : 0, ptrFactory.make<size_t>());
		std::vector< AccPtr<size_t> > fd3_ref_extent(use_fd3 && fd3_mode == 2 ? n_cls_fd3 : 0, ptrFactory.make<size_t>());
		std::vector< AccPtr<XFLOAT> > fd3_ref_w(use_fd3 && fd3_mode == 2 ? n_cls_fd3 : 0, ptrFactory.make<XFLOAT>());
#ifndef ACC_DOUBLE_PRECISION
		std::vector< AccPtr<XFLOAT> > fd2_v2_w(use_fd2_v2 && !tomo_large_t_fd2 && fd2_mode == 2 ? n_cls_fd3 : 0, ptrFactory.make<XFLOAT>());
		AccPtr<float2>   fd2_shifted_compact = ptrFactory.make<float2>();
		AccPtr<float2>   fd2_pxy = ptrFactory.make<float2>();
		AccPtr<float>    fd2_corr_half_act = ptrFactory.make<float>();
		AccPtr<uint16_t> fd2_shift_ids = ptrFactory.make<uint16_t>();
		const unsigned *d2f_act = nullptr;
		unsigned d2f_act_n = (unsigned)image_size;
		std::vector<uint16_t> fd2_h_shift_ids;
		std::vector<uint16_t> fd2_h_orig_to_compact;
		unsigned fd2_sl_n = 0;
#endif
#else
		const bool use_fd3 = false;
		const int fd3_chunk = 0, fd3_mode = 0;
#endif

		std::vector< AccPtr<XFLOAT> > eulers((size_t)(sp.iclass_max-sp.iclass_min+1), ptrFactory.make<XFLOAT>());

#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
		const bool saveEulersForStore = (savedAllEulers != NULL && savedEulerOffsets != NULL && haveSavedEulers != NULL &&
		                                 !op.is_tomo && sp.nr_images == 1);
#else
		const bool saveEulersForStore = false;
#endif
		AccPtrBundle localAllEulers = ptrFactory.makeBundle();
		AccPtrBundle &AllEulers = saveEulersForStore ? (*savedAllEulers)
#ifdef _CUDA_ENABLED
			: (tomo_batch_eulers_fine ? tomoAllEulersFine : localAllEulers);
#else
			: localAllEulers;
#endif
#ifdef _SYCL_ENABLED
		AllEulers.setStreamAccType(devAcc);
#endif
		if (!tomo_batch_eulers_fine)
		{
			AllEulers.setSize(9*FineProjectionData.orientationNumAllClasses*sizeof(XFLOAT));
			if (FineProjectionData.orientationNumAllClasses > 0)
				AllEulers.allAlloc();
		}
		if (saveEulersForStore)
		{
			savedEulerOffsets->assign(baseMLO->mymodel.nr_classes, 0);
			*haveSavedEulers = (FineProjectionData.orientationNumAllClasses > 0);
		}
		const size_t euler_img_base_off = tomo_batch_eulers_fine ? ((size_t)img_id * 9 * FineProjectionData.orientationNumAllClasses * sizeof(XFLOAT)) : (size_t)0;
		size_t euler_byte_offset = euler_img_base_off;

		const bool build_jobs_this_img = (!tomo_reuse_jobs_fine || img_id == 0);
		if (build_jobs_this_img)
			newDataSize = 0;

		// Precompute ihiddens / iover_transes once outside the class loop
		std::vector< long unsigned > iover_transes, ihiddens;
		if (build_jobs_this_img)
		{
			iover_transes.reserve((sp.itrans_max - sp.itrans_min + 1) * sp.nr_oversampled_trans);
			ihiddens.reserve((sp.itrans_max - sp.itrans_min + 1) * sp.nr_oversampled_trans);
			long unsigned ihidden(0);
			for (long int itrans = sp.itrans_min; itrans <= sp.itrans_max; itrans++, ihidden++)
			{
				for (long int iover_trans = 0; iover_trans < sp.nr_oversampled_trans; iover_trans++)
				{
					ihiddens.push_back(ihidden);
					iover_transes.push_back(iover_trans);
				}
			}
		}

		// Precompute MBL/MBR/mag once outside the class loop (invariant across classes)
		Matrix2D<RFLOAT> MBL, MBR;
		if (baseMLO->mymodel.nr_bodies > 1)
		{
			Matrix2D<RFLOAT> Aori;
			RFLOAT rot_ori = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
			RFLOAT tilt_ori = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
			RFLOAT psi_ori = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
			Euler_angles2matrix(rot_ori, tilt_ori, psi_ori, Aori, false);

			MBL = Aori * (baseMLO->mymodel.orient_bodies[ibody]).transpose() * baseMLO->A_rot90;
			MBR = baseMLO->mymodel.orient_bodies[ibody];
		}
		Matrix2D<RFLOAT> mag;
		if (op.is_tomo)
			mag = baseMLO->mydata.getRotationMatrix(op.part_id, img_id);
		else
			mag.initIdentity(3);
		mag = baseMLO->mydata.obsModel.applyAnisoMag(mag, optics_group);
		mag = baseMLO->mydata.obsModel.applyScaleDifference(mag, optics_group, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);
		if (!mag.isIdentity())
		{
			if (MBL.mdimx == 3 && MBL.mdimy == 3) MBL = mag * MBL;
			else MBL = mag;
		}

		for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
		{
			if (build_jobs_this_img)
				FPCMasks[exp_iclass].weightNum=0;

			if ((baseMLO->mymodel.pdf_class[exp_iclass] > 0.) && (FineProjectionData.class_entries[exp_iclass] > 0) )
			{
                const size_t class_start = FineProjectionData.class_idx[exp_iclass];
                const long unsigned orientation_num = FineProjectionData.class_entries[exp_iclass];

               if(orientation_num==0)
                    continue;

                if (build_jobs_this_img)
                {
                CTIC(accMLO->timer,"pair_list_1");
                long unsigned significant_num(0);
                long int nr_over_orient = baseMLO->sampling.oversamplingFactorOrientations(sp.current_oversampling);
                long int nr_over_trans = baseMLO->sampling.oversamplingFactorTranslations(sp.current_oversampling);
                // Prepare the mask of the weight-array for this class
                if (FPCMasks[exp_iclass].weightNum==0)
                    FPCMasks[exp_iclass].firstPos = newDataSize;

                int chunkSize(0);
                if(accMLO->dataIs3D)
                    chunkSize = D2F_CHUNK_DATA3D;
                else if(accMLO->refIs3D)
                    chunkSize = D2F_CHUNK_REF3D;
                else
                    chunkSize = D2F_CHUNK_2D;
                const int refChunkSize = chunkSize;
                if (use_fd3)
                    chunkSize = fd3_chunk;

                auto &fine_mask = FPCMasks[exp_iclass];
                auto legacy_jobs = [&]() {
                    return makeJobsForDiff2Fine(op,
                                                sp,
                                                orientation_num, translation_num,
                                                FineProjectionData,
                                                iover_transes, ihiddens,
                                                nr_over_orient, nr_over_trans,
                                                FinePassWeights,
                                                fine_mask,
                                                chunkSize,
                                                class_start,
                                                use_fd3);
                };
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                if (d10_sig_pairs != nullptr)
                {
                    significant_num = d10MakeJobsForDiff2FineSparse(
                        *d10_sig_pairs, sp, orientation_num, translation_num,
                        FineProjectionData, nr_over_orient, nr_over_trans,
                        FinePassWeights, fine_mask, chunkSize, class_start, use_fd3);
                }
                else
                {
#endif
#ifdef _CUDA_ENABLED
                // I82 (adapted from genisvalentin/relion): bitmap job emitter for nr_trans <= 64
                static const int fine_jobs_mode = [] {
                    const char *e = std::getenv("RELION_I82_FINE_JOBS");
                    return (e && *e) ? std::atoi(e) : 1;
                }();
                const bool bitmap = fine_jobs_mode > 0 &&
                        (baseMLO->mymodel.nr_bodies == 1 || getMultibodyGpuOptMode() > 0) &&
                        !op.is_tomo && !accMLO->dataIs3D && sp.nr_dir > 0 && sp.nr_psi > 0 &&
                        sp.nr_trans > 0 && sp.nr_trans <= 64 &&
                        sp.nr_trans == sp.itrans_max - sp.itrans_min + 1 &&
                        sp.nr_oversampled_trans > 0 && chunkSize > 0 &&
                        translation_num == size_t(sp.nr_trans) * sp.nr_oversampled_trans;
                if (bitmap)
                {
                    auto run_bitmap = [&]() {
                        return makeJobsForDiff2FineRuns(op, sp, orientation_num, translation_num,
                                FineProjectionData, nr_over_orient, nr_over_trans,
                                FinePassWeights, fine_mask, chunkSize, class_start, use_fd3);
                    };
                    if (fine_jobs_mode == 2)
                    {
                        const size_t n = legacy_jobs(), j = fine_mask.jobNum, start = fine_mask.firstPos;
                        if (n == 0)
                        {
                            if (run_bitmap() != 0 || fine_mask.jobNum != j)
                                REPORT_ERROR("I82 changed the empty fine-job stream");
                        }
                        else
                        {
                            size_t *idx[] = {FinePassWeights.rot_id.getHostPtr() + start,
                                    FinePassWeights.rot_idx.getHostPtr() + start,
                                    FinePassWeights.trans_idx.getHostPtr() + start,
                                    FinePassWeights.ihidden_overs.getHostPtr() + start};
                            std::vector<size_t> expected[4];
                            for (int a = 0; a < 4; ++a) expected[a].assign(idx[a], idx[a] + n);
                            const std::vector<size_t> origin(fine_mask.jobOrigin.getHostPtr(), fine_mask.jobOrigin.getHostPtr() + j);
                            const std::vector<size_t> extent(fine_mask.jobExtent.getHostPtr(), fine_mask.jobExtent.getHostPtr() + j);
                            significant_num = run_bitmap();
                            if (significant_num != n || j != fine_mask.jobNum ||
                                !std::equal(origin.begin(), origin.end(), fine_mask.jobOrigin.getHostPtr()) ||
                                !std::equal(extent.begin(), extent.end(), fine_mask.jobExtent.getHostPtr()))
                                REPORT_ERROR("I82 changed the fine-job partition");
                            for (int a = 0; a < 4; ++a)
                                if (!std::equal(expected[a].begin(), expected[a].end(), idx[a]))
                                    REPORT_ERROR("I82 changed a fine-job index stream");
                        }
                    }
                    else
                        significant_num = run_bitmap();
                }
                else
#endif
                    significant_num = legacy_jobs();
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                }
#endif
#ifdef _CUDA_ENABLED
                if (use_fd3 && fd3_mode == 2 && significant_num > 0)
                {
                    const size_t c = exp_iclass - sp.iclass_min, fp = FPCMasks[exp_iclass].firstPos;
                    std::vector<size_t> ro, rx;
                    size_t prev_r = 0, prev_t = 0; int tk = 0;
                    for (long int w = 0; w < (long int)significant_num; w++)
                    {
                        const size_t r = FinePassWeights.rot_idx[fp + w], t = FinePassWeights.trans_idx[fp + w];
                        if (w == 0 || r != prev_r || t != prev_t + 1 || tk >= refChunkSize)
                        {
                            ro.push_back((size_t)w); rx.push_back(0); tk = 0;
                        }
                        rx.back()++; tk++; prev_r = r; prev_t = t;
                    }
                    fd3_ref_origin[c].setSize(ro.size()); fd3_ref_origin[c].hostAlloc();
                    fd3_ref_extent[c].setSize(rx.size()); fd3_ref_extent[c].hostAlloc();
                    for (size_t k = 0; k < ro.size(); k++) { fd3_ref_origin[c][k] = ro[k]; fd3_ref_extent[c][k] = rx[k]; }
                    fd3_ref_origin[c].deviceAlloc(); fd3_ref_origin[c].cpToDevice();
                    fd3_ref_extent[c].deviceAlloc(); fd3_ref_extent[c].cpToDevice();
                }
#endif

                // extend size by number of significants found this class
                newDataSize += significant_num;

                FPCMasks[exp_iclass].weightNum = significant_num;
                FPCMasks[exp_iclass].lastPos = FPCMasks[exp_iclass].firstPos + significant_num;
                CTOC(accMLO->timer,"pair_list_1");

                CTIC(accMLO->timer,"IndexedArrayMemCp2");
#ifdef _SYCL_ENABLED
				FPCMasks[exp_iclass].jobOrigin.setStreamAccType(devAcc);
				FPCMasks[exp_iclass].jobExtent.setStreamAccType(devAcc);
#endif
                FPCMasks[exp_iclass].jobOrigin.freeDeviceIfSet();
				FPCMasks[exp_iclass].jobExtent.freeDeviceIfSet();
				FPCMasks[exp_iclass].jobOrigin.deviceAlloc();
				FPCMasks[exp_iclass].jobExtent.deviceAlloc();
                FPCMasks[exp_iclass].jobOrigin.cpToDevice();
                FPCMasks[exp_iclass].jobExtent.cpToDevice();
                CTOC(accMLO->timer,"IndexedArrayMemCp2");
                }

				CTIC(accMLO->timer,"generateEulerMatrices");
				const size_t euler_count = 9 * orientation_num;
				eulers[exp_iclass-sp.iclass_min].setSize(euler_count);
#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
				// Write directly into AllEulers staging buffer (eliminates per-class alloc + memcpy)
				XFLOAT *h_eulers_dst = (XFLOAT*)(AllEulers.getHostPtr() + euler_byte_offset);
				XFLOAT *d_eulers_dst = (XFLOAT*)(AllEulers.getDevicePtr() + euler_byte_offset);
				generateEulerMatrices(
						FineProjectionData,
						class_start,
						class_start + orientation_num,
						h_eulers_dst,
						true,
						MBL,
						MBR);
				eulers[exp_iclass-sp.iclass_min].setHostPtr(h_eulers_dst);
				eulers[exp_iclass-sp.iclass_min].setDevicePtr(d_eulers_dst);
				if (saveEulersForStore)
					(*savedEulerOffsets)[exp_iclass] = euler_byte_offset;
				euler_byte_offset += euler_count * sizeof(XFLOAT);
#else
				eulers[exp_iclass-sp.iclass_min].hostAlloc();
				generateEulerMatrices(
						FineProjectionData,
						class_start,
						class_start + orientation_num,
						&(eulers[exp_iclass-sp.iclass_min])[0],
						true,
						MBL,
						MBR);
#ifdef _SYCL_ENABLED
				eulers[exp_iclass-sp.iclass_min].setStreamAccType(devAcc);
#endif
				AllEulers.pack(eulers[exp_iclass-sp.iclass_min]);
#endif
				CTOC(accMLO->timer,"generateEulerMatrices");
			}
		}

#ifdef _CUDA_ENABLED
		if (use_shiftlist)
		{
			// H13-S4: shift only candidate translations referenced by any fine-pass entry of this image
			std::vector<char> need(translation_num, 0);
			for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
			{
				const size_t fp = FPCMasks[iclass].firstPos, nw = FPCMasks[iclass].weightNum;
				for (size_t w = 0; w < nw; w++)
					need[FinePassWeights.trans_idx[fp + w]] = 1;
			}
			H13ShiftList sl; sl.n = 0;
			for (unsigned t = 0; t < translation_num; t++)
				if (need[t]) sl.t[sl.n++] = (unsigned short)t;
			if (sl.n > 0)
			{
				dim3 sgrid((image_size + 127) / 128, sl.n);
				cuda_kernel_shift_images_2d_list<<<sgrid, 128, 0, cudaStreamPerThread>>>(
					&(~Fimg_)[img_re_offset], &(~Fimg_)[img_im_offset],
					&(~trans_xyz)[t_slice_base_f + trans_x_offset], &(~trans_xyz)[t_slice_base_f + trans_y_offset],
					~shifted, (unsigned)image_size, sl,
					(int)op.local_Minvsigma2.xdim, (int)op.local_Minvsigma2.ydim, (int)op.local_Minvsigma2.xdim - 1);
				LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
			}
		}
#ifndef ACC_DOUBLE_PRECISION
		const uint16_t *fd2_d_shift_ids_ptr = nullptr;
		const std::vector<uint16_t> *fd2_h_shift_ids_ptr = &fd2_h_shift_ids;
		const std::vector<uint16_t> *fd2_h_orig_to_compact_ptr = &fd2_h_orig_to_compact;
		if (use_fd2_v2 && newDataSize > 0)
		{
			if (tomo_reuse_jobs_fine && img_id > 0)
			{
				if (tomo_cached_fd2_valid && tomo_cached_sl_n > 0 && tomo_cached_d2f_act_n > 0)
				{
					d2f_act = tomo_cached_d2f_act;
					d2f_act_n = tomo_cached_d2f_act_n;
					fd2_sl_n = tomo_cached_sl_n;
					fd2_d_shift_ids_ptr = ~tomo_cached_d_shift_ids;
					fd2_h_shift_ids_ptr = &tomo_cached_shift_ids;
					fd2_h_orig_to_compact_ptr = &tomo_cached_orig_to_compact;
				}
				else
				{
					use_fd2_v2 = false;
				}
			}
			else
			{
				bool fd2_can_run = (FinePassWeights.rot_idx.getHostPtr() != nullptr &&
				                    FinePassWeights.trans_idx.getHostPtr() != nullptr &&
				                    newDataSize <= (size_t)UINT32_MAX);
				if (fd2_can_run)
				{
					for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
					{
						if (FineProjectionData.class_entries[iclass] == 0 || FPCMasks[iclass].weightNum == 0)
							continue;
						if (FineProjectionData.class_entries[iclass] > (unsigned long)UINT32_MAX ||
						    FPCMasks[iclass].jobOrigin.getHostPtr() == nullptr ||
						    FPCMasks[iclass].jobExtent.getHostPtr() == nullptr)
						{
							fd2_can_run = false;
							break;
						}
					}
				}
				if (fd2_can_run)
				{
					const i93act::List *al = i93act::coarseList(
						op.local_Minvsigma2.data, (size_t)image_size, (size_t)op.local_Minvsigma2.xdim);
					if (al != nullptr && al->d != nullptr && al->n > 0)
					{
						d2f_act = al->d;
						d2f_act_n = (unsigned)al->n;
					}
					else
					{
						d2f_act = nullptr;
						d2f_act_n = (unsigned)image_size;
					}

					if (tomo_reuse_jobs_fine)
					{
						fd2_sl_n = fd2fine::buildCompactShiftMap(
							(const unsigned long *)FinePassWeights.trans_idx.getHostPtr(),
							newDataSize,
							translation_num,
							tomo_cached_shift_ids,
							tomo_cached_orig_to_compact);
						tomo_cached_d2f_act = d2f_act;
						tomo_cached_d2f_act_n = d2f_act_n;
						tomo_cached_sl_n = fd2_sl_n;
						if (fd2_sl_n > 0 && d2f_act_n > 0)
						{
							tomo_cached_d_shift_ids.setSize((size_t)fd2_sl_n);
							tomo_cached_d_shift_ids.allAlloc();
							std::memcpy(tomo_cached_d_shift_ids.getHostPtr(), tomo_cached_shift_ids.data(), (size_t)fd2_sl_n * sizeof(uint16_t));
							tomo_cached_d_shift_ids.cpToDevice();
							fd2_d_shift_ids_ptr = ~tomo_cached_d_shift_ids;
							fd2_h_shift_ids_ptr = &tomo_cached_shift_ids;
							fd2_h_orig_to_compact_ptr = &tomo_cached_orig_to_compact;
							tomo_cached_fd2_valid = true;
						}
						else
						{
							tomo_cached_fd2_valid = false;
							use_fd2_v2 = false;
						}
					}
					else
					{
						fd2_sl_n = fd2fine::buildCompactShiftMap(
							(const unsigned long *)FinePassWeights.trans_idx.getHostPtr(),
							newDataSize,
							translation_num,
							fd2_h_shift_ids,
							fd2_h_orig_to_compact);
						if (fd2_sl_n > 0 && d2f_act_n > 0)
						{
							fd2_shift_ids.setSize((size_t)fd2_sl_n);
							fd2_shift_ids.allAlloc();
							std::memcpy(fd2_shift_ids.getHostPtr(), fd2_h_shift_ids.data(), (size_t)fd2_sl_n * sizeof(uint16_t));
							fd2_shift_ids.cpToDevice();
							fd2_d_shift_ids_ptr = ~fd2_shift_ids;
						}
						else
						{
							use_fd2_v2 = false;
						}
					}
				}
				else
				{
					use_fd2_v2 = false;
				}
			}

			if (use_fd2_v2 && fd2_sl_n > 0 && d2f_act_n > 0 && fd2_d_shift_ids_ptr != nullptr)
			{
				// Strictly bound compact shift buffer to <= H13_SHIFT_LIST_MAX (256) shifts per chunk!
				const unsigned fd2_alloc_sl = (tomo_large_t_fd2 && fd2_sl_n > (unsigned)H13_SHIFT_LIST_MAX)
					? (unsigned)H13_SHIFT_LIST_MAX : fd2_sl_n;
				fd2_shifted_compact.setSize((size_t)fd2_alloc_sl * (size_t)d2f_act_n);
				fd2_shifted_compact.deviceAlloc();
				fd2_pxy.setSize((size_t)d2f_act_n);
				fd2_pxy.deviceAlloc();
				fd2_corr_half_act.setSize((size_t)d2f_act_n);
				fd2_corr_half_act.deviceAlloc();

				cudaError_t sh_err = fd2fine::launchShiftImages2DCompactAct(
					&(~Fimg_)[img_re_offset],
					&(~Fimg_)[img_im_offset],
					&(~trans_xyz)[t_slice_base_f + trans_x_offset],
					&(~trans_xyz)[t_slice_base_f + trans_y_offset],
					fd2_d_shift_ids_ptr,
					d2f_act,
					~corr_img,
					~fd2_shifted_compact,
					~fd2_pxy,
					~fd2_corr_half_act,
					(unsigned)image_size,
					d2f_act_n,
					fd2_alloc_sl,
					(int)op.local_Minvsigma2.xdim,
					(int)op.local_Minvsigma2.ydim,
					(int)op.local_Minvsigma2.xdim - 1,
					cudaStreamPerThread);
				LAUNCH_PRIVATE_ERROR(sh_err, accMLO->errorStatus);
			}

			// If B2-2 could not engage and legacy shifted was skipped, allocate & shift now before mainEvent
			if (!use_fd2_v2 && use_fd1 && !need_legacy_shifted && !tomo_large_t_fd2)
			{
				shifted.setSize((size_t)translation_num * image_size * 2);
				shifted.deviceAlloc();
				dim3 sgrid((image_size + 127) / 128, translation_num);
				cuda_kernel_shift_images_2d<<<sgrid, 128, 0, cudaStreamPerThread>>>(
					&(~Fimg_)[img_re_offset], &(~Fimg_)[img_im_offset],
					&(~trans_xyz)[t_slice_base_f + trans_x_offset], &(~trans_xyz)[t_slice_base_f + trans_y_offset],
					~shifted, (unsigned)image_size, (unsigned)translation_num,
					(int)op.local_Minvsigma2.xdim, (int)op.local_Minvsigma2.ydim, (int)op.local_Minvsigma2.xdim - 1);
				LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
			}
			else if (!use_fd2_v2 && tomo_large_t_fd2 && use_fd3 && newDataSize > 0)
			{
				// Wave 2B P1(a) guard: fd2_v2 disabled after use_fd3 built wide (> D2F_CHUNK_REF3D) jobs
				// without allocating legacy shifted. Re-partition FPCMasks into contiguous runs <= D2F_CHUNK_REF3D
				// so stock diff2_fine<true, false, D2F_BLOCK_SIZE_REF3D, D2F_CHUNK_REF3D> is 100% in-bounds.
				if (build_jobs_this_img)
				{
					for (unsigned long ic = sp.iclass_min; ic <= sp.iclass_max; ic++)
					{
						const size_t snum = FPCMasks[ic].weightNum;
						if (FineProjectionData.class_entries[ic] == 0 || snum == 0)
							continue;
						const size_t fp = FPCMasks[ic].firstPos;
						std::vector<size_t> ro, rx;
						size_t prev_r = 0, prev_t = 0;
						int tk = 0;
						for (size_t w = 0; w < snum; w++)
						{
							const size_t r = FinePassWeights.rot_idx[fp + w];
							const size_t t = FinePassWeights.trans_idx[fp + w];
							if (w == 0 || r != prev_r || t != prev_t + 1 || tk >= D2F_CHUNK_REF3D)
							{
								ro.push_back(w);
								rx.push_back(0);
								tk = 0;
							}
							rx.back()++;
							tk++;
							prev_r = r;
							prev_t = t;
						}
						FPCMasks[ic].jobOrigin.freeIfSet();
						FPCMasks[ic].jobExtent.freeIfSet();
						FPCMasks[ic].setNumberOfJobs(ro.size());
						FPCMasks[ic].jobOrigin.allAlloc();
						FPCMasks[ic].jobExtent.allAlloc();
						std::memcpy(FPCMasks[ic].jobOrigin.getHostPtr(), ro.data(), ro.size() * sizeof(size_t));
						std::memcpy(FPCMasks[ic].jobExtent.getHostPtr(), rx.data(), rx.size() * sizeof(size_t));
						FPCMasks[ic].jobOrigin.cpToDevice();
						FPCMasks[ic].jobExtent.cpToDevice();
					}
				}
				fd3_chunk = D2F_CHUNK_REF3D;
				use_fd3 = false;
			}
		}
#endif
#endif
//		bundleD2.cpToDevice();
		if (FineProjectionData.orientationNumAllClasses > 0)
		{
#ifdef _CUDA_ENABLED
			if (tomo_batch_eulers_fine)
			{
				HANDLE_ERROR(cudaMemcpyAsync(
					AllEulers.getDevicePtr() + euler_img_base_off,
					AllEulers.getHostPtr() + euler_img_base_off,
					per_img_eulers_bytes_fine,
					cudaMemcpyHostToDevice,
					cudaStreamPerThread));
			}
			else
#endif
				AllEulers.cpToDevice();
		}

		if (build_jobs_this_img)
		{
			FinePassWeights.rot_id.cpToDevice(); //FIXME this is not used
			FinePassWeights.rot_idx.cpToDevice();
			FinePassWeights.trans_idx.cpToDevice();
		}

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		// Wave F-B (fd2fine-2D): fused multi-class register-tiled 2D fine diff2 over layered2DTex
		bool ran_fine_2d = false;
		const bool do_cc_fine = ((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc);
		if (!accMLO->refIs3D && !accMLO->dataIs3D && sp.nr_images == 1 && !do_cc_fine && !use_pps_fine &&
		    fine2d::enabled() && newDataSize > 0 && image_size > 0 &&
		    FinePassWeights.rot_idx.getHostPtr() != nullptr &&
		    FinePassWeights.trans_idx.getHostPtr() != nullptr &&
		    newDataSize <= (size_t)UINT32_MAX)
		{
			std::vector<uint16_t> f2_shift_ids, f2_orig_to_compact;
			const unsigned f2_sl_n = fine2d::buildCompactShiftMap2D(
				(const unsigned long *)FinePassWeights.trans_idx.getHostPtr(),
				newDataSize, translation_num, f2_shift_ids, f2_orig_to_compact);
			const i93act::List *f2_al = i93act::coarseList(
				op.local_Minvsigma2.data, (size_t)image_size, (size_t)op.local_Minvsigma2.xdim);
			const unsigned *f2_act = (f2_al != nullptr && f2_al->d != nullptr && f2_al->n > 0) ? f2_al->d : nullptr;
			const unsigned f2_act_n = (f2_act != nullptr) ? (unsigned)f2_al->n : (unsigned)image_size;

			const size_t f2_shift_cap = std::max<size_t>(
				(64ULL << 20),
				std::min<size_t>((512ULL << 20), accMLO->allocator->getInitFreeBytes() / 16));
			if (f2_sl_n > 0 && f2_act_n > 0 &&
			    (size_t)f2_sl_n * (size_t)f2_act_n * sizeof(float2) <= f2_shift_cap)
			{
				AccPtr<float2>   f2_shifted = ptrFactory.make<float2>((size_t)f2_sl_n * (size_t)f2_act_n);
				AccPtr<float2>   f2_pxy     = ptrFactory.make<float2>((size_t)f2_act_n);
				AccPtr<float>    f2_chalf   = ptrFactory.make<float>((size_t)f2_act_n);
				AccPtr<uint16_t> f2_sids    = ptrFactory.make<uint16_t>((size_t)f2_sl_n);
				f2_shifted.deviceAlloc();
				f2_pxy.deviceAlloc();
				f2_chalf.deviceAlloc();
				fine2d::uploadViaPinnedStage(f2_sids, f2_shift_ids.data(), (size_t)f2_sl_n, cudaStreamPerThread);

				cudaError_t sh_err = fd2fine::launchShiftImages2DCompactAct(
					&(~Fimg_)[img_re_offset], &(~Fimg_)[img_im_offset],
					&(~trans_xyz)[trans_x_offset], &(~trans_xyz)[trans_y_offset],
					~f2_sids, f2_act, ~corr_img, ~f2_shifted, ~f2_pxy, ~f2_chalf,
					(unsigned)image_size, f2_act_n, f2_sl_n,
					(int)op.local_Minvsigma2.xdim, (int)op.local_Minvsigma2.ydim,
					(int)op.local_Minvsigma2.xdim - 1, cudaStreamPerThread);
				LAUNCH_PRIVATE_ERROR(sh_err, accMLO->errorStatus);

				const float f2_seed = (float)(op.highres_Xi2_img[img_id] / 2.);
#ifdef RELION_CUDA_FLOAT2_TEX
				const bool f2_use_layered = accMLO->bundle->layered2DValid &&
				                            baseMLO->mymodel.nr_bodies == 1 &&
				                            sp.iclass_max < (unsigned long)accMLO->bundle->layered2DLayers;
#else
				const bool f2_use_layered = false;
#endif
				if (f2_use_layered)
				{
#ifdef RELION_CUDA_FLOAT2_TEX
					const int imgMaxR = op.local_Minvsigma2.xdim - 1;
					const int maxR = (accMLO->bundle->layered2DMaxR >= imgMaxR) ? imgMaxR : accMLO->bundle->layered2DMaxR;
					const float pf = (float)accMLO->bundle->layered2DPadFactor;
					const int maxR2_padded = (int)((float)(maxR * maxR) * pf * pf);

					std::vector<fine2d::Fine2DTask> f2_tasks;
					uint16_t f2_max_nt = 0;
					bool tasks_ok = true;
					for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max && tasks_ok; iclass++)
					{
						if (FineProjectionData.class_entries[iclass] == 0 || FPCMasks[iclass].weightNum == 0)
							continue;
						IndexedDataArray tcFPW(FinePassWeights, FPCMasks[iclass]);
						tasks_ok = fine2d::appendClassTasks(
							(int)iclass, pf,
							eulers[iclass - sp.iclass_min].getHostPtr(),
							(const unsigned long *)tcFPW.rot_idx.getHostPtr(),
							(const unsigned long *)tcFPW.trans_idx.getHostPtr(),
							(const unsigned long *)FPCMasks[iclass].jobOrigin.getHostPtr(),
							(const unsigned long *)FPCMasks[iclass].jobExtent.getHostPtr(),
							FPCMasks[iclass].jobOrigin.getSize(),
							FPCMasks[iclass].firstPos,
							f2_orig_to_compact, translation_num, f2_tasks, f2_max_nt);
					}
					if (tasks_ok && !f2_tasks.empty())
					{
						ran_fine_2d = fine2d::launchFusedLayered(
							accMLO->bundle->layered2DTex, maxR2_padded, accMLO->bundle->layered2DInitY,
							~f2_shifted, ~f2_pxy, ~f2_chalf, ~FinePassWeights.weights, newDataSize,
							f2_tasks, f2_max_nt, f2_act_n, f2_seed, ptrFactory, cudaStreamPerThread);
					}
#endif
				}
				else
				{
					struct SingleClassFineItem
					{
						AccProjectorKernel pk;
						size_t firstPos;
						size_t weightNum;
						std::vector<fine2d::Fine2DTask> tasks;
						uint16_t max_nt = 0;
					};
					std::vector<SingleClassFineItem> sc_items;
					bool build_ok = true;
					for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max && build_ok; iclass++)
					{
						if (FineProjectionData.class_entries[iclass] == 0 || FPCMasks[iclass].weightNum == 0)
							continue;
						const int iproj = (baseMLO->mymodel.nr_bodies > 1) ? ibody : (int)iclass;
						AccProjectorKernel pk = AccProjectorKernel::makeKernel(
							accMLO->bundle->projectors[iproj],
							op.local_Minvsigma2.xdim, op.local_Minvsigma2.ydim, op.local_Minvsigma2.zdim,
							op.local_Minvsigma2.xdim - 1);
						IndexedDataArray tcFPW(FinePassWeights, FPCMasks[iclass]);
						SingleClassFineItem item{pk, FPCMasks[iclass].firstPos, FPCMasks[iclass].weightNum, {}, 0};
						if (!fine2d::appendClassTasks(
							(int)iclass, (float)pk.padding_factor,
							eulers[iclass - sp.iclass_min].getHostPtr(),
							(const unsigned long *)tcFPW.rot_idx.getHostPtr(),
							(const unsigned long *)tcFPW.trans_idx.getHostPtr(),
							(const unsigned long *)FPCMasks[iclass].jobOrigin.getHostPtr(),
							(const unsigned long *)FPCMasks[iclass].jobExtent.getHostPtr(),
							FPCMasks[iclass].jobOrigin.getSize(),
							FPCMasks[iclass].firstPos,
							f2_orig_to_compact, translation_num, item.tasks, item.max_nt))
						{
							build_ok = false;
						}
						else if (!item.tasks.empty())
						{
							sc_items.push_back(std::move(item));
						}
					}
					if (build_ok)
					{
						bool launch_ok = true;
						for (const auto &item : sc_items)
						{
							if (!fine2d::launchSingleClass(
								item.pk, ~f2_shifted, ~f2_pxy, ~f2_chalf, ~FinePassWeights.weights,
								item.firstPos, item.weightNum,
								item.tasks, item.max_nt, f2_act_n, f2_seed, ptrFactory, cudaStreamPerThread))
							{
								launch_ok = false;
								break;
							}
						}
						ran_fine_2d = launch_ok;
					}
				}
				if (!ran_fine_2d && newDataSize > 0)
					deviceInitValue<XFLOAT>(FinePassWeights.weights, 0);

				// RELION_FINE_2D=2 live self-check vs legacy cuda_kernel_diff2_fine<false,false>
				if (ran_fine_2d && fine2d::checking())
				{
					static std::atomic<int> f2_chk_cnt{0};
					if (f2_chk_cnt.fetch_add(1) < 32)
					{
						AccPtr<XFLOAT> ref_w = ptrFactory.make<XFLOAT>(newDataSize);
						ref_w.deviceAlloc();
						deviceInitValue<XFLOAT>(ref_w, 0);
						for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
						{
							const unsigned long onum = FineProjectionData.class_entries[iclass];
							const unsigned long snum = FPCMasks[iclass].weightNum;
							if (onum == 0 || snum == 0) continue;
							const int iproj = (baseMLO->mymodel.nr_bodies > 1) ? ibody : (int)iclass;
							AccProjectorKernel pk = AccProjectorKernel::makeKernel(
								accMLO->bundle->projectors[iproj],
								op.local_Minvsigma2.xdim, op.local_Minvsigma2.ydim, op.local_Minvsigma2.zdim,
								op.local_Minvsigma2.xdim - 1);
							IndexedDataArray tcFPW(FinePassWeights, FPCMasks[iclass]);
							AccUtilities::diff2_fine<false, false, D2F_BLOCK_SIZE_2D, D2F_CHUNK_2D>(
								FPCMasks[iclass].jobOrigin.getSize(), D2F_BLOCK_SIZE_2D,
								~eulers[iclass - sp.iclass_min],
								&(~Fimg_)[img_re_offset], &(~Fimg_)[img_im_offset],
								&(~trans_xyz)[trans_x_offset], &(~trans_xyz)[trans_y_offset], &(~trans_xyz)[trans_z_offset],
								pk, ~corr_img, &(~ref_w)[FPCMasks[iclass].firstPos],
								image_size, op.highres_Xi2_img[img_id] / 2.,
								onum, translation_num, FPCMasks[iclass].jobOrigin.getSize(),
								~tcFPW.rot_idx, ~tcFPW.trans_idx,
								~FPCMasks[iclass].jobOrigin, ~FPCMasks[iclass].jobExtent,
								cudaStreamPerThread);
						}
						std::vector<XFLOAT> h_got(newDataSize), h_ref(newDataSize);
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(h_got.data(), ~FinePassWeights.weights, newDataSize * sizeof(XFLOAT), cudaMemcpyDeviceToHost, cudaStreamPerThread));
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(h_ref.data(), ~ref_w, newDataSize * sizeof(XFLOAT), cudaMemcpyDeviceToHost, cudaStreamPerThread));
						DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
						double max_rel = 0.0;
						size_t worst_i = 0;
						bool non_fin = false;
						for (size_t i = 0; i < newDataSize; i++)
						{
							const double g = (double)h_got[i], r = (double)h_ref[i];
							if (!std::isfinite(g) || !std::isfinite(r)) { non_fin = true; worst_i = i; break; }
							const double rel = std::fabs(g - r) / std::max(1.0, std::fabs(r));
							if (rel > max_rel) { max_rel = rel; worst_i = i; }
						}
						if (non_fin || max_rel > 1e-4)
						{
							fine2d::totals().fd2_mismatches++;
							std::fprintf(stderr, "FINE_2D=2 fd2fine mismatch part=%ld idx=%zu/%zu got=%.9g ref=%.9g rel=%.3e\n",
									(long)op.part_id, worst_i, newDataSize, (double)h_got[worst_i], (double)h_ref[worst_i], max_rel);
							REPORT_ERROR("RELION_FINE_2D=2 self-check: fd2fine-2D differs from legacy diff2_fine");
						}
						fine2d::totals().fd2_checked++;
					}
				}
			}
		}
#endif

	#ifdef _HIP_ENABLED
        for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
			DEBUG_HANDLE_ERROR(hipStreamSynchronize(accMLO->classStreams[exp_iclass]));
		DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
    #elif _CUDA_ENABLED
		const unsigned n_cstreams = (unsigned)accMLO->classStreams.size();
#ifndef ACC_DOUBLE_PRECISION
		// Wave 2B: RELION_TOMO_REFINE_OPT=2 live self-check snapshot for T > 256 compact/chunked fd2_v2
		bool do_tomo_fd2_chk = false;
		AccPtr<XFLOAT> tomo_fd2_ref_w = ptrFactory.make<XFLOAT>();
		if (tomo_large_t_fd2 && (tomoRefineOptMode() == 2 || fd2_mode == 2) && use_fd2_v2 && fd2_sl_n > 0 && newDataSize > 0)
		{
			static std::atomic<unsigned long long> tomo_fd2_chk_ctr{0};
			const unsigned long long cidx = tomo_fd2_chk_ctr.fetch_add(1, std::memory_order_relaxed);
			if (cidx < 8ULL || (cidx & 31ULL) == 0ULL)
			{
				do_tomo_fd2_chk = true;
				tomo_fd2_ref_w.setSize(newDataSize);
				tomo_fd2_ref_w.deviceAlloc();
				DEBUG_HANDLE_ERROR(cudaMemcpyAsync(~tomo_fd2_ref_w, ~FinePassWeights.weights,
					newDataSize * sizeof(XFLOAT), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
			}
		}
		const unsigned fd2_num_chunks = (use_fd2_v2 && tomo_large_t_fd2 && fd2_sl_n > (unsigned)H13_SHIFT_LIST_MAX)
			? ((fd2_sl_n + (unsigned)H13_SHIFT_LIST_MAX - 1u) / (unsigned)H13_SHIFT_LIST_MAX)
			: 1u;
		std::vector<uint16_t> fd2_chunk_orig_to_compact;
		for (unsigned fd2_chunk_i = 0; fd2_chunk_i < fd2_num_chunks; fd2_chunk_i++)
		{
			const uint16_t *fd2_active_map_ptr = fd2_h_orig_to_compact_ptr->data();
			if (fd2_num_chunks > 1u)
			{
				const unsigned c0 = fd2_chunk_i * (unsigned)H13_SHIFT_LIST_MAX;
				const unsigned c_len = std::min<unsigned>((unsigned)H13_SHIFT_LIST_MAX, fd2_sl_n - c0);
				if (fd2_chunk_i > 0u)
				{
					cudaError_t sh_err = fd2fine::launchShiftImages2DCompactAct(
						&(~Fimg_)[img_re_offset],
						&(~Fimg_)[img_im_offset],
						&(~trans_xyz)[t_slice_base_f + trans_x_offset],
						&(~trans_xyz)[t_slice_base_f + trans_y_offset],
						fd2_d_shift_ids_ptr + c0,
						d2f_act,
						nullptr,
						~fd2_shifted_compact,
						nullptr,
						nullptr,
						(unsigned)image_size,
						d2f_act_n,
						c_len,
						(int)op.local_Minvsigma2.xdim,
						(int)op.local_Minvsigma2.ydim,
						(int)op.local_Minvsigma2.xdim - 1,
						cudaStreamPerThread);
					LAUNCH_PRIVATE_ERROR(sh_err, accMLO->errorStatus);
				}
				fd2_chunk_orig_to_compact.assign(translation_num, (uint16_t)0xFFFEu);
				for (unsigned k = 0; k < c_len; k++)
					fd2_chunk_orig_to_compact[(*fd2_h_shift_ids_ptr)[c0 + k]] = (uint16_t)k;
				fd2_active_map_ptr = fd2_chunk_orig_to_compact.data();
			}
#endif
		DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->mainEvent, cudaStreamPerThread));
		uint16_t touched_mask = 0;
	#elif _SYCL_ENABLED
		if (accMLO->useStream())
			for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
				(accMLO->classStreams[exp_iclass])->waitAll();
        devAcc->waitAll();
	#endif

		for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
		{
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (ran_fine_2d) break;
#endif
			int iproj;
			if (baseMLO->mymodel.nr_bodies > 1) iproj = ibody;
			else                                iproj = iclass;

			{
				long unsigned orientation_num  = FineProjectionData.class_entries[iclass];
				if(orientation_num==0)
					continue;

				long unsigned significant_num(FPCMasks[iclass].weightNum);
				if(significant_num==0)
					continue;

#ifdef _CUDA_ENABLED
				const unsigned sidx = (unsigned)(iclass % n_cstreams);
				if (!(touched_mask & (1u << sidx)))
				{
					DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(accMLO->classStreams[sidx], accMLO->mainEvent, 0));
					touched_mask |= (uint16_t)(1u << sidx);
				}
#else
				const unsigned sidx = (unsigned)iclass;
#endif
				CTIC(accMLO->timer,"Diff2MakeKernel");
				AccProjectorKernel projKernel = AccProjectorKernel::makeKernel(
						accMLO->bundle->projectors[iproj],
						op.local_Minvsigma2.xdim,
						op.local_Minvsigma2.ydim,
						op.local_Minvsigma2.zdim,
						op.local_Minvsigma2.xdim-1);
				CTOC(accMLO->timer,"Diff2MakeKernel");

				// Use the constructed mask to construct a partial class-specific input
				IndexedDataArray thisClassFinePassWeights(FinePassWeights,FPCMasks[iclass]);

				CTIC(accMLO->timer,"Diff2CALL");

#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
				if (use_pps_fine)
				{
					runDiff2KernelFinePpsExp(
							projKernel,
							~corr_img,
							&(~Fimg_)[img_re_offset],
							&(~Fimg_)[img_im_offset],
							&(~trans_xyz)[trans_x_offset],
							&(~trans_xyz)[trans_y_offset],
							~eulers[iclass-sp.iclass_min],
							~thisClassFinePassWeights.rot_idx,
							~thisClassFinePassWeights.trans_idx,
							~FPCMasks[iclass].jobOrigin,
							~FPCMasks[iclass].jobExtent,
							~thisClassFinePassWeights.weights,
							&(~ppsFineBufs->d_pps_xa)[FPCMasks[iclass].firstPos],
							&(~ppsFineBufs->d_pps_aa)[FPCMasks[iclass].firstPos],
							image_size,
							FPCMasks[iclass].jobOrigin.getSize(),
							(double)baseMLO->per_particle_scale_min,
							(double)baseMLO->per_particle_scale_max,
							(baseMLO->per_particle_scale_prior > 0.) ? (double)baseMLO->per_particle_scale_prior : 0.0,
							baseMLO->do_pps_exp_laplace,
							accMLO->classStreams[sidx]);
				}
				else
#endif
				{
#ifdef _CUDA_ENABLED
					if (use_fd3 && fd3_mode == 2)
					{
						const size_t c = iclass - sp.iclass_min;
						fd3_ref_w[c].setSize(significant_num);
						fd3_ref_w[c].deviceAlloc();
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(~fd3_ref_w[c], ~thisClassFinePassWeights.weights, significant_num * sizeof(XFLOAT),
								cudaMemcpyDeviceToDevice, accMLO->classStreams[sidx]));
					}
#ifndef ACC_DOUBLE_PRECISION
					Fd2FineV2Args fd2_args;
					const bool run_v2_this_class = use_fd2_v2 && fd2_sl_n > 0 && (~fd2_shifted_compact != nullptr);
					if (run_v2_this_class)
					{
						if (accMLO->fd2ws == NULL)
							accMLO->fd2ws = static_cast<void *>(new fd2fine::Workspace(accMLO->allocator));
						fd2_args.d_shifted_compact = ~fd2_shifted_compact;
						fd2_args.d_act = d2f_act;
						fd2_args.d_pxy = ~fd2_pxy;
						fd2_args.d_corr_half_act = ~fd2_corr_half_act;
						fd2_args.act_n = d2f_act_n;
						fd2_args.h_rot_idx = (const unsigned long *)thisClassFinePassWeights.rot_idx.getHostPtr();
						fd2_args.h_trans_idx = (const unsigned long *)thisClassFinePassWeights.trans_idx.getHostPtr();
						fd2_args.h_job_idx = (const unsigned long *)FPCMasks[iclass].jobOrigin.getHostPtr();
						fd2_args.h_job_num = (const unsigned long *)FPCMasks[iclass].jobExtent.getHostPtr();
						fd2_args.h_orig_to_compact = fd2_active_map_ptr;
						fd2_args.ws = accMLO->fd2ws;
					}
					if (run_v2_this_class && !tomo_large_t_fd2 && fd2_mode == 2)
					{
						const size_t c = iclass - sp.iclass_min;
						fd2_v2_w[c].setSize(significant_num);
						fd2_v2_w[c].deviceAlloc();
						DEBUG_HANDLE_ERROR(cudaMemcpyAsync(~fd2_v2_w[c], ~thisClassFinePassWeights.weights, significant_num * sizeof(XFLOAT),
								cudaMemcpyDeviceToDevice, accMLO->classStreams[sidx]));
					}
#endif
#endif
					runDiff2KernelFine(
							projKernel,
							~corr_img,
							&(~Fimg_)[img_re_offset], //~Fimg_real,
							&(~Fimg_)[img_im_offset], //~Fimg_imag,
							&(~trans_xyz)[t_slice_base_f + trans_x_offset], //~trans_x,
							&(~trans_xyz)[t_slice_base_f + trans_y_offset], //~trans_y,
							&(~trans_xyz)[t_slice_base_f + trans_z_offset], //~trans_z,
							~eulers[iclass-sp.iclass_min],
							~thisClassFinePassWeights.rot_id,
							~thisClassFinePassWeights.rot_idx,
							~thisClassFinePassWeights.trans_idx,
							~FPCMasks[iclass].jobOrigin,
							~FPCMasks[iclass].jobExtent,
							~thisClassFinePassWeights.weights,
							op,
							baseMLO,
							orientation_num,
							translation_num,
							significant_num,
							image_size,
							img_id,
							iclass,
							accMLO->classStreams[sidx],
							FPCMasks[iclass].jobOrigin.getSize(),
							((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc),
							accMLO->dataIs3D
#ifdef _CUDA_ENABLED
							, (shifted.getSize() > 0) ? ~shifted : (XFLOAT *)nullptr
							, fd3_chunk
#ifndef ACC_DOUBLE_PRECISION
							, (run_v2_this_class && (tomo_large_t_fd2 || fd2_mode != 2)) ? &fd2_args : (const Fd2FineV2Args *)nullptr
#endif
#endif
							);
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
					if (run_v2_this_class && !tomo_large_t_fd2 && fd2_mode == 2)
					{
						const size_t c = iclass - sp.iclass_min;
						runDiff2KernelFine(
								projKernel,
								~corr_img,
								&(~Fimg_)[img_re_offset],
								&(~Fimg_)[img_im_offset],
								&(~trans_xyz)[t_slice_base_f + trans_x_offset],
								&(~trans_xyz)[t_slice_base_f + trans_y_offset],
								&(~trans_xyz)[t_slice_base_f + trans_z_offset],
								~eulers[iclass-sp.iclass_min],
								~thisClassFinePassWeights.rot_id,
								~thisClassFinePassWeights.rot_idx,
								~thisClassFinePassWeights.trans_idx,
								~FPCMasks[iclass].jobOrigin,
								~FPCMasks[iclass].jobExtent,
								~fd2_v2_w[c],
								op,
								baseMLO,
								orientation_num,
								translation_num,
								significant_num,
								image_size,
								img_id,
								iclass,
								accMLO->classStreams[sidx],
								FPCMasks[iclass].jobOrigin.getSize(),
								((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc),
								accMLO->dataIs3D,
								(shifted.getSize() > 0) ? ~shifted : (XFLOAT *)nullptr,
								fd3_chunk,
								&fd2_args);
					}
#endif
#ifdef _CUDA_ENABLED
					if (use_fd3 && fd3_mode == 2)
					{
						const size_t c = iclass - sp.iclass_min;
						cuda_kernel_diff2_fine_pre<D2F_BLOCK_SIZE_REF3D,D2F_CHUNK_REF3D><<<fd3_ref_origin[c].getSize(),D2F_BLOCK_SIZE_REF3D,0,accMLO->classStreams[sidx]>>>(
							~eulers[iclass-sp.iclass_min], ~shifted, projKernel, ~corr_img, ~fd3_ref_w[c], (unsigned)image_size,
							(XFLOAT)(op.highres_Xi2_img[img_id] / 2.), ~thisClassFinePassWeights.rot_idx, ~thisClassFinePassWeights.trans_idx,
							~fd3_ref_origin[c], ~fd3_ref_extent[c]);
						LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
					}
#endif
				}

				CTOC(accMLO->timer,"Diff2CALL");

			} // end if class significant
#if defined(_SYCL_ENABLED) && !defined(USE_ONEDPL)
			FPCMasks[iclass].jobOrigin.freeDeviceIfSet();
			FPCMasks[iclass].jobOrigin.setAccType(accCPU);
			FPCMasks[iclass].jobExtent.freeDeviceIfSet();
			FPCMasks[iclass].jobExtent.setAccType(accCPU);
#endif
		} // end loop iclass

	#ifdef _HIP_ENABLED
        for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
			DEBUG_HANDLE_ERROR(hipStreamSynchronize(accMLO->classStreams[exp_iclass]));
		DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
    #elif _CUDA_ENABLED
		for (unsigned s = 0; s < n_cstreams; s++)
		{
			if (touched_mask & (1u << s))
			{
				DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->classEvents[s], accMLO->classStreams[s]));
				DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(cudaStreamPerThread, accMLO->classEvents[s], 0));
			}
		}
#ifndef ACC_DOUBLE_PRECISION
		} // end loop fd2_chunk_i
		if (do_tomo_fd2_chk)
		{
			// Compare compact/chunked fd2_v2 output against stock need_legacy_shifted (or stock diff2_fine if shifted > VRAM/2)
			size_t free_b = 0, total_b = 0;
			const size_t full_sh_b = (size_t)translation_num * (size_t)image_size * 2 * sizeof(XFLOAT);
			XFLOAT *tmp_ref_shifted = nullptr;
			const bool use_legacy_sh_ref = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
			                                full_sh_b < free_b / 2 &&
			                                cudaMalloc(&tmp_ref_shifted, full_sh_b) == cudaSuccess);
			if (!use_legacy_sh_ref)
				cudaGetLastError();
			if (use_legacy_sh_ref)
			{
				dim3 sgrid((image_size + 127) / 128, translation_num);
				cuda_kernel_shift_images_2d<<<sgrid, 128, 0, cudaStreamPerThread>>>(
					&(~Fimg_)[img_re_offset], &(~Fimg_)[img_im_offset],
					&(~trans_xyz)[t_slice_base_f + trans_x_offset], &(~trans_xyz)[t_slice_base_f + trans_y_offset],
					tmp_ref_shifted, (unsigned)image_size, (unsigned)translation_num,
					(int)op.local_Minvsigma2.xdim, (int)op.local_Minvsigma2.ydim, (int)op.local_Minvsigma2.xdim - 1);
				LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
			}
			for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
			{
				const long unsigned onum = FineProjectionData.class_entries[iclass];
				const long unsigned snum = FPCMasks[iclass].weightNum;
				if (onum == 0 || snum == 0) continue;
				const int iproj = (baseMLO->mymodel.nr_bodies > 1) ? ibody : (int)iclass;
				AccProjectorKernel pk = AccProjectorKernel::makeKernel(
					accMLO->bundle->projectors[iproj],
					op.local_Minvsigma2.xdim, op.local_Minvsigma2.ydim, op.local_Minvsigma2.zdim,
					op.local_Minvsigma2.xdim - 1);
				IndexedDataArray tcFPW(FinePassWeights, FPCMasks[iclass]);
				if (use_legacy_sh_ref)
				{
					runDiff2KernelFine(
						pk, ~corr_img, &(~Fimg_)[img_re_offset], &(~Fimg_)[img_im_offset],
						&(~trans_xyz)[t_slice_base_f + trans_x_offset],
						&(~trans_xyz)[t_slice_base_f + trans_y_offset],
						&(~trans_xyz)[t_slice_base_f + trans_z_offset],
						~eulers[iclass - sp.iclass_min],
						~tcFPW.rot_id, ~tcFPW.rot_idx, ~tcFPW.trans_idx,
						~FPCMasks[iclass].jobOrigin, ~FPCMasks[iclass].jobExtent,
						&(~tomo_fd2_ref_w)[FPCMasks[iclass].firstPos],
						op, baseMLO, onum, translation_num, snum, image_size, img_id, iclass,
						cudaStreamPerThread, FPCMasks[iclass].jobOrigin.getSize(),
						false, false, tmp_ref_shifted, fd3_chunk, nullptr);
				}
				else
				{
					// Re-partition jobs into contiguous runs of <= D2F_CHUNK_REF3D for stock diff2_fine
					const size_t fp = FPCMasks[iclass].firstPos;
					std::vector<size_t> ro, rx;
					size_t prev_r = 0, prev_t = 0; int tk = 0;
					for (size_t w = 0; w < snum; w++)
					{
						const size_t r = FinePassWeights.rot_idx[fp + w], t = FinePassWeights.trans_idx[fp + w];
						if (w == 0 || r != prev_r || t != prev_t + 1 || tk >= D2F_CHUNK_REF3D)
						{
							ro.push_back(w); rx.push_back(0); tk = 0;
						}
						rx.back()++; tk++; prev_r = r; prev_t = t;
					}
					AccPtr<size_t> d_ro = ptrFactory.make<size_t>(ro.size());
					AccPtr<size_t> d_rx = ptrFactory.make<size_t>(rx.size());
					d_ro.allAlloc(); d_rx.allAlloc();
					std::memcpy(d_ro.getHostPtr(), ro.data(), ro.size() * sizeof(size_t));
					std::memcpy(d_rx.getHostPtr(), rx.data(), rx.size() * sizeof(size_t));
					d_ro.cpToDevice(); d_rx.cpToDevice();
					AccUtilities::diff2_fine<true, false, D2F_BLOCK_SIZE_REF3D, D2F_CHUNK_REF3D>(
						ro.size(), D2F_BLOCK_SIZE_REF3D, ~eulers[iclass - sp.iclass_min],
						&(~Fimg_)[img_re_offset], &(~Fimg_)[img_im_offset],
						&(~trans_xyz)[t_slice_base_f + trans_x_offset],
						&(~trans_xyz)[t_slice_base_f + trans_y_offset],
						&(~trans_xyz)[t_slice_base_f + trans_z_offset],
						pk, ~corr_img, &(~tomo_fd2_ref_w)[fp], image_size,
						(XFLOAT)(op.highres_Xi2_img[img_id] / 2.), onum, translation_num, ro.size(),
						~tcFPW.rot_idx, ~tcFPW.trans_idx, ~d_ro, ~d_rx, cudaStreamPerThread);
				}
			}
			std::vector<XFLOAT> h_got(newDataSize), h_ref(newDataSize);
			DEBUG_HANDLE_ERROR(cudaMemcpyAsync(h_got.data(), ~FinePassWeights.weights, newDataSize * sizeof(XFLOAT), cudaMemcpyDeviceToHost, cudaStreamPerThread));
			DEBUG_HANDLE_ERROR(cudaMemcpyAsync(h_ref.data(), ~tomo_fd2_ref_w, newDataSize * sizeof(XFLOAT), cudaMemcpyDeviceToHost, cudaStreamPerThread));
			DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
			if (tmp_ref_shifted != nullptr)
				cudaFree(tmp_ref_shifted);
			double max_rel = 0.0;
			size_t worst_i = 0;
			bool non_fin = false;
			for (size_t i = 0; i < newDataSize; i++)
			{
				const double a = (double)h_got[i], b = (double)h_ref[i];
				if (!std::isfinite(a) || !std::isfinite(b)) { non_fin = true; worst_i = i; break; }
				const double rel = std::abs(a - b) / std::max(1.0, std::abs(b));
				if (rel > max_rel) { max_rel = rel; worst_i = i; }
			}
			if (non_fin || max_rel > 1e-4)
			{
				std::fprintf(stderr, "TOMO_FD2_CHECK MISMATCH part=%ld img=%lu idx=%zu/%lu got=%.9g ref=%.9g max_rel=%.3e (T=%lu sl_n=%u chunks=%u)\n",
					(long)op.part_id, img_id, worst_i, newDataSize, (double)h_got[worst_i], (double)h_ref[worst_i],
					max_rel, translation_num, fd2_sl_n, fd2_num_chunks);
				REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 self-check: compact/chunked T>256 fd2_v2 differs from stock");
			}
		}
#endif
		if (use_fd3 && fd3_mode == 2)
		{
			DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
			static std::atomic<long> fd3_calls(0), fd3_scores(0);
			for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
			{
				const size_t c = iclass - sp.iclass_min;
				const size_t n = FPCMasks[iclass].weightNum;
				if (n == 0 || fd3_ref_w[c].getSize() == 0)
					continue;
				std::vector<XFLOAT> a(n), b(n);
				DEBUG_HANDLE_ERROR(cudaMemcpy(a.data(), &(~FinePassWeights.weights)[FPCMasks[iclass].firstPos], n * sizeof(XFLOAT), cudaMemcpyDeviceToHost));
				DEBUG_HANDLE_ERROR(cudaMemcpy(b.data(), ~fd3_ref_w[c], n * sizeof(XFLOAT), cudaMemcpyDeviceToHost));
				for (size_t i = 0; i < n; i++)
					if (std::memcmp(&a[i], &b[i], sizeof(XFLOAT)) != 0)
					{
						std::fprintf(stderr, "FD3_CHECK MISMATCH part %ld class %lu score %zu of %zu: grouped %.9g reference %.9g\n",
								(long)op.part_id, iclass, i, n, (double)a[i], (double)b[i]);
						REPORT_ERROR("H13-FD3 check: grouped fine diff2 differs from the reference");
					}
				const long nc = ++fd3_calls, ns = (fd3_scores += (long)n);
				if ((nc & (nc - 1)) == 0)
					std::fprintf(stderr, "FD3_CHECK ok %ld calls %ld scores\n", nc, ns);
			}
		}
#ifndef ACC_DOUBLE_PRECISION
		if (use_fd2_v2 && !tomo_large_t_fd2 && fd2_mode == 2)
		{
			DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
			static std::atomic<long> fd2_calls(0), fd2_scores(0);
			for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
			{
				const size_t c = iclass - sp.iclass_min;
				const size_t n = FPCMasks[iclass].weightNum;
				if (n == 0 || fd2_v2_w[c].getSize() == 0)
					continue;
				std::vector<XFLOAT> ref_v(n), v2_v(n);
				DEBUG_HANDLE_ERROR(cudaMemcpy(ref_v.data(), &(~FinePassWeights.weights)[FPCMasks[iclass].firstPos], n * sizeof(XFLOAT), cudaMemcpyDeviceToHost));
				DEBUG_HANDLE_ERROR(cudaMemcpy(v2_v.data(), ~fd2_v2_w[c], n * sizeof(XFLOAT), cudaMemcpyDeviceToHost));
				double max_rel = 0.0;
				size_t worst_i = 0;
				bool non_finite = false;
				for (size_t i = 0; i < n; i++)
				{
					const double a = (double)v2_v[i];
					const double b = (double)ref_v[i];
					if (!std::isfinite(a) || !std::isfinite(b))
					{
						non_finite = true;
						worst_i = i;
						break;
					}
					const double denom = std::max(1.0, std::abs(b));
					const double rel = std::abs(a - b) / denom;
					if (rel > max_rel)
					{
						max_rel = rel;
						worst_i = i;
					}
				}
				if (non_finite || max_rel > 5e-5)
				{
					std::fprintf(stderr, "FD2_FINE_CHECK MISMATCH part %ld class %lu score %zu of %zu: v2 %.9g legacy %.9g max_rel %.3e\n",
							(long)op.part_id, iclass, worst_i, n, (double)v2_v[worst_i], (double)ref_v[worst_i], max_rel);
					REPORT_ERROR("B2-2 RELION_FD2_FINE=2 check: diff2_fine_v2 differs from legacy pre_g beyond 5e-5");
				}
				const long nc = ++fd2_calls, ns = (fd2_scores += (long)n);
				if ((nc & (nc - 1)) == 0)
					std::fprintf(stderr, "FD2_FINE_CHECK ok %ld calls %ld scores (max_rel=%.3e)\n", nc, ns, max_rel);
			}
		}
#endif
		// For multi-image tomo particles, wait before next img_id overwrites host staging buffers
		// (elided when tomo_no_inter_tilt_sync_fine guarantees disjoint trans_xyz/AllEulers and device-resident TomoS10Data)
		if (img_id + 1 < sp.nr_images && !tomo_no_inter_tilt_sync_fine)
			DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
	#elif _SYCL_ENABLED
		if (accMLO->useStream())
			for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
				(accMLO->classStreams[exp_iclass])->waitAll();
		devAcc->waitAll();
	 #ifndef USE_ONEDPL
		FinePassWeights.rot_id.freeDeviceIfSet();
		FinePassWeights.rot_id.setAccType(accCPU);

		FinePassWeights.rot_idx.freeDeviceIfSet();
		FinePassWeights.rot_idx.setAccType(accCPU);

		FinePassWeights.trans_idx.freeDeviceIfSet();
		FinePassWeights.trans_idx.setAccType(accCPU);

		FinePassWeights.weights.cpToHost();
		FinePassWeights.weights.streamSync();
		FinePassWeights.weights.freeDeviceIfSet();
		FinePassWeights.weights.setAccType(accCPU);
	 #endif
	#endif


	}// end loop img_id

    // This was moved outside the loop over img_id SHWS26Jul2022....
    FinePassWeights.setDataSize( newDataSize );
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
    const bool use_pps_fine_min = (ppsFineBufs != NULL && ppsFineBufs->active);
    if (use_pps_fine_min)
    {
        ppsFineBufs->d_pps_xa.setSize(newDataSize);
        ppsFineBufs->d_pps_aa.setSize(newDataSize);
    }
#else
    const bool use_pps_fine_min = false;
#endif

    CTIC(accMLO->timer,"collect_data_1");
    // SHWS6July2022: only search for smallest diff2 after all img_id have been summed
    // Under deep joint PPS, Delta E^prof can be negative so ALWAYS compute min_diff2 (even when adaptive_oversampling == 0).
    if(newDataSize > 0 && (baseMLO->adaptive_oversampling!=0 || use_pps_fine_min)
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
       && !skip_min_diff2_sync
#endif
      )
    {
        op.min_diff2 = (RFLOAT) AccUtilities::getMinOnDevice<XFLOAT>(FinePassWeights.weights);
    }
    CTOC(accMLO->timer,"collect_data_1");
    //std::cerr << "  fine pass minweight  =  " << op.min_diff2 << std::endl;

#ifdef TIMING
	if (op.part_id == baseMLO->exp_my_first_part_id)
		baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF2);
#endif
}

// ----------------------------------------------------------------------------
// -------------- convertAllSquaredDifferencesToWeights -----------------------
// ----------------------------------------------------------------------------
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
struct E1FineConvertDeferred
{
	AccPtr<XFLOAT> d_weights_max;
	size_t n_active_classes = 0;
	bool deferred = false;
	explicit E1FineConvertDeferred(AccPtrFactory &pf) : d_weights_max(pf.make<XFLOAT>(1)) {}
	E1FineConvertDeferred(const E1FineConvertDeferred &) = delete;
	E1FineConvertDeferred &operator=(const E1FineConvertDeferred &) = delete;
};
#endif

template<class MlClass>
void convertAllSquaredDifferencesToWeights(unsigned exp_ipass,
											OptimisationParamters &op,
											SamplingParameters &sp,
											MlOptimiser *baseMLO,
											MlClass *accMLO,
											IndexedDataArray &PassWeights,
											std::vector< IndexedDataArrayMask > &FPCMasks,
											AccPtr<XFLOAT> &Mweight, // FPCMasks = Fine-Pass Class-Masks
											AccPtrFactory ptrFactory,
											int ibody
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
											, E1FineConvertDeferred *e1_defer = nullptr
#endif
											)
{
#ifdef TIMING
	if (op.part_id == baseMLO->exp_my_first_part_id)
	{
		if (exp_ipass == 0) baseMLO->timer.tic(baseMLO->TIMING_ESP_WEIGHT1);
		else baseMLO->timer.tic(baseMLO->TIMING_ESP_WEIGHT2);
	}
#endif

    RFLOAT my_sigma2_offset_x, my_sigma2_offset_y, my_sigma2_offset_z;
    if (baseMLO->offset_range_x > 0.) // after initialise() this implies also y/z ranges are > 0
    {
        my_sigma2_offset_x = (baseMLO->offset_range_x * baseMLO->offset_range_x) / 9.; // The search ranges are 3 sigma wide
        my_sigma2_offset_y = (baseMLO->offset_range_y * baseMLO->offset_range_y) / 9.; // The search ranges are 3 sigma wide
        my_sigma2_offset_z = (baseMLO->offset_range_z * baseMLO->offset_range_z) / 9.; // The search ranges are 3 sigma wide
    }
    else
    {
        my_sigma2_offset_x = my_sigma2_offset_y = my_sigma2_offset_z = (baseMLO->mymodel.nr_bodies > 1) ?
			baseMLO->mymodel.sigma_offset_bodies[ibody]*baseMLO->mymodel.sigma_offset_bodies[ibody] : baseMLO->mymodel.sigma2_offset;
    }

#if defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
	deviceStream_t devAcc = accMLO->getSyclDevice();
#endif
	// Ready the "prior-containers" for all classes (remake every img_id)
	AccPtr<XFLOAT>  pdf_orientation       = ptrFactory.make<XFLOAT>((size_t)((sp.iclass_max-sp.iclass_min+1) * sp.nr_dir * sp.nr_psi));
	AccPtr<bool>    pdf_orientation_zeros = ptrFactory.make<bool>(pdf_orientation.getSize());
	AccPtr<XFLOAT>  pdf_offset            = ptrFactory.make<XFLOAT>((size_t)((sp.iclass_max-sp.iclass_min+1)*sp.nr_trans));
	AccPtr<bool>    pdf_offset_zeros      = ptrFactory.make<bool>(pdf_offset.getSize());

#if defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
	pdf_orientation.setStreamAccType(devAcc);
	pdf_orientation_zeros.setStreamAccType(devAcc);

	pdf_orientation.allAlloc();
	pdf_orientation_zeros.allAlloc();

	pdf_offset.setStreamAccType(devAcc);
	pdf_offset_zeros.setStreamAccType(devAcc);
#else
	pdf_orientation.accAlloc();
	pdf_orientation_zeros.accAlloc();
#endif
	pdf_offset.allAlloc();
	pdf_offset_zeros.allAlloc();

	CUSTOM_ALLOCATOR_REGION_NAME("CASDTW_PDF");

	// pdf_orientation is img_id-independent, so we keep it above img_id scope
	CTIC(accMLO->timer,"get_orient_priors");
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	// A2 slice 2b-1 (adapted from genisvalentin/relion): reuse identical orientation-prior device arrays across particles
	bool a2pc_done = false;
	if (A2PriorCache::enabled() && sizeof(XFLOAT) == sizeof(float) && sizeof(RFLOAT) == sizeof(double) &&
	    !(baseMLO->do_skip_align || baseMLO->do_skip_rotate) && baseMLO->mymodel.orientational_prior_mode == NOPRIOR)
	{
		A2PriorCache &pc = accMLO->priorCache;
		const unsigned long key[6] = {sp.iclass_min, sp.iclass_max, sp.idir_min, sp.idir_max, sp.ipsi_min, sp.ipsi_max};
		const size_t ndir = sp.idir_max - sp.idir_min + 1;
		bool same = pc.valid && pc.device == accMLO->device_id &&
		            std::memcmp(key, pc.key, sizeof(key)) == 0 && pc.n == pdf_orientation.getSize() &&
		            pc.pdfdir.size() == (sp.iclass_max - sp.iclass_min + 1) * ndir;
		for (unsigned long c = sp.iclass_min; same && c <= sp.iclass_max; c++)
			same = std::memcmp(&pc.pdfdir[(c - sp.iclass_min) * ndir],
			                   &DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[c], sp.idir_min), ndir * sizeof(double)) == 0;
		if (!same)
		{
			AccPtr<RFLOAT> pdfs = ptrFactory.make<RFLOAT>((size_t)((sp.iclass_max-sp.iclass_min+1) * sp.nr_dir * sp.nr_psi));
			pdfs.allAlloc();
			for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
				for (unsigned long idir = sp.idir_min, iorientclass = (exp_iclass-sp.iclass_min) * sp.nr_dir * sp.nr_psi; idir <=sp.idir_max; idir++)
					for (unsigned long ipsi = sp.ipsi_min; ipsi <= sp.ipsi_max; ipsi++, iorientclass++)
						pdfs[iorientclass] = DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[exp_iclass], idir);
			pdfs.cpToDevice();
			AccUtilities::initOrientations(pdfs, pdf_orientation, pdf_orientation_zeros);
			const size_t n = pdf_orientation.getSize();
			if (n > pc.cap || pc.device != accMLO->device_id)
			{
				pc.release();
				HANDLE_ERROR(cudaMalloc((void **)&pc.d_orient, n * sizeof(float)));
				HANDLE_ERROR(cudaMalloc((void **)&pc.d_zeros, n * sizeof(bool)));
				pc.cap = n;
				pc.device = accMLO->device_id;
			}
			HANDLE_ERROR(cudaMemcpyAsync(pc.d_orient, ~pdf_orientation, n * sizeof(float), cudaMemcpyDeviceToDevice, pdf_orientation.getStream()));
			HANDLE_ERROR(cudaMemcpyAsync(pc.d_zeros, ~pdf_orientation_zeros, n * sizeof(bool), cudaMemcpyDeviceToDevice, pdf_orientation.getStream()));
			std::memcpy(pc.key, key, sizeof(key));
			pc.n = n;
			pc.pdfdir.resize((sp.iclass_max - sp.iclass_min + 1) * ndir);
			for (unsigned long c = sp.iclass_min; c <= sp.iclass_max; c++)
				std::memcpy(&pc.pdfdir[(c - sp.iclass_min) * ndir],
				            &DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[c], sp.idir_min), ndir * sizeof(double));
			pc.valid = true;
			pc.builds++;
		}
		else
		{
			HANDLE_ERROR(cudaMemcpyAsync(~pdf_orientation, pc.d_orient, pc.n * sizeof(float), cudaMemcpyDeviceToDevice, pdf_orientation.getStream()));
			HANDLE_ERROR(cudaMemcpyAsync(~pdf_orientation_zeros, pc.d_zeros, pc.n * sizeof(bool), cudaMemcpyDeviceToDevice, pdf_orientation.getStream()));
			pc.hits++;
		}
		a2pc_done = true;
	}
	if (!a2pc_done)
	{
#endif
	AccPtr<RFLOAT> pdfs				= ptrFactory.make<RFLOAT>((size_t)((sp.iclass_max-sp.iclass_min+1) * sp.nr_dir * sp.nr_psi));
	pdfs.allAlloc();

	for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
		for (unsigned long idir = sp.idir_min, iorientclass = (exp_iclass-sp.iclass_min) * sp.nr_dir * sp.nr_psi; idir <=sp.idir_max; idir++)
			for (unsigned long ipsi = sp.ipsi_min; ipsi <= sp.ipsi_max; ipsi++, iorientclass++)
			{
				RFLOAT pdf(0);

				if (baseMLO->do_skip_align || baseMLO->do_skip_rotate)
					pdf = baseMLO->mymodel.pdf_class[exp_iclass];
				else if (baseMLO->mymodel.orientational_prior_mode == NOPRIOR)
					pdf = DIRECT_MULTIDIM_ELEM(baseMLO->mymodel.pdf_direction[exp_iclass], idir);
				else
					pdf = op.directions_prior[idir] * op.psi_prior[ipsi];

				pdfs[iorientclass] = pdf;
			}

	pdfs.cpToDevice();
	AccUtilities::initOrientations(pdfs, pdf_orientation, pdf_orientation_zeros);
#if defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
	pdf_orientation.cpToDevice();
	pdf_orientation_zeros.cpToDevice();
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	}
#endif
	CTOC(accMLO->timer,"get_orient_priors");

	if(exp_ipass==0 || baseMLO->adaptive_oversampling!=0)
	{
		op.sum_weight = 1.; // initialised to one for firstiter_cc!
		op.max_weight = (RFLOAT)-1.;
	}

	if (exp_ipass==0)
		op.Mcoarse_significant.resizeNoCp(1,1,1, Mweight.getSize());

	XFLOAT my_significant_weight;
	op.significant_weight = 0.;

    RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(op.part_id);

    RFLOAT old_offset_x(0.), old_offset_y(0.), old_offset_z(0.);

    if (baseMLO->mymodel.nr_bodies > 1)
    {
        old_offset_x = old_offset_y = old_offset_z = 0.;
    }
    else
    {
        old_offset_x = XX(op.old_offset);
        old_offset_y = YY(op.old_offset);
        if (accMLO->shiftsIs3D)
            old_offset_z = ZZ(op.old_offset);
    }

    if ((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc)
    {
        if(exp_ipass==0)
        {
            int nr_coarse_weights = (sp.iclass_max-sp.iclass_min+1) * sp.nr_dir * sp.nr_psi * sp.nr_trans;
#if defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
			PassWeights.weights.setStreamAccType(devAcc);
#endif
            PassWeights.weights.setAccPtr(&(~Mweight)[0]);
            PassWeights.weights.setHostPtr(&Mweight[0]);
            PassWeights.weights.setSize(nr_coarse_weights);
            PassWeights.weights.doFreeHost=false;
        }

        std::pair<size_t, XFLOAT> min_pair=AccUtilities::getArgMinOnDevice<XFLOAT>(PassWeights.weights);

        //Set all device-located weights to zero, and only the smallest one to 1.
#ifdef _CUDA_ENABLED
        DEBUG_HANDLE_ERROR(cudaMemsetAsync(~(PassWeights.weights), 0, PassWeights.weights.getSize()*sizeof(XFLOAT), PassWeights.weights.getStream()));

        XFLOAT unity=1;
        DEBUG_HANDLE_ERROR(cudaMemcpyAsync( &(PassWeights.weights(min_pair.first) ), &unity, sizeof(XFLOAT), cudaMemcpyHostToDevice, PassWeights.weights.getStream()));

        PassWeights.weights.cpToHost();
        DEBUG_HANDLE_ERROR(cudaStreamSynchronize(PassWeights.weights.getStream()));
#elif _HIP_ENABLED
        DEBUG_HANDLE_ERROR(hipMemsetAsync(~(PassWeights.weights), 0.f, PassWeights.weights.getSize()*sizeof(XFLOAT),0));

        XFLOAT unity=1;
        DEBUG_HANDLE_ERROR(hipMemcpyAsync( &(PassWeights.weights(min_pair.first) ), &unity, sizeof(XFLOAT), hipMemcpyHostToDevice, 0));

        PassWeights.weights.cpToHost();
        DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
#elif defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
		deviceInitValue<XFLOAT>(PassWeights.weights, (XFLOAT)0.0);
		PassWeights.weights.setAccValueAt((XFLOAT)1.0, min_pair.first);
		PassWeights.weights.cpToHost();
		PassWeights.weights.streamSync();
#else
        deviceInitValue<XFLOAT>(PassWeights.weights, (XFLOAT)0.0);
        PassWeights.weights[min_pair.first] = (XFLOAT)1.0;
#endif


        my_significant_weight = 0.999;
        DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NR_SIGN) = (RFLOAT) 1.;
        if (exp_ipass==0) // TODO better memset, 0 => false , 1 => true
            for (int ihidden = 0; ihidden < XSIZE(op.Mcoarse_significant); ihidden++)
                if (DIRECT_A1D_ELEM(op.Mweight, ihidden) >= my_significant_weight)
                    DIRECT_A1D_ELEM(op.Mcoarse_significant, ihidden) = true;
                else
                    DIRECT_A1D_ELEM(op.Mcoarse_significant, ihidden) = false;
        else
        {
            std::pair<size_t, XFLOAT> max_pair = AccUtilities::getArgMaxOnDevice<XFLOAT>(PassWeights.weights);
            op.max_index.fineIdx = PassWeights.ihidden_overs[max_pair.first];
            op.max_weight = max_pair.second;
        }

    }
    else
    {


        long int sumRedSize=0;
        for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
            sumRedSize+= (exp_ipass==0) ? ceilf((float)(sp.nr_dir*sp.nr_psi)/(float)SUMW_BLOCK_SIZE) : ceil((float)FPCMasks[exp_iclass].jobNum / (float)SUMW_BLOCK_SIZE);

        // loop through making translational priors for all classes this img_id - then copy all at once - then loop through kernel calls ( TODO: group kernel calls into one big kernel)
        CTIC(accMLO->timer,"get_offset_priors");

        for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
        {
            RFLOAT myprior_x(0.), myprior_y(0.), myprior_z(0.);
            if (baseMLO->mymodel.nr_bodies > 1)
            {
                myprior_x = myprior_y = myprior_z = 0.;
            }
            else if (baseMLO->mymodel.ref_dim == 2 && !baseMLO->do_helical_refine)
            {
                myprior_x = XX(baseMLO->mymodel.prior_offset_class[exp_iclass]);
                myprior_y = YY(baseMLO->mymodel.prior_offset_class[exp_iclass]);
            }
            else
            {
                myprior_x = XX(op.prior);
                myprior_y = YY(op.prior);
                if (accMLO->shiftsIs3D)
                    myprior_z = ZZ(op.prior);
            }

            for (unsigned long itrans = sp.itrans_min; itrans <= sp.itrans_max; itrans++)
            {

                // If it is doing helical refinement AND Cartesian vector myprior has a length > 0, transform the vector to its helical coordinates
                if ( (baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry))
                {
                    RFLOAT mypriors_len2 = myprior_x * myprior_x + myprior_y * myprior_y;
                    if (accMLO->shiftsIs3D)
                        mypriors_len2 += myprior_z * myprior_z;

                    if (mypriors_len2 > 0.00001)
                    {
                        RFLOAT rot_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
                        RFLOAT tilt_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
                        RFLOAT psi_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
                        transformCartesianAndHelicalCoords(myprior_x, myprior_y, myprior_z, myprior_x, myprior_y, myprior_z, rot_deg, tilt_deg, psi_deg,
                                                           (accMLO->shiftsIs3D) ? (3) : (2), CART_TO_HELICAL_COORDS);
                    }
                }
                // (For helical refinement) Now offset, old_offset, sampling.translations and myprior are all in helical coordinates

                // To speed things up, only calculate pdf_offset at the coarse sampling.
                // That should not matter much, and that way one does not need to calculate all the OversampledTranslations
                double pdf(0), pdf_zeros(0);
                RFLOAT offset_x = old_offset_x + baseMLO->sampling.translations_x[itrans];
                RFLOAT offset_y = old_offset_y + baseMLO->sampling.translations_y[itrans];
                double tdiff2 = 0.;

                if ( (! baseMLO->do_helical_refine) || (baseMLO->ignore_helical_symmetry) )
                    tdiff2 += (offset_x - myprior_x) * (offset_x - myprior_x) / (-2. * my_sigma2_offset_x);
                tdiff2 += (offset_y - myprior_y) * (offset_y - myprior_y) / (-2. * my_sigma2_offset_y);
                if (accMLO->shiftsIs3D)
                {
                    RFLOAT offset_z = old_offset_z + baseMLO->sampling.translations_z[itrans];
                    if ( (! baseMLO->do_helical_refine) || (baseMLO->ignore_helical_symmetry) )
                        tdiff2 += (offset_z - myprior_z) * (offset_z - myprior_z) / (-2. * my_sigma2_offset_z);
                }

                // As of version 3.1, sigma_offsets are in Angstroms!
                tdiff2 *= my_pixel_size * my_pixel_size;

                // P(offset|sigma2_offset)
                // This is the probability of the offset, given the model offset and variance.
                if (my_sigma2_offset_x < 0.0001)
                {
                    pdf_zeros = tdiff2 > 0.;
                    pdf = pdf_zeros ? 0. : 1.;

                }
                else
                {
                    pdf_zeros = false;
                    pdf = tdiff2;
                }

                pdf_offset_zeros[(exp_iclass-sp.iclass_min)*sp.nr_trans + itrans] = pdf_zeros;
                pdf_offset     [(exp_iclass-sp.iclass_min)*sp.nr_trans + itrans] = pdf;
            }
        }

        pdf_offset_zeros.cpToDevice();
        pdf_offset.cpToDevice();

        CTOC(accMLO->timer,"get_offset_priors");
        CTIC(accMLO->timer,"sumweight1");

        if(exp_ipass==0)
        {
            AccPtr<XFLOAT>  ipartMweight(
                    Mweight, sp.nr_dir * sp.nr_psi * sp.nr_trans * sp.iclass_min,
                    (sp.iclass_max-sp.iclass_min+1) * sp.nr_dir * sp.nr_psi * sp.nr_trans);

#ifndef _CUDA_ENABLED
            pdf_offset.streamSync();
#endif

            AccUtilities::kernel_weights_exponent_coarse(
                    sp.iclass_max-sp.iclass_min+1,
                    pdf_orientation,
                    pdf_orientation_zeros,
                    pdf_offset,
                    pdf_offset_zeros,
                    ipartMweight,
                    (XFLOAT)op.min_diff2,
                    sp.nr_dir*sp.nr_psi,
                    sp.nr_trans);


#ifdef _CUDA_ENABLED
            /*
             * Device-side max reduction + exponentiation without host sync
             * (works identically under both CUB and CUDA_FORCESTL=ON).
             */
            if (ipartMweight.getSize() > 0)
            {
                AccPtr<XFLOAT> d_weights_max = ptrFactory.make<XFLOAT>(1);
                d_weights_max.deviceAlloc();
                cudaLaunchReduceMaxOnDevice<XFLOAT>(
                        ~ipartMweight, ipartMweight.getSize(), ~d_weights_max, ptrFactory, cudaStreamPerThread);
                const size_t exp_blocks = (ipartMweight.getSize() + (size_t)BLOCK_SIZE - 1ULL) / (size_t)BLOCK_SIZE;
                cuda_kernel_exponentiate_from_dmax<XFLOAT><<<(unsigned)exp_blocks, BLOCK_SIZE, 0, cudaStreamPerThread>>>(
                        ~ipartMweight, ~d_weights_max, (XFLOAT)50.0, ipartMweight.getSize());
                LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
            }
#else
            XFLOAT weights_max = AccUtilities::getMaxOnDevice<XFLOAT>(ipartMweight);

            /*
             * Add 50 since we want to stay away from e^88, which approaches the single precision limit.
             * We still want as high numbers as possible to utilize most of the single precision span.
             * Dari - 201710
            */
            AccUtilities::kernel_exponentiate( ipartMweight, 50 - weights_max);
#endif

            CTIC(accMLO->timer,"sort");
#ifdef _HIP_ENABLED
            DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
#elif !defined(_CUDA_ENABLED)
            DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
#endif

            unsigned long ipart_length = (sp.iclass_max-sp.iclass_min+1) * sp.nr_dir * sp.nr_psi * sp.nr_trans;
            size_t offset = sp.nr_dir * sp.nr_psi * sp.nr_trans * sp.iclass_min;

            if (ipart_length > 1)
            {
                //Wrap the current ipart data in a new pointer
                AccPtr<XFLOAT> unsorted_ipart(
                        Mweight,
                        offset,
                        ipart_length);

                long int my_nr_significant_coarse_samples = 0;
                size_t thresholdIdx = 0;
                XFLOAT significant_weight = (XFLOAT)0;
                bool d8_done = false;

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                const int d8_mode = d8hist::mode();
                if (d8_mode > 0)
                {
                    d8hist::D8Result d8 = d8hist::computeThresholdAndArgMax(
                            unsorted_ipart, /*filter_gt_zero=*/true,
                            (double)baseMLO->adaptive_fraction, baseMLO->maximum_significants);
                    if (d8.ok)
                    {
                        if (d8.filtered_size == 0)
                        {
                            std::cerr << std::endl;
                            std::cerr << " fn_img= " << sp.current_img << std::endl;
                            std::cerr << " adaptive_fraction= " << baseMLO->adaptive_fraction << std::endl;
                            std::cerr << " min_diff2= " << op.min_diff2 << std::endl;
                            CRITICAL(ERRFILTEREDZERO);
                        }
                        op.sum_weight = (RFLOAT)d8.sum_weight;
                        thresholdIdx = d8.threshold_idx;
                        my_nr_significant_coarse_samples = (long int)d8.nr_significant;
                        significant_weight = (XFLOAT)d8.significant_weight;
                        if (my_nr_significant_coarse_samples == 0)
                            CRITICAL(ERRNOSIGNIFS);
                        op.max_index.coarseIdx = d8.max_idx;
                        op.max_weight = (XFLOAT)d8.max_val;
                        if (d8_mode == 1)
                        {
                            CTOC(accMLO->timer,"sort");
                            d8_done = true;
                        }
                    }
                }
#endif
                if (!d8_done)
                {
                AccPtr<XFLOAT> filtered = ptrFactory.make<XFLOAT>((size_t)unsorted_ipart.getSize());
#if defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
				filtered.setStreamAccType(devAcc);
#endif

                CUSTOM_ALLOCATOR_REGION_NAME("CASDTW_SORTSUM");

                filtered.accAlloc();

#if defined DEBUG_CUDA || defined DEBUG_HIP
                if (unsorted_ipart.getSize()==0)
                    ACC_PTR_DEBUG_FATAL("Unsorted array size zero.\n");  // Hopefully Impossible
#endif
                size_t filteredSize = AccUtilities::filterGreaterZeroOnDevice<XFLOAT>(unsorted_ipart, filtered);

                if (filteredSize == 0)
                {
                    std::cerr << std::endl;
                    std::cerr << " fn_img= " << sp.current_img << std::endl;
                    std::cerr << " adaptive_fraction= " << baseMLO->adaptive_fraction << std::endl;
                    std::cerr << " min_diff2= " << op.min_diff2 << std::endl;

                    pdf_orientation.dumpAccToFile("error_dump_pdf_orientation");
                    pdf_offset.dumpAccToFile("error_dump_pdf_offset");
                    unsorted_ipart.dumpAccToFile("error_dump_filtered");

                    std::cerr << "Dumped data: error_dump_pdf_orientation, error_dump_pdf_orientation and error_dump_unsorted." << std::endl;

                    CRITICAL(ERRFILTEREDZERO); // "filteredSize == 0"
                }
                filtered.setSize(filteredSize);

                AccPtr<XFLOAT> sorted =         ptrFactory.make<XFLOAT>((size_t)filteredSize);
                AccPtr<XFLOAT> cumulative_sum = ptrFactory.make<XFLOAT>((size_t)filteredSize);
#if defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
				sorted.setStreamAccType(devAcc);
				cumulative_sum.setStreamAccType(devAcc);
#endif

                sorted.accAlloc();
                cumulative_sum.accAlloc();

                AccUtilities::sortOnDevice<XFLOAT>(filtered, sorted);
                AccUtilities::scanOnDevice<XFLOAT>(sorted, cumulative_sum);

                CTOC(accMLO->timer,"sort");

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                const RFLOAT d8_chk_sum = op.sum_weight;
                const XFLOAT d8_chk_sig = significant_weight;
                const size_t d8_chk_maxi = op.max_index.coarseIdx;
#endif
#ifdef _CUDA_ENABLED
                ThresholdSumResult<XFLOAT> tsr = extractThresholdAndSumOnDevice<XFLOAT>(
                        sorted, cumulative_sum, 1.0 - (double)baseMLO->adaptive_fraction, baseMLO->maximum_significants);
                op.sum_weight = (RFLOAT)tsr.sum_weight;
                thresholdIdx = tsr.threshold_idx;
                my_nr_significant_coarse_samples = (long int)tsr.nr_significant;
                significant_weight = tsr.significant_weight;
                if (my_nr_significant_coarse_samples == 0)
                {
                    std::cerr << std::endl;
                    std::cerr << " fn_img= " << sp.current_img << std::endl;
                    std::cerr << " adaptive_fraction= " << baseMLO->adaptive_fraction << std::endl;
                    std::cerr << " threshold= " << (1 - baseMLO->adaptive_fraction) * op.sum_weight << " thresholdIdx= " << thresholdIdx << std::endl;
                    std::cerr << " op.sum_weight[img_id]= " << op.sum_weight << std::endl;
                    std::cerr << " min_diff2= " << op.min_diff2 << std::endl;

                    unsorted_ipart.dumpAccToFile("error_dump_unsorted");
                    filtered.dumpAccToFile("error_dump_filtered");
                    sorted.dumpAccToFile("error_dump_sorted");
                    cumulative_sum.dumpAccToFile("error_dump_cumulative_sum");

                    std::cerr << "Written error_dump_unsorted, error_dump_filtered, error_dump_sorted, and error_dump_cumulative_sum." << std::endl;

                    CRITICAL(ERRNOSIGNIFS); // "my_nr_significant_coarse_samples == 0"
                }
#else
                op.sum_weight = cumulative_sum.getAccValueAt(cumulative_sum.getSize() - 1);

                thresholdIdx = findThresholdIdxInCumulativeSum<XFLOAT>(cumulative_sum,
                        (1 - baseMLO->adaptive_fraction) * op.sum_weight);

                my_nr_significant_coarse_samples = filteredSize - thresholdIdx;

                if (my_nr_significant_coarse_samples == 0)
                {
                    std::cerr << std::endl;
                    std::cerr << " fn_img= " << sp.current_img << std::endl;
                    std::cerr << " adaptive_fraction= " << baseMLO->adaptive_fraction << std::endl;
                    std::cerr << " threshold= " << (1 - baseMLO->adaptive_fraction) * op.sum_weight << " thresholdIdx= " << thresholdIdx << std::endl;
                    std::cerr << " op.sum_weight[img_id]= " << op.sum_weight << std::endl;
                    std::cerr << " min_diff2= " << op.min_diff2 << std::endl;

                    unsorted_ipart.dumpAccToFile("error_dump_unsorted");
                    filtered.dumpAccToFile("error_dump_filtered");
                    sorted.dumpAccToFile("error_dump_sorted");
                    cumulative_sum.dumpAccToFile("error_dump_cumulative_sum");

                    std::cerr << "Written error_dump_unsorted, error_dump_filtered, error_dump_sorted, and error_dump_cumulative_sum." << std::endl;

                    CRITICAL(ERRNOSIGNIFS); // "my_nr_significant_coarse_samples == 0"
                }

                if (baseMLO->maximum_significants > 0 &&
                        my_nr_significant_coarse_samples > baseMLO->maximum_significants)
                {
                    my_nr_significant_coarse_samples = baseMLO->maximum_significants;
                    thresholdIdx = filteredSize - my_nr_significant_coarse_samples;
                }

                significant_weight = sorted.getAccValueAt(thresholdIdx);
#endif

                CTIC(accMLO->timer,"getArgMaxOnDevice");
                std::pair<size_t, XFLOAT> max_pair = AccUtilities::getArgMaxOnDevice<XFLOAT>(unsorted_ipart);
                CTOC(accMLO->timer,"getArgMaxOnDevice");
                op.max_index.coarseIdx = max_pair.first;
                op.max_weight = max_pair.second;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                if (d8_mode == 2 && d8_chk_sum > 0.0)
                {
                    const double rel_sum = std::fabs((double)d8_chk_sum - (double)op.sum_weight) / std::max(1e-30, (double)op.sum_weight);
                    if (d8_chk_maxi != max_pair.first || rel_sum > 1e-4)
                        REPORT_ERROR("RELION_D8_HIST_THRESH=2 coarse self-check mismatch vs CUB");
                    (void)d8_chk_sig;
                }
#endif
                } // end if (!d8_done)

                // Store nr_significant_coarse_samples for this particle
                // Don't do this for multibody, as it would be overwritten for each body,
                // and we also use METADATA_NR_SIGN in the new safeguard for the gold-standard separation
                if (baseMLO->mymodel.nr_bodies == 1)
                    DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NR_SIGN) = (RFLOAT) my_nr_significant_coarse_samples;

                AccPtr<bool> Mcoarse_significant = ptrFactory.make<bool>(ipart_length);
                Mcoarse_significant.setHostPtr(&op.Mcoarse_significant.data[offset]);

                CUSTOM_ALLOCATOR_REGION_NAME("CASDTW_SIG");
                Mcoarse_significant.deviceAlloc();

#ifdef _HIP_ENABLED
                DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
                arrayOverThreshold<XFLOAT>(unsorted_ipart, Mcoarse_significant, significant_weight);
                Mcoarse_significant.cpToHost();
                DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
#elif _CUDA_ENABLED
                arrayOverThreshold<XFLOAT>(unsorted_ipart, Mcoarse_significant, significant_weight);
                Mcoarse_significant.cpToHost();
                DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
#elif defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
				unsorted_ipart.cpToHost();
				unsorted_ipart.streamSync();
				unsorted_ipart.setAccType(accCPU);
				arrayOverThreshold<XFLOAT>(unsorted_ipart, Mcoarse_significant, significant_weight);
#else	// ALTCPU
				arrayOverThreshold<XFLOAT>(unsorted_ipart, Mcoarse_significant, significant_weight);
#endif
            }
            else if (ipart_length == 1)
            {
                op.Mcoarse_significant.data[sp.nr_dir * sp.nr_psi * sp.nr_trans * sp.iclass_min] = 1;
            }
            else
                CRITICAL(ERRNEGLENGTH);
        }
        else
        {

#ifdef _HIP_ENABLED
            for (int exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
                DEBUG_HANDLE_ERROR(hipStreamSynchronize(accMLO->classStreams[exp_iclass]));
            DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
#elif _CUDA_ENABLED
            // cudaStreamPerThread already waited on classEvents at end of getAllSquaredDifferencesFine;
            // record mainEvent after pdf_orientation/pdf_offset uploads so classStreams start concurrently.
            DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->mainEvent, cudaStreamPerThread));
#elif defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
			if (accMLO->useStream())
				for (int exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
					(accMLO->classStreams[exp_iclass])->waitAll();
			devAcc->waitAll();
#endif

            XFLOAT weights_max = std::numeric_limits<XFLOAT>::lowest();

#ifdef _CUDA_ENABLED
            const unsigned n_cstreams = (unsigned)accMLO->classStreams.size();
            uint16_t touched_mask = 0;
            size_t n_active_classes = 0;
            size_t total_active_weights = 0;

            for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
            {
                if ((baseMLO->mymodel.pdf_class[exp_iclass] > 0.) && (FPCMasks[exp_iclass].weightNum > 0) )
                {
                    const unsigned sidx = (unsigned)(exp_iclass % n_cstreams);
                    IndexedDataArray thisClassPassWeights(PassWeights,FPCMasks[exp_iclass]);
                    thisClassPassWeights.weights.setStream(accMLO->classStreams[sidx]);
                    if (!(touched_mask & (1u << sidx)))
                    {
                        DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(accMLO->classStreams[sidx], accMLO->mainEvent, 0));
                        touched_mask |= (uint16_t)(1u << sidx);
                    }

                    const unsigned long cidx = exp_iclass - sp.iclass_min;
                    AccUtilities::kernel_exponentiate_weights_fine(
                            &((~pdf_orientation)      [cidx*sp.nr_dir*sp.nr_psi]),
                            &((~pdf_orientation_zeros)[cidx*sp.nr_dir*sp.nr_psi]),
                            &((~pdf_offset)           [cidx*sp.nr_trans]),
                            &((~pdf_offset_zeros)     [cidx*sp.nr_trans]),
                            ~thisClassPassWeights.weights,
                            (XFLOAT)op.min_diff2,
                            sp.nr_oversampled_rot,
                            sp.nr_oversampled_trans,
                            ~thisClassPassWeights.rot_id,
                            ~thisClassPassWeights.trans_idx,
                            ~FPCMasks[exp_iclass].jobOrigin,
                            ~FPCMasks[exp_iclass].jobExtent,
                            FPCMasks[exp_iclass].jobNum,
                            accMLO->classStreams[sidx]);

                    n_active_classes++;
                    total_active_weights += (size_t)FPCMasks[exp_iclass].weightNum;
                }
            }

            // Wait on at most 16 touched classStreams via GPU events (zero host sync!)
            for (unsigned s = 0; s < n_cstreams; s++)
            {
                if (touched_mask & (1u << s))
                {
                    DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->classEvents[s], accMLO->classStreams[s]));
                    DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(cudaStreamPerThread, accMLO->classEvents[s], 0));
                }
            }

            AccPtr<XFLOAT> local_d_weights_max = ptrFactory.make<XFLOAT>(1);
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
            const bool do_e1_defer_fine = (e1_defer != nullptr && !baseMLO->is_som_iter &&
                                           baseMLO->adaptive_oversampling != 0 &&
                                           !((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc));
            AccPtr<XFLOAT> &d_weights_max = do_e1_defer_fine ? e1_defer->d_weights_max : local_d_weights_max;
#else
            AccPtr<XFLOAT> &d_weights_max = local_d_weights_max;
#endif
            d_weights_max.allAlloc();
            d_weights_max[0] = std::numeric_limits<XFLOAT>::lowest();
            bool weights_max_async_copied = false;

            if (n_active_classes > 0)
            {
                if (total_active_weights == PassWeights.weights.getSize())
                {
                    cudaLaunchReduceMaxOnDevice<XFLOAT>(
                            ~PassWeights.weights, PassWeights.weights.getSize(), ~d_weights_max, ptrFactory, cudaStreamPerThread);
                    const size_t exp_blocks = (PassWeights.weights.getSize() + (size_t)BLOCK_SIZE - 1ULL) / (size_t)BLOCK_SIZE;
                    cuda_kernel_exponentiate_from_dmax<XFLOAT><<<(unsigned)exp_blocks, BLOCK_SIZE, 0, cudaStreamPerThread>>>(
                            ~PassWeights.weights, ~d_weights_max, (XFLOAT)50.0, PassWeights.weights.getSize());
                    LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
                }
                else
                {
                    const unsigned long nr_class_span = sp.iclass_max - sp.iclass_min + 1;
                    AccPtr<XFLOAT> classMax = ptrFactory.make<XFLOAT>(nr_class_span);
                    classMax.deviceAlloc();
                    deviceInitValue<XFLOAT>(classMax, std::numeric_limits<XFLOAT>::lowest());
                    for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
                    {
                        if ((baseMLO->mymodel.pdf_class[exp_iclass] > 0.) && (FPCMasks[exp_iclass].weightNum > 0) )
                        {
                            IndexedDataArray thisClassPassWeights(PassWeights,FPCMasks[exp_iclass]);
                            cudaLaunchReduceMaxOnDevice<XFLOAT>(
                                    ~thisClassPassWeights.weights, thisClassPassWeights.weights.getSize(),
                                    &(~classMax)[exp_iclass - sp.iclass_min], ptrFactory, cudaStreamPerThread);
                        }
                    }
                    cudaLaunchReduceMaxOnDevice<XFLOAT>(
                            ~classMax, (size_t)nr_class_span, ~d_weights_max, ptrFactory, cudaStreamPerThread);
                    for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
                    {
                        if ((baseMLO->mymodel.pdf_class[exp_iclass] > 0.) && (FPCMasks[exp_iclass].weightNum > 0) )
                        {
                            IndexedDataArray thisClassPassWeights(PassWeights,FPCMasks[exp_iclass]);
                            const size_t nw = thisClassPassWeights.weights.getSize();
                            const size_t exp_blocks = (nw + (size_t)BLOCK_SIZE - 1ULL) / (size_t)BLOCK_SIZE;
                            cuda_kernel_exponentiate_from_dmax<XFLOAT><<<(unsigned)exp_blocks, BLOCK_SIZE, 0, cudaStreamPerThread>>>(
                                    ~thisClassPassWeights.weights, ~d_weights_max, (XFLOAT)50.0, nw);
                            LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
                        }
                    }
                }
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                if (!do_e1_defer_fine)
#endif
                {
                    d_weights_max.cpToHost();
                    weights_max_async_copied = true;
                }
            }
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
            if (do_e1_defer_fine)
            {
                e1_defer->n_active_classes = n_active_classes;
                e1_defer->deferred = true;
                return;
            }
#endif
#else
            pdf_offset.streamSync();

            for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++) // TODO could use classStreams
            {
                if ((baseMLO->mymodel.pdf_class[exp_iclass] > 0.) && (FPCMasks[exp_iclass].weightNum > 0) )
                {
                    // Use the constructed mask to build a partial (class-specific) input
                    // (until now, PassWeights has been an empty placeholder. We now create class-partials pointing at it, and start to fill it with stuff)

                    IndexedDataArray thisClassPassWeights(PassWeights,FPCMasks[exp_iclass]);

                    AccPtr<XFLOAT> pdf_orientation_class =       ptrFactory.make<XFLOAT>(sp.nr_dir*sp.nr_psi),
                                   pdf_offset_class =            ptrFactory.make<XFLOAT>(sp.nr_trans);
                    AccPtr<bool>   pdf_orientation_zeros_class = ptrFactory.make<bool>(sp.nr_dir*sp.nr_psi),
                                   pdf_offset_zeros_class =      ptrFactory.make<bool>(sp.nr_trans);
#if defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
					pdf_orientation_class.setStreamAccType(devAcc);
					pdf_offset_class.setStreamAccType(devAcc);
					pdf_orientation_zeros_class.setStreamAccType(devAcc);
					pdf_offset_zeros_class.setStreamAccType(devAcc);
#endif


                    pdf_orientation_class      .setAccPtr(&((~pdf_orientation)      [(exp_iclass-sp.iclass_min)*sp.nr_dir*sp.nr_psi]));
                    pdf_orientation_zeros_class.setAccPtr(&((~pdf_orientation_zeros)[(exp_iclass-sp.iclass_min)*sp.nr_dir*sp.nr_psi]));

                    pdf_offset_class           .setAccPtr(&((~pdf_offset)           [(exp_iclass-sp.iclass_min)*sp.nr_trans]));
                    pdf_offset_zeros_class     .setAccPtr(&((~pdf_offset_zeros)     [(exp_iclass-sp.iclass_min)*sp.nr_trans]));

                    thisClassPassWeights.weights.setStream(accMLO->classStreams[exp_iclass]);

                    AccUtilities::kernel_exponentiate_weights_fine(
                            ~pdf_orientation_class,
                            ~pdf_orientation_zeros_class,
                            ~pdf_offset_class,
                            ~pdf_offset_zeros_class,
                            ~thisClassPassWeights.weights,
                            (XFLOAT)op.min_diff2,
                            sp.nr_oversampled_rot,
                            sp.nr_oversampled_trans,
                            ~thisClassPassWeights.rot_id,
                            ~thisClassPassWeights.trans_idx,
                            ~FPCMasks[exp_iclass].jobOrigin,
                            ~FPCMasks[exp_iclass].jobExtent,
                            FPCMasks[exp_iclass].jobNum,
                            accMLO->classStreams[exp_iclass]);

                    XFLOAT m = AccUtilities::getMaxOnDevice<XFLOAT>(thisClassPassWeights.weights);

                    if (m > weights_max)
                        weights_max = m;
                }
            }

            for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
            {
                if ((baseMLO->mymodel.pdf_class[exp_iclass] > 0.) && (FPCMasks[exp_iclass].weightNum > 0) )
                {
                    IndexedDataArray thisClassPassWeights(PassWeights,FPCMasks[exp_iclass]);

                    thisClassPassWeights.weights.setStream(accMLO->classStreams[exp_iclass]);
                    /*
                     * Add 50 since we want to stay away from e^88, which approaches the single precision limit.
                     * We still want as high numbers as possible to utilize most of the single precision span.
                     * Dari - 201710
                    */
                    AccUtilities::kernel_exponentiate( thisClassPassWeights.weights, 50 - weights_max );
                }
            }

            op.min_diff2 += 50 - weights_max;
#endif
#ifdef _HIP_ENABLED
            for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
                DEBUG_HANDLE_ERROR(hipStreamSynchronize(accMLO->classStreams[exp_iclass]));
            DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
#elif _CUDA_ENABLED
            // Ordered via classEvents -> cudaStreamWaitEvent(cudaStreamPerThread) above
#elif defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
			if (accMLO->useStream())
				for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
					(accMLO->classStreams[exp_iclass])->waitAll();
			devAcc->waitAll();
#endif

            if(baseMLO->is_som_iter) {
                op.sum_weight_class.resize(baseMLO->mymodel.nr_classes, 0);

                for (unsigned long exp_iclass = sp.iclass_min;
                     exp_iclass <= sp.iclass_max; exp_iclass++) // TODO could use classStreams
                {
                    if ((baseMLO->mymodel.pdf_class[exp_iclass] > 0.) &&
                        (FPCMasks[exp_iclass].weightNum > 0)) {
                        IndexedDataArray thisClassPassWeights(PassWeights, FPCMasks[exp_iclass]);
                        op.sum_weight_class[exp_iclass] = AccUtilities::getSumOnDevice(thisClassPassWeights.weights);
                    }
                }
            }

#ifndef _CUDA_ENABLED
            PassWeights.weights.cpToHost(); // On CUDA, storeWeightedSums scatters weights directly on GPU
#endif

            CTIC(accMLO->timer,"sort");
#ifdef _HIP_ENABLED
            DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
#elif _CUDA_ENABLED
            // Already ordered on cudaStreamPerThread
#elif defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
			devAcc->waitAll();
#endif
            size_t weightSize = PassWeights.weights.getSize();
            bool d8_fine_done = false;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
            const int d8_fine_mode = d8hist::mode();
            RFLOAT d8_fine_chk_sum = 0.0;
            size_t d8_fine_chk_maxi = 0;
            if (d8_fine_mode > 0 && weightSize > 0)
            {
                if (baseMLO->adaptive_oversampling != 0)
                {
                    d8hist::D8Result d8 = d8hist::computeThresholdAndArgMax(
                            PassWeights.weights, /*filter_gt_zero=*/false,
                            (double)baseMLO->adaptive_fraction, 0);
                    if (d8.ok)
                    {
                        // computeThresholdAndArgMax synchronized cudaStreamPerThread, so d_weights_max[0] is ready
                        if (d8_fine_mode == 1)
                        {
                            CTOC(accMLO->timer,"sort");
                            weights_max = d_weights_max[0];
                            op.min_diff2 += 50 - weights_max;
                            op.sum_weight = (RFLOAT)d8.sum_weight;
                            if (op.sum_weight == 0)
                                CRITICAL(ERRSUMWEIGHTZERO);
                            my_significant_weight = (XFLOAT)d8.significant_weight;
                            op.nr_significant_fine_samples = (long int)d8.nr_significant;
                            op.max_index.fineIdx = PassWeights.ihidden_overs[d8.max_idx];
                            op.max_weight = (XFLOAT)d8.max_val;
                            d8_fine_done = true;
                        }
                        else
                        {
                            d8_fine_chk_sum = (RFLOAT)d8.sum_weight;
                            d8_fine_chk_maxi = d8.max_idx;
                        }
                    }
                }
                else
                {
                    // adaptive_oversampling == 0: only need min(weights) and d_weights_max[0];
                    // do NOT overwrite op.sum_weight, op.max_weight, or op.max_index.coarseIdx!
                    float min_w = 0.0f;
                    if (d8hist::computeMinOnly(PassWeights.weights, min_w) && d8_fine_mode == 1)
                    {
                        CTOC(accMLO->timer,"sort");
                        weights_max = d_weights_max[0];
                        op.min_diff2 += 50 - weights_max;
                        my_significant_weight = (XFLOAT)min_w;
                        op.nr_significant_fine_samples = (long int)weightSize;
                        d8_fine_done = true;
                    }
                }
            }
#endif
            if (!d8_fine_done)
            {
            AccPtr<XFLOAT> sorted =         ptrFactory.make<XFLOAT>((size_t)weightSize);
            AccPtr<XFLOAT> cumulative_sum = ptrFactory.make<XFLOAT>((size_t)weightSize);
#if defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
			sorted.setStreamAccType(devAcc);
			cumulative_sum.setStreamAccType(devAcc);
#endif

            CUSTOM_ALLOCATOR_REGION_NAME("CASDTW_FINE");

            sorted.accAlloc();
            cumulative_sum.accAlloc();

            AccUtilities::sortOnDevice<XFLOAT>(PassWeights.weights, sorted);
            AccUtilities::scanOnDevice<XFLOAT>(sorted, cumulative_sum);
            CTOC(accMLO->timer,"sort");

            if(baseMLO->adaptive_oversampling!=0)
            {
#ifdef _CUDA_ENABLED
                ThresholdSumResult<XFLOAT> tsr = extractThresholdAndSumOnDevice<XFLOAT>(
                        sorted, cumulative_sum, 1.0 - (double)baseMLO->adaptive_fraction, 0);
                // extractThresholdAndSumOnDevice synchronized cudaStreamPerThread, so d_weights_max[0] is ready
                weights_max = d_weights_max[0];
                op.min_diff2 += 50 - weights_max;
                op.sum_weight = (RFLOAT)tsr.sum_weight;

                if (op.sum_weight==0)
                {
                    std::cerr << std::endl;
                    std::cerr << " fn_img= " << sp.current_img << std::endl;
                    std::cerr << " op.part_id= " << op.part_id << std::endl;
                    std::cerr << " op.min_diff2= " << op.min_diff2 << std::endl;
                    int group_id = baseMLO->mydata.getGroupId(op.part_id);
                    std::cerr << " group_id= " << group_id << std::endl;
                    int optics_group = baseMLO->mydata.getOpticsGroup(op.part_id);
                    std::cerr << " optics_group= " << optics_group << std::endl;
                    std::cerr << " ml_model.scale_correction[group_id]= " << baseMLO->mymodel.scale_correction[group_id] << std::endl;
                    std::cerr << " exp_significant_weight= " << op.significant_weight << std::endl;
                    std::cerr << " exp_max_weight= " << op.max_weight << std::endl;
                    std::cerr << " ml_model.sigma2_noise[optics_group]= " << baseMLO->mymodel.sigma2_noise[optics_group] << std::endl;
                    CRITICAL(ERRSUMWEIGHTZERO); //"op.sum_weight[img_id]==0"
                }

                my_significant_weight = tsr.significant_weight;
                op.nr_significant_fine_samples = (long int)tsr.nr_significant;
#else
                op.sum_weight = cumulative_sum.getAccValueAt(cumulative_sum.getSize() - 1);

                if (op.sum_weight==0)
                {
                    std::cerr << std::endl;
                    std::cerr << " fn_img= " << sp.current_img << std::endl;
                    std::cerr << " op.part_id= " << op.part_id << std::endl;
                    std::cerr << " op.min_diff2= " << op.min_diff2 << std::endl;
                    int group_id = baseMLO->mydata.getGroupId(op.part_id);
                    std::cerr << " group_id= " << group_id << std::endl;
                    int optics_group = baseMLO->mydata.getOpticsGroup(op.part_id);
                    std::cerr << " optics_group= " << optics_group << std::endl;
                    std::cerr << " ml_model.scale_correction[group_id]= " << baseMLO->mymodel.scale_correction[group_id] << std::endl;
                    std::cerr << " exp_significant_weight= " << op.significant_weight << std::endl;
                    std::cerr << " exp_max_weight= " << op.max_weight << std::endl;
                    std::cerr << " ml_model.sigma2_noise[optics_group]= " << baseMLO->mymodel.sigma2_noise[optics_group] << std::endl;
                    CRITICAL(ERRSUMWEIGHTZERO); //"op.sum_weight[img_id]==0"
                }

                size_t thresholdIdx = findThresholdIdxInCumulativeSum<XFLOAT>(cumulative_sum, (1 - baseMLO->adaptive_fraction) * op.sum_weight);
                my_significant_weight = sorted.getAccValueAt(thresholdIdx);
#endif

                CTIC(accMLO->timer,"getArgMaxOnDevice");
                std::pair<size_t, XFLOAT> max_pair = AccUtilities::getArgMaxOnDevice<XFLOAT>(PassWeights.weights);
                CTOC(accMLO->timer,"getArgMaxOnDevice");
                op.max_index.fineIdx = PassWeights.ihidden_overs[max_pair.first];
                op.max_weight = max_pair.second;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                if (d8_fine_mode == 2 && d8_fine_chk_sum > 0.0)
                {
                    const double rel_sum = std::fabs((double)d8_fine_chk_sum - (double)op.sum_weight) / std::max(1e-30, (double)op.sum_weight);
                    if (d8_fine_chk_maxi != max_pair.first || rel_sum > 1e-4)
                        REPORT_ERROR("RELION_D8_HIST_THRESH=2 fine self-check mismatch vs CUB");
                }
#endif
            }
            else
            {
#ifdef _CUDA_ENABLED
                if (weights_max_async_copied)
                    DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
                weights_max = d_weights_max[0];
                op.min_diff2 += 50 - weights_max;
#endif
                my_significant_weight = sorted.getAccValueAt(0);
                op.nr_significant_fine_samples = (long int)weightSize;
            }
            } // end if (!d8_fine_done)
        }
        CTOC(accMLO->timer,"sumweight1");
    }

    op.significant_weight = (RFLOAT) my_significant_weight;

#ifdef TIMING
	if (op.part_id == baseMLO->exp_my_first_part_id)
	{
		if (exp_ipass == 0) baseMLO->timer.toc(baseMLO->TIMING_ESP_WEIGHT1);
		else baseMLO->timer.toc(baseMLO->TIMING_ESP_WEIGHT2);
	}
#endif
}

// ----------------------------------------------------------------------------
// -------------------------- storeWeightedSums -------------------------------
// ----------------------------------------------------------------------------
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
struct E1StoreWSDeferred
{
	AccPtr<XFLOAT> p_weights;
	AccPtr<XFLOAT> p_thr_wsum_prior_offsetxyz_class;
	AccPtr<double> h14res;

	bool deferred = false;
	bool need_scale_buf = false;
	int h14_nact = 0;
	int h14_nsh = 0;
	int sumBlockNum = 0;
	int optics_group = 0;
	int group_id = 0;
	int my_image_size = 0;
	RFLOAT my_pixel_size = 1.;
	long int part_id = 0;
	unsigned metadata_offset = 0;
	RFLOAT min_diff2 = 0.;
	RFLOAT sum_weight = 0.;
	RFLOAT norm_tail = 0.;
	std::vector<long int> collect_mydir;
	std::vector<int> collect_iclass;
	std::vector<int> active_classes;
	MultidimArray<RFLOAT> thr_wsum_sigma2_noise;
	MultidimArray<RFLOAT> thr_wsum_ctf2;

	explicit E1StoreWSDeferred(AccPtrFactory &pf)
		: p_weights(pf.make<XFLOAT>()),
		  p_thr_wsum_prior_offsetxyz_class(pf.make<XFLOAT>()),
		  h14res(pf.make<double>()) {}
	E1StoreWSDeferred(const E1StoreWSDeferred &) = delete;
	E1StoreWSDeferred &operator=(const E1StoreWSDeferred &) = delete;
};

inline void finalizeStoreWeightedSumsBatch(
		MlOptimiser *baseMLO,
		std::vector<std::unique_ptr<E1StoreWSDeferred>> &batch,
		cudaStream_t stream)
{
	bool any = false;
	for (auto &sp : batch)
		if (sp && sp->deferred) { any = true; break; }
	if (!any) return;

	DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));

	const int nr_classes = baseMLO->mymodel.nr_classes;
	const int nr_og = (int)baseMLO->wsum_model.sigma2_noise.size();
	std::vector<std::vector<std::pair<long int, RFLOAT>>> batch_pdf_dir((size_t)nr_classes);
	std::vector<RFLOAT> batch_pdf_class((size_t)nr_classes, 0.);
	std::vector<RFLOAT> batch_prior_offx((size_t)nr_classes, 0.);
	std::vector<RFLOAT> batch_prior_offy((size_t)nr_classes, 0.);
	std::vector<RFLOAT> batch_sumw_group((size_t)nr_og, 0.);
	std::vector<MultidimArray<RFLOAT>> batch_sigma2((size_t)nr_og);
	std::vector<MultidimArray<RFLOAT>> batch_ctf2((size_t)nr_og);
	std::vector<uint8_t> og_touched((size_t)nr_og, 0u);
	std::vector<std::pair<int, std::pair<RFLOAT, RFLOAT>>> batch_scale_updates;
	RFLOAT batch_sigma2_offset = 0.;
	RFLOAT batch_avg_norm = 0.;
	RFLOAT batch_dLL = 0.;
	RFLOAT batch_Pmax = 0.;

	for (auto &sp : batch)
	{
		if (!sp || !sp->deferred) continue;
		E1StoreWSDeferred &s = *sp;
		const int og = s.optics_group;
		if (!og_touched[(size_t)og])
		{
			batch_sigma2[(size_t)og].initZeros(XSIZE(baseMLO->wsum_model.sigma2_noise[og]));
			batch_ctf2[(size_t)og].initZeros(XSIZE(baseMLO->wsum_model.sumw_ctf2[og]));
			og_touched[(size_t)og] = 1u;
		}

		// 1. Collect2 sums
		const size_t sigma2_off = 3 * (size_t)s.sumBlockNum;
		const RFLOAT ps2 = s.my_pixel_size * s.my_pixel_size;
		for (int n = 0; n < s.sumBlockNum; n++)
		{
			const RFLOAT pw = (RFLOAT)s.p_weights[n];
			const int ic = s.collect_iclass[(size_t)n];
			const long int md = s.collect_mydir[(size_t)n];
			if (md >= 0)
			{
				auto &spv = batch_pdf_dir[(size_t)ic];
				if (!spv.empty() && spv.back().first == md)
					spv.back().second += pw;
				else
					spv.emplace_back(md, pw);
			}
			batch_sumw_group[(size_t)og] += pw;
			batch_pdf_class[(size_t)ic] += pw;
			batch_sigma2_offset += ps2 * (RFLOAT)s.p_thr_wsum_prior_offsetxyz_class[sigma2_off + (size_t)n];
			if (baseMLO->mymodel.ref_dim == 2)
			{
				batch_prior_offx[(size_t)ic] += s.my_pixel_size * (RFLOAT)s.p_thr_wsum_prior_offsetxyz_class[(size_t)n];
				batch_prior_offy[(size_t)ic] += s.my_pixel_size * (RFLOAT)s.p_thr_wsum_prior_offsetxyz_class[(size_t)s.sumBlockNum + (size_t)n];
			}
		}

		// 2. H14-S2 shell sums
		RFLOAT exp_norm = s.norm_tail;
		RFLOAT exp_aa = 0., exp_xa = 0.;
		const int nsh = s.h14_nsh;
		if (baseMLO->do_scale_correction && s.need_scale_buf)
		{
			for (int q = 0; q < s.h14_nact; q++)
			{
				const int ic = s.active_classes[(size_t)q];
				const int max_ires = std::min(nsh, (int)XSIZE(baseMLO->mymodel.data_vs_prior_class[ic]));
				for (int ires = 0; ires < max_ires; ires++)
					if (DIRECT_A1D_ELEM(baseMLO->mymodel.data_vs_prior_class[ic], ires) > 3.)
					{
						exp_aa += s.h14res[(size_t)q * nsh + ires];
						exp_xa += s.h14res[(size_t)(s.h14_nact + q) * nsh + ires];
					}
			}
		}
		if (nsh > 0)
		{
			const double *sum_s = &s.h14res[(size_t)2 * s.h14_nact * nsh];
			for (int ires = 0; ires < nsh; ires++)
			{
				s.thr_wsum_sigma2_noise.data[ires] += sum_s[ires];
				exp_norm += sum_s[ires];
			}
		}

		// 3. Norm correction & scale correction
		if (baseMLO->do_norm_correction)
		{
			RFLOAT old_norm = DIRECT_A2D_ELEM(baseMLO->exp_metadata, s.metadata_offset, METADATA_NORM);
			old_norm /= baseMLO->mymodel.avg_norm_correction;
			RFLOAT normcorr = old_norm * sqrt(exp_norm * 2.);
			batch_avg_norm += normcorr;
			DIRECT_A2D_ELEM(baseMLO->exp_metadata, s.metadata_offset, METADATA_NORM) = normcorr;
			if (normcorr > 10.)
			{
				std::cout << " WARNING: norm_correction= " << normcorr
				          << " for particle " << s.part_id
				          << "; Are your groups large enough? Or is the reference on the correct greyscale?" << std::endl;
			}
		}
		if (baseMLO->do_scale_correction)
		{
			const RFLOAT sc = baseMLO->mymodel.scale_correction[s.group_id];
			batch_scale_updates.push_back({s.group_id, {exp_xa / sc, exp_aa / (sc * sc)}});
		}

		// 4. dLL & Pmax
		RFLOAT logsigma2 = 0.;
		if (og < (int)baseMLO->cached_logsigma2_per_image.size())
		{
			logsigma2 = baseMLO->cached_logsigma2_per_image[og];
		}
		else
		{
			RFLOAT remap_ls = (baseMLO->mymodel.ori_size * baseMLO->mymodel.pixel_size) / (s.my_image_size * s.my_pixel_size);
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(baseMLO->Mresol_fine[og])
			{
				int ires = DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[og], n);
				int ires_remapped = ROUND(remap_ls * ires);
				if (ires > 0 && ires_remapped < XSIZE(baseMLO->mymodel.sigma2_noise[og]))
					logsigma2 += log(2. * PI * DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[og], ires_remapped));
			}
		}
		const RFLOAT dLL = log(s.sum_weight) - s.min_diff2 - logsigma2;
		DIRECT_A2D_ELEM(baseMLO->exp_metadata, s.metadata_offset, METADATA_DLL) = dLL;
		batch_dLL += dLL;
		batch_Pmax += DIRECT_A2D_ELEM(baseMLO->exp_metadata, s.metadata_offset, METADATA_PMAX);

		// 5. Fold remapped sigma2_noise & ctf2 into per-OG batch buffers outside critical section
		const int og_img_sz = baseMLO->mydata.getOpticsImageSize(og);
		const RFLOAT og_ps = baseMLO->mydata.getOpticsPixelSize(og);
		const RFLOAT remap = (baseMLO->mymodel.ori_size * baseMLO->mymodel.pixel_size) / (og_img_sz * og_ps);
		const int max_s2 = (int)XSIZE(batch_sigma2[(size_t)og]);
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(s.thr_wsum_sigma2_noise)
		{
			int i_resam = ROUND(i * remap);
			if (i_resam < max_s2)
			{
				DIRECT_A1D_ELEM(batch_sigma2[(size_t)og], i_resam) += DIRECT_A1D_ELEM(s.thr_wsum_sigma2_noise, i);
				DIRECT_A1D_ELEM(batch_ctf2[(size_t)og], i_resam) += DIRECT_A1D_ELEM(s.thr_wsum_ctf2, i);
			}
		}

		// Free small pinned/device buffers immediately
		s.p_weights.freeIfSet();
		s.p_thr_wsum_prior_offsetxyz_class.freeIfSet();
		s.h14res.freeIfSet();
	}
	// CUDA <= 11.x cudafe++ emits the range-for's closing scope after a directly following #pragma,
	// attaching the pragma to '}' (host compile error). An empty statement keeps them apart.
	(void)0;

	// Single global critical section for the entire batch of B particles!
	#pragma omp critical(AccMLO_global)
	{
		for (int og = 0; og < nr_og; og++)
		{
			if (!og_touched[(size_t)og]) continue;
			baseMLO->wsum_model.sigma2_noise[og] += batch_sigma2[(size_t)og];
			baseMLO->wsum_model.sumw_ctf2[og] += batch_ctf2[(size_t)og];
			baseMLO->wsum_model.sumw_group[og] += batch_sumw_group[(size_t)og];
		}
		if (baseMLO->do_scale_correction)
		{
			for (const auto &u : batch_scale_updates)
			{
				baseMLO->wsum_model.wsum_signal_product[u.first] += u.second.first;
				baseMLO->wsum_model.wsum_reference_power[u.first] += u.second.second;
			}
		}
		for (int n = 0; n < nr_classes; n++)
		{
			baseMLO->wsum_model.pdf_class[n] += batch_pdf_class[(size_t)n];
			if (baseMLO->mymodel.ref_dim == 2)
			{
				XX(baseMLO->wsum_model.prior_offset_class[n]) += batch_prior_offx[(size_t)n];
				YY(baseMLO->wsum_model.prior_offset_class[n]) += batch_prior_offy[(size_t)n];
			}
			RFLOAT *dst = baseMLO->wsum_model.pdf_direction[n].data;
			const long int ndir = (long int)XSIZE(baseMLO->wsum_model.pdf_direction[n]);
			for (const auto &kv : batch_pdf_dir[(size_t)n])
				if (kv.first >= 0 && kv.first < ndir)
					dst[kv.first] += kv.second;
		}
		baseMLO->wsum_model.sigma2_offset += batch_sigma2_offset;
		if (baseMLO->do_norm_correction)
			baseMLO->wsum_model.avg_norm_correction += batch_avg_norm;
		baseMLO->wsum_model.LL += batch_dLL;
		baseMLO->wsum_model.ave_Pmax += batch_Pmax;
	}
}
#endif

template<class MlClass>
void storeWeightedSums(OptimisationParamters &op, SamplingParameters &sp,
						MlOptimiser *baseMLO,
						MlClass *accMLO,
						IndexedDataArray &FinePassWeights,
						ProjectionParams &ProjectionData,
						std::vector<IndexedDataArrayMask > &FPCMasks,
						AccPtrFactory ptrFactory,
						int ibody, AccPtrBundle &bundleSWS,
						AccPtrBundle *savedAllEulers = NULL,
						const std::vector<size_t> *savedEulerOffsets = NULL,
						bool haveSavedEulers = false
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
						, E1StoreWSDeferred *e1_sws = nullptr
#endif
						)
{
#ifdef TIMING
	if (op.part_id == baseMLO->exp_my_first_part_id)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_WSUM);
#endif
	CTIC(accMLO->timer,"store_init");

	// Re-do below because now also want unmasked images AND if (stricht_highres_exp >0.) then may need to resize
	std::vector<MultidimArray<Complex > > dummy;
	std::vector<std::vector<MultidimArray<Complex > > > dummy2;
	MultidimArray<RFLOAT> exp_local_STMulti;
	bool do_subtomo_correction = YSIZE(op.FstMulti) > 1;

	int group_id = baseMLO->mydata.getGroupId(op.part_id);
	int optics_group = baseMLO->mydata.getOpticsGroup(op.part_id);
	RFLOAT my_pixel_size = baseMLO->mydata.getImagePixelSize(op.part_id);
	int my_image_size = baseMLO->mydata.getOpticsImageSize(optics_group);

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	TomoS10Data *ts10_sws_pre = tomoS10Get(op);
	const int sws_s10np = baseMLO->image_current_size[optics_group];
	const int sws_s10nph = sws_s10np / 2 + 1;
	const size_t sws_s10_sz = (size_t)sws_s10np * (size_t)sws_s10nph;
	const bool sws_ctf_premul = baseMLO->mydata.obsModel.getCtfPremultiplied(optics_group);
	const bool sws_mresol_match =
			(sws_s10_sz > 0 && baseMLO->Mresol_fine[optics_group].data != NULL &&
			 (size_t)baseMLO->Mresol_fine[optics_group].nzyxdim == sws_s10_sz &&
			 baseMLO->Mresol_fine[optics_group].zdim == 1 &&
			 baseMLO->Mresol_fine[optics_group].ydim == sws_s10np &&
			 baseMLO->Mresol_fine[optics_group].xdim == sws_s10nph);
	const bool tomo_gpu_ctf2_eligible =
			(sws_ctf_premul && tomoRefineOptMode() >= 1 &&
			 ts10_sws_pre != nullptr && ts10_sws_pre->ready() &&
			 !accMLO->dataIs3D && !do_subtomo_correction && baseMLO->do_map &&
			 sp.nr_images > 0 && baseMLO->image_full_size[optics_group] > 0 &&
			 sws_mresol_match &&
			 sws_s10np <= ts10_sws_pre->cy && sws_s10nph <= ts10_sws_pre->cx);
	const bool skip_precalc_sws =
			(ts10_sws_pre != nullptr && ts10_sws_pre->ready() &&
			 baseMLO->do_map && !do_subtomo_correction &&
			 (!sws_ctf_premul || tomo_gpu_ctf2_eligible) &&
			 !h7s10::checking() && tomoRefineOptMode() == 1 &&
			 sws_s10np <= ts10_sws_pre->cy && sws_s10nph <= ts10_sws_pre->cx);
	if (skip_precalc_sws)
	{
		tomoFillLocalMinvsigma2(baseMLO, op, sp, optics_group, sws_s10np);
	}
	else
	{
		if (ts10_sws_pre != nullptr && (!ts10_sws_pre->hostValid || !ts10_sws_pre->ctfHostValid))
			tomoS10EnsureHost(op);
		baseMLO->precalculateShiftedImagesCtfsAndInvSigma2s(false, true, op.part_id, sp.current_oversampling, op.metadata_offset, // inserted SHWS 12112015
				sp.itrans_min, sp.itrans_max, op.Fimg, op.Fimg_nomask, op.Fctf, op.old_offset, dummy2, dummy2,
				op.local_Fctf, op.local_sqrtXi2, op.local_Minvsigma2, op.FstMulti, exp_local_STMulti);
	}
#else
	baseMLO->precalculateShiftedImagesCtfsAndInvSigma2s(false, true, op.part_id, sp.current_oversampling, op.metadata_offset, // inserted SHWS 12112015
			sp.itrans_min, sp.itrans_max, op.Fimg, op.Fimg_nomask, op.Fctf, op.old_offset, dummy2, dummy2,
			op.local_Fctf, op.local_sqrtXi2, op.local_Minvsigma2, op.FstMulti, exp_local_STMulti);
#endif

    // In doThreadPrecalculateShiftedImagesCtfsAndInvSigma2s() the origin of the op.local_Minvsigma2s was omitted.
    // Set those back here
    DIRECT_MULTIDIM_ELEM(op.local_Minvsigma2, 0) = 1. / (baseMLO->sigma2_fudge * DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[optics_group], 0));

	// For norm_correction and scale_correction of all images of this particle
	RFLOAT exp_wsum_norm_correction = 0.;
	RFLOAT exp_wsum_scale_correction_XA = 0., exp_wsum_scale_correction_AA = 0.;
	double exp_wsum_part_scale_XA = 0., exp_wsum_part_scale_AA = 0.;
	const bool do_pps = baseMLO->shouldUpdatePerParticleScale() && !baseMLO->shouldUseDeepJointPPS();
	RFLOAT thr_wsum_signal_product_spectra = 0., thr_wsum_reference_power_spectra = 0.;
	MultidimArray<RFLOAT> thr_wsum_sigma2_noise, thr_wsum_ctf2, thr_wsum_stMulti;

    thr_wsum_sigma2_noise.initZeros(baseMLO->image_full_size[optics_group]/2 + 1);
    thr_wsum_ctf2.initZeros(baseMLO->image_full_size[optics_group]/2 + 1);
    if (do_subtomo_correction)
        thr_wsum_stMulti.initZeros(baseMLO->image_full_size[optics_group]/2 + 1);

	std::vector<RFLOAT> oversampled_translations_x, oversampled_translations_y, oversampled_translations_z;
	bool have_warned_small_scale = false;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	const size_t e1_expected_img_sz = (size_t)baseMLO->image_current_size[optics_group] *
	                                  (size_t)(baseMLO->image_current_size[optics_group] / 2 + 1);
	h14::ShellMap *e1_h14sm = (e1_sws != nullptr && !do_pps && h14::wdiffMode() == 1 && i86tab::mode() != 2 &&
	                           !baseMLO->do_skip_maximization && sp.nr_images == 1 && !accMLO->dataIs3D &&
	                           !op.is_tomo && !baseMLO->do_helical_refine && baseMLO->mymodel.nr_bodies == 1 &&
	                           (baseMLO->mymodel.ref_dim == 3 || baseMLO->mymodel.ref_dim == 2) &&
	                           !((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc) &&
	                           !(baseMLO->do_skip_align || baseMLO->do_skip_rotate) &&
	                           !baseMLO->is_som_iter && !do_subtomo_correction &&
	                           op.local_Minvsigma2.nzyxdim == e1_expected_img_sz)
		? h14::shellMap(accMLO->h14shells, optics_group, MULTIDIM_ARRAY(baseMLO->Mresol_fine[optics_group]),
		                (size_t)MULTIDIM_SIZE(baseMLO->Mresol_fine[optics_group]),
		                e1_expected_img_sz, ptrFactory)
		: NULL;
	const bool use_e1_sws = (e1_h14sm != NULL);
#endif

	// Make local copies of weighted sums (except BPrefs, which are too big)
	// so that there are not too many mutex locks below
	// Wave 14A (D3, adapted from moritztng/tt-cryo relion5-sparse-pdf-dir):
	// Sparse per-particle direction weights avoid O(NrDirections) alloc/zero and serial dense critical-section adds.
	static const bool d3_sparse_pdf_dir = []() {
		const char *e = std::getenv("RELION_SPARSE_PDF_DIR");
		return !(e && *e && std::atoi(e) == 0);
	}();
	std::vector<MultidimArray<RFLOAT> > thr_wsum_pdf_direction;
	std::vector<std::vector<std::pair<long int, RFLOAT> > > thr_wsum_pdf_dir_sparse;
	std::vector<RFLOAT> thr_wsum_norm_correction, thr_wsum_pdf_class, thr_wsum_prior_offsetx_class, thr_wsum_prior_offsety_class;
	RFLOAT thr_wsum_sigma2_offset, thr_sumw_group;
	MultidimArray<RFLOAT> thr_metadata, zeroArray;
	// wsum_pdf_direction is a 1D-array (of length sampling.NrDirections()) for each class
	if (!(baseMLO->do_skip_align || baseMLO->do_skip_rotate))
	{
		if (d3_sparse_pdf_dir)
		{
			thr_wsum_pdf_dir_sparse.resize(baseMLO->mymodel.nr_classes * baseMLO->mymodel.nr_bodies);
		}
		else
		{
			zeroArray.initZeros(baseMLO->sampling.NrDirections());
			thr_wsum_pdf_direction.resize(baseMLO->mymodel.nr_classes * baseMLO->mymodel.nr_bodies, zeroArray);
		}
	}
	// sumw_group is a RFLOAT for each group
	thr_sumw_group= 0.;
	// wsum_pdf_class is a RFLOAT for each class
	thr_wsum_pdf_class.resize(baseMLO->mymodel.nr_classes, 0.);
	if (baseMLO->mymodel.ref_dim == 2)
	{
		thr_wsum_prior_offsetx_class.resize(baseMLO->mymodel.nr_classes, 0.);
		thr_wsum_prior_offsety_class.resize(baseMLO->mymodel.nr_classes, 0.);
	}
	// wsum_sigma2_offset is just a RFLOAT
	thr_wsum_sigma2_offset = 0.;
	CTOC(accMLO->timer,"store_init");

#ifdef _SYCL_ENABLED
	deviceStream_t devAcc = accMLO->getSyclDevice();
#endif
	/*=======================================================================================
	                           COLLECT 2 AND SET METADATA
	=======================================================================================*/

	CTIC(accMLO->timer,"collect_data_2");
	unsigned long nr_transes = sp.nr_trans*sp.nr_oversampled_trans;
	unsigned long nr_fake_classes = (sp.iclass_max-sp.iclass_min+1);
	unsigned long oversamples = sp.nr_oversampled_trans * sp.nr_oversampled_rot;
	std::vector<long int> block_nums(nr_fake_classes);

    // Hoist class-invariant otrans_x/y/z out of exp_iclass loop (shared across all classes; only x2y2z2 is per-class)
    size_t otrans_x      = 0*(size_t)nr_transes;
    size_t otrans_y      = 1*(size_t)nr_transes;
    size_t otrans_z      = 2*(size_t)nr_transes;
    size_t otrans_x2y2z2 = 3*(size_t)nr_transes;

    AccPtr<XFLOAT>          oo_otrans = ptrFactory.make<XFLOAT>((size_t)(3 + nr_fake_classes)*nr_transes);

    oo_otrans.allAlloc();

    const RFLOAT old_offset_x_all = XX(op.old_offset);
    const RFLOAT old_offset_y_all = YY(op.old_offset);
    const RFLOAT old_offset_z_all = accMLO->shiftsIs3D ? ZZ(op.old_offset) : (RFLOAT)0.;
    const bool do_helical_trans = (baseMLO->do_helical_refine && !baseMLO->ignore_helical_symmetry);

    CTIC(accMLO->timer,"collect_data_2_pre_kernel");

    // Precompute otrans_x/y/z ONCE outside the exp_iclass loop (keep double precision for exact x2y2z2 parity)
    std::vector<double> h_otrans_x((size_t)nr_transes);
    std::vector<double> h_otrans_y((size_t)nr_transes);
    std::vector<double> h_otrans_z(accMLO->shiftsIs3D ? (size_t)nr_transes : (size_t)0);
    for (long int itrans = 0, iitrans = 0; itrans < sp.nr_trans; itrans++)
    {
        baseMLO->sampling.getTranslationsInPixel(itrans, baseMLO->adaptive_oversampling, my_pixel_size,
                oversampled_translations_x, oversampled_translations_y, oversampled_translations_z,
                do_helical_trans);
        for (long int iover_trans = 0; iover_trans < sp.nr_oversampled_trans; iover_trans++, iitrans++)
        {
            const double xshift = old_offset_x_all + oversampled_translations_x[iover_trans];
            const double yshift = old_offset_y_all + oversampled_translations_y[iover_trans];
            h_otrans_x[iitrans] = xshift;
            h_otrans_y[iitrans] = yshift;
            oo_otrans[otrans_x + iitrans] = xshift;
            oo_otrans[otrans_y + iitrans] = yshift;
            if (accMLO->shiftsIs3D)
            {
                const double zshift = old_offset_z_all + oversampled_translations_z[iover_trans];
                h_otrans_z[iitrans] = zshift;
                oo_otrans[otrans_z + iitrans] = zshift;
            }
            else
                oo_otrans[otrans_z + iitrans] = (XFLOAT)0.;
        }
    }

    int sumBlockNum =0;

    for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
    {
        unsigned long fake_class = exp_iclass-sp.iclass_min; // if we only have the third class to do, the third class will be the "first" we do, i.e. the "fake" first.
        if ((baseMLO->mymodel.pdf_class[exp_iclass] == 0.) || (ProjectionData.class_entries[exp_iclass] == 0) )
            continue;

        // Use the constructed mask to construct a partial class-specific input
        IndexedDataArray thisClassFinePassWeights(FinePassWeights,FPCMasks[exp_iclass]);

        // Re-define the job-partition of the indexedArray of weights so that the collect-kernel can work with it.
        block_nums[fake_class] = makeJobsForCollect(thisClassFinePassWeights, FPCMasks[exp_iclass], ProjectionData.orientation_num[exp_iclass]);

        bundleSWS.pack(FPCMasks[exp_iclass].jobOrigin);
        bundleSWS.pack(FPCMasks[exp_iclass].jobExtent);

        sumBlockNum+=block_nums[fake_class];

        RFLOAT myprior_x(0.), myprior_y(0.), myprior_z(0.);

        if (baseMLO->mymodel.ref_dim == 2 && baseMLO->mymodel.nr_bodies == 1)
        {
            myprior_x = XX(baseMLO->mymodel.prior_offset_class[exp_iclass]);
            myprior_y = YY(baseMLO->mymodel.prior_offset_class[exp_iclass]);
        }
        else
        {
            myprior_x = XX(op.prior);
            myprior_y = YY(op.prior);
            if (accMLO->shiftsIs3D)
                myprior_z = ZZ(op.prior);
        }

        /*======================================================
                            COLLECT 2
        ======================================================*/

        XFLOAT *dst_x2y2z2 = &oo_otrans[otrans_x2y2z2 + fake_class*nr_transes];
        if (!do_helical_trans)
        {
            if (accMLO->shiftsIs3D)
            {
                for (unsigned long iitrans = 0; iitrans < nr_transes; iitrans++)
                {
                    const RFLOAT diffx = myprior_x - h_otrans_x[iitrans];
                    const RFLOAT diffy = myprior_y - h_otrans_y[iitrans];
                    const RFLOAT diffz = myprior_z - h_otrans_z[iitrans];
                    dst_x2y2z2[iitrans] = diffx*diffx + diffy*diffy + diffz*diffz;
                }
            }
            else
            {
                for (unsigned long iitrans = 0; iitrans < nr_transes; iitrans++)
                {
                    const RFLOAT diffx = myprior_x - h_otrans_x[iitrans];
                    const RFLOAT diffy = myprior_y - h_otrans_y[iitrans];
                    dst_x2y2z2[iitrans] = diffx*diffx + diffy*diffy;
                }
            }
        }
        else
        {
            // Preserve exact helical coordinate transformation semantics
            for (unsigned long iitrans = 0; iitrans < nr_transes; iitrans++)
            {
                const double yshift = h_otrans_y[iitrans];
                const double zshift = accMLO->shiftsIs3D ? h_otrans_z[iitrans] : 0.;

                RFLOAT mypriors_len2 = myprior_x * myprior_x + myprior_y * myprior_y;
                if (accMLO->shiftsIs3D)
                    mypriors_len2 += myprior_z * myprior_z;

                if (mypriors_len2 > 0.00001)
                {
                    RFLOAT rot_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
                    RFLOAT tilt_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
                    RFLOAT psi_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
                    transformCartesianAndHelicalCoords(myprior_x, myprior_y, myprior_z, myprior_x, myprior_y, myprior_z, rot_deg, tilt_deg, psi_deg,
                                                       (accMLO->shiftsIs3D) ? (3) : (2), CART_TO_HELICAL_COORDS);
                }

                RFLOAT diffy = myprior_y - yshift;
                RFLOAT diffz = 0;
                if (accMLO->shiftsIs3D)
                    diffz = myprior_z - zshift;

                dst_x2y2z2[iitrans] = diffy*diffy + diffz*diffz;
            }
        }
    }

    bundleSWS.cpToDevice();
    oo_otrans.cpToDevice();

#ifdef _HIP_ENABLED
    DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
#elif !defined(_CUDA_ENABLED)
    DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
#endif

    // here we introduce offsets for the clases in an array as it is more efficient to
    // copy one big array to/from GPU rather than four small arrays
    size_t offsetx_class = 0*(size_t)sumBlockNum;
    size_t offsety_class = 1*(size_t)sumBlockNum;
    size_t offsetz_class = 2*(size_t)sumBlockNum;
    size_t sigma2_offset = 3*(size_t)sumBlockNum;

    AccPtr<XFLOAT> local_p_weights = ptrFactory.make<XFLOAT>((size_t)sumBlockNum);
    AccPtr<XFLOAT> local_p_thr_wsum_prior_offsetxyz_class = ptrFactory.make<XFLOAT>((size_t)sumBlockNum*4);
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
    if (use_e1_sws)
    {
        e1_sws->p_weights.setSize((size_t)sumBlockNum);
        e1_sws->p_thr_wsum_prior_offsetxyz_class.setSize((size_t)sumBlockNum * 4);
    }
    AccPtr<XFLOAT> &p_weights = use_e1_sws ? e1_sws->p_weights : local_p_weights;
    AccPtr<XFLOAT> &p_thr_wsum_prior_offsetxyz_class = use_e1_sws ? e1_sws->p_thr_wsum_prior_offsetxyz_class : local_p_thr_wsum_prior_offsetxyz_class;
#else
    AccPtr<XFLOAT> &p_weights = local_p_weights;
    AccPtr<XFLOAT> &p_thr_wsum_prior_offsetxyz_class = local_p_thr_wsum_prior_offsetxyz_class;
#endif

    p_weights.allAlloc();
    p_thr_wsum_prior_offsetxyz_class.allAlloc();
    CTOC(accMLO->timer,"collect_data_2_pre_kernel");
    int partial_pos=0;

    for (long int exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
    {
        long int fake_class = exp_iclass-sp.iclass_min; // if we only have the third class to do, the third class will be the "first" we do, i.e. the "fake" first.
        if ((baseMLO->mymodel.pdf_class[exp_iclass] == 0.) || (ProjectionData.class_entries[exp_iclass] == 0) )
            continue;

        // Use the constructed mask to construct a partial class-specific input
        IndexedDataArray thisClassFinePassWeights(FinePassWeights,FPCMasks[exp_iclass]);

        long int cpos=fake_class*nr_transes;
        int block_num = block_nums[fake_class];

        runCollect2jobs(block_num,
                    &(~oo_otrans)[otrans_x],               // shared otrans_x
                    &(~oo_otrans)[otrans_y],               // shared otrans_y
                    &(~oo_otrans)[otrans_z],               // shared otrans_z
                    &(~oo_otrans)[otrans_x2y2z2+cpos],     // per-class x2y2z2
                    ~thisClassFinePassWeights.weights,
                    (XFLOAT)op.significant_weight,
                    (XFLOAT)op.sum_weight,
                    sp.nr_trans,
                    sp.nr_oversampled_trans,
                    sp.nr_oversampled_rot,
                    oversamples,
                    (baseMLO->do_skip_align || baseMLO->do_skip_rotate ),
                    &(~p_weights)[partial_pos],
                    &(~p_thr_wsum_prior_offsetxyz_class)[offsetx_class+partial_pos],
                    &(~p_thr_wsum_prior_offsetxyz_class)[offsety_class+partial_pos],
                    &(~p_thr_wsum_prior_offsetxyz_class)[offsetz_class+partial_pos],
                    &(~p_thr_wsum_prior_offsetxyz_class)[sigma2_offset+partial_pos],
                    ~thisClassFinePassWeights.rot_idx,
                    ~thisClassFinePassWeights.trans_idx,
                    ~FPCMasks[exp_iclass].jobOrigin,
                    ~FPCMasks[exp_iclass].jobExtent,
                    accMLO->dataIs3D,
#ifdef _HIP_ENABLED
                    hipStreamPerThread);
        LAUNCH_PRIVATE_ERROR(hipGetLastError(),accMLO->errorStatus);
#else
                    cudaStreamPerThread);
        LAUNCH_PRIVATE_ERROR(cudaGetLastError(),accMLO->errorStatus);
#endif

        partial_pos+=block_num;
    }

    CTIC(accMLO->timer,"collect_data_2_post_kernel");
    p_weights.cpToHost();
    p_thr_wsum_prior_offsetxyz_class.cpToHost();

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
    if (use_e1_sws)
    {
        // Defer sync to batch end! Pre-extract (mydir, iclass) while FinePassWeights & FPCMasks are alive.
        e1_sws->sumBlockNum = sumBlockNum;
        e1_sws->collect_mydir.assign((size_t)sumBlockNum, -1L);
        e1_sws->collect_iclass.assign((size_t)sumBlockNum, 0);
        int ppos = 0;
        for (long int iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
        {
            long int fake_class = iclass - sp.iclass_min;
            if ((baseMLO->mymodel.pdf_class[iclass] == 0.) || (ProjectionData.class_entries[iclass] == 0))
                continue;
            int block_num = block_nums[fake_class];
            for (long int n = ppos; n < ppos + block_num; n++)
            {
                int ior = FinePassWeights.rot_id[FPCMasks[iclass].jobOrigin[n - ppos] + FPCMasks[iclass].firstPos];
                long int idir = floor(ior / sp.nr_psi);
                long int mydir = (baseMLO->mymodel.orientational_prior_mode == NOPRIOR)
                                 ? idir : op.pointer_dir_nonzeroprior[idir];
                e1_sws->collect_mydir[(size_t)n] = mydir;
                e1_sws->collect_iclass[(size_t)n] = (int)iclass;
            }
            ppos += block_num;
        }
    }
    else
#endif
    {
#ifdef _HIP_ENABLED
    DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
#else
    DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
#endif
    int iorient = 0;
    partial_pos=0;
    for (long int iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
    {
        long int fake_class = iclass-sp.iclass_min; // if we only have the third class to do, the third class will be the "first" we do, i.e. the "fake" first.
        if ((baseMLO->mymodel.pdf_class[iclass] == 0.) || (ProjectionData.class_entries[iclass] == 0) )
            continue;
        int block_num = block_nums[fake_class];

        for (long int n = partial_pos; n < partial_pos+block_num; n++)
        {
            iorient= FinePassWeights.rot_id[FPCMasks[iclass].jobOrigin[n-partial_pos]+FPCMasks[iclass].firstPos];
            long int mydir, idir=floor(iorient/sp.nr_psi);
            if (baseMLO->mymodel.orientational_prior_mode == NOPRIOR)
                mydir = idir;
            else
                mydir = op.pointer_dir_nonzeroprior[idir];

            // store partials according to indices of the relevant dimension
            if (!(baseMLO->do_skip_align || baseMLO->do_skip_rotate))
            {
                unsigned ithr_wsum_pdf_direction = baseMLO->mymodel.nr_bodies > 1 ? ibody : iclass;
                if (d3_sparse_pdf_dir)
                {
                    auto &spv = thr_wsum_pdf_dir_sparse[ithr_wsum_pdf_direction];
                    if (!spv.empty() && spv.back().first == mydir)
                        spv.back().second += (RFLOAT)p_weights[n];
                    else
                        spv.emplace_back(mydir, (RFLOAT)p_weights[n]);
                }
                else
                {
                    DIRECT_MULTIDIM_ELEM(thr_wsum_pdf_direction[ithr_wsum_pdf_direction], mydir) += p_weights[n];
                }
            }
            thr_sumw_group                                                               += p_weights[n];
            thr_wsum_pdf_class[iclass]                                                   += p_weights[n];

            thr_wsum_sigma2_offset                                                       += my_pixel_size * my_pixel_size * p_thr_wsum_prior_offsetxyz_class[sigma2_offset+n];

            if (baseMLO->mymodel.ref_dim == 2)
            {
                thr_wsum_prior_offsetx_class[iclass] += my_pixel_size * p_thr_wsum_prior_offsetxyz_class[offsetx_class+n];
                thr_wsum_prior_offsety_class[iclass] += my_pixel_size * p_thr_wsum_prior_offsetxyz_class[offsety_class+n];
            }
        }
        partial_pos+=block_num;
    } // end loop iclass
    }
    CTOC(accMLO->timer,"collect_data_2_post_kernel");

	/*======================================================
	                     SET METADATA
	======================================================*/

	std::vector< RFLOAT> oversampled_rot, oversampled_tilt, oversampled_psi;
    CTIC(accMLO->timer,"setMetadata");

    if(baseMLO->adaptive_oversampling!=0)
        op.max_index.fineIndexToFineIndices(sp); // set partial indices corresponding to the found max_index, to be used below
    else
        op.max_index.coarseIndexToCoarseIndices(sp);

    baseMLO->sampling.getTranslationsInPixel(op.max_index.itrans, baseMLO->adaptive_oversampling, my_pixel_size,
            oversampled_translations_x, oversampled_translations_y, oversampled_translations_z,
            (baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry));

    //TODO We already have rot, tilt and psi don't calculated them again
    if(baseMLO->do_skip_align || baseMLO->do_skip_rotate)
           baseMLO->sampling.getOrientations(sp.idir_min, sp.ipsi_min, baseMLO->adaptive_oversampling, oversampled_rot, oversampled_tilt, oversampled_psi,
                   op.pointer_dir_nonzeroprior, op.directions_prior, op.pointer_psi_nonzeroprior, op.psi_prior);
    else
           baseMLO->sampling.getOrientations(op.max_index.idir, op.max_index.ipsi, baseMLO->adaptive_oversampling, oversampled_rot, oversampled_tilt, oversampled_psi,
                op.pointer_dir_nonzeroprior, op.directions_prior, op.pointer_psi_nonzeroprior, op.psi_prior);

    RFLOAT rot = oversampled_rot[op.max_index.ioverrot];
    RFLOAT tilt = oversampled_tilt[op.max_index.ioverrot];
    RFLOAT psi = oversampled_psi[op.max_index.ioverrot];

    int icol_rot  = (baseMLO->mymodel.nr_bodies == 1) ? METADATA_ROT  : 0 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
    int icol_tilt = (baseMLO->mymodel.nr_bodies == 1) ? METADATA_TILT : 1 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
    int icol_psi  = (baseMLO->mymodel.nr_bodies == 1) ? METADATA_PSI  : 2 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
    int icol_xoff = (baseMLO->mymodel.nr_bodies == 1) ? METADATA_XOFF : 3 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
    int icol_yoff = (baseMLO->mymodel.nr_bodies == 1) ? METADATA_YOFF : 4 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;
    int icol_zoff = (baseMLO->mymodel.nr_bodies == 1) ? METADATA_ZOFF : 5 + METADATA_LINE_LENGTH_BEFORE_BODIES + (ibody) * METADATA_NR_BODY_PARAMS;

    RFLOAT old_rot = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_rot);
    DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_rot) = rot;
    RFLOAT old_tilt = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_tilt);
    DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_tilt) = tilt;
    RFLOAT old_psi = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_psi);
    DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_psi) = psi;

    int shiftdim = (accMLO->shiftsIs3D) ? 3 : 2 ;
    Matrix1D<RFLOAT> shifts(shiftdim);

    XX(shifts) = XX(op.old_offset) + oversampled_translations_x[op.max_index.iovertrans];
    YY(shifts) = YY(op.old_offset) + oversampled_translations_y[op.max_index.iovertrans];
    if (accMLO->shiftsIs3D)
    {
        ZZ(shifts) = ZZ(op.old_offset) + oversampled_translations_z[op.max_index.iovertrans];
    }

    // Use oldpsi-angle to rotate back the XX(exp_old_offset[img_id]) + oversampled_translations_x[iover_trans] and
    if ( (baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry) )
        transformCartesianAndHelicalCoords(shifts, shifts, old_rot, old_tilt, old_psi, HELICAL_TO_CART_COORDS);

    if (baseMLO->do_focused_center_pivot)
    {
        RFLOAT pcom_x = 0., pcom_y = 0.;
        baseMLO->computeFocusedComShift2D(rot, tilt, psi, my_pixel_size, pcom_x, pcom_y);
        XX(shifts) += pcom_x;
        YY(shifts) += pcom_y;
    }

    DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_xoff) = XX(shifts);
    DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_yoff) = YY(shifts);
    if (accMLO->shiftsIs3D)
        DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, icol_zoff) = ZZ(shifts);

    if (ibody == 0)
    {
        DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CLASS) = (RFLOAT)op.max_index.iclass + 1;
        RFLOAT pmax = op.max_weight/op.sum_weight;
        if(pmax>1) //maximum normalised probability weight is (unreasonably) larger than unity
        {
            std::cerr << " op.max_weight= " << op.max_weight << " op.sum_weight= " << op.sum_weight << std::endl;
            CRITICAL("Relion is finding a normalised probability greater than 1");
        }
        DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PMAX) = pmax;
    }
    CTOC(accMLO->timer,"setMetadata");
	CTOC(accMLO->timer,"collect_data_2");


	/*=======================================================================================
	                                   MAXIMIZATION
	=======================================================================================*/

	if (!baseMLO->do_skip_maximization)
	{
		CTIC(accMLO->timer,"maximization");

        int group_id = baseMLO->mydata.getGroupId(op.part_id);
        bool ctf_premultiplied = baseMLO->mydata.obsModel.getCtfPremultiplied(optics_group);

		long unsigned translation_num((sp.itrans_max - sp.itrans_min + 1) * sp.nr_oversampled_trans);

		size_t trans_x_offset = 0*(size_t)translation_num;
		size_t trans_y_offset = 1*(size_t)translation_num;
		size_t trans_z_offset = 2*(size_t)translation_num;

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		TomoS10Data *ts10_sws = tomoS10Get(op);
		const int s10np_sws = baseMLO->image_current_size[optics_group];
		const int s10nph_sws = s10np_sws / 2 + 1;
		const size_t s10_img_sz_sws = (size_t)s10np_sws * (size_t)s10nph_sws;
		XFLOAT *ts10_minv_sws = (ts10_sws != nullptr && ts10_sws->ready() && baseMLO->do_map &&
				s10np_sws <= ts10_sws->cy && s10nph_sws <= ts10_sws->cx)
			? tomoS10PassMinv(accMLO, op, ptrFactory, s10_img_sz_sws, s10np_sws, optics_group, 1)
			: NULL;
		const bool ts10_sws_chk = (ts10_minv_sws != NULL) && (h7s10::checking() || tomoRefineOptMode() == 2);
		const bool ts10_sws_nohost = (ts10_minv_sws != NULL) && !ts10_sws_chk;

		const size_t tomo_sws_trans_bytes = (size_t)sp.nr_images * (size_t)translation_num * 3ULL * sizeof(XFLOAT);
		const size_t tomo_sws_euler_bytes = (size_t)sp.nr_images * (size_t)ProjectionData.orientationNumAllClasses * 9ULL * sizeof(XFLOAT);
		const bool tomo_hoist_sws = (tomoRefineOptMode() == 1 && op.is_tomo && !accMLO->dataIs3D && accMLO->refIs3D &&
				sp.nr_images > 1 && !do_pps && !use_e1_sws && !do_subtomo_correction &&
				!(baseMLO->do_helical_refine && !baseMLO->ignore_helical_symmetry) &&
				h14::wdiffMode() != 2 && i86tab::mode() != 2 &&
				ts10_sws_nohost &&
				tomo_sws_trans_bytes <= (32ULL << 20) &&
				tomo_sws_euler_bytes <= (32ULL << 20));
#else
		const bool tomo_hoist_sws = false;
#endif

		AccPtr<XFLOAT> trans_xyz = ptrFactory.make<XFLOAT>(
				tomo_hoist_sws ? ((size_t)sp.nr_images * (size_t)translation_num * 3) : ((size_t)translation_num * 3));
#ifdef _SYCL_ENABLED
		trans_xyz.setStreamAccType(devAcc);
#endif
		trans_xyz.allAlloc();

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		// Hoisted Mode A multi-tilt device buffers (allocated once, reused across tilts via GPU stream events,
		// eliminating per-tilt host syncs, per-tilt sorted_weights scatters, and per-tilt wdiff2s reductions)
		AccPtr<XFLOAT> hoisted_Fimgs = ptrFactory.make<XFLOAT>();
		AccPtr<XFLOAT> hoisted_ctfs = ptrFactory.make<XFLOAT>();
		AccPtr<XFLOAT> hoisted_Minvsigma2s = ptrFactory.make<XFLOAT>();
		AccPtr<XFLOAT> hoisted_wdiff2s = ptrFactory.make<XFLOAT>();
		AccPtr<XFLOAT> hoisted_sorted_weights = ptrFactory.make<XFLOAT>();
		AccPtr<XFLOAT> hoisted_all_eulers = ptrFactory.make<XFLOAT>();
		AccPtr<XFLOAT> hoisted_i86tab_buf = ptrFactory.make<XFLOAT>();
		h14::ShellMap *hoisted_h14sm = NULL;
		if (tomo_hoist_sws)
		{
			std::vector<RFLOAT> base_tx((size_t)translation_num), base_ty((size_t)translation_num), base_tz((size_t)translation_num);
			int j_b = 0;
			for (long int itrans = 0; itrans < (sp.itrans_max - sp.itrans_min + 1); itrans++)
			{
				baseMLO->sampling.getTranslationsInPixel(itrans, baseMLO->adaptive_oversampling, my_pixel_size,
						oversampled_translations_x, oversampled_translations_y, oversampled_translations_z, false);
				for (long int iover_trans = 0; iover_trans < (long int)oversampled_translations_x.size(); iover_trans++, j_b++)
				{
					base_tx[j_b] = oversampled_translations_x[iover_trans] + XX(op.old_offset);
					base_ty[j_b] = oversampled_translations_y[iover_trans] + YY(op.old_offset);
					base_tz[j_b] = (accMLO->shiftsIs3D ? oversampled_translations_z[iover_trans] : (RFLOAT)0.) + ZZ(op.old_offset);
				}
			}
			const double inv_full_sws = -2.0 * PI / (double)baseMLO->image_full_size[optics_group];
			for (unsigned long t_img = 0; t_img < sp.nr_images; t_img++)
			{
				const size_t tbase = (size_t)t_img * (size_t)translation_num * 3;
				for (unsigned long jt = 0; jt < translation_num; jt++)
				{
					RFLOAT xs = base_tx[jt], ys = base_ty[jt], zs = base_tz[jt];
					baseMLO->mydata.getTranslationInTiltSeries(op.part_id, t_img, xs, ys, zs, xs, ys, zs);
					trans_xyz[tbase + trans_x_offset + jt] = (XFLOAT)(xs * inv_full_sws);
					trans_xyz[tbase + trans_y_offset + jt] = (XFLOAT)(ys * inv_full_sws);
					trans_xyz[tbase + trans_z_offset + jt] = (XFLOAT)(zs * inv_full_sws);
				}
			}
			trans_xyz.cpToDevice();

			hoisted_Fimgs.setSize(4 * s10_img_sz_sws);
			hoisted_Fimgs.deviceAlloc();
			hoisted_ctfs.setSize(s10_img_sz_sws);
			hoisted_ctfs.deviceAlloc();
			hoisted_Minvsigma2s.setSize(s10_img_sz_sws);
			hoisted_Minvsigma2s.deviceAlloc();
			HANDLE_ERROR(cudaMemcpyAsync(~hoisted_Minvsigma2s, ts10_minv_sws, s10_img_sz_sws * sizeof(XFLOAT),
					cudaMemcpyDeviceToDevice, hoisted_Minvsigma2s.getStream()));

			const bool need_scale_hoist = baseMLO->do_scale_correction || do_pps;
			const size_t wdiff_hoist_sz = need_scale_hoist
				? ((size_t)(baseMLO->mymodel.nr_classes * s10_img_sz_sws) * 2 + s10_img_sz_sws)
				: s10_img_sz_sws;
			hoisted_h14sm = (h14::wdiffMode() != 0)
				? h14::shellMap(accMLO->h14shells, optics_group, MULTIDIM_ARRAY(baseMLO->Mresol_fine[optics_group]),
						(size_t)MULTIDIM_SIZE(baseMLO->Mresol_fine[optics_group]), s10_img_sz_sws, ptrFactory)
				: NULL;
			hoisted_wdiff2s.setSize(wdiff_hoist_sz);
			if (hoisted_h14sm != NULL)
				hoisted_wdiff2s.accAlloc();
			else
				hoisted_wdiff2s.allAlloc();
			hoisted_wdiff2s.accInit(0);

			hoisted_sorted_weights.setSize((size_t)(ProjectionData.orientationNumAllClasses * translation_num));
			hoisted_sorted_weights.deviceAlloc();
			if (hoisted_sorted_weights.getSize() > 0)
				deviceInitValue<XFLOAT>(hoisted_sorted_weights, std::numeric_limits<XFLOAT>::lowest());
			size_t h_cpos = 0;
			for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
			{
				if ((baseMLO->mymodel.pdf_class[iclass] == 0.) || (ProjectionData.class_entries[iclass] == 0))
					continue;
				IndexedDataArray thisClassFPW(FinePassWeights, FPCMasks[iclass]);
				const size_t n_w = thisClassFPW.weights.getSize();
				if (n_w > 0)
				{
					const int scatter_blocks = (int)((n_w + ELEMENTWISE_BLOCK_SIZE - 1) / ELEMENTWISE_BLOCK_SIZE);
					cuda_kernel_scatter_weights<<<scatter_blocks, ELEMENTWISE_BLOCK_SIZE, 0, cudaStreamPerThread>>>(
						~thisClassFPW.weights, ~thisClassFPW.rot_idx, ~thisClassFPW.trans_idx,
						&(~hoisted_sorted_weights)[h_cpos], n_w, translation_num);
					LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
				}
				h_cpos += (size_t)ProjectionData.orientation_num[iclass] * (size_t)translation_num;
			}

			if (ProjectionData.orientationNumAllClasses > 0)
			{
				hoisted_all_eulers.setSize((size_t)sp.nr_images * (size_t)ProjectionData.orientationNumAllClasses * 9);
				hoisted_all_eulers.allAlloc();
			}
		}

		// STA-1a (Mode A --stack2d): Async FP64 GPU accumulation of thr_wsum_ctf2 for rlnCtfPremultiplied=1.
		// Launched on cudaStreamPerThread before the img_id loop so its ~1-2 KB D2H finishes alongside wdiff2s sync.
		AccPtr<double> tomo_gpu_ctf2_buf = ptrFactory.make<double>();
		bool tomo_gpu_ctf2_launched = false;
		if (tomo_gpu_ctf2_eligible && XSIZE(thr_wsum_ctf2) > 0)
		{
			int *d_mresol_fine = tomoS10MresolFine(accMLO, optics_group, baseMLO->Mresol_fine[optics_group], ptrFactory);
			if (d_mresol_fine != NULL)
			{
				const int n_shells = (int)XSIZE(thr_wsum_ctf2);
				const int max_s = (sws_s10nph < n_shells) ? sws_s10nph : n_shells;
				const int smem_shells = (max_s <= 2048) ? max_s : 0;
				const size_t smem_bytes = (size_t)smem_shells * sizeof(double);
				const double ctf2_myscale = (double)XMIPP_MAX(0.001, baseMLO->mymodel.scale_correction[group_id]);
				const bool identity = (sws_s10np == ts10_sws_pre->cy && sws_s10nph == ts10_sws_pre->cx);
				const int threads = 256;
				const int blocks_x = (int)((sws_s10_sz + (size_t)threads - 1) / (size_t)threads);
				const int imgs_per_block = 16;
				const int blocks_y = ((int)sp.nr_images + imgs_per_block - 1) / imgs_per_block;
				const dim3 ctf2_grid((unsigned)blocks_x, (unsigned)blocks_y);

				tomo_gpu_ctf2_buf.setSize((size_t)n_shells);
				tomo_gpu_ctf2_buf.setStream(cudaStreamPerThread);
				tomo_gpu_ctf2_buf.allAlloc();
				tomo_gpu_ctf2_buf.accInit(0);
				cuda_kernel_tomo_sum_ctf2<<<ctf2_grid, threads, smem_bytes, cudaStreamPerThread>>>(
						~(*ts10_sws_pre->fctf),
						d_mresol_fine,
						~tomo_gpu_ctf2_buf,
						(int)sp.nr_images,
						sws_s10np,
						sws_s10nph,
						ts10_sws_pre->cy,
						ts10_sws_pre->cx,
						identity ? 1 : 0,
						baseMLO->do_ctf_correction ? 1 : 0,
						n_shells,
						smem_shells,
						imgs_per_block,
						ctf2_myscale);
				LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
				tomo_gpu_ctf2_buf.cpToHost();
				tomo_gpu_ctf2_launched = true;
			}
		}
#endif

        for (unsigned long img_id = 0; img_id < sp.nr_images; img_id++)
		{

			/*======================================================
			                     TRANSLATIONS
			======================================================*/

			const size_t t_slice_base_sws = tomo_hoist_sws ? ((size_t)img_id * (size_t)translation_num * 3) : (size_t)0;
			if (!tomo_hoist_sws)
			{
				int j = 0;
				for (long int itrans = 0; itrans < (sp.itrans_max - sp.itrans_min + 1); itrans++)
				{
					//TODO Called multiple time to generate same list, reuse the same list
					baseMLO->sampling.getTranslationsInPixel(itrans, baseMLO->adaptive_oversampling, my_pixel_size,
							oversampled_translations_x, oversampled_translations_y, oversampled_translations_z,
							(baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry));

					for (long int iover_trans = 0; iover_trans < oversampled_translations_x.size(); iover_trans++)
					{
						RFLOAT xshift(0.), yshift(0.), zshift(0.);

						xshift = oversampled_translations_x[iover_trans];
						yshift = oversampled_translations_y[iover_trans];
						if (accMLO->shiftsIs3D)
							zshift = oversampled_translations_z[iover_trans];

	                    if (op.is_tomo)
	                    {
	                        // op.old_offset was not yet applied for subtomos!
	                        // For helices: op.old_offset is in HELICAL COORDS, not CART_COORDS!
	                        xshift += XX(op.old_offset);
	                        yshift += YY(op.old_offset);
	                        zshift += ZZ(op.old_offset);
	                    }

						if ( (baseMLO->do_helical_refine) && (! baseMLO->ignore_helical_symmetry) )
						{
							RFLOAT rot_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
							RFLOAT tilt_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
							RFLOAT psi_deg = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
							transformCartesianAndHelicalCoords(xshift, yshift, zshift, xshift, yshift, zshift, rot_deg, tilt_deg, psi_deg,
	                                                           (accMLO->shiftsIs3D) ? (3) : (2), HELICAL_TO_CART_COORDS);
						}

	                    if (op.is_tomo)
	                    {
	                        baseMLO->mydata.getTranslationInTiltSeries(op.part_id, img_id,
	                                                                   xshift, yshift, zshift,
	                                                                   xshift, yshift, zshift);
	                    }

	                    trans_xyz[trans_x_offset+j] = -2 * PI * xshift / (double)baseMLO->image_full_size[optics_group];
						trans_xyz[trans_y_offset+j] = -2 * PI * yshift / (double)baseMLO->image_full_size[optics_group];
						trans_xyz[trans_z_offset+j] = -2 * PI * zshift / (double)baseMLO->image_full_size[optics_group];
						j ++;
					}
				}

				trans_xyz.cpToDevice();
			}


			/*======================================================
			                     IMAGES
			======================================================*/

			CUSTOM_ALLOCATOR_REGION_NAME("TRANS_3");

			CTIC(accMLO->timer,"translation_3");

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			h7s10::ParticleData *s10pd = (!op.is_tomo) ? h7s10::get(op.s10) : NULL;
			const int s10np = baseMLO->image_current_size[optics_group], s10nph = s10np / 2 + 1;
			XFLOAT *s10minv = NULL;
			const bool use_ts10_sws = (ts10_minv_sws != NULL);
			if (use_ts10_sws)
				s10minv = ts10_minv_sws;
			else if (s10pd != NULL && s10pd->ready() && img_id == 0 && baseMLO->do_map &&
					s10np <= s10pd->cy && s10nph <= s10pd->cx)
				s10minv = h7s10Minv(accMLO, op, optics_group, (size_t) s10np * s10nph, 1, ptrFactory);
			const bool s10host = (s10minv == NULL) || h7s10::checking() || (use_ts10_sws && ts10_sws_chk);
			if (s10host)
			{
				if (op.is_tomo)
					tomoS10EnsureHost(op);
				else
					h7s10EnsureHost(op);
			}
#else
			const bool s10host = true;
#endif
			MultidimArray<Complex > Fimg, Fimg_nonmask;
			unsigned long image_size;
			if (s10host)
			{
				windowFourierTransform(op.Fimg[img_id], Fimg, baseMLO->image_current_size[optics_group]); //TODO PO isen't this already done in getFourierTransformsAndCtfs?
				windowFourierTransform(op.Fimg_nomask[img_id], Fimg_nonmask, baseMLO->image_current_size[optics_group]);
				image_size = Fimg.nzyxdim;
			}
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			else
				image_size = (unsigned long) s10np * s10nph;
#endif

			size_t re_offset = 0*(size_t)image_size;
			size_t im_offset = 1*(size_t)image_size;
			size_t re_nomask_offset = 2*(size_t)image_size;
			size_t im_nomask_offset = 3*(size_t)image_size;

			AccPtr<XFLOAT> local_Fimgs = ptrFactory.make<XFLOAT>(tomo_hoist_sws ? (size_t)0 : (4*(size_t)image_size));
#ifdef _SYCL_ENABLED
			local_Fimgs.setStreamAccType(devAcc);
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			AccPtr<XFLOAT> &Fimgs = tomo_hoist_sws ? hoisted_Fimgs : local_Fimgs;
#else
			AccPtr<XFLOAT> &Fimgs = local_Fimgs;
#endif
			if (!tomo_hoist_sws)
			{
				if (s10host) Fimgs.allAlloc();
				else Fimgs.deviceAlloc();
			}

			for (unsigned long i = 0; s10host && i < image_size; i ++)
			{
				Fimgs[re_offset+i] = Fimg.data[i].real;
				Fimgs[im_offset+i] = Fimg.data[i].imag;
				Fimgs[re_nomask_offset+i] = Fimg_nonmask.data[i].real;
				Fimgs[im_nomask_offset+i] = Fimg_nonmask.data[i].imag;
			}

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (s10minv == NULL)
#endif
			Fimgs.cpToDevice();

			CTOC(accMLO->timer,"translation_3");


			/*======================================================
			                       SCALE
			======================================================*/

			XFLOAT part_scale(1.);

			if (baseMLO->do_scale_correction)
			{
				part_scale = baseMLO->mymodel.scale_correction[group_id];
				if (part_scale > 10000.)
				{
					std::cerr << " rlnMicrographScaleCorrection= " << part_scale << " group= " << group_id + 1 << std::endl;
					CRITICAL(ERRHIGHSCALE);
				}
				else if (part_scale < 0.001)
				{
					if (!have_warned_small_scale)
					{
						std::cout << " WARNING: ignoring group " << group_id + 1 << " with very small or negative scale (" << part_scale <<
								"); Use larger groups for more stable scale estimates." << std::endl;
						have_warned_small_scale = true;
					}
					part_scale = 0.001;
				}
			}

			AccPtr<XFLOAT> local_ctfs = ptrFactory.make<XFLOAT>(tomo_hoist_sws ? (size_t)0 : (size_t)image_size);
#ifdef _SYCL_ENABLED
			local_ctfs.setStreamAccType(devAcc);
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			AccPtr<XFLOAT> &ctfs = tomo_hoist_sws ? hoisted_ctfs : local_ctfs;
#else
			AccPtr<XFLOAT> &ctfs = local_ctfs;
#endif
			if (!tomo_hoist_sws)
			{
				if (s10host) ctfs.allAlloc();
				else ctfs.deviceAlloc();
			}

			if (baseMLO->do_ctf_correction)
			{
				for (unsigned long i = 0; s10host && i < image_size; i++)
					ctfs[i] = (XFLOAT) op.local_Fctf[img_id].data[i] * part_scale;
			}
			else //TODO should be handled by memset
			{
				for (unsigned long i = 0; s10host && i < image_size; i++)
					ctfs[i] = part_scale;
			}

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (s10minv == NULL)
#endif
			ctfs.cpToDevice();

			/*======================================================
			                       MINVSIGMA
			======================================================*/

			AccPtr<XFLOAT> local_Minvsigma2s = ptrFactory.make<XFLOAT>(tomo_hoist_sws ? (size_t)0 : (size_t)image_size);
#ifdef _SYCL_ENABLED
			local_Minvsigma2s.setStreamAccType(devAcc);
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			AccPtr<XFLOAT> &Minvsigma2s = tomo_hoist_sws ? hoisted_Minvsigma2s : local_Minvsigma2s;
#else
			AccPtr<XFLOAT> &Minvsigma2s = local_Minvsigma2s;
#endif
			if (!tomo_hoist_sws)
			{
				if (s10host) Minvsigma2s.allAlloc();
				else Minvsigma2s.deviceAlloc();
			}

			if (baseMLO->do_map)
				for (unsigned long i = 0; s10host && i < image_size; i++)
					Minvsigma2s[i] = op.local_Minvsigma2.data[i];
			else
				for (unsigned long i = 0; s10host && i < image_size; i++)
					Minvsigma2s[i] = 1;

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (s10minv != NULL)
			{
				if (use_ts10_sws)
				{
					const bool identity = (s10np == ts10_sws->cy && s10nph == ts10_sws->cx);
					const size_t t_off = (size_t)img_id * ts10_sws->nF;
					h7s10::cuda_kernel_s10_sws<<<(int) ((image_size + 255) / 256), 256, 0, Fimgs.getStream()>>>(
							((const float2 *) ~(*ts10_sws->fimg)) + t_off,
							((const float2 *) ~(*ts10_sws->fimgNomask)) + t_off,
							(~(*ts10_sws->fctf)) + t_off,
							~Fimgs, ~ctfs, s10np, s10nph, ts10_sws->cy, ts10_sws->cx, identity ? 1 : 0,
							baseMLO->do_ctf_correction ? 1 : 0, part_scale);
					LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
					if (!tomo_hoist_sws)
						HANDLE_ERROR(cudaMemcpyAsync(~Minvsigma2s, s10minv, image_size * sizeof(XFLOAT), cudaMemcpyDeviceToDevice, Minvsigma2s.getStream()));
					if (ts10_sws_chk)
					{
						h7s10::checkEqual(~Fimgs, Fimgs.getHostPtr(), 4 * image_size, Fimgs.getStream(), "tomo sws Fimgs", (long) op.part_id);
						h7s10::checkEqual(~ctfs, ctfs.getHostPtr(), image_size, ctfs.getStream(), "tomo sws ctfs", (long) op.part_id);
						h7s10::checkEqual(~Minvsigma2s, Minvsigma2s.getHostPtr(), image_size, Minvsigma2s.getStream(), "tomo sws Minvsigma2s", (long) op.part_id);
					}
				}
				else
				{
					const bool identity = (s10np == s10pd->cy && s10nph == s10pd->cx);
					h7s10::cuda_kernel_s10_sws<<<(int) ((image_size + 255) / 256), 256, 0, Fimgs.getStream()>>>(
							(const float2 *) ~(*s10pd->fimg), (const float2 *) ~(*s10pd->fimgNomask), ~(*s10pd->fctf),
							~Fimgs, ~ctfs, s10np, s10nph, s10pd->cy, s10pd->cx, identity ? 1 : 0,
							baseMLO->do_ctf_correction ? 1 : 0, part_scale);
					LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
					HANDLE_ERROR(cudaMemcpyAsync(~Minvsigma2s, s10minv, image_size * sizeof(XFLOAT), cudaMemcpyDeviceToDevice, Minvsigma2s.getStream()));
					if (h7s10::checking())
					{
						h7s10::checkEqual(~Fimgs, Fimgs.getHostPtr(), 4 * image_size, Fimgs.getStream(), "sws Fimgs", (long) op.part_id);
						h7s10::checkEqual(~ctfs, ctfs.getHostPtr(), image_size, ctfs.getStream(), "sws ctfs", (long) op.part_id);
						h7s10::checkEqual(~Minvsigma2s, Minvsigma2s.getHostPtr(), image_size, Minvsigma2s.getStream(), "sws Minvsigma2s", (long) op.part_id);
					}
				}
			}
			else
				Minvsigma2s.cpToDevice();
#else
			Minvsigma2s.cpToDevice();
#endif

			/*======================================================
			                      CLASS LOOP
			======================================================*/

			CUSTOM_ALLOCATOR_REGION_NAME("wdiff2s");

#ifdef _CUDA_ENABLED
			const bool need_scale_buf = baseMLO->do_scale_correction || do_pps;
#else
			const bool need_scale_buf = true;
#endif
			size_t wdiff2s_buf = need_scale_buf
				? ((size_t)(baseMLO->mymodel.nr_classes*image_size)*2 + (size_t)image_size)
				: (size_t)image_size;
			size_t AA_offset  = 0;
			size_t XA_offset  = need_scale_buf ? (size_t)(baseMLO->mymodel.nr_classes*image_size) : 0;
			size_t sum_offset = need_scale_buf ? (size_t)(baseMLO->mymodel.nr_classes*image_size)*2 : 0;

			AccPtr<XFLOAT> local_wdiff2s = ptrFactory.make<XFLOAT>(tomo_hoist_sws ? (size_t)0 : wdiff2s_buf);
#ifdef _SYCL_ENABLED
			local_wdiff2s.setStreamAccType(devAcc);
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			AccPtr<XFLOAT> &wdiff2s = tomo_hoist_sws ? hoisted_wdiff2s : local_wdiff2s;
			// H14-S2 (adapted from genisvalentin/relion): per-shell sums on device instead of downloading wdiff2s.
			// Disabled when do_pps is active (per-pixel inv_s2 weighting in host loop).
			h14::ShellMap *h14sm = tomo_hoist_sws ? hoisted_h14sm :
					(use_e1_sws ? e1_h14sm :
					((!do_pps && h14::wdiffMode() != 0) ?
					h14::shellMap(accMLO->h14shells, optics_group, MULTIDIM_ARRAY(baseMLO->Mresol_fine[optics_group]),
							(size_t) MULTIDIM_SIZE(baseMLO->Mresol_fine[optics_group]), image_size, ptrFactory) : NULL));
			if (!tomo_hoist_sws)
			{
				if (h14sm != NULL && h14::wdiffMode() != 2)
					wdiff2s.accAlloc();
				else
					wdiff2s.allAlloc();
				wdiff2s.accInit(0);
			}
#else
			AccPtr<XFLOAT> &wdiff2s = local_wdiff2s;
			wdiff2s.allAlloc();
			wdiff2s.accInit(0);
#endif

			unsigned long AAXA_pos=0;

			CUSTOM_ALLOCATOR_REGION_NAME("BP_data");

			// Loop from iclass_min to iclass_max to deal with seed generation in first iteration
			AccPtr<XFLOAT> local_sorted_weights = ptrFactory.make<XFLOAT>(
					tomo_hoist_sws ? (size_t)0 : (size_t)(ProjectionData.orientationNumAllClasses * translation_num));
#ifdef _SYCL_ENABLED
			local_sorted_weights.setStreamAccType(devAcc);
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			AccPtr<XFLOAT> &sorted_weights = tomo_hoist_sws ? hoisted_sorted_weights : local_sorted_weights;
#else
			AccPtr<XFLOAT> &sorted_weights = local_sorted_weights;
#endif
#ifdef _CUDA_ENABLED
			if (!tomo_hoist_sws)
			{
				sorted_weights.deviceAlloc();
				if (sorted_weights.getSize() > 0)
					deviceInitValue<XFLOAT>(sorted_weights, std::numeric_limits<XFLOAT>::lowest());
			}
#else
			sorted_weights.allAlloc();
#endif
			std::vector<AccPtr<XFLOAT> > eulers(baseMLO->mymodel.nr_classes, ptrFactory.make<XFLOAT>());

#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
			const bool reuseSavedEulers = (haveSavedEulers && savedAllEulers != NULL && savedEulerOffsets != NULL &&
			                               !op.is_tomo && sp.nr_images == 1);
#else
			const bool reuseSavedEulers = false;
#endif

			Matrix2D<RFLOAT> MBL_sws, MBR_sws;
			if (!reuseSavedEulers)
			{
				if (baseMLO->mymodel.nr_bodies > 1)
				{
					Matrix2D<RFLOAT> Aori;
					RFLOAT rot_ori = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_ROT);
					RFLOAT tilt_ori = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_TILT);
					RFLOAT psi_ori = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PSI);
					Euler_angles2matrix(rot_ori, tilt_ori, psi_ori, Aori, false);

					MBL_sws = Aori * (baseMLO->mymodel.orient_bodies[ibody]).transpose() * baseMLO->A_rot90;
					MBR_sws = baseMLO->mymodel.orient_bodies[ibody];
				}
				Matrix2D<RFLOAT> mag;
				if (op.is_tomo)
					mag = baseMLO->mydata.getRotationMatrix(op.part_id, img_id);
				else
					mag.initIdentity(3);
				mag = baseMLO->mydata.obsModel.applyAnisoMag(mag, optics_group);
				mag = baseMLO->mydata.obsModel.applyScaleDifference(mag, optics_group, baseMLO->mymodel.ori_size, baseMLO->mymodel.pixel_size);
				if (!mag.isIdentity())
				{
					if (MBL_sws.mdimx == 3 && MBL_sws.mdimy == 3) MBL_sws = mag * MBL_sws;
					else MBL_sws = mag;
				}
			}

			unsigned long classPos = 0;
			size_t hoisted_euler_ori_pos = 0;
#ifdef _CUDA_ENABLED
			const unsigned n_cstreams = (unsigned)accMLO->classStreams.size();
#endif
		#ifdef _HIP_ENABLED
            for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
				DEBUG_HANDLE_ERROR(hipStreamSynchronize(accMLO->classStreams[exp_iclass]));
			DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
        #elif _CUDA_ENABLED
			// All uploads/init/scatter happen on cudaStreamPerThread; mainEvent synchronizes classStreams below.
		#elif _SYCL_ENABLED
			if (accMLO->useStream())
				for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
					(accMLO->classStreams[exp_iclass])->waitAll();
			devAcc->waitAll();
		#endif

			for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
			{
				if((baseMLO->mymodel.pdf_class[iclass] == 0.) || (ProjectionData.class_entries[iclass] == 0))
					continue;

				// Use the constructed mask to construct a partial class-specific input
				IndexedDataArray thisClassFinePassWeights(FinePassWeights,FPCMasks[iclass]);
				const size_t class_start = ProjectionData.class_idx[iclass];
				long unsigned orientation_num(ProjectionData.orientation_num[iclass]);

				/*======================================================
									PROJECTIONS
				======================================================*/

				eulers[iclass].setSize(orientation_num * 9);
#ifdef _CUDA_ENABLED
				eulers[iclass].setStream(accMLO->classStreams[iclass % n_cstreams]);
#else
				eulers[iclass].setStream(accMLO->classStreams[iclass]);
#endif
#ifdef _SYCL_ENABLED
				eulers[iclass].setAccType(accSYCL);
#endif
				if (reuseSavedEulers)
				{
					const size_t e_off = (*savedEulerOffsets)[iclass];
					eulers[iclass].setDevicePtr((XFLOAT*)(savedAllEulers->getDevicePtr() + e_off));
					eulers[iclass].setHostPtr((XFLOAT*)(savedAllEulers->getHostPtr() + e_off));
				}
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
				else if (tomo_hoist_sws)
				{
					const size_t e_off = ((size_t)img_id * (size_t)ProjectionData.orientationNumAllClasses + hoisted_euler_ori_pos) * 9;
					eulers[iclass].setDevicePtr(&(~hoisted_all_eulers)[e_off]);
					eulers[iclass].setHostPtr(&hoisted_all_eulers[e_off]);
					CTIC(accMLO->timer,"generateEulerMatricesProjector");
					generateEulerMatrices(
							ProjectionData,
							class_start,
							class_start + orientation_num,
							&hoisted_all_eulers[e_off],
							true,
							MBL_sws,
							MBR_sws);
					CTOC(accMLO->timer,"generateEulerMatricesProjector");
					hoisted_euler_ori_pos += orientation_num;
				}
#endif
				else
				{
					eulers[iclass].hostAlloc();
					CTIC(accMLO->timer,"generateEulerMatricesProjector");
					generateEulerMatrices(
							ProjectionData,
							class_start,
							class_start + orientation_num,
							&eulers[iclass][0],
							true,
							MBL_sws,
							MBR_sws);
					eulers[iclass].deviceAlloc();
					eulers[iclass].cpToDevice();
					CTOC(accMLO->timer,"generateEulerMatricesProjector");
				}

				/*======================================================
									 MAP WEIGHTS
				======================================================*/

				CTIC(accMLO->timer,"pre_wavg_map");
#ifdef _CUDA_ENABLED
				if (!tomo_hoist_sws)
				{
					const size_t n_w = thisClassFinePassWeights.weights.getSize();
					if (n_w > 0)
					{
						const int scatter_blocks = (int)((n_w + ELEMENTWISE_BLOCK_SIZE - 1) / ELEMENTWISE_BLOCK_SIZE);
						cuda_kernel_scatter_weights<<<scatter_blocks, ELEMENTWISE_BLOCK_SIZE, 0, cudaStreamPerThread>>>(
							~thisClassFinePassWeights.weights,
							~thisClassFinePassWeights.rot_idx,
							~thisClassFinePassWeights.trans_idx,
							&(~sorted_weights)[classPos],
							n_w,
							translation_num);
						LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
					}
				}
#else
				for (long unsigned i = 0; i < orientation_num*translation_num; i++)
					sorted_weights[classPos+i] = std::numeric_limits<XFLOAT>::lowest();

				for (long unsigned i = 0; i < thisClassFinePassWeights.weights.getSize(); i++)
					sorted_weights[classPos+(thisClassFinePassWeights.rot_idx[i]) * translation_num + thisClassFinePassWeights.trans_idx[i] ]
									= thisClassFinePassWeights.weights[i];
#endif
				classPos+=orientation_num*translation_num;
				CTOC(accMLO->timer,"pre_wavg_map");
			}
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (tomo_hoist_sws && hoisted_euler_ori_pos > 0)
			{
				const size_t slice_base = (size_t)img_id * (size_t)ProjectionData.orientationNumAllClasses * 9;
				HANDLE_ERROR(cudaMemcpyAsync(
						&(~hoisted_all_eulers)[slice_base],
						&hoisted_all_eulers[slice_base],
						hoisted_euler_ori_pos * 9 * sizeof(XFLOAT),
						cudaMemcpyHostToDevice,
						cudaStreamPerThread));
			}
#endif
#ifndef _CUDA_ENABLED
			sorted_weights.cpToDevice();
#endif

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			// Pre-compute i86tab feasibility so large-box (448^3/512^3) workloads where
			// 64 <= T < d9z::effectiveMinT AND i86tab overflows its 128 MiB cap do not fall
			// into a dead zone and regress to slow TAB=0 sincosf inner loops.
			const size_t i86_pairs = (op.nr_significant_fine_samples > 0)
					? (size_t)op.nr_significant_fine_samples
					: (size_t)FinePassWeights.weights.getSize();
			const bool i86_wavg_fits = i86tab::wavgTabFits(translation_num);
			const bool i86_bp_col = (i86tab::bp8Col() != 0) && (translation_num <= i86tab::kBp8MaxT) && i86tab::bp8ColFits(translation_num);
			const bool i86_bp_tab = (translation_num <= i86tab::kBp8MaxT) && (!i86_bp_col || i86tab::mode() == 2);
			const size_t i86_tab_floats = (size_t)(i86_bp_tab ? 4 : 2) * translation_num * image_size;
			const bool i86_overflows_cap = (i86tab::mode() != 0) &&
					(!i86_wavg_fits || (i86_tab_floats * sizeof(XFLOAT) > i86tab::maxBytes()));
			const bool d9_want =
					(translation_num >= (unsigned long)d9z::effectiveMinT(accMLO->device_id)) ||
					(!d9z::hasExplicitMinT() && i86_overflows_cap &&
					 translation_num >= d9z::kFallbackMinT && i86_pairs >= (size_t)4 * translation_num);

			// Wave 14C (D9): Separable Z-phase factorization for wide Cartesian translations
			// (T >= d9z::effectiveMinT, or fallback when i86tab overflows its 128 MiB cap at T >= 64)
			static const int bp8_grad_mode = []() {
				const char *e = std::getenv("RELION_BP8_GRAD");
				if (!e || !*e) return 1;
				int v = std::atoi(e);
				return (v < 0) ? 0 : ((v > 2) ? 2 : v);
			}();
			d9z::CtxGuard d9_guard;
			d9z::DeviceStorage d9_storage;
			bool d9_active_this_img = false;
			if (d9z::mode() > 0 && accMLO->refIs3D && !accMLO->dataIs3D && (!baseMLO->do_grad || bp8_grad_mode > 0) && !op.is_tomo &&
				!(baseMLO->do_helical_refine && !baseMLO->ignore_helical_symmetry) &&
				image_size > 0 && d9_want)
			{
				d9z::HostPlan hp = d9z::buildPlan(&trans_xyz[trans_x_offset], &trans_xyz[trans_y_offset], translation_num);
				if (hp.valid && d9_storage.build(hp, (int)op.local_Minvsigma2.xdim, (int)op.local_Minvsigma2.ydim,
						(int)op.local_Minvsigma2.xdim - 1, ptrFactory))
				{
					d9z::ctx().active = true;
					d9z::ctx().dev = d9_storage.dev;
					d9_active_this_img = true;
				}
			}

			// I86 translated-image tables for wavg_tiled_grp and BP8 (allocated via Neon dynamic
			// pool on cudaStreamPerThread; uses op.nr_significant_fine_samples with zero host scan).
			// Skip i86tab allocation when D9 handles wide translations in mode 1.
			AccPtr<XFLOAT> local_i86tab_buf = ptrFactory.make<XFLOAT>();
			AccPtr<XFLOAT> &i86tab_buf = tomo_hoist_sws ? hoisted_i86tab_buf : local_i86tab_buf;
			unsigned long long *i86chk = nullptr;
			i86tab::CtxGuard i86_guard;
			const bool i86_2d_ok = (!accMLO->refIs3D && !accMLO->dataIs3D && (fine2d::enabled() || bp8_2d::enabled()));
			const bool i86_3d_ok = (accMLO->refIs3D && !accMLO->dataIs3D && (!baseMLO->do_grad || bp8_grad_mode > 0));
			const bool i86_bp_tab_eff = i86_2d_ok
				? (translation_num <= i86tab::kBp8MaxT && bp8_2d::enabled())
				: i86_bp_tab;
			const size_t i86_tab_floats_eff = (size_t)(i86_bp_tab_eff ? 4 : 2) * translation_num * image_size;
			const bool i86_pairs_ok = i86_2d_ok
				? (i86_pairs >= 4 || ProjectionData.orientationNumAllClasses >= 2)
				: (i86_pairs >= (size_t)4 * translation_num);
			if (!(d9_active_this_img && d9z::mode() == 1) &&
				i86tab::mode() != 0 && (i86_3d_ok || i86_2d_ok) && image_size > 0)
			{
				long iproj0 = -1;
				for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max && iproj0 < 0; iclass++)
					if (!((baseMLO->mymodel.pdf_class[iclass] == 0.) || (ProjectionData.class_entries[iclass] == 0)))
						iproj0 = (baseMLO->mymodel.nr_bodies > 1) ? ibody : (long)iclass;
				if (iproj0 >= 0 && i86_wavg_fits && i86_pairs_ok && i86_tab_floats_eff * sizeof(XFLOAT) <= i86tab::maxBytes())
				{
					AccProjectorKernel pk0 = AccProjectorKernel::makeKernel(accMLO->bundle->projectors[iproj0],
							op.local_Minvsigma2.xdim, op.local_Minvsigma2.ydim, op.local_Minvsigma2.zdim,
							op.local_Minvsigma2.xdim - 1);
					if (~i86tab_buf == nullptr || i86tab_buf.getSize() < i86_tab_floats_eff)
					{
						i86tab_buf.setSize(i86_tab_floats_eff);
						i86tab_buf.deviceAlloc();
					}
					float2 *tab_w = (float2 *)~i86tab_buf;
					float2 *tab_b = tab_w + (size_t)translation_num * image_size;
					const dim3 tg((unsigned)((image_size + 127) / 128), (unsigned)translation_num);
					i86tab::cuda_kernel_i86_shift_table<1><<<tg, 128, 0, cudaStreamPerThread>>>(
							&(~Fimgs)[re_offset], &(~Fimgs)[im_offset],
							&(~trans_xyz)[t_slice_base_sws + trans_x_offset], &(~trans_xyz)[t_slice_base_sws + trans_y_offset],
							tab_w, (unsigned)image_size,
							(unsigned)pk0.imgX, (unsigned)pk0.imgY, pk0.maxR);
					if (i86_bp_tab_eff)
						i86tab::cuda_kernel_i86_shift_table<0><<<tg, 128, 0, cudaStreamPerThread>>>(
								&(~Fimgs)[re_nomask_offset], &(~Fimgs)[im_nomask_offset],
								&(~trans_xyz)[t_slice_base_sws + trans_x_offset], &(~trans_xyz)[t_slice_base_sws + trans_y_offset],
								tab_b, (unsigned)image_size,
								(unsigned)op.local_Minvsigma2.xdim, (unsigned)op.local_Minvsigma2.ydim, 0);
					LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
					i86tab::Ctx &tc = i86tab::ctx();
					tc.wavg = (!i86_2d_ok || fine2d::enabled()) ? tab_w : nullptr;
					tc.bp = i86_bp_tab_eff ? tab_b : nullptr;
					tc.bp_col = i86_2d_ok ? false : i86_bp_col;
					tc.src_wavg = &(~Fimgs)[re_offset];
					tc.src_bp = &(~Fimgs)[re_nomask_offset];
					tc.trans_x = &(~trans_xyz)[t_slice_base_sws + trans_x_offset];
					tc.wavg_imgX = pk0.imgX;
					tc.wavg_imgY = pk0.imgY;
					tc.wavg_maxR = pk0.maxR;
					tc.T = translation_num;
					tc.np = image_size;
					if (i86tab::mode() == 2)
						tc.chk = i86chk = i86tab::chkBuffer(cudaStreamPerThread);
					i86tab::totals().images++;
				}
				else
					i86tab::totals().skipped++;
			}
#endif

			// These syncs are necessary (for multiple ranks on the same GPU), and (assumed) low-cost.
		#ifdef _HIP_ENABLED
            for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
				DEBUG_HANDLE_ERROR(hipStreamSynchronize(accMLO->classStreams[iclass]));
			DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
        #elif _CUDA_ENABLED
			DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->mainEvent, cudaStreamPerThread));
			uint16_t touched_mask = 0;
		#elif _SYCL_ENABLED
			if (accMLO->useStream())
				for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
					(accMLO->classStreams[iclass])->waitAll();
			devAcc->waitAll();
		#endif

			// I93-P1 / I93-P1-3D: active pixels/voxels for wavg (Mresol_fine > -1)
			const unsigned *wavg_act = nullptr;
			unsigned wavg_act_n = 0;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (!accMLO->dataIs3D && (size_t) baseMLO->Mresol_fine[optics_group].nzyxdim == (size_t) image_size)
			{
				const i93act::List *al = i93act::wavgList(baseMLO->Mresol_fine[optics_group].data, (size_t) image_size,
						(size_t) baseMLO->Mresol_fine[optics_group].xdim);
				if (al != nullptr)
				{
					wavg_act = al->d;
					wavg_act_n = (unsigned) al->n;
				}
			}
#endif
#ifdef _CUDA_ENABLED
			if (accMLO->dataIs3D && tomoRefineOptMode() > 0 &&
				(size_t)baseMLO->Mresol_fine[optics_group].nzyxdim == (size_t)image_size)
			{
				const tomo3dact::List *al3 = tomo3dact::mresolList(
						baseMLO->Mresol_fine[optics_group].data,
						(size_t)image_size,
						(int)baseMLO->Mresol_fine[optics_group].xdim,
						(int)baseMLO->Mresol_fine[optics_group].ydim,
						(int)baseMLO->Mresol_fine[optics_group].zdim);
				if (al3 != nullptr && al3->n > 0)
				{
					wavg_act = al3->d;
					wavg_act_n = (unsigned)al3->n;
				}
			}
#endif

			bool ran_wavg_2d_multi = false;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION) && defined(RELION_CUDA_FLOAT2_TEX)
			if (!accMLO->refIs3D && !accMLO->dataIs3D && fine2d::enabled() &&
			    accMLO->bundle->layered2DValid && baseMLO->mymodel.nr_bodies == 1 &&
			    sp.iclass_max < (unsigned long)accMLO->bundle->layered2DLayers)
			{
				if (!reuseSavedEulers)
				{
					for (unsigned s = 0; s < n_cstreams; s++)
					{
						DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->classEvents[s], accMLO->classStreams[s]));
						DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(cudaStreamPerThread, accMLO->classEvents[s], 0));
					}
				}
				std::vector<fine2d::Wavg2DClassDesc> w2d_cls;
				size_t w2d_cpos = 0;
				size_t w2d_aaxa = 0;
				int w2d_imgX = op.local_Minvsigma2.xdim;
				int w2d_imgY = op.local_Minvsigma2.ydim;
				int w2d_maxR = w2d_imgX - 1;
				for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
				{
					if ((baseMLO->mymodel.pdf_class[iclass] == 0.) || (ProjectionData.class_entries[iclass] == 0))
						continue;
					const unsigned long onum = ProjectionData.orientation_num[iclass];
					AccProjectorKernel pk = AccProjectorKernel::makeKernel(
						accMLO->bundle->projectors[iclass],
						op.local_Minvsigma2.xdim, op.local_Minvsigma2.ydim, op.local_Minvsigma2.zdim,
						op.local_Minvsigma2.xdim - 1);
					w2d_imgX = pk.imgX;
					w2d_imgY = pk.imgY;
					w2d_maxR = pk.maxR;
					fine2d::Wavg2DClassDesc d{};
					d.g_eulers       = ~eulers[iclass];
					d.g_weights      = &(~sorted_weights)[w2d_cpos];
					d.g_wdiff2s_AA   = need_scale_buf ? &(~wdiff2s)[AA_offset + w2d_aaxa] : nullptr;
					d.g_wdiff2s_XA   = need_scale_buf ? &(~wdiff2s)[XA_offset + w2d_aaxa] : nullptr;
					d.iclass         = (int)iclass;
					d.ori_num        = (unsigned)onum;
					d.max_r2_pad     = pk.maxR2_padded;
					d.mdl_inity      = pk.mdlInitY;
					d.padding_factor = pk.padding_factor;
					w2d_cls.push_back(d);
					w2d_aaxa += image_size;
					w2d_cpos += onum * translation_num;
				}
				if (!w2d_cls.empty())
				{
					const i86tab::Ctx &tc = i86tab::ctx();
					const float2 *wavg_tab = (tc.wavg != nullptr && tc.T == translation_num &&
					                          tc.np == image_size &&
					                          tc.src_wavg == &(~Fimgs)[re_offset] &&
					                          tc.trans_x == &(~trans_xyz)[trans_x_offset] &&
					                          tc.wavg_imgX == w2d_imgX && tc.wavg_imgY == w2d_imgY && tc.wavg_maxR == w2d_maxR)
					                         ? tc.wavg : nullptr;
					const unsigned n_slots = (wavg_act != nullptr) ? wavg_act_n : (unsigned)image_size;
					ran_wavg_2d_multi = fine2d::launchWavgMultiClass(
						w2d_cls, accMLO->bundle->layered2DTex,
						&(~Fimgs)[re_offset], &(~Fimgs)[im_offset],
						&(~trans_xyz)[trans_x_offset], &(~trans_xyz)[trans_y_offset],
						~ctfs, wavg_tab, wavg_act, n_slots, (unsigned)image_size,
						w2d_imgX, w2d_imgY, w2d_maxR, translation_num,
						(XFLOAT)op.sum_weight, (XFLOAT)op.significant_weight, part_scale,
						baseMLO->refs_are_ctf_corrected, need_scale_buf,
						&(~wdiff2s)[sum_offset], ptrFactory, cudaStreamPerThread);
					if (ran_wavg_2d_multi)
					{
						AAXA_pos = w2d_aaxa;
						classPos = w2d_cpos;
					}
				}
				else
				{
					ran_wavg_2d_multi = true;
				}
			}
#endif

			classPos = 0;
			for (unsigned long iclass = sp.iclass_min; !ran_wavg_2d_multi && iclass <= sp.iclass_max; iclass++)
			{
				int iproj;
				if (baseMLO->mymodel.nr_bodies > 1) iproj = ibody;
				else                                iproj = iclass;

				if((baseMLO->mymodel.pdf_class[iclass] == 0.) || (ProjectionData.class_entries[iclass] == 0))
					continue;
				/*======================================================
									 KERNEL CALL
				======================================================*/

#ifdef _CUDA_ENABLED
				const unsigned sidx = (unsigned)(iclass % n_cstreams);
				if (!(touched_mask & (1u << sidx)))
				{
					DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(accMLO->classStreams[sidx], accMLO->mainEvent, 0));
					touched_mask |= (uint16_t)(1u << sidx);
				}
#else
				const unsigned sidx = (unsigned)iclass;
#endif
				long unsigned orientation_num(ProjectionData.orientation_num[iclass]);

				AccProjectorKernel projKernel = AccProjectorKernel::makeKernel(
						accMLO->bundle->projectors[iproj],
						op.local_Minvsigma2.xdim,
						op.local_Minvsigma2.ydim,
						op.local_Minvsigma2.zdim,
						op.local_Minvsigma2.xdim-1);

				runWavgKernel(
						projKernel,
						~eulers[iclass],
						&(~Fimgs)[re_offset], //~Fimgs_real,
						&(~Fimgs)[im_offset], //~Fimgs_imag,
						&(~trans_xyz)[t_slice_base_sws + trans_x_offset], //~trans_x,
						&(~trans_xyz)[t_slice_base_sws + trans_y_offset], //~trans_y,
						&(~trans_xyz)[t_slice_base_sws + trans_z_offset], //~trans_z,
						&(~sorted_weights)[classPos],
						~ctfs,
						&(~wdiff2s)[sum_offset],
						need_scale_buf ? &(~wdiff2s)[AA_offset+AAXA_pos] : NULL,
						need_scale_buf ? &(~wdiff2s)[XA_offset+AAXA_pos] : NULL,
						op,
						orientation_num,
						translation_num,
						image_size,
						img_id,
						group_id,
						iclass,
						part_scale,
						baseMLO->refs_are_ctf_corrected,
						ctf_premultiplied,
						accMLO->dataIs3D,
						accMLO->classStreams[sidx],
						wavg_act, wavg_act_n);

				AAXA_pos += image_size;
				classPos += orientation_num*translation_num;
			}

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			// RELION_FINE_2D=2 live self-check: verify wavg_2d_multi (or wavg_tiled_grp<false>) vs legacy cuda_kernel_wavg<false>
			if (!accMLO->refIs3D && !accMLO->dataIs3D && fine2d::checking() && (ran_wavg_2d_multi || i86tab::ctx().wavg != nullptr))
			{
				static std::atomic<int> wavg2d_chk_cnt{0};
				if (wavg2d_chk_cnt.fetch_add(1) < 32)
				{
					if (!ran_wavg_2d_multi && !reuseSavedEulers)
					{
						for (unsigned s = 0; s < n_cstreams; s++)
						{
							DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->classEvents[s], accMLO->classStreams[s]));
							DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(cudaStreamPerThread, accMLO->classEvents[s], 0));
						}
					}
					size_t chk_cpos = 0;
					for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
					{
						if ((baseMLO->mymodel.pdf_class[iclass] == 0.) || (ProjectionData.class_entries[iclass] == 0))
							continue;
						const unsigned long onum = ProjectionData.orientation_num[iclass];
						const int iproj = (baseMLO->mymodel.nr_bodies > 1) ? ibody : (int)iclass;
						AccProjectorKernel pk = AccProjectorKernel::makeKernel(
							accMLO->bundle->projectors[iproj],
							op.local_Minvsigma2.xdim, op.local_Minvsigma2.ydim, op.local_Minvsigma2.zdim,
							op.local_Minvsigma2.xdim - 1);
						AccPtr<XFLOAT> gp = ptrFactory.make<XFLOAT>(image_size), rp = ptrFactory.make<XFLOAT>(image_size);
						AccPtr<XFLOAT> gaa = ptrFactory.make<XFLOAT>(need_scale_buf ? image_size : 1);
						AccPtr<XFLOAT> raa = ptrFactory.make<XFLOAT>(need_scale_buf ? image_size : 1);
						AccPtr<XFLOAT> gxa = ptrFactory.make<XFLOAT>(need_scale_buf ? image_size : 1);
						AccPtr<XFLOAT> rxa = ptrFactory.make<XFLOAT>(need_scale_buf ? image_size : 1);
						gp.allAlloc(); rp.allAlloc(); gaa.allAlloc(); raa.allAlloc(); gxa.allAlloc(); rxa.allAlloc();
						deviceInitValue<XFLOAT>(gp, 0); deviceInitValue<XFLOAT>(rp, 0);
						if (need_scale_buf)
						{
							deviceInitValue<XFLOAT>(gaa, 0); deviceInitValue<XFLOAT>(raa, 0);
							deviceInitValue<XFLOAT>(gxa, 0); deviceInitValue<XFLOAT>(rxa, 0);
						}
#ifdef RELION_CUDA_FLOAT2_TEX
						if (ran_wavg_2d_multi)
						{
							fine2d::Wavg2DClassDesc cd{};
							cd.g_eulers       = ~eulers[iclass];
							cd.g_weights      = &(~sorted_weights)[chk_cpos];
							cd.g_wdiff2s_AA   = need_scale_buf ? ~gaa : nullptr;
							cd.g_wdiff2s_XA   = need_scale_buf ? ~gxa : nullptr;
							cd.iclass         = (int)iclass;
							cd.ori_num        = (unsigned)onum;
							cd.max_r2_pad     = pk.maxR2_padded;
							cd.mdl_inity      = pk.mdlInitY;
							cd.padding_factor = pk.padding_factor;
							std::vector<fine2d::Wavg2DClassDesc> one(1, cd);
							const i86tab::Ctx &tc = i86tab::ctx();
							const float2 *wavg_tab = (tc.wavg != nullptr && tc.T == translation_num &&
							                          tc.np == image_size &&
							                          tc.src_wavg == &(~Fimgs)[re_offset] &&
							                          tc.trans_x == &(~trans_xyz)[trans_x_offset] &&
							                          tc.wavg_imgX == pk.imgX && tc.wavg_imgY == pk.imgY && tc.wavg_maxR == pk.maxR)
							                         ? tc.wavg : nullptr;
							const unsigned n_slots = (wavg_act != nullptr) ? wavg_act_n : (unsigned)image_size;
							fine2d::launchWavgMultiClass(
								one, accMLO->bundle->layered2DTex,
								&(~Fimgs)[re_offset], &(~Fimgs)[im_offset],
								&(~trans_xyz)[trans_x_offset], &(~trans_xyz)[trans_y_offset],
								~ctfs, wavg_tab, wavg_act, n_slots, (unsigned)image_size,
								pk.imgX, pk.imgY, pk.maxR, translation_num,
								(XFLOAT)op.sum_weight, (XFLOAT)op.significant_weight, part_scale,
								baseMLO->refs_are_ctf_corrected, need_scale_buf,
								~gp, ptrFactory, cudaStreamPerThread);
						}
						else
#endif
						runWavgKernel(pk, ~eulers[iclass], &(~Fimgs)[re_offset], &(~Fimgs)[im_offset],
							&(~trans_xyz)[trans_x_offset], &(~trans_xyz)[trans_y_offset], &(~trans_xyz)[trans_z_offset],
							&(~sorted_weights)[chk_cpos], ~ctfs, ~gp,
							need_scale_buf ? ~gaa : NULL, need_scale_buf ? ~gxa : NULL,
							op, onum, translation_num, image_size, img_id, group_id, iclass, part_scale,
							baseMLO->refs_are_ctf_corrected, ctf_premultiplied, false, cudaStreamPerThread, wavg_act, wavg_act_n);
						if (baseMLO->refs_are_ctf_corrected)
							cuda_kernel_wavg<true, false, false, WAVG_BLOCK_SIZE><<<(unsigned)onum, WAVG_BLOCK_SIZE, 0, cudaStreamPerThread>>>(
								~eulers[iclass], pk, image_size, onum, &(~Fimgs)[re_offset], &(~Fimgs)[im_offset],
								&(~trans_xyz)[trans_x_offset], &(~trans_xyz)[trans_y_offset], &(~trans_xyz)[trans_z_offset],
								&(~sorted_weights)[chk_cpos], ~ctfs, ~rp,
								need_scale_buf ? ~raa : NULL, need_scale_buf ? ~rxa : NULL,
								translation_num, (XFLOAT)op.sum_weight, (XFLOAT)op.significant_weight, part_scale);
						else
							cuda_kernel_wavg<false, false, false, WAVG_BLOCK_SIZE><<<(unsigned)onum, WAVG_BLOCK_SIZE, 0, cudaStreamPerThread>>>(
								~eulers[iclass], pk, image_size, onum, &(~Fimgs)[re_offset], &(~Fimgs)[im_offset],
								&(~trans_xyz)[trans_x_offset], &(~trans_xyz)[trans_y_offset], &(~trans_xyz)[trans_z_offset],
								&(~sorted_weights)[chk_cpos], ~ctfs, ~rp,
								need_scale_buf ? ~raa : NULL, need_scale_buf ? ~rxa : NULL,
								translation_num, (XFLOAT)op.sum_weight, (XFLOAT)op.significant_weight, part_scale);
						gp.cpToHost(); rp.cpToHost();
						if (need_scale_buf) { gaa.cpToHost(); raa.cpToHost(); gxa.cpToHost(); rxa.cpToHost(); }
						DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
						auto chkW = [&](AccPtr<XFLOAT> &a, AccPtr<XFLOAT> &b, const char *tag) {
							double e2 = 0.0, r2 = 0.0;
							for (unsigned long k = 0; k < image_size; k++)
							{
								if (wavg_act != nullptr && DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[optics_group], k) <= -1) continue;
								const double rv = (double)b[k], dv = (double)a[k] - rv;
								e2 += dv * dv; r2 += rv * rv;
							}
							if (r2 > 1e-12 && std::sqrt(e2 / r2) > 5e-4)
							{
								fine2d::totals().wavg_mismatches++;
								REPORT_ERROR(std::string(ran_wavg_2d_multi
									? "RELION_FINE_2D=2 wavg_2d_multi mismatch on "
									: "RELION_FINE_2D=2 wavg_tiled_grp<false> mismatch on ") + tag);
							}
						};
						chkW(gp, rp, "wdiff2s_parts");
						if (need_scale_buf) { chkW(gaa, raa, "wdiff2s_AA"); chkW(gxa, rxa, "wdiff2s_XA"); }
						fine2d::totals().wavg_checked++;
						break;
					}
				}
			}
#endif

			/*======================================================
								      SOM
			======================================================*/

			int nr_classes = baseMLO->mymodel.nr_classes;
			std::vector<RFLOAT> class_sum_weight(nr_classes, baseMLO->is_som_iter ? 0 : op.sum_weight);

			if (baseMLO->is_som_iter)
			{
				std::vector<unsigned> s = SomGraph::arg_sort(op.sum_weight_class, false);
				unsigned bpu = s[0];
				unsigned sbpu = s[1];

				baseMLO->wsum_model.som.add_edge_activity(bpu, sbpu);

				class_sum_weight[bpu] = op.sum_weight_class[bpu];
				thr_wsum_pdf_class[bpu] += 1;
				baseMLO->wsum_model.som.add_node_activity(bpu);
				baseMLO->mymodel.som.add_node_age(bpu);

				std::vector<std::pair<unsigned, float> > weights = baseMLO->mymodel.som.get_neighbours(bpu);

				for (int i = 0; i < weights.size(); i++) {
					unsigned idx = weights[i].first;
					float w = weights[i].second * baseMLO->som_neighbour_pull;
					class_sum_weight[idx] = op.sum_weight_class[idx] / w;
					thr_wsum_pdf_class[idx] += w;
					baseMLO->wsum_model.som.add_node_activity(idx, w);
					baseMLO->mymodel.som.add_node_age(idx, w);
				}
			}

			/*======================================================
								BACKPROJECTION
			======================================================*/

			bool ran_bp8_2d_multi = false;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION) && defined(RELION_CUDA_FLOAT2_TEX)
			if (!accMLO->refIs3D && !accMLO->dataIs3D && bp8_2d::enabled() &&
			    accMLO->bundle->layered2DValid && baseMLO->mymodel.nr_bodies == 1 &&
			    sp.iclass_max < (unsigned long)accMLO->bundle->layered2DLayers)
			{
				if (!reuseSavedEulers && !ran_wavg_2d_multi)
				{
					for (unsigned s = 0; s < n_cstreams; s++)
					{
						DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->classEvents[s], accMLO->classStreams[s]));
						DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(cudaStreamPerThread, accMLO->classEvents[s], 0));
					}
				}
				std::vector<bp8_2d::Bp2DClassDesc> bp2d_cls;
				std::vector<AccBackprojector *> bp2d_bps;
				std::vector<AccProjectorKernel> bp2d_projs;
				std::vector<XFLOAT> bp2d_wnorms;
				size_t bp_cpos = 0;
				const int iproj_offset = baseMLO->grad_pseudo_halfsets ? (int)((op.part_id % 2) * baseMLO->mymodel.nr_classes) : 0;
				for (unsigned long iclass = sp.iclass_min; iclass <= sp.iclass_max; iclass++)
				{
					if ((baseMLO->mymodel.pdf_class[iclass] == 0.) || (ProjectionData.class_entries[iclass] == 0))
						continue;
					const unsigned long onum = ProjectionData.orientation_num[iclass];
					if (baseMLO->is_som_iter && class_sum_weight[iclass] == 0)
					{
						bp_cpos += onum * translation_num;
						continue;
					}
					AccBackprojector &BP = accMLO->bundle->backprojectors[iclass + iproj_offset];
					AccProjectorKernel pk = AccProjectorKernel::makeKernel(
						accMLO->bundle->projectors[iclass],
						op.local_Minvsigma2.xdim, op.local_Minvsigma2.ydim, op.local_Minvsigma2.zdim,
						op.local_Minvsigma2.xdim - 1);
					const XFLOAT wn = (XFLOAT)(baseMLO->is_som_iter ? class_sum_weight[iclass] : op.sum_weight);
					bp8_2d::Bp2DClassDesc d{};
					d.g_eulers        = ~eulers[iclass];
					d.g_weights       = &(~sorted_weights)[bp_cpos];
					d.g_model_real    = BP.d_mdlReal;
					d.g_model_imag    = BP.d_mdlImag;
					d.g_model_weight  = BP.d_mdlWeight;
					d.inv_weight_norm = (XFLOAT)1.0 / wn;
					d.iclass          = (int)iclass;
					d.ori_num         = (unsigned)onum;
					d.mdl_x           = (unsigned)BP.mdlX;
					d.mdl_inity       = BP.mdlInitY;
					d.max_r2_out      = (int)(BP.maxR2 * BP.padding_factor * BP.padding_factor);
					d.padding_factor  = BP.padding_factor;
					d.pad_ratio       = (pk.padding_factor == BP.padding_factor) ? (XFLOAT)1.0 : (pk.padding_factor / BP.padding_factor);
					d.proj_max_r2_pad = pk.maxR2_padded;
					d.proj_mdl_inity  = pk.mdlInitY;
					bp2d_cls.push_back(d);
					if (bp8_2d::checking())
					{
						bp2d_bps.push_back(&BP);
						bp2d_projs.push_back(pk);
						bp2d_wnorms.push_back(wn);
					}
					bp_cpos += onum * translation_num;
				}
				if (!bp2d_cls.empty())
				{
					const i86tab::Ctx &tc = i86tab::ctx();
					const float2 *bp_tab = (tc.bp != nullptr && tc.T == translation_num &&
					                        tc.np == image_size &&
					                        tc.src_bp == &(~Fimgs)[re_nomask_offset] &&
					                        tc.trans_x == &(~trans_xyz)[trans_x_offset])
					                       ? tc.bp : nullptr;
					if (bp8_2d::checking())
					{
						bp8_2d::verifyMultiClass(
							bp2d_cls, bp2d_bps, bp2d_projs, bp2d_wnorms,
							accMLO->bundle->layered2DTex,
							&(~Fimgs)[re_nomask_offset], &(~Fimgs)[im_nomask_offset],
							&(~trans_xyz)[trans_x_offset], &(~trans_xyz)[trans_y_offset],
							~Minvsigma2s, ~ctfs, bp_tab,
							translation_num, (XFLOAT)op.significant_weight,
							op.local_Minvsigma2.xdim, op.local_Minvsigma2.ydim,
							baseMLO->do_grad, ctf_premultiplied, ptrFactory, cudaStreamPerThread);
					}
					ran_bp8_2d_multi = bp8_2d::launchMultiClass(
						bp2d_cls, accMLO->bundle->layered2DTex,
						&(~Fimgs)[re_nomask_offset], &(~Fimgs)[im_nomask_offset],
						&(~trans_xyz)[trans_x_offset], &(~trans_xyz)[trans_y_offset],
						~Minvsigma2s, ~ctfs, bp_tab,
						translation_num, (XFLOAT)op.significant_weight,
						op.local_Minvsigma2.xdim, op.local_Minvsigma2.ydim,
						baseMLO->do_grad, ctf_premultiplied, ptrFactory, cudaStreamPerThread);
				}
				else
				{
					ran_bp8_2d_multi = true;
				}
			}
#endif

			classPos = 0;
#ifdef _CUDA_ENABLED
			const tomo3dact::List *bp_act3d = nullptr;
			if (accMLO->dataIs3D && tomoRefineOptMode() > 0 && baseMLO->do_map &&
				(size_t)op.local_Minvsigma2.nzyxdim == (size_t)image_size)
			{
				bp_act3d = tomo3dact::bpMinvList(
						op.local_Minvsigma2.data,
						(size_t)image_size,
						(int)op.local_Minvsigma2.xdim,
						(int)op.local_Minvsigma2.ydim,
						(int)op.local_Minvsigma2.zdim);
			}
#endif
			for (unsigned long iclass = sp.iclass_min; !ran_bp8_2d_multi && iclass <= sp.iclass_max; iclass++)
			{

				int iproj;
				if (baseMLO->mymodel.nr_bodies > 1) iproj = ibody;
				else                                iproj = iclass;

				if((baseMLO->mymodel.pdf_class[iclass] == 0.) || (ProjectionData.class_entries[iclass] == 0))
					continue;

				if ( baseMLO->is_som_iter && class_sum_weight[iclass] == 0)
					continue;

				long unsigned orientation_num(ProjectionData.orientation_num[iclass]);

				AccProjectorKernel projKernel = AccProjectorKernel::makeKernel(
						accMLO->bundle->projectors[iproj],
						op.local_Minvsigma2.xdim,
						op.local_Minvsigma2.ydim,
						op.local_Minvsigma2.zdim,
						op.local_Minvsigma2.xdim - 1);

	#ifdef TIMING
				if (op.part_id == baseMLO->exp_my_first_part_id)
					baseMLO->timer.tic(baseMLO->TIMING_WSUM_BACKPROJ);
	#endif

				// If doing pseudo gold standard select random half-model
				int iproj_offset = 0;
				if (baseMLO->grad_pseudo_halfsets)
					// Backproject every other particle into separate volumes
					iproj_offset = (op.part_id % 2) * baseMLO->mymodel.nr_classes;

				CTIC(accMLO->timer,"backproject");
#ifdef _CUDA_ENABLED
				const unsigned sidx = (unsigned)(iclass % n_cstreams);
				if (!(touched_mask & (1u << sidx)))
				{
					DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(accMLO->classStreams[sidx], accMLO->mainEvent, 0));
					touched_mask |= (uint16_t)(1u << sidx);
				}
				const tomo3dact::List *bp_act_cls = bp_act3d;
				if (bp_act_cls == nullptr && accMLO->dataIs3D && tomoRefineOptMode() > 0 && !baseMLO->do_map &&
					!baseMLO->mydata.obsModel.hasMagMatrices &&
					baseMLO->mydata.obsModel.getBoxSize(optics_group) == baseMLO->mymodel.ori_size &&
					ABS(baseMLO->mydata.obsModel.getPixelSize(optics_group) - baseMLO->mymodel.pixel_size) < 1e-6)
				{
					bp_act_cls = tomo3dact::bpSphereList(
							(size_t)image_size,
							(int)op.local_Minvsigma2.xdim,
							(int)op.local_Minvsigma2.ydim,
							(int)op.local_Minvsigma2.zdim,
							accMLO->bundle->backprojectors[iproj + iproj_offset].maxR2 + 1);
				}
				tomo3dact::BpActGuard bp_act_guard(
						bp_act_cls ? bp_act_cls->d : nullptr,
						bp_act_cls ? (unsigned)bp_act_cls->n : 0u,
						(int)op.local_Minvsigma2.xdim,
						(int)op.local_Minvsigma2.ydim,
						(int)op.local_Minvsigma2.zdim);
#else
				const unsigned sidx = (unsigned)iclass;
#endif
				runBackProjectKernel(
					accMLO->bundle->backprojectors[iproj + iproj_offset],
					projKernel,
					&(~Fimgs)[re_nomask_offset], //~Fimgs_nomask_real,
					&(~Fimgs)[im_nomask_offset], //~Fimgs_nomask_imag,
					&(~trans_xyz)[t_slice_base_sws + trans_x_offset], //~trans_x,
					&(~trans_xyz)[t_slice_base_sws + trans_y_offset], //~trans_y,
					&(~trans_xyz)[t_slice_base_sws + trans_z_offset], //~trans_z,
					&(~sorted_weights)[classPos],
					~Minvsigma2s,
					~ctfs,
					translation_num,
					(XFLOAT) op.significant_weight,
					(XFLOAT) (baseMLO->is_som_iter ? class_sum_weight[iclass] : op.sum_weight),
					~eulers[iclass],
					op.local_Minvsigma2.xdim,
					op.local_Minvsigma2.ydim,
					op.local_Minvsigma2.zdim,
					orientation_num,
					accMLO->dataIs3D,
					(baseMLO->do_grad),
					ctf_premultiplied,
					accMLO->classStreams[sidx]);

				CTOC(accMLO->timer,"backproject");

	#ifdef TIMING
				if (op.part_id == baseMLO->exp_my_first_part_id)
					baseMLO->timer.toc(baseMLO->TIMING_WSUM_BACKPROJ);
	#endif

				//Update indices
				AAXA_pos += image_size;
				classPos += orientation_num*translation_num;

			} // end loop iclass

			CUSTOM_ALLOCATOR_REGION_NAME("UNSET");

	#ifdef _HIP_ENABLED
            // NOTE: We've never seen that this sync is necessary, but it is needed in principle, and
			// its absence in other parts of the code has caused issues. It is also very low-cost.
			for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
				DEBUG_HANDLE_ERROR(hipStreamSynchronize(accMLO->classStreams[exp_iclass]));
			DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));

			wdiff2s.cpToHost();
			DEBUG_HANDLE_ERROR(hipStreamSynchronize(hipStreamPerThread));
    #elif _CUDA_ENABLED
			// Wait on at most 16 touched classStreams via GPU events before reducing / copying wdiff2s
			for (unsigned s = 0; s < n_cstreams; s++)
			{
				if (touched_mask & (1u << s))
				{
					DEBUG_HANDLE_ERROR(cudaEventRecord(accMLO->classEvents[s], accMLO->classStreams[s]));
					DEBUG_HANDLE_ERROR(cudaStreamWaitEvent(cudaStreamPerThread, accMLO->classEvents[s], 0));
				}
			}
#ifndef ACC_DOUBLE_PRECISION
			if (tomo_hoist_sws && img_id + 1 < sp.nr_images)
				continue;
#endif

#ifndef ACC_DOUBLE_PRECISION
			// H14-S2: per-shell sums on device (when !need_scale_buf, h14_nact == 0 reduces ONLY sum_offset)
			int h14_nact = 0;
			AccPtr<double> local_h14res = ptrFactory.make<double>();
			AccPtr<double> &h14res = use_e1_sws ? e1_sws->h14res : local_h14res;
			if (h14sm != NULL)
			{
				if (need_scale_buf)
				{
					for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
						if (!((baseMLO->mymodel.pdf_class[exp_iclass] == 0.) || (ProjectionData.class_entries[exp_iclass] == 0)))
						{
							h14_nact++;
							if (use_e1_sws) e1_sws->active_classes.push_back((int)exp_iclass);
						}
				}
				const int nq = 2 * h14_nact + 1, nsh = h14sm->nshells;
				h14res.setSize((size_t) nq * nsh > 0 ? (size_t) nq * nsh : (size_t) 1);
				h14res.allAlloc();
				if (nsh > 0)
				{
					dim3 g((nsh + 3) / 4, nq);
					h14::cuda_kernel_h14_shell_sums<<<g, 128, 0, cudaStreamPerThread>>>(
							~wdiff2s, image_size, AA_offset, XA_offset, sum_offset, h14_nact,
							~(*h14sm->perm), ~(*h14sm->start), nsh, (double) sp.nr_images, ~h14res);
					LAUNCH_PRIVATE_ERROR(cudaGetLastError(), accMLO->errorStatus);
					h14res.cpToHost();
				}
				if (use_e1_sws)
				{
					// Defer final sync & host merge to finalizeStoreWeightedSumsBatch!
					e1_sws->need_scale_buf = need_scale_buf;
					e1_sws->h14_nact = h14_nact;
					e1_sws->h14_nsh = nsh;
					e1_sws->optics_group = optics_group;
					e1_sws->group_id = group_id;
					e1_sws->my_image_size = my_image_size;
					e1_sws->my_pixel_size = my_pixel_size;
					e1_sws->part_id = op.part_id;
					e1_sws->metadata_offset = op.metadata_offset;
					e1_sws->min_diff2 = op.min_diff2;
					e1_sws->sum_weight = op.sum_weight;
					e1_sws->thr_wsum_sigma2_noise = thr_wsum_sigma2_noise;
					e1_sws->thr_wsum_ctf2 = thr_wsum_ctf2;
					RFLOAT norm_tail = 0.;
					for (unsigned long ires = baseMLO->image_current_size[optics_group] / 2 + 1;
					     ires < baseMLO->image_full_size[optics_group] / 2 + 1; ires++)
					{
						DIRECT_A1D_ELEM(e1_sws->thr_wsum_sigma2_noise, ires) += DIRECT_A1D_ELEM(op.power_img[0], ires);
						norm_tail += DIRECT_A1D_ELEM(op.power_img[0], ires);
					}
					e1_sws->norm_tail = norm_tail;
					if (baseMLO->mydata.obsModel.getCtfPremultiplied(optics_group))
					{
						RFLOAT myscale = XMIPP_MAX(0.001, baseMLO->mymodel.scale_correction[group_id]);
						FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(baseMLO->Mresol_fine[optics_group])
						{
							int ires = DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[optics_group], n);
							if (ires > -1)
								DIRECT_MULTIDIM_ELEM(e1_sws->thr_wsum_ctf2, ires) +=
										myscale * DIRECT_MULTIDIM_ELEM(op.local_Fctf[0], n);
						}
					}
					e1_sws->deferred = true;
					return;
				}
				if (h14::wdiffMode() == 2)
					wdiff2s.cpToHost();
				DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
			}
			else
#endif
			{
				wdiff2s.cpToHost();
				DEBUG_HANDLE_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
			}
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (i86chk != nullptr)
				i86tab::collect(i86chk);
#endif
	#elif _SYCL_ENABLED
			if (accMLO->useStream())
				for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
					(accMLO->classStreams[exp_iclass])->waitAll();
			devAcc->waitAll();

			wdiff2s.cpToHost();
			wdiff2s.streamSync();
	#endif

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (h14sm != NULL && h14::wdiffMode() != 2)
			{
				const int nsh = h14sm->nshells;
				if (baseMLO->do_scale_correction && need_scale_buf)
				{
					int q = 0;
					for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
					{
						if((baseMLO->mymodel.pdf_class[exp_iclass] == 0.) || (ProjectionData.class_entries[exp_iclass] == 0))
							continue;
						const int max_ires = std::min(nsh, (int)XSIZE(baseMLO->mymodel.data_vs_prior_class[exp_iclass]));
						for (int ires = 0; ires < max_ires; ires++)
							if (DIRECT_A1D_ELEM(baseMLO->mymodel.data_vs_prior_class[exp_iclass], ires) > 3.)
							{
								exp_wsum_scale_correction_AA += h14res[(size_t) q * nsh + ires];
								exp_wsum_scale_correction_XA += h14res[(size_t) (h14_nact + q) * nsh + ires];
							}
						q++;
					}
				}
				const double *s = &h14res[(size_t) 2 * h14_nact * nsh];
				for (int ires = 0; ires < nsh; ires++)
				{
					thr_wsum_sigma2_noise.data[ires] += s[ires];
					exp_wsum_norm_correction += s[ires];
				}
			}
			else
			{
			const bool h14chk = (h14sm != NULL);
			const int h14nsh = h14chk ? h14sm->nshells : 0;
			std::vector<double> h14hs(h14chk ? (size_t) (2 * h14_nact + 1) * h14nsh : 0, 0.), h14ha(h14hs.size(), 0.);
			int h14q = 0;
#endif
			if (need_scale_buf)
			{
				AAXA_pos=0;

				for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
				{
					if((baseMLO->mymodel.pdf_class[exp_iclass] == 0.) || (ProjectionData.class_entries[exp_iclass] == 0))
						continue;
					for (long int j = 0; j < image_size; j++)
					{
						int ires = DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[optics_group], j);
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
						if (h14chk && ires > -1)
						{
							const double vaa = (double) wdiff2s[AA_offset+AAXA_pos+j];
							const double vxa = (double) wdiff2s[XA_offset+AAXA_pos+j];
							h14hs[(size_t) h14q * h14nsh + ires] += vaa;
							h14ha[(size_t) h14q * h14nsh + ires] += std::fabs(vaa);
							h14hs[(size_t) (h14_nact + h14q) * h14nsh + ires] += vxa;
							h14ha[(size_t) (h14_nact + h14q) * h14nsh + ires] += std::fabs(vxa);
						}
#endif
						if (ires > -1 &&
								ires < XSIZE(baseMLO->mymodel.data_vs_prior_class[exp_iclass]) &&
								DIRECT_A1D_ELEM(baseMLO->mymodel.data_vs_prior_class[exp_iclass], ires) > 3.)
						{
							const XFLOAT aa_j = wdiff2s[AA_offset+AAXA_pos+j];
							const XFLOAT xa_j = wdiff2s[XA_offset+AAXA_pos+j];
							if (baseMLO->do_scale_correction)
							{
								exp_wsum_scale_correction_AA += aa_j;
								exp_wsum_scale_correction_XA += xa_j;
							}
							if (do_pps && ires > 0)
							{
								const double inv_s2 = baseMLO->do_map ? (double)op.local_Minvsigma2.data[j] : 1.0;
								if (inv_s2 > 0.0)
								{
									exp_wsum_part_scale_AA += inv_s2 * (double)aa_j;
									exp_wsum_part_scale_XA += inv_s2 * (double)xa_j;
								}
							}
						}
					}
					AAXA_pos += image_size;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
					h14q++;
#endif
				} // end loop iclass
			}

			for (unsigned long j = 0; j < image_size; j++)
			{
				int ires = DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[optics_group], j);
				if (ires > -1)
				{
					// For multiple images, divide by sp.nr_images!
					const double vsum = (double) wdiff2s[sum_offset+j] / (double) sp.nr_images;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
					if (h14chk)
					{
						h14hs[(size_t) 2 * h14_nact * h14nsh + ires] += vsum;
						h14ha[(size_t) 2 * h14_nact * h14nsh + ires] += std::fabs(vsum);
					}
#endif
					thr_wsum_sigma2_noise.data[ires] += (RFLOAT) vsum;
					exp_wsum_norm_correction += (RFLOAT) vsum; //TODO could be gpu-reduced
				}
			}
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
			if (h14chk)
			{
				const int nq = 2 * h14_nact + 1;
				for (int q = 0; q < nq; q++)
					for (int ires = 0; ires < h14nsh; ires++)
						h14::checkSum(h14res[(size_t) q * h14nsh + ires], h14hs[(size_t) q * h14nsh + ires],
								h14ha[(size_t) q * h14nsh + ires],
								q < h14_nact ? "AA" : (q < 2 * h14_nact ? "XA" : "sum"), (long) op.part_id, ires);
				h14::checkOk();
			}
			}
#endif

		} // end loop img_id
		CTOC(accMLO->timer,"maximization");

		CTIC(accMLO->timer,"store_post_gpu");

		// Extend norm_correction and sigma2_noise estimation to higher resolutions for all particles
		// Also calculate dLL for each particle and store in metadata
		// loop over all images inside this particle
		RFLOAT thr_avg_norm_correction = 0.;
		RFLOAT thr_sum_dLL = 0., thr_sum_Pmax = 0.;

        // If the current images were smaller than the original size, fill the rest of wsum_model.sigma2_noise with the power_class spectrum of the images
        for (unsigned long img_id = 0; img_id < sp.nr_images; img_id++)
        {

            for (unsigned long ires = baseMLO->image_current_size[optics_group] / 2 + 1;
                 ires < baseMLO->image_full_size[optics_group] / 2 + 1; ires++)
            {
                // For multiple images, divide by sp.nr_images!
                DIRECT_A1D_ELEM(thr_wsum_sigma2_noise, ires) += DIRECT_A1D_ELEM(op.power_img[img_id], ires)/(RFLOAT)sp.nr_images;
                // Also extend the weighted sum of the norm_correction
                exp_wsum_norm_correction += DIRECT_A1D_ELEM(op.power_img[img_id], ires)/(RFLOAT)sp.nr_images;
            }
        }

        // Store norm_correction
        // Multiply by old value because the old norm_correction term was already applied to the image
        if (baseMLO->do_norm_correction && baseMLO->mymodel.nr_bodies == 1)
        {

            RFLOAT old_norm_correction = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NORM);
            old_norm_correction /= baseMLO->mymodel.avg_norm_correction;
            // The factor two below is because exp_wsum_norm_correctiom is similar to sigma2_noise, which is the variance for the real/imag components
            // The variance of the total image (on which one normalizes) is twice this value!
            RFLOAT normcorr = old_norm_correction * sqrt(exp_wsum_norm_correction * 2.);
            thr_avg_norm_correction += normcorr;

            // Now set the new norm_correction in the relevant position of exp_metadata
            DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NORM) = normcorr;

            // Print warning for strange norm-correction values
            if (!((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc) && DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NORM) > 10.)
            {
                std::cout << " WARNING: norm_correction= "<< DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NORM)
                        << " for particle " << op.part_id
                        << "; Are your groups large enough? Or is the reference on the correct greyscale?" << std::endl;
            }

        }

        // Store weighted sums for scale_correction
        if (baseMLO->do_scale_correction)
        {

            // Divide XA by the old scale_correction and AA by the square of that, because was incorporated into Fctf
            exp_wsum_scale_correction_XA /= baseMLO->mymodel.scale_correction[group_id];
            exp_wsum_scale_correction_AA /= baseMLO->mymodel.scale_correction[group_id] * baseMLO->mymodel.scale_correction[group_id];

            thr_wsum_signal_product_spectra += exp_wsum_scale_correction_XA;
            thr_wsum_reference_power_spectra += exp_wsum_scale_correction_AA;
        }

        // Opt-in per-particle scale update (stored directly in METADATA_CTF_KFACTOR -> _rlnCtfScalefactor)
        if (do_pps)
        {
            const RFLOAT old_kfac = DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_KFACTOR);
            DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_KFACTOR) =
                baseMLO->computeUpdatedPerParticleScale(old_kfac, exp_wsum_part_scale_XA, exp_wsum_part_scale_AA);
        }

        // Calculate DLL for each particle (use precomputed per-optics-group logsigma2 when available)
        RFLOAT logsigma2 = 0.;
        if (optics_group < (int)baseMLO->cached_logsigma2_per_image.size())
        {
            logsigma2 = sp.nr_images * baseMLO->cached_logsigma2_per_image[optics_group];
        }
        else
        {
            RFLOAT remap_image_sizes = (baseMLO->mymodel.ori_size * baseMLO->mymodel.pixel_size) / (my_image_size * my_pixel_size);
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(baseMLO->Mresol_fine[optics_group])
            {
                int ires = DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[optics_group], n);
                int ires_remapped = ROUND(remap_image_sizes * ires);
                if (ires > 0 && ires_remapped < XSIZE(baseMLO->mymodel.sigma2_noise[optics_group]))
                    logsigma2 += sp.nr_images * log( 2. * PI * DIRECT_A1D_ELEM(baseMLO->mymodel.sigma2_noise[optics_group], ires_remapped));
            }
        }

        RFLOAT dLL;
        if ((baseMLO->iter==1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc)
            dLL = -op.min_diff2/sp.nr_images;
        else
            dLL = log(op.sum_weight) - op.min_diff2 - logsigma2;

        // Store dLL of each image in the output array, and keep track of total sum
        DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_DLL) = dLL;
        thr_sum_dLL += dLL;

        // Also store sum of Pmax
        thr_sum_Pmax += DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_PMAX);

        // Compute thread-local ctf2 and stMulti sums OUTSIDE the global critical section
        long int igroup = baseMLO->mydata.getGroupId(op.part_id);
        if (baseMLO->mydata.obsModel.getCtfPremultiplied(optics_group))
        {
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
            if (tomo_gpu_ctf2_launched)
            {
                tomo_gpu_ctf2_buf.streamSync();
                const int n_shells = (int)XSIZE(thr_wsum_ctf2);
                if (tomoRefineOptMode() == 2)
                {
                    RFLOAT myscale = XMIPP_MAX(0.001, baseMLO->mymodel.scale_correction[igroup]);
                    std::vector<double> cpu_ctf2((size_t)n_shells, 0.0);
                    for (int img_id = 0; img_id < sp.nr_images; img_id++)
                    {
                        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(baseMLO->Mresol_fine[optics_group])
                        {
                            int ires = DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[optics_group], n);
                            if (ires > -1)
                                cpu_ctf2[ires] += (double)(myscale * DIRECT_MULTIDIM_ELEM(op.local_Fctf[img_id], n));
                        }
                    }
                    double max_rel_err = 0.0, max_abs_err = 0.0;
                    int worst_shell = 0;
                    for (int ires = 0; ires < n_shells; ires++)
                    {
                        const double gv = tomo_gpu_ctf2_buf[ires];
                        const double cv = cpu_ctf2[ires];
                        if (!std::isfinite(gv) || !std::isfinite(cv))
                        {
                            std::fprintf(stderr,
                                "[TOMO_CTF2_CHECK] NON-FINITE part=%ld og=%d shell=%d gpu=%.17g cpu=%.17g\n",
                                (long)op.part_id, optics_group, ires, gv, cv);
                            REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 GPU thr_wsum_ctf2 self-check non-finite");
                        }
                        const double ae = std::fabs(gv - cv);
                        const double re = (ae == 0.0) ? 0.0 : (ae / std::max(std::fabs(cv), 1e-30));
                        if (ae > max_abs_err) max_abs_err = ae;
                        if (re > max_rel_err)
                        {
                            max_rel_err = re;
                            worst_shell = ires;
                        }
                    }
                    if (max_rel_err > 1e-11)
                    {
                        std::fprintf(stderr,
                            "[TOMO_CTF2_CHECK] MISMATCH part=%ld og=%d n_images=%lu n_shells=%d worst_shell=%d gpu=%.17g cpu=%.17g max_rel_err=%.3e max_abs_err=%.3e\n",
                            (long)op.part_id, optics_group, (unsigned long)sp.nr_images, n_shells, worst_shell,
                            tomo_gpu_ctf2_buf[worst_shell], cpu_ctf2[worst_shell], max_rel_err, max_abs_err);
                        REPORT_ERROR("RELION_TOMO_REFINE_OPT=2 GPU thr_wsum_ctf2 self-check mismatch: max_rel_err=" + std::to_string(max_rel_err));
                    }
                    static std::atomic<unsigned long long> tomo_ctf2_chk_ctr{0};
                    const unsigned long long c = tomo_ctf2_chk_ctr.fetch_add(1, std::memory_order_relaxed) + 1ULL;
                    if ((c & (c - 1ULL)) == 0ULL)
                    {
                        std::fprintf(stderr,
                            "[TOMO_CTF2_CHECK] PASS count=%llu part=%ld og=%d n_images=%lu n_shells=%d max_rel_err=%.3e max_abs_err=%.3e\n",
                            c, (long)op.part_id, optics_group, (unsigned long)sp.nr_images, n_shells, max_rel_err, max_abs_err);
                    }
                }
                for (int ires = 0; ires < n_shells; ires++)
                    DIRECT_MULTIDIM_ELEM(thr_wsum_ctf2, ires) += (RFLOAT)tomo_gpu_ctf2_buf[ires];
            }
            else
#endif
            {
                RFLOAT myscale = XMIPP_MAX(0.001, baseMLO->mymodel.scale_correction[igroup]);
                for (int img_id = 0; img_id < sp.nr_images; img_id++)
                {
                    FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(baseMLO->Mresol_fine[optics_group])
                    {
                        int ires = DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[optics_group], n);
                        if (ires > -1)
                            DIRECT_MULTIDIM_ELEM(thr_wsum_ctf2, ires) +=
                                    myscale * DIRECT_MULTIDIM_ELEM(op.local_Fctf[img_id], n);
                    }
                }
            }
        }
        if (do_subtomo_correction)
        {
            FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(baseMLO->Mresol_fine[optics_group])
            {
                int ires = DIRECT_MULTIDIM_ELEM(baseMLO->Mresol_fine[optics_group], n);
                if (ires > -1)
                    DIRECT_MULTIDIM_ELEM(thr_wsum_stMulti, ires) += DIRECT_MULTIDIM_ELEM(exp_local_STMulti, n);
            }
        }

		// Now, inside a global_mutex, update the other weighted sums among all threads
		#pragma omp critical(AccMLO_global)
        {
            int my_image_size = baseMLO->mydata.getOpticsImageSize(optics_group);
            RFLOAT my_pixel_size = baseMLO->mydata.getOpticsPixelSize(optics_group);
            RFLOAT remap_image_sizes =
                    (baseMLO->mymodel.ori_size * baseMLO->mymodel.pixel_size) / (my_image_size * my_pixel_size);
            FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(thr_wsum_sigma2_noise) {
                int i_resam = ROUND(i * remap_image_sizes);
                if (i_resam < XSIZE(baseMLO->wsum_model.sigma2_noise[optics_group])) {
                    DIRECT_A1D_ELEM(baseMLO->wsum_model.sigma2_noise[optics_group], i_resam) += DIRECT_A1D_ELEM(
                            thr_wsum_sigma2_noise, i);
                    DIRECT_A1D_ELEM(baseMLO->wsum_model.sumw_ctf2[optics_group], i_resam) += DIRECT_A1D_ELEM(
                            thr_wsum_ctf2, i);

                    if (do_subtomo_correction)
                        DIRECT_A1D_ELEM(baseMLO->wsum_model.sumw_stMulti[optics_group], i_resam) += DIRECT_A1D_ELEM(
                                thr_wsum_stMulti, i);
                }
            }
            baseMLO->wsum_model.sumw_group[optics_group] += thr_sumw_group;
            if (baseMLO->do_scale_correction) {
                baseMLO->wsum_model.wsum_signal_product[igroup] += thr_wsum_signal_product_spectra;
                baseMLO->wsum_model.wsum_reference_power[igroup] += thr_wsum_reference_power_spectra;
            }
            for (int n = 0; n < baseMLO->mymodel.nr_classes; n++) {
                baseMLO->wsum_model.pdf_class[n] += thr_wsum_pdf_class[n];
                if (baseMLO->mymodel.ref_dim == 2) {
                    XX(baseMLO->wsum_model.prior_offset_class[n]) += thr_wsum_prior_offsetx_class[n];
                    YY(baseMLO->wsum_model.prior_offset_class[n]) += thr_wsum_prior_offsety_class[n];
                }
            }

            for (int n = 0; n < baseMLO->mymodel.nr_classes * baseMLO->mymodel.nr_bodies; n++) {
                if (!(baseMLO->do_skip_align || baseMLO->do_skip_rotate))
                {
                    if (d3_sparse_pdf_dir)
                    {
                        RFLOAT *dst = baseMLO->wsum_model.pdf_direction[n].data;
                        const long int ndir = (long int)XSIZE(baseMLO->wsum_model.pdf_direction[n]);
                        for (const auto &kv : thr_wsum_pdf_dir_sparse[n])
                        {
                            if (kv.first >= 0 && kv.first < ndir)
                                dst[kv.first] += kv.second;
                        }
                    }
                    else
                    {
                        baseMLO->wsum_model.pdf_direction[n] += thr_wsum_pdf_direction[n];
                    }
                }
            }

            baseMLO->wsum_model.sigma2_offset += thr_wsum_sigma2_offset;

            if (baseMLO->do_norm_correction && baseMLO->mymodel.nr_bodies == 1)
                baseMLO->wsum_model.avg_norm_correction += thr_avg_norm_correction;


            baseMLO->wsum_model.LL += thr_sum_dLL;
            baseMLO->wsum_model.ave_Pmax += thr_sum_Pmax;

        } // end pragma lock
	} // end if !do_skip_maximization

	CTOC(accMLO->timer,"store_post_gpu");
#ifdef TIMING
	if (op.part_id == baseMLO->exp_my_first_part_id)
		baseMLO->timer.toc(baseMLO->TIMING_ESP_WSUM);
#endif
}

// ----------------------------------------------------------------------------
// -------------------- accDoExpectationOneParticle ---------------------------
// ----------------------------------------------------------------------------
template <class MlClass>
void accDoExpectationOneParticle(MlClass *myInstance, unsigned long part_id_sorted, int thread_id, AccPtrFactory ptrFactory)
{
	SamplingParameters sp;
	MlOptimiser *baseMLO = myInstance->baseMLO;

	CTIC(timer,"oneParticle");
#ifdef TIMING
	// Only time one thread
	if (thread_id == 0)
		baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2_A);
#endif

	long int part_id = baseMLO->mydata.sorted_idx[part_id_sorted];
	sp.nr_images = baseMLO->mydata.numberOfImagesInParticle(part_id);

	OptimisationParamters op(sp.nr_images, part_id, baseMLO->mydata.is_tomo);
	if (baseMLO->mydata.is_3D)
		op.FstMulti.resize(sp.nr_images);

	// In the first iteration, multiple seeds will be generated
	// A single random class is selected for each pool of images, and one does not marginalise over the orientations
	// The optimal orientation is based on signal-product (rather than the signal-intensity sensitive Gaussian)
	// If do_firstiter_cc, then first perform a single iteration with K=1 and cross-correlation criteria, afterwards

	// Decide which classes to integrate over (for random class assignment in 1st iteration)
	sp.iclass_min = 0;
	sp.iclass_max = baseMLO->mymodel.nr_classes - 1;
	// low-pass filter again and generate the seeds
	if (baseMLO->do_generate_seeds)
	{
		if (baseMLO->do_firstiter_cc && baseMLO->iter == 1)
		{
			// In first (CC) iter, use a single reference (and CC)
			sp.iclass_min = sp.iclass_max = 0;
		}
		else if ( (baseMLO->do_firstiter_cc && baseMLO->iter == 2) ||

				(!baseMLO->do_firstiter_cc && baseMLO->iter == 1))
		{
			// In second CC iter, or first iter without CC: generate the seeds
			// Now select a single random class
			// exp_part_id is already in randomized order (controlled by -seed)
			// WARNING: USING SAME iclass_min AND iclass_max FOR SomeParticles!!
			// Make sure random division is always the same with the same seed
			long int idx = part_id_sorted - baseMLO->exp_my_first_part_id;
			if (idx >= baseMLO->exp_random_class_some_particles.size())
				REPORT_ERROR("BUG: expectationOneParticle idx>random_class_some_particles.size()");
			sp.iclass_min = sp.iclass_max = baseMLO->exp_random_class_some_particles[idx];
		}
	}
    // Loop over all bodies of the multi-body refinement
    // Basically, subsequently align and store weighted sums for each body
    MultibodyParticleCache mb_cache;
    mb_cache.enabled = (baseMLO->mymodel.nr_bodies > 1 && !baseMLO->mydata.is_tomo &&
                        !myInstance->dataIs3D && sp.nr_images == 1);
    for (int ibody = 0; ibody < baseMLO->mymodel.nr_bodies; ibody++)
    {

    	OptimisationParamters op(sp.nr_images, part_id, baseMLO->mydata.is_tomo);
		if (baseMLO->mydata.is_3D)
			op.FstMulti.resize(sp.nr_images);

		// Skip this body if keep_fixed_bodies[ibody] or if it's angular accuracy is worse than 1.5x the sampling rate
    	if ( baseMLO->mymodel.nr_bodies > 1 && baseMLO->mymodel.keep_fixed_bodies[ibody] > 0)
			continue;

		// Global exp_metadata array has metadata of all particles. Where does part_id start?
		op.metadata_offset = (unsigned)(part_id_sorted - baseMLO->exp_my_first_part_id);
#ifdef TIMING
// Only time one thread
if (thread_id == 0)
baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF2_A);
#endif
		CTIC(timer,"getFourierTransformsAndCtfs");
		getFourierTransformsAndCtfs<MlClass>(part_id, op, sp, baseMLO, myInstance, ptrFactory, ibody,
		                                     mb_cache.enabled ? &mb_cache : NULL);
		CTOC(timer,"getFourierTransformsAndCtfs");

		// To deal with skipped alignments/rotations
		if (baseMLO->do_skip_align)
		{
			sp.itrans_min = sp.itrans_max = sp.idir_min = sp.idir_max = sp.ipsi_min = sp.ipsi_max =
					part_id_sorted - baseMLO->exp_my_first_part_id;
		}
		else
		{
			sp.itrans_min = 0;
			sp.itrans_max = baseMLO->sampling.NrTranslationalSamplings() - 1;
		}
		if (baseMLO->do_skip_align || baseMLO->do_skip_rotate)
		{
			sp.idir_min = sp.idir_max = sp.ipsi_min = sp.ipsi_max =
					part_id_sorted - baseMLO->exp_my_first_part_id;
		}
		else if (baseMLO->do_only_sample_tilt)
		{
			sp.idir_min = 0;
			sp.idir_max = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior) - 1;
			sp.ipsi_min = sp.ipsi_max = part_id_sorted - baseMLO->exp_my_first_part_id;

		}
		else
		{
			sp.idir_min = sp.ipsi_min = 0;
			sp.idir_max = baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior) - 1;
			sp.ipsi_max = baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior ) - 1;
		}

		// Initialise significant weight to minus one, so that all coarse sampling points will be handled in the first pass
		op.significant_weight = -1.;

		// Only perform a second pass when using adaptive oversampling
		//int nr_sampling_passes = (baseMLO->adaptive_oversampling > 0) ? 2 : 1;
		// But on the gpu the data-structures are different between passes, so we need to make a symbolic pass to set the weights up for storeWS
		int nr_sampling_passes = 2;
        // This will not work for maxCC!
        if (baseMLO->adaptive_oversampling == 0 && (baseMLO->do_firstiter_cc || baseMLO->do_always_cc) )
            REPORT_ERROR("ERROR-SHWS23sep2022: GPU code will not work for maxCC without oversampling...");

		/// -- This is a iframe-indexed vector, each entry of which is a dense data-array. These are replacements to using
		//    Mweight in the sparse (Fine-sampled) pass, coarse is unused but created empty input for convert ( FIXME )
		IndexedDataArray CoarsePassWeights(ptrFactory);
		IndexedDataArray FinePassWeights(ptrFactory);

		// -- This is a iframe-indexed vector, each entry of which is a class-indexed vector of masks, one for each
		//    class in FinePassWeights
		std::vector <IndexedDataArrayMask > FinePassClassMasks( std::vector <IndexedDataArrayMask >(baseMLO->mymodel.nr_classes, ptrFactory));

		// -- This is a iframe-indexed vector, each entry of which is parameters used in the projection-operations *after* the
		//    coarse pass, declared here to keep scope to storeWS
		ProjectionParams FineProjectionData( baseMLO->mymodel.nr_classes);
		AccPtrBundle savedFineEulers(ptrFactory.makeBundle());
		std::vector<size_t> savedFineEulerOffsets;
		bool haveSavedFineEulers = false;
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
		const bool use_pps_fine = baseMLO->shouldUseDeepJointPPS() && sp.nr_images == 1 && !myInstance->dataIs3D;
		PpsFineBuffers ppsFineBufs(ptrFactory);
#endif

        // See commented out print statements in convertAllSquaredDifferences....
        //if (baseMLO->adaptive_oversampling == 0 && baseMLO->do_firstiter_cc)
        //    REPORT_ERROR("ERROR; somehow oversampling==0 and firstiter_cc are giving non-reproducible results.... DEBUG later...  (randomly changing with subsequent runs)");


#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		d10cand::SparseCoarseResult d10_res;
		bool d10_used = false;
#endif
        for (int ipass = 0; ipass < nr_sampling_passes; ipass++)
		{
			CTIC(timer,"weightPass");
#ifdef TIMING
// Only time one thread
if (thread_id == 0)
baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2_B);
#endif

			// Use coarse sampling in the first pass, oversampled one the second pass
			sp.current_oversampling = (ipass == 0) ? 0 : baseMLO->adaptive_oversampling;

			sp.nr_dir = (baseMLO->do_skip_align || baseMLO->do_skip_rotate) ? 1 : baseMLO->sampling.NrDirections(0, &op.pointer_dir_nonzeroprior);
			sp.nr_psi = (baseMLO->do_skip_align || baseMLO->do_skip_rotate) ? 1 : baseMLO->sampling.NrPsiSamplings(0, &op.pointer_psi_nonzeroprior);
			sp.nr_trans = (baseMLO->do_skip_align) ? 1 : baseMLO->sampling.NrTranslationalSamplings();
			sp.nr_oversampled_rot = baseMLO->sampling.oversamplingFactorOrientations(sp.current_oversampling);
			sp.nr_oversampled_trans = baseMLO->sampling.oversamplingFactorTranslations(sp.current_oversampling);
#ifdef TIMING
// Only time one thread
if (thread_id == 0)
baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF2_B);
#endif

			op.min_diff2 = 0.;

            if (ipass == 0)
			{
				unsigned long weightsPerPart(baseMLO->mymodel.nr_classes * sp.nr_dir * sp.nr_psi * sp.nr_trans * sp.nr_oversampled_rot * sp.nr_oversampled_trans);

				const bool needHostMweight =
#ifdef _CUDA_ENABLED
					((baseMLO->iter == 1 && baseMLO->do_firstiter_cc) || baseMLO->do_always_cc);
#else
					true;
#endif
				if (needHostMweight)
					op.Mweight.resizeNoCp(1,1,1, weightsPerPart);

				AccPtr<XFLOAT> Mweight = ptrFactory.make<XFLOAT>();
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
				const bool try_d10 = d10Eligible(baseMLO, myInstance, op, sp, ibody);
				if (!try_d10)
#endif
				{
					Mweight.setSize(weightsPerPart);
					if (needHostMweight)
						Mweight.setHostPtr(op.Mweight.data);
#if defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
					Mweight.setStreamAccType(myInstance->getSyclDevice());
#endif
					Mweight.deviceAlloc();
					deviceInitValue<XFLOAT>(Mweight, std::numeric_limits<XFLOAT>::lowest());
#ifndef _CUDA_ENABLED
					Mweight.streamSync();
#endif
				}

				CTIC(timer,"getAllSquaredDifferencesCoarse");
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
				getAllSquaredDifferencesCoarse<MlClass>(ipass, op, sp, baseMLO, myInstance, Mweight, ptrFactory, ibody, try_d10 ? &d10_res : nullptr);
#else
				getAllSquaredDifferencesCoarse<MlClass>(ipass, op, sp, baseMLO, myInstance, Mweight, ptrFactory, ibody);
#endif
				CTOC(timer,"getAllSquaredDifferencesCoarse");

				CTIC(timer,"convertAllSquaredDifferencesToWeightsCoarse");
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
				const bool d10_self_chk_1p = (d10cand::mode() == 2) ||
				                             (baseMLO->mymodel.ref_dim == 2 && d10_2d::checking()) ||
				                             (baseMLO->mymodel.nr_bodies > 1 && getMultibodyGpuOptMode() == 2) ||
				                             ((op.is_tomo || myInstance->dataIs3D) && tomoRefineOptMode() == 2);
				if (try_d10 && d10_res.ok && !d10_self_chk_1p)
				{
					op.sum_weight = (RFLOAT)d10_res.sum_weight;
					op.significant_weight = (RFLOAT)d10_res.significant_weight;
					op.max_weight = (XFLOAT)d10_res.max_weight;
					op.max_index.coarseIdx = d10_res.max_coarse_idx;
					if (baseMLO->mymodel.nr_bodies == 1)
						DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_NR_SIGN) = (RFLOAT)d10_res.nr_significant;
					d10_used = true;
				}
				else
				{
					convertAllSquaredDifferencesToWeights<MlClass>(ipass, op, sp, baseMLO, myInstance, CoarsePassWeights, FinePassClassMasks, Mweight, ptrFactory, ibody);
					if (try_d10 && d10_res.ok && d10_self_chk_1p)
					{
						// Verify sparse candidate significant set matches dense op.Mcoarse_significant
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
						{
							if (baseMLO->mymodel.ref_dim == 2)
								d10_2d::totals().mismatches++;
							std::fprintf(stderr, "D10_1P=2 mismatch iter=%d part=%ld is_tomo=%d K=%lu nr_imgs=%d dense_n=%zu sparse_n=%zu sw_dense=%.8g sw_sparse=%.8g sigw_dense=%.8g sigw_sparse=%.8g mw_dense=%.8g mw_sparse=%.8g\n",
								baseMLO->iter, (long)op.part_id, (int)op.is_tomo, (unsigned long)(sp.iclass_max - sp.iclass_min + 1), (int)sp.nr_images,
								dense_pairs.size(), d10_res.sig_pairs.size(),
								(double)op.sum_weight, d10_res.sum_weight, (double)op.significant_weight, (double)d10_res.significant_weight,
								(double)op.max_weight, (double)d10_res.max_weight);
							REPORT_ERROR("RELION_D10_SPARSE_CAND=2 self-check: sparse significant set differs from dense");
						}
						if (baseMLO->mymodel.ref_dim == 2) d10_2d::totals().checked++;
					}
				}
#else
				convertAllSquaredDifferencesToWeights<MlClass>(ipass, op, sp, baseMLO, myInstance, CoarsePassWeights, FinePassClassMasks, Mweight, ptrFactory, ibody);
#endif
                CTOC(timer,"convertAllSquaredDifferencesToWeightsCoarse");
			}
			else
			{
#ifdef TIMING
// Only time one thread
if (thread_id == 0)
baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2_D);
#endif
                // -- go through all classes and generate projectionsetups for all classes - to be used in getASDF and storeWS below --
                // the reason to do this globally is subtle - we want the orientation_num of all classes to estimate a largest possible
                // weight-array, which would be insanely much larger than necessary if we had to assume the worst.
                FineProjectionData.orientationNumAllClasses = 0;
                size_t dataSize = 0;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
                if (d10_used)
                {
                    CTIC(timer, "generateProjectionSetup");
                    d10GenerateProjectionSetupFineSparse(d10_res.sig_pairs, op, sp, baseMLO, FineProjectionData);
                    CTOC(timer, "generateProjectionSetup");
                    dataSize = d10_res.sig_pairs.size() * (size_t)sp.nr_oversampled_rot * (size_t)sp.nr_oversampled_trans;
                }
                else
#endif
                {
                    for (int exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
                    {
                        if (exp_iclass > 0)
                            FineProjectionData.class_idx[exp_iclass] = FineProjectionData.rots.size();
                        FineProjectionData.class_entries[exp_iclass] = 0;

                        CTIC(timer, "generateProjectionSetup");
                        FineProjectionData.orientationNumAllClasses += generateProjectionSetupFine(
                                op,
                                sp,
                                baseMLO,
                                exp_iclass,
                                FineProjectionData);
                        CTOC(timer, "generateProjectionSetup");

                    }
                    //set a maximum possible size for all weights (to be reduced by significance-checks)
                    // SHWS 6Jul2022: assume dataSize of FineProjectionData is the same for all img_id
                    dataSize = FineProjectionData.orientationNumAllClasses*sp.nr_trans*sp.nr_oversampled_trans;
                }
#ifdef _SYCL_ENABLED
				FinePassWeights.setStreamAccType_all(myInstance->getSyclDevice(), accSYCL);
				FinePassWeights.ihidden_overs.setAccType(accCPU);
				assert(dataSize > 0);
#endif
                FinePassWeights.setDataSize(dataSize);
                FinePassWeights.dual_alloc_all();
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
                if (use_pps_fine && dataSize > 0)
                {
                    ppsFineBufs.d_pps_xa.setSize(dataSize);
                    ppsFineBufs.d_pps_aa.setSize(dataSize);
                    ppsFineBufs.d_pps_xa.deviceAlloc();
                    ppsFineBufs.d_pps_aa.deviceAlloc();
                    ppsFineBufs.pps_XX_fine = 0.0;
                    ppsFineBufs.active = true;
                }
#endif

#ifdef TIMING
// Only time one thread
if (thread_id == 0)
baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF2_D);
#endif

                //AccPtrBundle bundleD2(ptrFactory.makeBundle());
				//bundleD2.setSize(2*(FineProjectionData.orientationNumAllClasses*sp.nr_trans*sp.nr_oversampled_trans)*sizeof(unsigned long));
				//bundleD2.allAlloc();

                CTIC(timer,"getAllSquaredDifferencesFine");
				getAllSquaredDifferencesFine<MlClass>(ipass, op, sp, baseMLO, myInstance, FinePassWeights, FinePassClassMasks, FineProjectionData, ptrFactory, ibody,
						&savedFineEulers, &savedFineEulerOffsets, &haveSavedFineEulers
#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
						, ppsFineBufs.active ? &ppsFineBufs : NULL
#endif
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
						, d10_used ? &d10_res.sig_pairs : nullptr
#endif
						);
				CTOC(timer,"getAllSquaredDifferencesFine");

				AccPtr<XFLOAT> Mweight = ptrFactory.make<XFLOAT>(); //DUMMY

				CTIC(timer,"convertAllSquaredDifferencesToWeightsFine");
                convertAllSquaredDifferencesToWeights<MlClass>(ipass, op, sp, baseMLO, myInstance, FinePassWeights, FinePassClassMasks, Mweight, ptrFactory, ibody);
                CTOC(timer,"convertAllSquaredDifferencesToWeightsFine");

#if defined(RELION_PPS_EXP) && defined(_CUDA_ENABLED)
                if (ppsFineBufs.active)
                {
                    AccPtr<double> d_pps_red = ptrFactory.make<double>(5);
                    d_pps_red.allAlloc();
                    runReducePpsScaleKernel(
                        ~FinePassWeights.weights,
                        ~ppsFineBufs.d_pps_xa,
                        ~ppsFineBufs.d_pps_aa,
                        FinePassWeights.weights.getSize(),
                        (XFLOAT)op.significant_weight,
                        ~d_pps_red,
                        d_pps_red.getStream());
                    d_pps_red.cpToHost();
                    d_pps_red.streamSync();

                    const double sum_w = d_pps_red[0];
                    const double sum_w_xa = d_pps_red[1];
                    const double sum_w_aa = d_pps_red[2];
                    const double xa_at_pmax = d_pps_red[3];
                    const double aa_at_pmax = d_pps_red[4];

                    const double xa_bar = (sum_w > 0.0 && std::isfinite(sum_w)) ? (sum_w_xa / sum_w) : xa_at_pmax;
                    const double aa_bar = (sum_w > 0.0 && std::isfinite(sum_w)) ? (sum_w_aa / sum_w) : aa_at_pmax;
                    const double tau = (baseMLO->per_particle_scale_prior > 0.) ? (double)baseMLO->per_particle_scale_prior : 0.0;
                    const double smin = (double)baseMLO->per_particle_scale_min;
                    const double smax = (double)baseMLO->per_particle_scale_max;
                    double alpha_em = 1.0;
                    if (std::isfinite(xa_bar) && std::isfinite(aa_bar) && (aa_bar + tau) > 1e-12)
                        alpha_em = (xa_bar + tau) / (aa_bar + tau);
                    if (!std::isfinite(alpha_em))
                        alpha_em = 1.0;
                    if (alpha_em < smin) alpha_em = smin;
                    if (alpha_em > smax) alpha_em = smax;

                    // Restore constant 0.5*(XX_fine + highres_Xi2) in FP64 for exact dLL in storeWeightedSums
                    op.min_diff2 += (RFLOAT)(0.5 * (ppsFineBufs.pps_XX_fine + (double)op.highres_Xi2_img[0]));

                    // Store alpha_em in metadata and explicitly scale BOTH op.Fctf[0] and op.local_Fctf[0]
                    // so scaled CTFs flow into untouched wavg.cuh and BP.cuh regardless of strict_highres_exp.
                    DIRECT_A2D_ELEM(baseMLO->exp_metadata, op.metadata_offset, METADATA_CTF_KFACTOR) = (RFLOAT)alpha_em;
                    const RFLOAT a_rf = (RFLOAT)alpha_em;
                    if (!op.Fctf.empty())
                    {
                        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(op.Fctf[0])
                            DIRECT_MULTIDIM_ELEM(op.Fctf[0], n) *= a_rf;
                    }
                    if (!op.local_Fctf.empty())
                    {
                        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(op.local_Fctf[0])
                            DIRECT_MULTIDIM_ELEM(op.local_Fctf[0], n) *= a_rf;
                    }

                    // Release PPS fine buffers before storeWeightedSums to keep peak VRAM minimal
                    ppsFineBufs.d_pps_xa.freeDeviceIfSet();
                    ppsFineBufs.d_pps_aa.freeDeviceIfSet();
                    ppsFineBufs.active = false;
                }
#endif

			}

			CTOC(timer,"weightPass");
		}
#ifdef TIMING
// Only time one thread
if (thread_id == 0)
baseMLO->timer.tic(baseMLO->TIMING_ESP_DIFF2_E);
#endif

		// For the reconstruction step use mymodel.current_size!
		// as of 3.1, no longer necessary?
		sp.current_image_size = baseMLO->mymodel.current_size;
        AccPtrBundle bundleSWS(ptrFactory.makeBundle());

        bundleSWS.setSize(2*(FineProjectionData.orientationNumAllClasses)*sizeof(unsigned long));
        bundleSWS.allAlloc();

#if defined(_SYCL_ENABLED) && defined(USE_ONEDPL)
		FinePassWeights.setAccType_all(accCPU);
		for (unsigned long exp_iclass = sp.iclass_min; exp_iclass <= sp.iclass_max; exp_iclass++)
		{
			FinePassClassMasks[exp_iclass].jobOrigin.setAccType(accCPU);
			FinePassClassMasks[exp_iclass].jobExtent.setAccType(accCPU);
		}
#endif

#ifdef TIMING
// Only time one thread
if (thread_id == 0)
baseMLO->timer.toc(baseMLO->TIMING_ESP_DIFF2_E);
#endif
		CTIC(timer,"storeWeightedSums");
		storeWeightedSums<MlClass>(op, sp, baseMLO, myInstance, FinePassWeights, FineProjectionData, FinePassClassMasks, ptrFactory, ibody, bundleSWS,
				&savedFineEulers, &savedFineEulerOffsets, haveSavedFineEulers);
		CTOC(timer,"storeWeightedSums");

        FinePassWeights.dual_free_all();
    }

	CTOC(timer,"oneParticle");
}
