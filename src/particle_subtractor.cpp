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

#include "src/particle_subtractor.h"
#include "src/mpi.h"
#include "src/mrcs_reader.h"
#include "src/mrcs_writer.h"
#include "src/fftw_plan_cache.h"
#include "src/float16.h"
#include "src/acc/cuda/cuda_particle_subtract.h"

#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_reconstruct.h"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{

inline bool isMpiActive()
{
	int inited = 0;
	MPI_Initialized(&inited);
	if (!inited) return false;
	int finalized = 0;
	MPI_Finalized(&finalized);
	return !finalized;
}

inline void abortJobCleanly()
{
	if (isMpiActive())
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
	else
		exit(RELION_EXIT_ABORTED);
}

inline bool isStockParityEnvSet()
{
	const char *sp = std::getenv("RELION_STOCK_PARITY");
	return (sp != NULL && sp[0] != '\0' && std::atoi(sp) != 0);
}

inline bool isNoGpuSubtractEnvSet()
{
	if (isStockParityEnvSet())
		return true;
	const char *env = std::getenv("RELION_NO_GPU_SUBTRACT");
	if (env == NULL || env[0] == '\0')
		return false;
	return !(env[0] == '0' && env[1] == '\0');
}

inline int getSubtractOptMode()
{
	return relionSubtractOptMode();
}

// Thread-safe direct CTF initializer (identical fields to CTF::readByGroup without MDimg access)
struct CtfDirectInit : public CTF
{
	void initDirect(ObservationModel *obs, int og,
	                RFLOAT _kV, RFLOAT _defU, RFLOAT _defV, RFLOAT _defAng,
	                RFLOAT _Cs, RFLOAT _Bfac, RFLOAT _scale, RFLOAT _Q0, RFLOAT _phase_shift)
	{
		opticsGroup     = og;
		kV              = _kV;
		DeltafU         = _defU;
		DeltafV         = _defV;
		azimuthal_angle = _defAng;
		Cs              = _Cs;
		Bfac            = _Bfac;
		scale           = _scale;
		Q0              = _Q0;
		phase_shift     = _phase_shift;
		initialise();
		obsModel        = obs;
	}
};

#ifdef _CUDA_ENABLED
// Exact analytic 3x3 cofactor/determinant inverse scaled by padding_factor
// (matches src/projector.cpp:69-104 bit-for-bit with zero heap allocation).
inline void computeScaledAinv3x2(
	const Matrix2D<RFLOAT> &A, double scale,
	double &a00, double &a01,
	double &a10, double &a11,
	double &a20, double &a21)
{
	if (MAT_XSIZE(A) == 3 && MAT_YSIZE(A) == 3)
	{
		const double m00 = (double)MAT_ELEM(A, 0, 0), m01 = (double)MAT_ELEM(A, 0, 1), m02 = (double)MAT_ELEM(A, 0, 2);
		const double m10 = (double)MAT_ELEM(A, 1, 0), m11 = (double)MAT_ELEM(A, 1, 1), m12 = (double)MAT_ELEM(A, 1, 2);
		const double m20 = (double)MAT_ELEM(A, 2, 0), m21 = (double)MAT_ELEM(A, 2, 1), m22 = (double)MAT_ELEM(A, 2, 2);

		const double c00 =   m22 * m11 - m21 * m12;
		const double c01 = -(m22 * m01 - m21 * m02);
		const double c02 =   m12 * m01 - m11 * m02;
		const double c10 = -(m22 * m10 - m20 * m12);
		const double c11 =   m22 * m00 - m20 * m02;
		const double c20 =   m21 * m10 - m20 * m11;
		const double c21 = -(m21 * m00 - m20 * m01);

		const double det = m00 * c00 + m10 * c01 + m20 * c02;
		a00 = (c00 / det) * scale;
		a01 = (c01 / det) * scale;
		a10 = (c10 / det) * scale;
		a11 = (c11 / det) * scale;
		a20 = (c20 / det) * scale;
		a21 = (c21 / det) * scale;
	}
	else
	{
		Matrix2D<RFLOAT> Ainv = A.inv();
		Ainv *= (RFLOAT)scale;
		a00 = (double)Ainv(0, 0); a01 = (double)Ainv(0, 1);
		a10 = (double)Ainv(1, 0); a11 = (double)Ainv(1, 1);
		a20 = (double)Ainv(2, 0); a21 = (double)Ainv(2, 1);
	}
}
#endif

struct BodyOp
{
	int oobody;
	Matrix2D<RFLOAT> Abody_mag;
	RFLOAT shift_x, shift_y, shift_z;
};

struct ParticleTask
{
	long int cc;
	long int part_id;
	int optics_group;
	int myclass;
	int group_id;
	RFLOAT my_pixel_size;
	RFLOAT norm_scale;
	RFLOAT myscale;
	bool ctf_premultiplied;

	FileName fn_orig;
	FileName fn_stack;
	long int slice_idx; // 0-based; -1 if not fast-MRCS eligible
	bool fast_mrcs;
	int expected_box;

	// Normal (non-multibody) transform & shift
	Matrix2D<RFLOAT> A3D;
	RFLOAT old_off_x, old_off_y, old_off_z;

	// Pre-FFT integer cyclic translation (multi-body only)
	bool has_pre_shift;
	long long pre_dx, pre_dy, pre_dz;

	// Post-iFFT integer cyclic translation (do_center || multi-body)
	bool has_post_shift;
	long long post_dx, post_dy, post_dz;

	// 2D analytic CTF (when opt.do_ctf_correction && data_dim == 2)
	CtfDirectInit ctf;

	// 3D CTF filename (when opt.do_ctf_correction && data_dim == 3)
	FileName fn_ctf_3d;

	// Serial output metadata updates (applied to MDimg_out after parallel/GPU stages)
	bool update_angles;
	RFLOAT out_rot, out_tilt, out_psi;
	bool update_offsets;
	RFLOAT out_off_x_ang, out_off_y_ang, out_off_z_ang;
	FileName out_fn_img;

	ParticleTask()
		: cc(0), part_id(0), optics_group(0), myclass(0), group_id(0),
		  my_pixel_size(1.0), norm_scale(1.0), myscale(1.0), ctf_premultiplied(false),
		  slice_idx(-1), fast_mrcs(false), expected_box(-1),
		  old_off_x(0.0), old_off_y(0.0), old_off_z(0.0),
		  has_pre_shift(false), pre_dx(0), pre_dy(0), pre_dz(0),
		  has_post_shift(false), post_dx(0), post_dy(0), post_dz(0),
		  update_angles(false), out_rot(0.0), out_tilt(0.0), out_psi(0.0),
		  update_offsets(false), out_off_x_ang(0.0), out_off_y_ang(0.0), out_off_z_ang(0.0)
	{}
};

// Manages one contiguous MrcsBufferedStackWriter per optics group on this rank.
class StackWriterBank
{
public:
	StackWriterBank(
		int num_og, const FileName &fn_out, int rank, int size, bool write_float16,
		size_t flush_bytes = (8ULL << 20))
		: writers_(static_cast<size_t>(std::max(0, num_og))),
		  fn_stacks_(static_cast<size_t>(std::max(0, num_og))),
		  open_box_(static_cast<size_t>(std::max(0, num_og)), -1),
		  write_float16_(write_float16),
		  flush_bytes_(flush_bytes)
	{
		if (relion_io::getLocalStageOutMode() >= 1 && relion_io::isPathParentRemote(fn_out + "Particles") && flush_bytes_ < (32ULL << 20))
			flush_bytes_ = (32ULL << 20);
		FileName base = fn_out + "Particles/subtracted";
		if (size > 1)
			base += "_rank" + integerToString(rank + 1);
		for (int og = 0; og < num_og; og++)
			fn_stacks_[og] = base + "_opticsgroup" + integerToString(og + 1) + ".mrcs";
	}

	void appendPreconverted(
		int og, int out_box, double angpix,
		const void *raw_slice_bytes,
		const relion_io::MrcsBufferedStackWriter::SliceStats &st,
		FileName &out_fn_img,
		long int &og_count)
	{
		if (og < 0 || og >= (int)writers_.size())
			REPORT_ERROR("StackWriterBank: invalid optics group index " + std::to_string(og));

		auto &w = writers_[og];
		if (!w.isOpen())
		{
			w.open(fn_stacks_[og], out_box, out_box, angpix, write_float16_,
			       relion_io::MrcsBufferedStackWriter::StatsMode::GLOBAL_STDDEV, flush_bytes_);
			open_box_[og] = out_box;
		}
		else if (open_box_[og] != out_box)
		{
			REPORT_ERROR("StackWriterBank: inconsistent output box size within optics group " + std::to_string(og + 1));
		}

		w.appendPreconvertedSlice(raw_slice_bytes, st);
		const long int slice_1based = static_cast<long int>(w.slicesWritten());
		og_count = slice_1based;
		out_fn_img.compose(slice_1based, fn_stacks_[og]);
	}

	void appendFromFP64(
		int og, int out_nx, int out_ny, double angpix,
		const double *data,
		FileName &out_fn_img,
		long int &og_count)
	{
		if (og < 0 || og >= (int)writers_.size())
			REPORT_ERROR("StackWriterBank: invalid optics group index " + std::to_string(og));

		auto &w = writers_[og];
		if (!w.isOpen())
		{
			w.open(fn_stacks_[og], out_nx, out_ny, angpix, write_float16_,
			       relion_io::MrcsBufferedStackWriter::StatsMode::GLOBAL_STDDEV, flush_bytes_);
			open_box_[og] = out_nx;
		}

		w.appendSliceFromFP64(data);
		const long int slice_1based = static_cast<long int>(w.slicesWritten());
		og_count = slice_1based;
		out_fn_img.compose(slice_1based, fn_stacks_[og]);
	}

	void abortAll() noexcept
	{
		for (auto &w : writers_)
			w.abortAndCleanupPublic();
	}

	void finalizeAll()
	{
		std::vector<size_t> open_idx;
		for (size_t i = 0; i < writers_.size(); i++)
			if (writers_[i].isOpen())
				open_idx.push_back(i);
		if (open_idx.size() <= 1 || relion_io::getLocalStageOutMode() <= 0)
		{
			for (size_t idx : open_idx)
				writers_[idx].finalize();
			return;
		}
		const size_t n_thr = std::min<size_t>(4, open_idx.size());
		std::atomic<size_t> next_k{0};
		std::mutex err_mtx;
		std::exception_ptr first_err = nullptr;
		std::vector<std::thread> thrs;
		thrs.reserve(n_thr);
		for (size_t t = 0; t < n_thr; t++)
		{
			thrs.emplace_back([&]() {
				while (true)
				{
					const size_t k = next_k.fetch_add(1, std::memory_order_relaxed);
					if (k >= open_idx.size())
						break;
					try
					{
						writers_[open_idx[k]].finalize();
					}
					catch (...)
					{
						std::lock_guard<std::mutex> lk(err_mtx);
						if (!first_err)
							first_err = std::current_exception();
					}
				}
			});
		}
		for (auto &th : thrs)
			th.join();
		if (first_err)
			std::rethrow_exception(first_err);
	}

private:
	std::vector<relion_io::MrcsBufferedStackWriter> writers_;
	std::vector<FileName> fn_stacks_;
	std::vector<int> open_box_;
	bool write_float16_;
	size_t flush_bytes_;
};

struct Cpu2DWorker
{
	relion_fftw::AlignedBuffer<double> real_buf;
	relion_fftw::AlignedBuffer<fftw_complex> fimg_buf;
	MultidimArray<Complex> Fsub;
	MultidimArray<Complex> Faux;
	MultidimArray<RFLOAT> Fctf;
	std::vector<double> thr_S2;
	std::vector<double> thr_N2;
	std::vector<double> thr_cnt;

	void ensureSsnr(int spec_sz)
	{
		if (spec_sz > 0 && (int)thr_S2.size() != spec_sz)
		{
			thr_S2.assign(static_cast<size_t>(spec_sz), 0.0);
			thr_N2.assign(static_cast<size_t>(spec_sz), 0.0);
			thr_cnt.assign(static_cast<size_t>(spec_sz), 0.0);
		}
	}
};

struct StackGroup2D
{
	FileName fn_stack;
	std::vector<std::pair<long int, long int>> slice_and_cc; // (slice_idx, cc)
};

// Pre-warm ObservationModel lazy caches single-threaded for (og, box_size)
inline void warmObsModelCacheForBox(ObservationModel &obsModel, int og, int bs, bool do_ctf)
{
	if (!do_ctf || bs <= 0)
		return;
	if (obsModel.hasEvenZernike)
		(void)obsModel.getGammaOffset(og, bs);
	if (obsModel.hasOddZernikeForGroup(og))
		(void)obsModel.getPhaseCorrection(og, bs);
	if (obsModel.hasMtfForGroup(og))
	{
		(void)obsModel.getMtfImage(og, bs);
		(void)obsModel.getAverageMtfImage(bs);
	}
}

// Compute one square 2D particle on CPU using persistent aligned buffers & 1-thread FFTW plans.
// Supports both float32 input (from MrcsFastReader::decodeSlice<float>) and RFLOAT input (fallback).
template <typename InT>
void processOne2DParticleCpu(
	const ParticleTask &t,
	const BodyOp *body_ops,
	int nr_bodies,
	bool is_multibody,
	MlOptimiser &opt,
	bool do_ssnr,
	bool write_float16,
	int S,
	int out_B,
	const InT *in_pix,
	Cpu2DWorker &w,
	fftw_plan plan_r2c,
	fftw_plan plan_c2r,
	unsigned char *out_raw_dst,
	relion_io::MrcsBufferedStackWriter::SliceStats &out_stats)
{
	const int sh = S / 2 + 1;
	const size_t n_real = static_cast<size_t>(S) * static_cast<size_t>(S);
	const size_t n_comp = static_cast<size_t>(S) * static_cast<size_t>(sh);

	w.real_buf.ensure(n_real);
	w.fimg_buf.ensure(n_comp);

	// 1. Pre-FFT: widen to FP64, apply norm_scale, and optional multi-body cyclic integer shift
	double *dst_r = w.real_buf.data();
	const double ns = static_cast<double>(t.norm_scale);
	if (t.has_pre_shift)
	{
		const long long S_ll = static_cast<long long>(S);
		const long long dx = t.pre_dx;
		const long long dy = t.pre_dy;
		const int sx0 = static_cast<int>(((0LL - dx) % S_ll + S_ll) % S_ll);
		const int len1 = S - sx0;
		for (int oy = 0; oy < S; oy++)
		{
			const int sy = static_cast<int>((((long long)oy - dy) % S_ll + S_ll) % S_ll);
			const InT *src_row = in_pix + static_cast<size_t>(sy) * static_cast<size_t>(S);
			double *dst_row = dst_r + static_cast<size_t>(oy) * static_cast<size_t>(S);
			for (int ox = 0; ox < len1; ox++)
				dst_row[ox] = static_cast<double>(src_row[sx0 + ox]) * ns;
			for (int ox = len1; ox < S; ox++)
				dst_row[ox] = static_cast<double>(src_row[ox - len1]) * ns;
		}
	}
	else if (ns != 1.0)
	{
		for (size_t p = 0; p < n_real; p++)
			dst_r[p] = static_cast<double>(in_pix[p]) * ns;
	}
	else
	{
		for (size_t p = 0; p < n_real; p++)
			dst_r[p] = static_cast<double>(in_pix[p]);
	}

	// 2. Forward 2D R2C FFT (aligned 1-thread plan, unnormalized)
	fftw_execute_dft_r2c(plan_r2c, dst_r, w.fimg_buf.data());

	// 3. Project reference(s) & shift in Fourier space into w.Fsub
	w.Fsub.reshape(S, sh);
	w.Fsub.initZeros();

	if (is_multibody)
	{
		for (int ob = 0; ob < nr_bodies; ob++)
		{
			const BodyOp &bop = body_ops[ob];
			Projector &proj = opt.mymodel.PPref[bop.oobody];
			if (proj.ref_dim == 3 && proj.data_dim == 2 && proj.interpolator == TRILINEAR)
			{
				proj.projectAndPhaseShiftAdd(w.Fsub, bop.Abody_mag, (RFLOAT)S, bop.shift_x, bop.shift_y);
			}
			else
			{
				w.Faux.reshape(S, sh);
				w.Faux.initZeros();
				Matrix2D<RFLOAT> A_tmp = bop.Abody_mag;
				proj.get2DFourierTransform(w.Faux, A_tmp);
				Projector::phaseShiftAdd2D(w.Faux, w.Fsub, (RFLOAT)S, bop.shift_x, bop.shift_y);
			}
		}
	}
	else
	{
		Projector &proj = opt.mymodel.PPref[t.myclass];
		if (proj.ref_dim == 3 && proj.data_dim == 2 && proj.interpolator == TRILINEAR)
		{
			proj.projectAndPhaseShiftAdd(w.Fsub, t.A3D, (RFLOAT)S, -t.old_off_x, -t.old_off_y);
		}
		else
		{
			Matrix2D<RFLOAT> A_tmp = t.A3D;
			proj.get2DFourierTransform(w.Fsub, A_tmp);
			shiftImageInFourierTransform(w.Fsub, w.Fsub, (RFLOAT)S, -t.old_off_x, -t.old_off_y, (RFLOAT)0.0);
		}
	}

	// 4. Fused CTF + odd Zernike (unconjugated) + multi-MTF (hasMultipleMtfs only) +
	//    scale_correction (even when !do_ctf) + 1/S^2 norm + both CenterFFTbySign passes!
	const RFLOAT *fctf_p = NULL;
	const Complex *corr_p = NULL;
	const RFLOAT *mtf_p = NULL;
	const RFLOAT *avgmtf_p = NULL;

	if (opt.do_ctf_correction)
	{
		w.Fctf.reshape(S, sh);
		t.ctf.getFftwImage(w.Fctf, S, S, t.my_pixel_size,
		                   opt.ctf_phase_flipped, false, opt.intact_ctf_first_peak, true);
		fctf_p = MULTIDIM_ARRAY(w.Fctf);

		if (opt.mydata.obsModel.hasOddZernikeForGroup(t.optics_group))
			corr_p = opt.mydata.obsModel.getPhaseCorrection(t.optics_group, S).getData();
		if (opt.mydata.obsModel.hasMtfForGroup(t.optics_group))
		{
			mtf_p = opt.mydata.obsModel.getMtfImage(t.optics_group, S).getData();
			avgmtf_p = opt.mydata.obsModel.getAverageMtfImage(S).getData();
		}
	}

	const bool do_scale = opt.do_scale_correction;
	const double myscale = static_cast<double>(t.myscale);
	const bool ctf_premult = t.ctf_premultiplied;
	const double inv_s2 = 1.0 / static_cast<double>(n_real);
	const Complex *fsub_p = MULTIDIM_ARRAY(w.Fsub);
	fftw_complex *fimg_p = w.fimg_buf.data();

	if (do_ssnr)
	{
		const int spec_sz = opt.mymodel.ori_size / 2 + 1;
		const double remap = (static_cast<double>(opt.mymodel.ori_size) * static_cast<double>(opt.mymodel.pixel_size))
		                   / (static_cast<double>(S) * static_cast<double>(t.my_pixel_size));
		double *l_S2 = w.thr_S2.data();
		double *l_N2 = w.thr_N2.data();
		double *l_cnt = w.thr_cnt.data();

		for (int i = 0; i < S; i++)
		{
			const int ip = (i < sh) ? i : (i - S);
			const int ip2 = ip * ip;
			const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(sh);
			for (int j = 0; j < sh; j++)
			{
				const size_t idx = row_off + static_cast<size_t>(j);
				double sr = static_cast<double>(fsub_p[idx].real);
				double si = static_cast<double>(fsub_p[idx].imag);

				if (fctf_p != NULL)
				{
					double c = static_cast<double>(fctf_p[idx]);
					if (ctf_premult) c *= c;
					sr *= c;
					si *= c;
					if (corr_p != NULL)
					{
						const double cr = static_cast<double>(corr_p[idx].real);
						const double ci = static_cast<double>(corr_p[idx].imag);
						const double nr = sr * cr - si * ci;
						const double ni = sr * ci + si * cr;
						sr = nr;
						si = ni;
					}
					if (mtf_p != NULL)
					{
						const double m = static_cast<double>(mtf_p[idx]);
						const double am = static_cast<double>(avgmtf_p[idx]);
						sr = (sr * m) / am;
						si = (si * m) / am;
					}
				}
				if (do_scale)
				{
					sr *= myscale;
					si *= myscale;
				}

				const double sgn = ((i ^ j) & 1) ? -1.0 : 1.0;
				const double ir = fimg_p[idx][0] * inv_s2 - sgn * sr;
				const double ii = fimg_p[idx][1] * inv_s2 - sgn * si;

				const long int r_idx = ROUND(std::sqrt(static_cast<double>(ip2 + j * j)));
				const int idx_remapped = ROUND(remap * static_cast<double>(r_idx));
				if (idx_remapped >= 0 && idx_remapped < spec_sz)
				{
					l_S2[idx_remapped] += (sr * sr + si * si) * 0.5;
					l_N2[idx_remapped] += (ir * ir + ii * ii) * 0.5;
					l_cnt[idx_remapped] += 1.0;
				}
			}
		}
		return;
	}

	// Non-SSNR subtraction
	for (int i = 0; i < S; i++)
	{
		const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(sh);
		for (int j = 0; j < sh; j++)
		{
			const size_t idx = row_off + static_cast<size_t>(j);
			double sr = static_cast<double>(fsub_p[idx].real);
			double si = static_cast<double>(fsub_p[idx].imag);

			if (fctf_p != NULL)
			{
				double c = static_cast<double>(fctf_p[idx]);
				if (ctf_premult) c *= c;
				sr *= c;
				si *= c;
				if (corr_p != NULL)
				{
					const double cr = static_cast<double>(corr_p[idx].real);
					const double ci = static_cast<double>(corr_p[idx].imag);
					const double nr = sr * cr - si * ci;
					const double ni = sr * ci + si * cr;
					sr = nr;
					si = ni;
				}
				if (mtf_p != NULL)
				{
					const double m = static_cast<double>(mtf_p[idx]);
					const double am = static_cast<double>(avgmtf_p[idx]);
					sr = (sr * m) / am;
					si = (si * m) / am;
				}
			}
			if (do_scale)
			{
				sr *= myscale;
				si *= myscale;
			}

			const double sgn = ((i ^ j) & 1) ? -1.0 : 1.0;
			fimg_p[idx][0] = fimg_p[idx][0] * inv_s2 - sgn * sr;
			fimg_p[idx][1] = fimg_p[idx][1] * inv_s2 - sgn * si;
		}
	}

	// 5. Inverse 2D C2R FFT (aligned 1-thread plan)
	fftw_execute_dft_c2r(plan_c2r, fimg_p, dst_r);

	// 6. Single zero-copy fused post-iFFT pass:
	//    bounds check FIRST (0.0 outside [0, S) when --new_box > orig_box),
	//    cyclic wrap modulo S in long long ONLY inside [0, S),
	//    FP64 stats BEFORE quantization, and exact float2half / float32 cast!
	const int offset = S / 2 - out_B / 2;
	const long long S_ll = static_cast<long long>(S);
	const bool do_shift = t.has_post_shift;
	const long long post_dx = t.post_dx;
	const long long post_dy = t.post_dy;

	auto runPostIfftLegacy = [&](unsigned char *dst_raw, relion_io::MrcsBufferedStackWriter::SliceStats &st_out)
	{
		double mn = std::numeric_limits<double>::max();
		double mx = -std::numeric_limits<double>::max();
		double s1 = 0.0;
		double s2 = 0.0;

		uint16_t *dst16 = write_float16 ? reinterpret_cast<uint16_t *>(dst_raw) : NULL;
		float *dst32 = (!write_float16) ? reinterpret_cast<float *>(dst_raw) : NULL;

		for (int oy = 0; oy < out_B; oy++)
		{
			const int sy = oy + offset;
			const bool y_in = (sy >= 0 && sy < S);
			const double *src_row = NULL;
			if (y_in)
			{
				const int src_y = do_shift
					? static_cast<int>((((long long)sy - post_dy) % S_ll + S_ll) % S_ll)
					: sy;
				src_row = dst_r + static_cast<size_t>(src_y) * static_cast<size_t>(S);
			}
			const size_t out_row_off = static_cast<size_t>(oy) * static_cast<size_t>(out_B);

			for (int ox = 0; ox < out_B; ox++)
			{
				double val = 0.0;
				if (y_in)
				{
					const int sx = ox + offset;
					if (sx >= 0 && sx < S)
					{
						const int src_x = do_shift
							? static_cast<int>((((long long)sx - post_dx) % S_ll + S_ll) % S_ll)
							: sx;
						val = src_row[src_x];
					}
				}

				if (val < mn) mn = val;
				if (val > mx) mx = val;
				s1 += val;
				s2 += val * val;

				if (write_float16)
					dst16[out_row_off + static_cast<size_t>(ox)] = float2half(static_cast<float>(val));
				else
					dst32[out_row_off + static_cast<size_t>(ox)] = static_cast<float>(val);
			}
		}

		const double npix_d = static_cast<double>(out_B) * static_cast<double>(out_B);
		const double mean = (npix_d > 0.0) ? (s1 / npix_d) : 0.0;
		double var = (npix_d > 0.0) ? (s2 / npix_d - mean * mean) : 0.0;
		if (var < 0.0) var = 0.0;
		st_out.min_val = (npix_d > 0.0) ? mn : 0.0;
		st_out.max_val = (npix_d > 0.0) ? mx : 0.0;
		st_out.sum_val = s1;
		st_out.sum2_val = s2;
		st_out.slice_std = std::sqrt(var);
	};

	auto runPostIfftVectorized = [&](unsigned char *dst_raw, relion_io::MrcsBufferedStackWriter::SliceStats &st_out)
	{
		double mn = std::numeric_limits<double>::max();
		double mx = -std::numeric_limits<double>::max();
		double s1 = 0.0;
		double s2 = 0.0;

		const int oy_beg = std::max(0, -offset);
		const int oy_end = std::min(out_B, S - offset);
		const int ox_beg = std::max(0, -offset);
		const int ox_end = std::min(out_B, S - offset);
		const int n_int = std::max(0, ox_end - ox_beg);
		const int n_right = out_B - ox_end;
		const bool has_border = (oy_beg > 0 || oy_end < out_B || ox_beg > 0 || ox_end < out_B);
		if (has_border && out_B > 0)
		{
			if (0.0 < mn) mn = 0.0;
			if (0.0 > mx) mx = 0.0;
		}

		const int src_x0 = (do_shift && n_int > 0)
			? static_cast<int>((((long long)(ox_beg + offset) - post_dx) % S_ll + S_ll) % S_ll)
			: (ox_beg + offset);
		const int len1 = (do_shift && n_int > 0) ? std::min(n_int, S - src_x0) : n_int;
		const int len2 = n_int - len1;

		auto emitSegF32 = [&](const double * __restrict__ src, float * __restrict__ dst, int len)
		{
			double lmn = mn, lmx = mx, ls1 = s1, ls2 = s2;
			for (int k = 0; k < len; k++)
			{
				const double v = src[k];
				if (v < lmn) lmn = v;
				if (v > lmx) lmx = v;
				ls1 += v;
				ls2 += v * v;
				dst[k] = static_cast<float>(v);
			}
			mn = lmn; mx = lmx; s1 = ls1; s2 = ls2;
		};

		auto emitSegF16 = [&](const double * __restrict__ src, uint16_t * __restrict__ dst, int len)
		{
			double lmn = mn, lmx = mx, ls1 = s1, ls2 = s2;
			for (int k = 0; k < len; k++)
			{
				const double v = src[k];
				if (v < lmn) lmn = v;
				if (v > lmx) lmx = v;
				ls1 += v;
				ls2 += v * v;
				dst[k] = float2half(static_cast<float>(v));
			}
			mn = lmn; mx = lmx; s1 = ls1; s2 = ls2;
		};

		if (write_float16)
		{
			uint16_t *dst16 = reinterpret_cast<uint16_t *>(dst_raw);
			if (oy_beg > 0)
				std::memset(dst16, 0, static_cast<size_t>(oy_beg) * static_cast<size_t>(out_B) * sizeof(uint16_t));
			for (int oy = oy_beg; oy < oy_end; oy++)
			{
				const int sy = oy + offset;
				const int src_y = do_shift
					? static_cast<int>((((long long)sy - post_dy) % S_ll + S_ll) % S_ll)
					: sy;
				const double *src_row = dst_r + static_cast<size_t>(src_y) * static_cast<size_t>(S);
				uint16_t *out_row = dst16 + static_cast<size_t>(oy) * static_cast<size_t>(out_B);
				if (ox_beg > 0)
					std::memset(out_row, 0, static_cast<size_t>(ox_beg) * sizeof(uint16_t));
				if (len1 > 0)
					emitSegF16(src_row + src_x0, out_row + ox_beg, len1);
				if (len2 > 0)
					emitSegF16(src_row, out_row + ox_beg + len1, len2);
				if (n_right > 0)
					std::memset(out_row + ox_end, 0, static_cast<size_t>(n_right) * sizeof(uint16_t));
			}
			if (oy_end < out_B)
				std::memset(dst16 + static_cast<size_t>(oy_end) * static_cast<size_t>(out_B), 0,
				            static_cast<size_t>(out_B - oy_end) * static_cast<size_t>(out_B) * sizeof(uint16_t));
		}
		else
		{
			float *dst32 = reinterpret_cast<float *>(dst_raw);
			if (oy_beg > 0)
				std::memset(dst32, 0, static_cast<size_t>(oy_beg) * static_cast<size_t>(out_B) * sizeof(float));
			for (int oy = oy_beg; oy < oy_end; oy++)
			{
				const int sy = oy + offset;
				const int src_y = do_shift
					? static_cast<int>((((long long)sy - post_dy) % S_ll + S_ll) % S_ll)
					: sy;
				const double *src_row = dst_r + static_cast<size_t>(src_y) * static_cast<size_t>(S);
				float *out_row = dst32 + static_cast<size_t>(oy) * static_cast<size_t>(out_B);
				if (ox_beg > 0)
					std::memset(out_row, 0, static_cast<size_t>(ox_beg) * sizeof(float));
				if (len1 > 0)
					emitSegF32(src_row + src_x0, out_row + ox_beg, len1);
				if (len2 > 0)
					emitSegF32(src_row, out_row + ox_beg + len1, len2);
				if (n_right > 0)
					std::memset(out_row + ox_end, 0, static_cast<size_t>(n_right) * sizeof(float));
			}
			if (oy_end < out_B)
				std::memset(dst32 + static_cast<size_t>(oy_end) * static_cast<size_t>(out_B), 0,
				            static_cast<size_t>(out_B - oy_end) * static_cast<size_t>(out_B) * sizeof(float));
		}

		const double npix_d = static_cast<double>(out_B) * static_cast<double>(out_B);
		const double mean = (npix_d > 0.0) ? (s1 / npix_d) : 0.0;
		double var = (npix_d > 0.0) ? (s2 / npix_d - mean * mean) : 0.0;
		if (var < 0.0) var = 0.0;
		st_out.min_val = (npix_d > 0.0) ? mn : 0.0;
		st_out.max_val = (npix_d > 0.0) ? mx : 0.0;
		st_out.sum_val = s1;
		st_out.sum2_val = s2;
		st_out.slice_std = std::sqrt(var);
	};

	const int opt_mode = getSubtractOptMode();
	if (opt_mode == 0)
	{
		runPostIfftLegacy(out_raw_dst, out_stats);
	}
	else
	{
		runPostIfftVectorized(out_raw_dst, out_stats);
		if (opt_mode == 2 && (t.cc < 64 || (t.cc & 63) == 0))
		{
			const size_t slice_bytes = static_cast<size_t>(out_B) * static_cast<size_t>(out_B)
			                         * (write_float16 ? 2ULL : 4ULL);
			std::vector<unsigned char> ref_raw(slice_bytes);
			relion_io::MrcsBufferedStackWriter::SliceStats ref_st{};
			runPostIfftLegacy(ref_raw.data(), ref_st);

			if (!std::isfinite(out_stats.min_val) || !std::isfinite(out_stats.max_val) ||
				!std::isfinite(out_stats.sum_val) || !std::isfinite(out_stats.sum2_val) ||
				!std::isfinite(out_stats.slice_std))
			{
				REPORT_ERROR("RELION_SUBTRACT_OPT=2: NaN/Inf detected in CPU post-iFFT stats for particle " + std::to_string(t.cc));
			}
			if (std::memcmp(out_raw_dst, ref_raw.data(), slice_bytes) != 0)
			{
				REPORT_ERROR("RELION_SUBTRACT_OPT=2: CPU vectorized post-iFFT output bytes differ from legacy reference for particle " + std::to_string(t.cc));
			}
			const double err_min = std::fabs(out_stats.min_val - ref_st.min_val) / std::max(1.0, std::fabs(ref_st.min_val));
			const double err_max = std::fabs(out_stats.max_val - ref_st.max_val) / std::max(1.0, std::fabs(ref_st.max_val));
			const double err_s1  = std::fabs(out_stats.sum_val - ref_st.sum_val) / std::max(1.0, std::fabs(ref_st.sum_val));
			const double err_s2  = std::fabs(out_stats.sum2_val - ref_st.sum2_val) / std::max(1.0, std::fabs(ref_st.sum2_val));
			if (err_min > 1e-12 || err_max > 1e-12 || err_s1 > 1e-12 || err_s2 > 1e-12)
			{
				REPORT_ERROR("RELION_SUBTRACT_OPT=2: CPU vectorized post-iFFT stats mismatch vs legacy reference for particle " + std::to_string(t.cc));
			}
		}
	}
}

// Persistent per-thread workspace for 3D subtomogram (STA) subtraction
struct Cpu3DWorker
{
	FourierTransformer transformer;
	MultidimArray<Complex> Fsub;
	MultidimArray<Complex> Faux;
	MultidimArray<RFLOAT> Fctf;
	std::vector<RFLOAT> cx, sx, cy, sy;
};

// Exact fused 3D Fourier rotation + 3D Fourier phase shift + accumulate into fsum
// (matches Projector::rotate3D + shiftImageInFourierTransform bit-for-bit without temporary volume).
inline void rotate3DAndPhaseShiftAdd(
	const Projector &proj,
	MultidimArray<Complex> &fsum,
	const Matrix2D<RFLOAT> &A,
	RFLOAT oridim,
	RFLOAT xshift,
	RFLOAT yshift,
	RFLOAT zshift,
	std::vector<RFLOAT> &cx,
	std::vector<RFLOAT> &sx,
	std::vector<RFLOAT> &cy,
	std::vector<RFLOAT> &sy)
{
	Matrix2D<RFLOAT> Ainv = A.inv();
	Ainv *= static_cast<RFLOAT>(proj.padding_factor);

	const int zdim = static_cast<int>(ZSIZE(fsum));
	const int ydim = static_cast<int>(YSIZE(fsum));
	const int xdim = static_cast<int>(XSIZE(fsum));
	const int r_max_out = xdim - 1;
	const int r_max_out_2 = r_max_out * r_max_out;
	const int r_max_ref = proj.r_max * proj.padding_factor;
	const int r_max_ref_2 = r_max_ref * r_max_ref;
	const int r_min_nn_ref_2 = proj.r_min_nn * proj.r_min_nn * proj.padding_factor * proj.padding_factor;

	const int start_y = STARTINGY(proj.data);
	const int start_z = STARTINGZ(proj.data);
	const int data_xdim = static_cast<int>(proj.data.xdim);
	const int data_ydim = static_cast<int>(proj.data.ydim);
	const int data_zdim = static_cast<int>(proj.data.zdim);
	const int dx_lim = data_xdim - 1;
	const int dy_lim = data_ydim - 1;
	const int dz_lim = data_zdim - 1;
	const bool is_trilinear = (proj.interpolator == TRILINEAR);
	const bool is_nn = (proj.interpolator == NEAREST_NEIGHBOUR);
	if (!is_trilinear && !is_nn)
		REPORT_ERROR("Unrecognized interpolator in rotate3DAndPhaseShiftAdd");

	const RFLOAT a00 = Ainv(0, 0), a01 = Ainv(0, 1), a02 = Ainv(0, 2);
	const RFLOAT a10 = Ainv(1, 0), a11 = Ainv(1, 1), a12 = Ainv(1, 2);
	const RFLOAT a20 = Ainv(2, 0), a21 = Ainv(2, 1), a22 = Ainv(2, 2);

	const RFLOAT xs = xshift / -oridim;
	const RFLOAT ys = yshift / -oridim;
	const RFLOAT zs = zshift / -oridim;
	const bool do_shift = !(ABS(xs) < XMIPP_EQUAL_ACCURACY && ABS(ys) < XMIPP_EQUAL_ACCURACY && ABS(zs) < XMIPP_EQUAL_ACCURACY);

	RFLOAT twopi_z = static_cast<RFLOAT>(0.0);
	if (do_shift)
	{
		const double twopi_x = (2.0 * PI) * static_cast<double>(xs);
		const double twopi_y = (2.0 * PI) * static_cast<double>(ys);
		twopi_z = static_cast<RFLOAT>((2.0 * PI) * static_cast<double>(zs));
		cx.resize(static_cast<size_t>(xdim));
		sx.resize(static_cast<size_t>(xdim));
		cy.resize(static_cast<size_t>(ydim));
		sy.resize(static_cast<size_t>(ydim));
		for (int j = 0; j < xdim; j++)
		{
			double s_d, c_d;
			SINCOS(twopi_x * static_cast<double>(j), &s_d, &c_d);
			sx[j] = static_cast<RFLOAT>(s_d);
			cx[j] = static_cast<RFLOAT>(c_d);
		}
		for (int i = 0; i < ydim; i++)
		{
			const double yv = (i < xdim) ? static_cast<double>(i) : static_cast<double>(i - ydim);
			double s_d, c_d;
			SINCOS(twopi_y * yv, &s_d, &c_d);
			sy[i] = static_cast<RFLOAT>(s_d);
			cy[i] = static_cast<RFLOAT>(c_d);
		}
	}

	for (int k = 0; k < zdim; k++)
	{
		const int z = (k <= r_max_out) ? k : (k - zdim);
		const int z2 = z * z;
		RFLOAT cz = static_cast<RFLOAT>(1.0), sz = static_cast<RFLOAT>(0.0);
		if (do_shift)
		{
#ifdef RELION_SINGLE_PRECISION
			SINCOSF(twopi_z * static_cast<RFLOAT>(z), &sz, &cz);
#else
			SINCOS(twopi_z * static_cast<RFLOAT>(z), &sz, &cz);
#endif
		}
		const RFLOAT xp_z = a02 * z;
		const RFLOAT yp_z = a12 * z;
		const RFLOAT zp_z = a22 * z;

		for (int i = 0; i < ydim; i++)
		{
			const int y = (i <= r_max_out) ? i : (i - ydim);
			const int y2 = y * y;
			const RFLOAT yz2 = static_cast<RFLOAT>(y2 + z2);
			if (yz2 > r_max_out_2) continue;

			const int x_max = FLOOR(sqrt(static_cast<RFLOAT>(r_max_out_2) - yz2));
			const RFLOAT cyz = do_shift ? (cy[i] * cz - sy[i] * sz) : static_cast<RFLOAT>(1.0);
			const RFLOAT syz = do_shift ? (sy[i] * cz + cy[i] * sz) : static_cast<RFLOAT>(0.0);

			Complex *out_row = &DIRECT_A3D_ELEM(fsum, k, i, 0);
			const RFLOAT xp_yz = a01 * y + xp_z;
			const RFLOAT yp_yz = a11 * y + yp_z;
			const RFLOAT zp_yz = a21 * y + zp_z;

			for (int x = 0; x <= x_max; x++)
			{
				RFLOAT xp = a00 * x + xp_yz;
				RFLOAT yp = a10 * x + yp_yz;
				RFLOAT zp = a20 * x + zp_yz;

				const int r_ref_2 = static_cast<int>(xp * xp + yp * yp + zp * zp);
				if (r_ref_2 > r_max_ref_2) continue;

				Complex val(static_cast<RFLOAT>(0.0), static_cast<RFLOAT>(0.0));
				bool valid = false;

				if (is_trilinear || r_ref_2 < r_min_nn_ref_2)
				{
					const bool is_neg_x = (xp < 0);
					if (is_neg_x)
					{
						xp = -xp;
						yp = -yp;
						zp = -zp;
					}
					const int x0 = FLOOR(xp);
					const RFLOAT fx = xp - x0;
					int y0 = FLOOR(yp);
					const RFLOAT fy = yp - y0;
					y0 -= start_y;
					int z0 = FLOOR(zp);
					const RFLOAT fz = zp - z0;
					z0 -= start_z;

					if (x0 >= 0 && x0 < dx_lim && y0 >= 0 && y0 < dy_lim && z0 >= 0 && z0 < dz_lim)
					{
						const int x1 = x0 + 1;
						const int y1 = y0 + 1;
						const int z1 = z0 + 1;

						const Complex d000 = DIRECT_A3D_ELEM(proj.data, z0, y0, x0);
						const Complex d001 = DIRECT_A3D_ELEM(proj.data, z0, y0, x1);
						const Complex d010 = DIRECT_A3D_ELEM(proj.data, z0, y1, x0);
						const Complex d011 = DIRECT_A3D_ELEM(proj.data, z0, y1, x1);
						const Complex d100 = DIRECT_A3D_ELEM(proj.data, z1, y0, x0);
						const Complex d101 = DIRECT_A3D_ELEM(proj.data, z1, y0, x1);
						const Complex d110 = DIRECT_A3D_ELEM(proj.data, z1, y1, x0);
						const Complex d111 = DIRECT_A3D_ELEM(proj.data, z1, y1, x1);

						const Complex dx00 = LIN_INTERP(fx, d000, d001);
						const Complex dx01 = LIN_INTERP(fx, d100, d101);
						const Complex dx10 = LIN_INTERP(fx, d010, d011);
						const Complex dx11 = LIN_INTERP(fx, d110, d111);
						const Complex dxy0 = LIN_INTERP(fy, dx00, dx10);
						const Complex dxy1 = LIN_INTERP(fy, dx01, dx11);
						val = LIN_INTERP(fz, dxy0, dxy1);
						if (is_neg_x)
							val = conj(val);
						valid = true;
					}
				}
				else
				{
					int x0 = ROUND(xp);
					int y0 = ROUND(yp);
					int z0 = ROUND(zp);
					const bool is_neg_x = (x0 < 0);
					if (is_neg_x)
					{
						x0 = -x0;
						y0 = -y0;
						z0 = -z0;
					}
					const int yr = y0 - start_y;
					const int zr = z0 - start_z;
					if (x0 >= 0 && x0 < data_xdim && yr >= 0 && yr < data_ydim && zr >= 0 && zr < data_zdim)
					{
						val = DIRECT_A3D_ELEM(proj.data, zr, yr, x0);
						if (is_neg_x)
							val = conj(val);
						valid = true;
					}
				}

				if (valid)
				{
					if (do_shift)
					{
						const RFLOAT a = cx[x] * cyz - sx[x] * syz;
						const RFLOAT b = sx[x] * cyz + cx[x] * syz;
						const RFLOAT c = val.real;
						const RFLOAT d = val.imag;
						val = Complex(a * c - b * d, a * d + b * c);
					}
					out_row[x].real += val.real;
					out_row[x].imag += val.imag;
				}
			}
		}
	}
}

// Shared multi-stack 2D batch packing plan (reused by both GPU PATH B and CPU PATH C)
struct BatchRun2D
{
	FileName fn_stack;
	std::vector<MrcsFastReader::SliceRequest> reqs; // dst_index = slot offset in [0, batch_n)
	std::vector<long int> ccs;                      // parallel to reqs
};

struct BatchPlan2D
{
	int required_class; // active class index (used when !all_proj_resident on GPU)
	int total_particles;
	std::vector<BatchRun2D> runs;
};

inline void packStackGroupsIntoBatches(
	const std::vector<StackGroup2D> &sgroups,
	int req_cls,
	int batch_cap,
	std::vector<BatchPlan2D> &out_plans)
{
	BatchPlan2D cur_plan;
	cur_plan.required_class = req_cls;
	cur_plan.total_particles = 0;

	for (const auto &g : sgroups)
	{
		size_t pos = 0;
		const size_t gn = g.slice_and_cc.size();
		while (pos < gn)
		{
			const int space = batch_cap - cur_plan.total_particles;
			const size_t take = std::min<size_t>(static_cast<size_t>(space), gn - pos);
			BatchRun2D run;
			run.fn_stack = g.fn_stack;
			run.reqs.resize(take);
			run.ccs.resize(take);
			for (size_t k = 0; k < take; k++)
			{
				run.reqs[k].slice_idx = g.slice_and_cc[pos + k].first;
				run.reqs[k].dst_index = static_cast<size_t>(cur_plan.total_particles) + k;
				run.ccs[k] = g.slice_and_cc[pos + k].second;
			}
			cur_plan.runs.push_back(std::move(run));
			cur_plan.total_particles += static_cast<int>(take);
			pos += take;

			if (cur_plan.total_particles >= batch_cap)
			{
				out_plans.push_back(std::move(cur_plan));
				cur_plan = BatchPlan2D();
				cur_plan.required_class = req_cls;
				cur_plan.total_particles = 0;
			}
		}
	}
	if (cur_plan.total_particles > 0)
		out_plans.push_back(std::move(cur_plan));
}

// Ordered multi-reader / 3-stage pipeline state for both CPU (S3) and single-GPU (S1).
// Atomic (bi, islot) claim guarantees zero deadlock and 100% deterministic batch order.
struct OrderedPipelineState
{
	std::mutex mtx;
	std::condition_variable cv_in;
	std::condition_variable cv_out;
	bool cancel = false;
	bool readers_done = false;
	bool compute_done = false;
	std::exception_ptr first_exc = nullptr;

	size_t next_read_bi = 0;
	size_t next_compute_bi = 0;
	int active_readers = 0;

	std::deque<int> in_free;
	std::map<size_t, int> in_ready_by_bi; // bi -> islot (-1 means empty/all-fallback batch)
	struct InMeta
	{
		int n_particles = 0;
		int required_class = 0;
		std::vector<long int> ccs;
	};
	std::vector<InMeta> in_meta;

	std::deque<int> out_free;
	std::deque<int> out_ready;
	struct OutMeta
	{
		int n_particles = 0;
		std::vector<long int> ccs;
	};
	std::vector<OutMeta> out_meta;

	std::map<size_t, std::vector<long int>> reader_fallback_by_bi;

	explicit OrderedPipelineState(int num_slots)
		: in_meta(static_cast<size_t>(std::max(1, num_slots))),
		  out_meta(static_cast<size_t>(std::max(1, num_slots)))
	{
		for (int s = 0; s < num_slots; s++)
		{
			in_free.push_back(s);
			out_free.push_back(s);
		}
	}

	void requestCancel()
	{
		std::lock_guard<std::mutex> lk(mtx);
		cancel = true;
		cv_in.notify_all();
		cv_out.notify_all();
	}

	void captureException(std::exception_ptr ep)
	{
		std::lock_guard<std::mutex> lk(mtx);
		if (!first_exc)
			first_exc = ep;
		cancel = true;
		cv_in.notify_all();
		cv_out.notify_all();
	}

	void appendFallbacksInOrder(std::vector<long int> &dst) const
	{
		for (const auto &kv : reader_fallback_by_bi)
			dst.insert(dst.end(), kv.second.begin(), kv.second.end());
	}
};

// Strict RAII guard ensuring all async Reader & Writer threads are ALWAYS cancelled and joined
// before unwinding on exception, aborting via MPI_Abort, or destroying pinned/staging buffers.
struct OrderedPipelineThreadGuard
{
	OrderedPipelineState &st;
	std::vector<std::thread> readers;
	std::thread writer;

	explicit OrderedPipelineThreadGuard(OrderedPipelineState &s) : st(s) {}

	~OrderedPipelineThreadGuard()
	{
		st.requestCancel();
		for (auto &th : readers)
			if (th.joinable()) th.join();
		if (writer.joinable()) writer.join();
	}

	void joinClean()
	{
		for (auto &th : readers)
			if (th.joinable()) th.join();
		if (writer.joinable()) writer.join();
	}

	OrderedPipelineThreadGuard(const OrderedPipelineThreadGuard &) = delete;
	OrderedPipelineThreadGuard &operator=(const OrderedPipelineThreadGuard &) = delete;
};

} // anonymous namespace

void ParticleSubtractor::read(int argc, char **argv)
{
	parser.setCommandLine(argc, argv);
	int gen_section = parser.addSection("General options");
	fn_opt = parser.getOption("--i", "Name of optimiser.star file from refinement/classification to use for subtraction", "");
	fn_out = parser.getOption("--o", "Output directory name", "Subtract/");
	fn_msk = parser.getOption("--mask", "Name of the 3D mask with all density that should be kept, i.e. not subtracted", "");
	fn_sel = parser.getOption("--data", "Name of particle STAR file, in case not all particles from optimiser are to be used", "");
	ignore_class = parser.checkOption("--ignore_class", "Ignore the rlnClassNumber column in the particle STAR file.");
	fn_revert = parser.getOption("--revert", "Name of particle STAR file to revert. When this is provided, all other options are ignored.", "");
	do_ssnr = parser.checkOption("--ssnr", "Don't subtract, only calculate average spectral SNR in the images");
	write_float16  = parser.checkOption("--float16", "Write in half-precision 16 bit floating point numbers (MRC mode 12), instead of 32 bit (MRC mode 0).");

	int center_section = parser.addSection("Centering options");
	do_recenter_on_mask = parser.checkOption("--recenter_on_mask", "Use this flag to center the subtracted particles on projections of the centre-of-mass of the input mask");
	new_center.resize(3);
	XX(new_center) = textToInteger(parser.getOption("--center_x", "X-coordinate of 3D coordinate, which will be projected to center the subtracted particles.", "9999"));
	YY(new_center) = textToInteger(parser.getOption("--center_y", "Y-coordinate of 3D coordinate, which will be projected to center the subtracted particles.", "9999"));
	ZZ(new_center) = textToInteger(parser.getOption("--center_z", "Z-coordinate of 3D coordinate, which will be projected to center the subtracted particles.", "9999"));
	boxsize = textToInteger(parser.getOption("--new_box", "Output size of the subtracted particles", "-1"));

	int comp_section = parser.addSection("Computational options");
	nr_threads = textToInteger(parser.getOption("--j", "Number of CPU threads to use", "1"));
	if (nr_threads < 1)
		nr_threads = 1;
	do_gpu = parser.checkOption("--gpu", "Use available GPU resources for exact-FP64 3D projector FFT and 2D particle subtraction (optional device ids: \"\", \"0\", \"0:1\")");
	gpu_ids = parser.getOption("--gpu", "Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "default");
	double raw_free_gpu_mb = textToDouble(parser.getOption("--free_gpu_memory", "GPU device memory (in Mb) to leave free after allocation.", "0"));
	if (!std::isfinite(raw_free_gpu_mb) || raw_free_gpu_mb < 0.0 || raw_free_gpu_mb > 1e12)
		REPORT_ERROR("Invalid --free_gpu_memory value.");
	min_free_gpu_bytes = static_cast<size_t>(raw_free_gpu_mb * 1024.0 * 1024.0);

	verb = 1;
	// Check for errors in the command-line option
	if (parser.checkForErrors())
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");

	if ((fn_opt == "" && fn_revert == "") || (fn_opt != "" && fn_revert != ""))
		REPORT_ERROR("Please specify only one of --i OR --revert");
}

void ParticleSubtractor::usage()
{
	parser.writeUsage(std::cout);
}

void ParticleSubtractor::divideLabour(int _rank, int _size, long int &my_first, long int &my_last)
{
	const int mpi_bal_mode = relionSubtractMpiBalanceMode();

	auto partitionSliceStackAligned = [&](long int base, long int count, int nr_workers, int sub_r,
	                                      long int &out_first, long int &out_last, int check_halfset)
	{
		if (count <= 0)
		{
			out_first = 0;
			out_last = -1;
			return;
		}
		if (nr_workers <= 1)
		{
			out_first = base;
			out_last = base + count - 1;
			return;
		}

		std::vector<long int> orig_slice;
		if (mpi_bal_mode == 2)
		{
			orig_slice.assign(opt.mydata.sorted_idx.begin() + base,
			                  opt.mydata.sorted_idx.begin() + base + count);
		}

		// Group particles within [base, base + count) by input stack path in order of first appearance
		// (strictly preserves half-set isolation and natural stack order).
		std::vector<std::vector<long int>> stack_buckets;
		std::unordered_map<std::string, size_t> key_to_bucket;
		key_to_bucket.reserve(1024);

		for (long int i = 0; i < count; i++)
		{
			const long int pid = opt.mydata.sorted_idx[base + i];
			const std::string &nm = opt.mydata.particles[pid].name;
			const size_t at_pos = nm.find('@');
			const std::string key = (at_pos != std::string::npos) ? nm.substr(at_pos + 1) : nm;
			auto it = key_to_bucket.find(key);
			if (it == key_to_bucket.end())
			{
				const size_t bid = stack_buckets.size();
				key_to_bucket.emplace(key, bid);
				stack_buckets.emplace_back();
				stack_buckets.back().push_back(pid);
			}
			else
			{
				stack_buckets[it->second].push_back(pid);
			}
		}

		std::vector<long int> stack_ends;
		stack_ends.reserve(stack_buckets.size());
		long int cursor = 0;
		for (const auto &bkt : stack_buckets)
		{
			for (long int pid : bkt)
			{
				opt.mydata.sorted_idx[base + cursor] = pid;
				cursor++;
			}
			stack_ends.push_back(cursor);
		}

		// Place nr_workers - 1 cut points snapping to nearest stack boundary within 5% tolerance
		// so per-micrograph stacks are never split across MPI ranks while huge single stacks stay balanced.
		std::vector<long int> cuts(static_cast<size_t>(nr_workers + 1), 0);
		cuts[0] = 0;
		cuts[nr_workers] = count;
		const long int ideal = count / nr_workers;
		const long int tol = std::max<long int>(16L, ideal / 20L);
		int split_stacks = 0;

		for (int r = 1; r < nr_workers; r++)
		{
			const long int target = static_cast<long int>(
				(static_cast<long long>(r) * static_cast<long long>(count)) / static_cast<long long>(nr_workers));
			auto it = std::lower_bound(stack_ends.begin(), stack_ends.end(), target);
			long int best_c = -1;
			long int best_dist = std::numeric_limits<long int>::max();

			if (it != stack_ends.end())
			{
				const long int c = *it;
				if (c > cuts[r - 1] && c < count)
				{
					const long int d = std::abs(c - target);
					if (d < best_dist) { best_dist = d; best_c = c; }
				}
			}
			if (it != stack_ends.begin())
			{
				const long int c = *(it - 1);
				if (c > cuts[r - 1] && c < count)
				{
					const long int d = std::abs(c - target);
					if (d < best_dist) { best_dist = d; best_c = c; }
				}
			}

			if (best_c > 0 && best_dist <= tol)
			{
				cuts[r] = best_c;
			}
			else
			{
				cuts[r] = std::max(cuts[r - 1], std::min(count, target));
				if (!std::binary_search(stack_ends.begin(), stack_ends.end(), cuts[r]))
					split_stacks++;
			}
		}

		if (mpi_bal_mode == 2)
		{
			if (cuts[0] != 0 || cuts[nr_workers] != count)
				REPORT_ERROR("RELION_SUBTRACT_MPI_BALANCE=2: invalid partition endpoints.");
			for (int r = 0; r < nr_workers; r++)
			{
				if (cuts[r] > cuts[r + 1])
					REPORT_ERROR("RELION_SUBTRACT_MPI_BALANCE=2: non-monotonic partition cuts.");
			}
			std::vector<long int> new_slice(opt.mydata.sorted_idx.begin() + base,
			                                opt.mydata.sorted_idx.begin() + base + count);
			std::sort(orig_slice.begin(), orig_slice.end());
			std::sort(new_slice.begin(), new_slice.end());
			if (orig_slice != new_slice)
				REPORT_ERROR("RELION_SUBTRACT_MPI_BALANCE=2: stack-aligned reordering violated particle bijection!");
			if (check_halfset > 0)
			{
				for (long int i = 0; i < count; i++)
				{
					if (opt.mydata.getRandomSubset(opt.mydata.sorted_idx[base + i]) != check_halfset)
						REPORT_ERROR("RELION_SUBTRACT_MPI_BALANCE=2: half-set isolation violated!");
				}
			}
			if (verb > 0)
			{
				long int min_load = count, max_load = 0;
				for (int r = 0; r < nr_workers; r++)
				{
					const long int ld = cuts[r + 1] - cuts[r];
					if (ld < min_load) min_load = ld;
					if (ld > max_load) max_load = ld;
				}
				std::cout << " + [MPI_BALANCE=2] Stack-aligned partition (halfset=" << check_halfset
				          << "): " << count << " particles across " << stack_buckets.size()
				          << " stacks -> " << nr_workers << " ranks (min=" << min_load
				          << ", max=" << max_load << ", split_stacks=" << split_stacks << ")." << std::endl;
			}
		}

		if (cuts[sub_r] < cuts[sub_r + 1])
		{
			out_first = base + cuts[sub_r];
			out_last = base + cuts[sub_r + 1] - 1;
		}
		else
		{
			out_first = 0;
			out_last = -1;
		}
	};

	if (opt.do_split_random_halves)
	{
		if (size < 2) REPORT_ERROR("You need to run this program with at least 2 MPI processes for subtraction of 3D auto-refine jobs");
		opt.mydata.divideParticlesInRandomHalves(0, opt.do_helical_refine);

		const int my_halfset = (_rank % 2 == 1) ? 1 : 2;
		const int mysize = (my_halfset == 1) ? (_size / 2) : (_size / 2 + _size % 2);
		const long int n1 = opt.mydata.numberOfParticles(1);
		const long int n_my = opt.mydata.numberOfParticles(my_halfset);
		const long int base = (my_halfset == 2) ? n1 : 0L;

		if (mpi_bal_mode >= 1 && mysize > 1 && opt.mymodel.data_dim == 2)
		{
			partitionSliceStackAligned(base, n_my, mysize, _rank / 2, my_first, my_last, my_halfset);
		}
		else
		{
			divide_equally(n_my, mysize, _rank / 2, my_first, my_last);
			if (my_halfset == 2)
			{
				my_first += n1;
				my_last += n1;
			}
		}
	}
	else
	{
		const long int n_tot = opt.mydata.numberOfParticles();
		if (mpi_bal_mode >= 1 && _size > 1 && opt.mymodel.data_dim == 2)
		{
			partitionSliceStackAligned(0L, n_tot, _size, _rank, my_first, my_last, 0);
		}
		else
		{
			divide_equally(n_tot, _size, _rank, my_first, my_last);
		}
	}
}

// Initialise some stuff after reading
void ParticleSubtractor::initialise(int _rank, int _size)
{
	rank = _rank;
	size = _size;

	if (rank > 0) verb = 0;

	relionInitCpuThreading(nr_threads);

	// Fix --revert trailing-slash quirk: normalise fn_out BEFORE early return for --revert!
	if (!fn_out.empty() && fn_out[fn_out.length() - 1] != '/')
		fn_out += "/";

	if (fn_revert != "")
	{
		if (!fn_out.empty() && !exists(fn_out))
			mktree(fn_out);
		return;
	}

	// Make directory for output particles (barrier prevents MPI rank>0 mkdir race)
	if (rank == 0)
	{
		mktree(fn_out + "Particles");
	}
	if (isMpiActive())
		MPI_Barrier(MPI_COMM_WORLD);

	// Strictly opt-in --gpu device resolution: ZERO CUDA calls unless --gpu explicitly passed!
	// Always check RELION_STOCK_PARITY and RELION_NO_GPU_SUBTRACT BEFORE any CUDA call.
	gpu_dev_id = -1;
	resolved_gpu_devices.clear();
	if (do_gpu && isNoGpuSubtractEnvSet())
	{
		if (verb > 0)
		{
			if (isStockParityEnvSet())
				std::cout << " + RELION_STOCK_PARITY is set - running on CPU." << std::endl;
			else
				std::cout << " + RELION_NO_GPU_SUBTRACT is set - running on CPU." << std::endl;
		}
		do_gpu = false;
	}
#ifdef _CUDA_ENABLED
	if (do_gpu)
	{
		if (cudaResolveGpuDevices(gpu_ids, resolved_gpu_devices) && !resolved_gpu_devices.empty())
		{
			gpu_dev_id = resolved_gpu_devices[static_cast<size_t>(rank) % resolved_gpu_devices.size()];
			if (verb > 0)
			{
				if (!isMpiActive() && size <= 1 && resolved_gpu_devices.size() > 1 && getSubtractOptMode() >= 1)
				{
					std::cout << " + Using opt-in standalone multi-GPU acceleration (--gpu " << gpu_ids
					          << "), CUDA devices:";
					for (int d : resolved_gpu_devices) std::cout << " " << d;
					std::cout << std::endl;
				}
				else
				{
					std::cout << " + Using opt-in GPU acceleration (--gpu " << gpu_ids
					          << "), rank " << rank << " assigned CUDA device " << gpu_dev_id << std::endl;
				}
			}
		}
		else
		{
			if (verb > 0)
				std::cerr << "+ WARNING: Could not resolve CUDA GPU device(s) for --gpu '" << gpu_ids
				          << "' - falling back to CPU." << std::endl;
			do_gpu = false;
			gpu_dev_id = -1;
		}
	}
#else
	if (do_gpu)
	{
		if (verb > 0)
			std::cerr << "+ WARNING: Relion was compiled without CUDA - ignoring --gpu and running on CPU." << std::endl;
		do_gpu = false;
	}
#endif

	opt.read(fn_opt, rank, true); // true means: prevent prereading all particle images

	// Overwrite the particles STAR file with a smaller subset
	if (fn_sel != "")
	{
		opt.mydata.clear();
		bool is_helical_segment = (opt.do_helical_refine) || ((opt.mymodel.ref_dim == 2) && (opt.helical_tube_outer_diameter > 0.));
		opt.mydata.read(fn_sel, "", "", false, false, false, is_helical_segment);
	}

	// Fix --data optics-group sizing bug: resize AFTER fn_sel is loaded!
	nr_particles_in_optics_group.assign(opt.mydata.obsModel.opticsMdt.numberOfObjects(), 0);

	divideLabour(rank, size, my_first_part_id, my_last_part_id);

	Image<RFLOAT> Imask;
	if (fn_msk != "" && !do_ssnr)
	{
		if (verb > 0) std::cout << " + Reading in mask ... " << std::endl;
		// Mask stuff
		Imask.read(fn_msk);
		Imask().setXmippOrigin();

		const long int nsz = (long int)NZYXSIZE(Imask());
		const RFLOAT *mp = MULTIDIM_ARRAY(Imask());
		RFLOAT minval = (nsz > 0) ? mp[0] : (RFLOAT)0.;
		RFLOAT maxval = (nsz > 0) ? mp[0] : (RFLOAT)0.;
		const bool use_omp = (nsz > 65536 && nr_threads > 1);
		#pragma omp parallel for reduction(min:minval) reduction(max:maxval) schedule(static) num_threads(nr_threads) if(use_omp)
		for (long int n = 0; n < nsz; n++)
		{
			if (mp[n] < minval) minval = mp[n];
			if (mp[n] > maxval) maxval = mp[n];
		}
		if (minval < 0. || maxval > 1.)
		{
			REPORT_ERROR("ERROR: the keep_inside mask has values outside the range [0,1]");
		}
	}
	else
	{
		Imask().initZeros(opt.mymodel.Iref[0]);
		Imask().setXmippOrigin();
	}

	if (do_ssnr)
	{
		sum_S2.initZeros(opt.mymodel.ori_size / 2 + 1);
		sum_N2.initZeros(opt.mymodel.ori_size / 2 + 1);
		sum_count.initZeros(opt.mymodel.ori_size / 2 + 1);
	}

	if (do_recenter_on_mask)
	{
		// Deterministic OpenMP-parallelized centerOfMass matching MultidimArray::centerOfMass()
		new_center.initZeros(3);
		const long int zdim = ZSIZE(Imask());
		const long int ydim = YSIZE(Imask());
		const long int xdim = XSIZE(Imask());
		const long int z0 = STARTINGZ(Imask());
		const long int y0 = STARTINGY(Imask());
		const long int x0 = STARTINGX(Imask());
		std::vector<double> kz_x(static_cast<size_t>(zdim), 0.0);
		std::vector<double> kz_y(static_cast<size_t>(zdim), 0.0);
		std::vector<double> kz_z(static_cast<size_t>(zdim), 0.0);
		std::vector<double> kz_m(static_cast<size_t>(zdim), 0.0);
		const bool use_omp = (zdim >= 8 && NZYXSIZE(Imask()) > 65536 && nr_threads > 1);
		#pragma omp parallel for schedule(static) num_threads(nr_threads) if(use_omp)
		for (long int kz = 0; kz < zdim; kz++)
		{
			const long int k = kz + z0;
			double sx = 0.0, sy = 0.0, sz = 0.0, sm = 0.0;
			for (long int iy = 0; iy < ydim; iy++)
			{
				const long int i = iy + y0;
				const RFLOAT *row = &DIRECT_A3D_ELEM(Imask(), kz, iy, 0);
				for (long int jx = 0; jx < xdim; jx++)
				{
					const double v = static_cast<double>(row[jx]);
					if (v > 0.0)
					{
						sx += static_cast<double>(jx + x0) * v;
						sy += static_cast<double>(i) * v;
						sz += static_cast<double>(k) * v;
						sm += v;
					}
				}
			}
			kz_x[kz] = sx;
			kz_y[kz] = sy;
			kz_z[kz] = sz;
			kz_m[kz] = sm;
		}
		double cx = 0.0, cy = 0.0, cz = 0.0, mass = 0.0;
		for (long int kz = 0; kz < zdim; kz++)
		{
			cx += kz_x[kz];
			cy += kz_y[kz];
			cz += kz_z[kz];
			mass += kz_m[kz];
		}
		if (mass != 0.0)
		{
			XX(new_center) = static_cast<RFLOAT>(cx / mass);
			YY(new_center) = static_cast<RFLOAT>(cy / mass);
			ZZ(new_center) = static_cast<RFLOAT>(cz / mass);
		}
		do_center = true;
	}
	else if ((int)XX(new_center) != 9999 && (int)YY(new_center) != 9999 && (int)ZZ(new_center) != 9999)
	{
		do_center = true;
	}
	else
	{
		new_center.initZeros();
		do_center = false;
	}

	if (verb > 0 && (do_center || opt.fn_body_masks != "None"))
	{
		std::cout << " + The subtracted particles will be re-centred on projections of 3D-coordinate: ("
		          << new_center(0) << " , " << new_center(1) << " , " << new_center(2) << ")" << std::endl;
	}

	const int n_ppref = (int)opt.mymodel.PPref.size();
	std::vector<bool> active_ppref(static_cast<size_t>(std::max(0, n_ppref)), false);
	const long int nsz_mask = (long int)NZYXSIZE(Imask());
	const RFLOAT *mask_ptr = MULTIDIM_ARRAY(Imask());
	const bool use_omp_vol = (nsz_mask > 65536 && nr_threads > 1);

	if (opt.fn_body_masks != "None")
	{
		if (verb > 0)
		{
			std::cout << " + Initialising multi-body subtraction ..." << std::endl;
		}

		// Rotation matrix for (rot,tilt,psi) = (0,90,0)
		rotation3DMatrix(90., 'Y', A_rot90, false);
		A_rot90T = A_rot90.transpose();

		// Find out which body has the biggest overlap with the keepmask, use these orientations
		RFLOAT best_overlap = 0.;
		subtract_body = -1;
		for (int ibody = 0; ibody < opt.mymodel.nr_bodies; ibody++)
		{
			if (!Imask().sameShape(opt.mymodel.masks_bodies[ibody]))
			{
				Imask().printShape();
				opt.mymodel.masks_bodies[ibody].printShape();
				REPORT_ERROR("ERROR: input mask is not of same shape as body masks.");
			}

			const RFLOAT *bmask_p = MULTIDIM_ARRAY(opt.mymodel.masks_bodies[ibody]);
			double overlap = 0.0;
			#pragma omp parallel for reduction(+:overlap) schedule(static) num_threads(nr_threads) if(use_omp_vol)
			for (long int n = 0; n < nsz_mask; n++)
				overlap += static_cast<double>(bmask_p[n]) * static_cast<double>(mask_ptr[n]);

			if (overlap > best_overlap)
			{
				best_overlap = overlap;
				subtract_body = ibody;
			}
		}

		if (subtract_body < 0) REPORT_ERROR("ERROR: input mask does not overlap with any of the bodies....");

		// Apply the inverse of the keepmask ONLY to active body-overlap masks and mark active PPref entries
		// (computes only nr_bodies projectors instead of up to B^2!).
		const bool rank_has_parts = (my_last_part_id >= my_first_part_id);
		for (int obody = 0; obody < opt.mymodel.nr_bodies; obody++)
		{
			const int ii = DIRECT_A2D_ELEM(opt.mymodel.pointer_body_overlap, subtract_body, obody);
			if (ii >= 0 && ii < n_ppref && rank_has_parts)
				active_ppref[ii] = true;

			RFLOAT *mb_p = MULTIDIM_ARRAY(opt.mymodel.masks_bodies[ii]);
			#pragma omp parallel for schedule(static) num_threads(nr_threads) if(use_omp_vol)
			for (long int n = 0; n < nsz_mask; n++)
				mb_p[n] *= ((RFLOAT)1.0 - mask_ptr[n]);
		}
	}
	else
	{
		// Determine which classes are actually used by this rank's assigned particles
		// (skips unused classes under --ignore_class or --data subsets!)
		const bool has_class_col = (!ignore_class && opt.mydata.MDimg.containsLabel(EMDL_PARTICLE_CLASS));
		for (long int pid_s = my_first_part_id; pid_s <= my_last_part_id; pid_s++)
		{
			const long int part_id = opt.mydata.sorted_idx[pid_s];
			int myclass = 0;
			if (has_class_col)
			{
				opt.mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, myclass, part_id);
				if (myclass < 1 || myclass > opt.mymodel.nr_classes)
				{
					std::cerr << "A particle belongs to class " << myclass
					          << " while the number of classes in the optimiser.star is only "
					          << opt.mymodel.nr_classes << "." << std::endl;
					REPORT_ERROR("Tried to subtract a non-existing class from a particle. If you have performed non-alignment Class3D after Refine3D and want to subtract a map from the Refine3D job, use the --ignore_class option.");
				}
				myclass--;
			}
			if (myclass >= 0 && myclass < n_ppref)
				active_ppref[myclass] = true;
		}

		// Validate shapes for all classes; apply (1 - Imask) in parallel only to active classes
		for (int iclass = 0; iclass < opt.mymodel.nr_classes; iclass++)
		{
			if (!Imask().sameShape(opt.mymodel.Iref[iclass]))
			{
				Imask().printShape();
				opt.mymodel.Iref[iclass].printShape();
				REPORT_ERROR("ERROR: input mask is not of same shape as reference inside the optimiser.");
			}

			if (iclass < n_ppref && active_ppref[iclass])
			{
				RFLOAT *ref_p = MULTIDIM_ARRAY(opt.mymodel.Iref[iclass]);
				#pragma omp parallel for schedule(static) num_threads(nr_threads) if(use_omp_vol)
				for (long int n = 0; n < nsz_mask; n++)
					ref_p[n] *= ((RFLOAT)1.0 - mask_ptr[n]);
			}
		}
	}

	// Release Imask before building 3D Fourier projectors to lower peak host RAM
	Imask.clear();

	bool any_active_ppref = false;
	for (bool b : active_ppref)
	{
		if (b) { any_active_ppref = true; break; }
	}

	if (verb > 0)
	{
		std::cout << " + Calculating Fourier transforms of the maps ..." << std::endl;
	}

	// Configure PPrefRank pruning + threaded / opt-in GPU 3D projector setup
	opt.mymodel.PPrefRank = active_ppref;
	opt.mymodel.do_gpu = do_gpu;
	opt.mymodel.gpu_device_id = gpu_dev_id;
	opt.mymodel.free_gpu_memory_bytes = min_free_gpu_bytes;

	if (any_active_ppref)
	{
		const std::vector<int> *multi_gpu_list =
			(do_gpu && size == 1 && resolved_gpu_devices.size() > 1) ? &resolved_gpu_devices : NULL;
		opt.mymodel.setFourierTransformMaps(false, nr_threads, -1, NULL, NULL, NULL, multi_gpu_list);
	}

	// CRITICAL RAM SAVING: computeFourierTransformMap allocates initZeros() even when !do_heavy.
	// Explicitly clear every skipped projector's data array to reclaim 2.9-8.4 GiB/class immediately!
	for (int c = 0; c < n_ppref; c++)
	{
		if (!active_ppref[c])
			opt.mymodel.PPref[c].data.clear();
	}

	// Real-space references and body masks are no longer needed once PPref is built
	opt.mymodel.Iref.clear();
	opt.mymodel.masks_bodies.clear();

	// Barrier after GPU 3D cuFFT projector setup so temporary 3D workspaces are freed on all ranks
	// before subtraction worker contexts allocate on shared GPUs!
	if (isMpiActive())
		MPI_Barrier(MPI_COMM_WORLD);

	// ensure even boxsize of subtracted images
	if (boxsize > 0)
		boxsize -= boxsize % 2;
}

void ParticleSubtractor::revert()
{
	ObservationModel obsModel;
	MetaDataTable MD;

	ObservationModel::loadSafely(fn_revert, obsModel, MD);

	if (!MD.containsLabel(EMDL_IMAGE_ORI_NAME))
		REPORT_ERROR("The input STAR file does not contain the rlnImageOriginalName column.");

	if (!MD.containsLabel(EMDL_IMAGE_NAME))
		REPORT_ERROR("The input STAR file does not contain the rlnImageName column");

	// Swap image names
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MD)
	{
		FileName f1, f2;
		MD.getValue(EMDL_IMAGE_ORI_NAME, f1);
		MD.getValue(EMDL_IMAGE_NAME, f2);
		MD.setValue(EMDL_IMAGE_ORI_NAME, f2);
		MD.setValue(EMDL_IMAGE_NAME, f1);
	}

	// Fix box size
	std::vector<bool> fixed_box_size(obsModel.numberOfOpticsGroups(), false);
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MD)
	{
		const int og = obsModel.getOpticsGroup(MD);
		if (fixed_box_size[og])
			continue;

		FileName img_name, fn_img;
		long int dummy;
		MD.getValue(EMDL_IMAGE_NAME, img_name);
		img_name.decompose(dummy, fn_img);

		if (!exists(fn_img))
			REPORT_ERROR("Failed to read " + fn_img + " to determine the box size.");
		Image<RFLOAT> Ihead;
		Ihead.read(img_name, false, -1, false, true);
		if (XSIZE(Ihead()) != YSIZE(Ihead()))
			REPORT_ERROR("Particle " + img_name + " is not square.");
		obsModel.setBoxSize(og, XSIZE(Ihead()));
		obsModel.opticsMdt.setValue(EMDL_IMAGE_SIZE, XSIZE(Ihead()), og);

		fixed_box_size[og] = true;
	}

	for (int i = 0; i < obsModel.numberOfOpticsGroups(); i++)
	{
		if (!fixed_box_size[i])
			std::cerr << "WARNING: could not determine the box size of optics group " << obsModel.getGroupName(i) << std::endl;
		else
			std::cout << "The box size of the optics group " << obsModel.getGroupName(i) << " was updated to " << obsModel.getBoxSize(i) << " px" << std::endl;
	}

	obsModel.save(MD, fn_out + "original.star");
	std::cout << "Writen " << (fn_out + "original.star") << std::endl;
}

void ParticleSubtractor::run()
{
	const long int nr_parts = (my_last_part_id >= my_first_part_id)
	                        ? (my_last_part_id - my_first_part_id + 1) : 0;
	const long int barstep = XMIPP_MAX(1L, nr_parts / 120L);
	if (verb > 0)
	{
		if (do_ssnr) std::cout << " + Calculating SNR for all particles ..." << std::endl;
		else std::cout << " + Subtracting all particles ..." << std::endl;
		time_config();
		init_progress_bar(XMIPP_MAX(1L, nr_parts));
	}

	MDimg_out.clear();
	if (nr_parts <= 0)
	{
		if (verb > 0) progress_bar(1);
		return;
	}

	const bool is_multibody = (opt.fn_body_masks != "None");
	const int nr_bodies = is_multibody ? opt.mymodel.nr_bodies : 1;
	const bool is_3d_data = (opt.mymodel.data_dim == 3);
	const bool has_class_col = (!ignore_class && opt.mydata.MDimg.containsLabel(EMDL_PARTICLE_CLASS));
	const int my_subset = (rank % 2 == 1) ? 1 : 2;
	const int num_og = opt.mydata.obsModel.numberOfOpticsGroups();
	const int opt_mode = getSubtractOptMode();

	// 1. Pre-extract per-particle POD inputs:
	//    Stage 1a (serial): read raw metadata columns from MDimg / MDbodies / opticsMdt
	//    Stage 1b (OpenMP schedule(static) when opt_mode >= 1): parallel Euler/matrix/CTF/string math
	std::vector<ParticleTask> tasks(static_cast<size_t>(nr_parts));
	std::vector<BodyOp> all_body_ops;
	if (is_multibody)
		all_body_ops.resize(static_cast<size_t>(nr_parts) * static_cast<size_t>(nr_bodies));

	struct RawPartGeom
	{
		RFLOAT rot, tilt, psi;
		RFLOAT ox_ang, oy_ang, oz_ang;
	};
	struct RawBodyGeom
	{
		RFLOAT rot, tilt, psi;
		RFLOAT ox_ang, oy_ang, oz_ang;
	};
	struct RawCtfVals
	{
		int og_ctf;
		RFLOAT kV, defU, defV, defAng, Cs, Bfac, scale, Q0, phase_shift;
	};
	struct OgCtfDefaults
	{
		RFLOAT kV, defU, defV, defAng, Cs, Bfac, scale, Q0, phase_shift;
		bool has_defV;
	};

	std::vector<RawPartGeom> raw_geom(static_cast<size_t>(nr_parts));
	std::vector<RawBodyGeom> raw_body_geom;
	if (is_multibody)
		raw_body_geom.resize(static_cast<size_t>(nr_parts) * static_cast<size_t>(nr_bodies));
	std::vector<RawCtfVals> raw_ctf;
	const bool do_2d_ctf = (opt.do_ctf_correction && !is_3d_data);
	if (do_2d_ctf)
		raw_ctf.resize(static_cast<size_t>(nr_parts));

	// Pre-cache per-optics-group CTF defaults once (matches CTF::readByGroup fallback order)
	std::vector<OgCtfDefaults> og_ctf_def(static_cast<size_t>(std::max(0, num_og)));
	if (do_2d_ctf)
	{
		const MetaDataTable &omdt = opt.mydata.obsModel.opticsMdt;
		for (int og = 0; og < num_og; og++)
		{
			OgCtfDefaults &d = og_ctf_def[og];
			if (!omdt.getValue(EMDL_CTF_VOLTAGE, d.kV, og)) d.kV = 200.;
			if (!omdt.getValue(EMDL_CTF_DEFOCUSU, d.defU, og)) d.defU = 0.;
			d.has_defV = omdt.getValue(EMDL_CTF_DEFOCUSV, d.defV, og);
			if (!d.has_defV) d.defV = d.defU;
			if (!omdt.getValue(EMDL_CTF_DEFOCUS_ANGLE, d.defAng, og)) d.defAng = 0.;
			if (!omdt.getValue(EMDL_CTF_CS, d.Cs, og)) d.Cs = 0.;
			if (!omdt.getValue(EMDL_CTF_BFACTOR, d.Bfac, og)) d.Bfac = 0.;
			if (!omdt.getValue(EMDL_CTF_SCALEFACTOR, d.scale, og)) d.scale = 1.;
			if (!omdt.getValue(EMDL_CTF_Q0, d.Q0, og)) d.Q0 = 0.;
			if (!omdt.getValue(EMDL_CTF_PHASESHIFT, d.phase_shift, og)) d.phase_shift = 0.;
		}
	}

	const MetaDataTable &md_img = opt.mydata.MDimg;
	const bool has_norm_col = md_img.containsLabel(EMDL_IMAGE_NORM_CORRECTION);
	const bool has_og_col = md_img.containsLabel(EMDL_IMAGE_OPTICS_GROUP);
	const bool has_ctf_kv = do_2d_ctf && md_img.containsLabel(EMDL_CTF_VOLTAGE);
	const bool has_ctf_du = do_2d_ctf && md_img.containsLabel(EMDL_CTF_DEFOCUSU);
	const bool has_ctf_dv = do_2d_ctf && md_img.containsLabel(EMDL_CTF_DEFOCUSV);
	const bool has_ctf_da = do_2d_ctf && md_img.containsLabel(EMDL_CTF_DEFOCUS_ANGLE);
	const bool has_ctf_cs = do_2d_ctf && md_img.containsLabel(EMDL_CTF_CS);
	const bool has_ctf_bf = do_2d_ctf && md_img.containsLabel(EMDL_CTF_BFACTOR);
	const bool has_ctf_sc = do_2d_ctf && md_img.containsLabel(EMDL_CTF_SCALEFACTOR);
	const bool has_ctf_q0 = do_2d_ctf && md_img.containsLabel(EMDL_CTF_Q0);
	const bool has_ctf_ps = do_2d_ctf && md_img.containsLabel(EMDL_CTF_PHASESHIFT);

	std::set<std::pair<int, int>> active_og_box;

	for (long int cc = 0; cc < nr_parts; cc++)
	{
		const long int part_id = opt.mydata.sorted_idx[my_first_part_id + cc];
		ParticleTask &t = tasks[cc];
		t.cc = cc;
		t.part_id = part_id;
		t.optics_group = opt.mydata.getOpticsGroup(part_id);
		t.fn_orig = opt.mydata.particles[part_id].name;

		if (opt.do_split_random_halves && my_subset != opt.mydata.getRandomSubset(part_id))
		{
			std::cerr << " rank= " << rank << " part_id= " << part_id
			          << " opt.mydata.getRandomSubset(part_id)= " << opt.mydata.getRandomSubset(part_id) << std::endl;
			REPORT_ERROR("BUG:: gold-standard separation of halves is broken!");
		}

		t.my_pixel_size = opt.mydata.getImagePixelSize(part_id);
		t.ctf_premultiplied = opt.mydata.obsModel.getCtfPremultiplied(t.optics_group);

		if (opt.mydata.obsModel.hasBoxSizes)
		{
			t.expected_box = opt.mydata.obsModel.getBoxSize(t.optics_group);
			if (t.expected_box > 0)
				active_og_box.insert(std::make_pair(t.optics_group, t.expected_box));
		}

		int myclass = 0;
		if (!is_multibody && has_class_col)
		{
			md_img.getValue(EMDL_PARTICLE_CLASS, myclass, part_id);
			if (myclass < 1 || myclass > opt.mymodel.nr_classes)
			{
				std::cerr << "A particle belongs to class " << myclass
				          << " while the number of classes in the optimiser.star is only "
				          << opt.mymodel.nr_classes << "." << std::endl;
				REPORT_ERROR("Tried to subtract a non-existing class from a particle. If you have performed non-alignment Class3D after Refine3D and want to subtract a map from the Refine3D job, use the --ignore_class option.");
			}
			myclass--;
		}
		t.myclass = myclass;

		RFLOAT mynorm = 1.;
		if (!has_norm_col || !md_img.getValue(EMDL_IMAGE_NORM_CORRECTION, mynorm, part_id))
			mynorm = 1.;
		t.norm_scale = opt.do_norm_correction ? (opt.mymodel.avg_norm_correction / mynorm) : (RFLOAT)1.0;

		t.group_id = opt.mydata.getGroupId(part_id);
		t.myscale = opt.do_scale_correction ? opt.mymodel.scale_correction[t.group_id] : (RFLOAT)1.0;

		RawPartGeom &rg = raw_geom[cc];
		rg.rot = rg.tilt = rg.psi = 0.;
		rg.ox_ang = rg.oy_ang = rg.oz_ang = 0.;
		md_img.getValue(EMDL_ORIENT_ROT, rg.rot, part_id);
		md_img.getValue(EMDL_ORIENT_TILT, rg.tilt, part_id);
		md_img.getValue(EMDL_ORIENT_PSI, rg.psi, part_id);
		md_img.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, rg.ox_ang, part_id);
		md_img.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, rg.oy_ang, part_id);
		if (is_3d_data)
			md_img.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, rg.oz_ang, part_id);

		if (opt.do_ctf_correction)
		{
			if (is_3d_data)
			{
				if (!t.ctf_premultiplied)
					REPORT_ERROR("3D data must be ctf_premultiplied for CTF correction.");
				md_img.getValue(EMDL_CTF_IMAGE, t.fn_ctf_3d, part_id);
			}
			else
			{
				RawCtfVals &rc = raw_ctf[cc];
				int og_ctf = 0;
				if (has_og_col)
					md_img.getValue(EMDL_IMAGE_OPTICS_GROUP, og_ctf, part_id);
				og_ctf--;
				rc.og_ctf = og_ctf;
				const bool valid_og = (og_ctf >= 0 && og_ctf < num_og);

				if (!has_ctf_kv || !md_img.getValue(EMDL_CTF_VOLTAGE, rc.kV, part_id))
					rc.kV = valid_og ? og_ctf_def[og_ctf].kV : static_cast<RFLOAT>(200.);
				if (!has_ctf_du || !md_img.getValue(EMDL_CTF_DEFOCUSU, rc.defU, part_id))
					rc.defU = valid_og ? og_ctf_def[og_ctf].defU : static_cast<RFLOAT>(0.);
				if (!has_ctf_dv || !md_img.getValue(EMDL_CTF_DEFOCUSV, rc.defV, part_id))
					rc.defV = (valid_og && og_ctf_def[og_ctf].has_defV) ? og_ctf_def[og_ctf].defV : rc.defU;
				if (!has_ctf_da || !md_img.getValue(EMDL_CTF_DEFOCUS_ANGLE, rc.defAng, part_id))
					rc.defAng = valid_og ? og_ctf_def[og_ctf].defAng : static_cast<RFLOAT>(0.);
				if (!has_ctf_cs || !md_img.getValue(EMDL_CTF_CS, rc.Cs, part_id))
					rc.Cs = valid_og ? og_ctf_def[og_ctf].Cs : static_cast<RFLOAT>(0.);
				if (!has_ctf_bf || !md_img.getValue(EMDL_CTF_BFACTOR, rc.Bfac, part_id))
					rc.Bfac = valid_og ? og_ctf_def[og_ctf].Bfac : static_cast<RFLOAT>(0.);
				if (!has_ctf_sc || !md_img.getValue(EMDL_CTF_SCALEFACTOR, rc.scale, part_id))
					rc.scale = valid_og ? og_ctf_def[og_ctf].scale : static_cast<RFLOAT>(1.);
				if (!has_ctf_q0 || !md_img.getValue(EMDL_CTF_Q0, rc.Q0, part_id))
					rc.Q0 = valid_og ? og_ctf_def[og_ctf].Q0 : static_cast<RFLOAT>(0.);
				if (!has_ctf_ps || !md_img.getValue(EMDL_CTF_PHASESHIFT, rc.phase_shift, part_id))
					rc.phase_shift = valid_og ? og_ctf_def[og_ctf].phase_shift : static_cast<RFLOAT>(0.);
			}
		}

		if (is_multibody)
		{
			RawBodyGeom *rbg = &raw_body_geom[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)];
			for (int obody = 0; obody < nr_bodies; obody++)
			{
				rbg[obody].rot = rbg[obody].tilt = rbg[obody].psi = 0.;
				rbg[obody].ox_ang = rbg[obody].oy_ang = rbg[obody].oz_ang = 0.;
				opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_ROT, rbg[obody].rot, part_id);
				opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_TILT, rbg[obody].tilt, part_id);
				opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_PSI, rbg[obody].psi, part_id);
				opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, rbg[obody].ox_ang, part_id);
				opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, rbg[obody].oy_ang, part_id);
				if (is_3d_data)
					opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, rbg[obody].oz_ang, part_id);
			}
		}
	}

	// Stage 1b: Parallel Euler / matrix / CTF initialization / stack-name parse (ZERO MDimg calls!)
	{
		const bool use_omp_setup = (opt_mode >= 1 && nr_threads > 1 && nr_parts >= 256);
		std::exception_ptr setup_exc = nullptr;

		#pragma omp parallel for schedule(static) num_threads(nr_threads) if(use_omp_setup)
		for (long int cc = 0; cc < nr_parts; cc++)
		{
			if (setup_exc) continue;
			try
			{
				ParticleTask &t = tasks[cc];
				if (!is_3d_data)
				{
					long int imgno_1based = -1;
					FileName fn_st;
					t.fn_orig.decompose(imgno_1based, fn_st);
					if (MrcsFastReader::isFastMrcsEligible(fn_st, imgno_1based))
					{
						t.fast_mrcs = true;
						t.slice_idx = imgno_1based - 1;
						t.fn_stack = MrcsFastReader::stripFormatSuffix(fn_st);
					}
				}

				if (do_2d_ctf)
				{
					const RawCtfVals &rc = raw_ctf[cc];
					t.ctf.initDirect(&opt.mydata.obsModel, rc.og_ctf,
					                 rc.kV, rc.defU, rc.defV, rc.defAng,
					                 rc.Cs, rc.Bfac, rc.scale, rc.Q0, rc.phase_shift);
				}

				const RawPartGeom &rg = raw_geom[cc];
				Matrix1D<RFLOAT> my_old_offset(3), my_residual_offset(3), centering_offset(3);
				XX(my_old_offset) = rg.ox_ang;
				YY(my_old_offset) = rg.oy_ang;
				ZZ(my_old_offset) = is_3d_data ? rg.oz_ang : static_cast<RFLOAT>(0.0);
				my_old_offset /= t.my_pixel_size;
				my_residual_offset.initZeros();
				centering_offset.initZeros();

				if (is_multibody)
				{
					Matrix2D<RFLOAT> Aori;
					Euler_angles2matrix(rg.rot, rg.tilt, rg.psi, Aori, false);
					Matrix1D<RFLOAT> my_projected_com = Aori * opt.mymodel.com_bodies[subtract_body];

					my_old_offset -= my_projected_com;
					my_residual_offset = my_old_offset;
					my_old_offset.selfROUND();
					t.pre_dx = static_cast<long long>(XX(my_old_offset));
					t.pre_dy = static_cast<long long>(YY(my_old_offset));
					t.pre_dz = is_3d_data ? static_cast<long long>(ZZ(my_old_offset)) : 0LL;
					t.has_pre_shift = (t.pre_dx != 0 || t.pre_dy != 0 || t.pre_dz != 0);
					my_residual_offset -= my_old_offset;

					Matrix2D<RFLOAT> Aresi_subtract;
					const RawBodyGeom *rbg = &raw_body_geom[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)];
					BodyOp *bops = &all_body_ops[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)];
					for (int obody = 0; obody < nr_bodies; obody++)
					{
						Matrix1D<RFLOAT> body_offset(3);
						XX(body_offset) = rbg[obody].ox_ang;
						YY(body_offset) = rbg[obody].oy_ang;
						ZZ(body_offset) = is_3d_data ? rbg[obody].oz_ang : static_cast<RFLOAT>(0.0);
						body_offset /= t.my_pixel_size;

						Matrix2D<RFLOAT> Aresi, Abody;
						Euler_angles2matrix(rbg[obody].rot, rbg[obody].tilt, rbg[obody].psi, Aresi, false);
						if (obody == subtract_body)
							Aresi_subtract = Aresi;

						Abody = Aori * (opt.mymodel.orient_bodies[obody]).transpose() * A_rot90 * Aresi * opt.mymodel.orient_bodies[obody];
						Abody = opt.mydata.obsModel.applyAnisoMag(Abody, t.optics_group);
						Abody = opt.mydata.obsModel.applyScaleDifference(Abody, t.optics_group, opt.mymodel.ori_size, opt.mymodel.pixel_size);

						Matrix1D<RFLOAT> other_projected_com = Aori * opt.mymodel.com_bodies[obody];
						other_projected_com -= body_offset;
						other_projected_com -= my_projected_com;

						bops[obody].oobody = DIRECT_A2D_ELEM(opt.mymodel.pointer_body_overlap, subtract_body, obody);
						bops[obody].Abody_mag = Abody;
						bops[obody].shift_x = XX(other_projected_com);
						bops[obody].shift_y = YY(other_projected_com);
						bops[obody].shift_z = is_3d_data ? ZZ(other_projected_com) : static_cast<RFLOAT>(0.0);
					}

					Matrix2D<RFLOAT> Abody_sub =
						Aori * (opt.mymodel.orient_bodies[subtract_body]).transpose() * A_rot90 * Aresi_subtract * opt.mymodel.orient_bodies[subtract_body];
					RFLOAT new_rot = 0., new_tilt = 0., new_psi = 0.;
					Euler_matrix2angles(Abody_sub, new_rot, new_tilt, new_psi);
					t.update_angles = true;
					t.out_rot = new_rot;
					t.out_tilt = new_tilt;
					t.out_psi = new_psi;

					Matrix1D<RFLOAT> my_refined_ibody_offset(3);
					XX(my_refined_ibody_offset) = rbg[subtract_body].ox_ang;
					YY(my_refined_ibody_offset) = rbg[subtract_body].oy_ang;
					ZZ(my_refined_ibody_offset) = is_3d_data ? rbg[subtract_body].oz_ang : static_cast<RFLOAT>(0.0);
					my_refined_ibody_offset /= t.my_pixel_size;

					my_residual_offset += my_refined_ibody_offset;
					my_residual_offset += Abody_sub * (opt.mymodel.com_bodies[subtract_body] - new_center * opt.mymodel.pixel_size / t.my_pixel_size);

					centering_offset = my_residual_offset;
					centering_offset.selfROUND();
					my_residual_offset -= centering_offset;
					t.post_dx = static_cast<long long>(XX(centering_offset));
					t.post_dy = static_cast<long long>(YY(centering_offset));
					t.post_dz = is_3d_data ? static_cast<long long>(ZZ(centering_offset)) : 0LL;
					t.has_post_shift = (t.post_dx != 0 || t.post_dy != 0 || t.post_dz != 0);
					t.update_offsets = true;
					t.out_off_x_ang = t.my_pixel_size * XX(my_residual_offset);
					t.out_off_y_ang = t.my_pixel_size * YY(my_residual_offset);
					t.out_off_z_ang = is_3d_data ? (t.my_pixel_size * ZZ(my_residual_offset)) : static_cast<RFLOAT>(0.0);
				}
				else
				{
					Matrix2D<RFLOAT> A3D_pure_rot;
					Euler_angles2matrix(rg.rot, rg.tilt, rg.psi, A3D_pure_rot);
					t.A3D = opt.mydata.obsModel.applyAnisoMag(A3D_pure_rot, t.optics_group);
					t.A3D = opt.mydata.obsModel.applyScaleDifference(t.A3D, t.optics_group, opt.mymodel.ori_size, opt.mymodel.pixel_size);
					t.old_off_x = XX(my_old_offset);
					t.old_off_y = YY(my_old_offset);
					t.old_off_z = is_3d_data ? ZZ(my_old_offset) : static_cast<RFLOAT>(0.0);

					if (do_center)
					{
						my_residual_offset = my_old_offset - A3D_pure_rot * (new_center * opt.mymodel.pixel_size / t.my_pixel_size);
						centering_offset = my_residual_offset;
						centering_offset.selfROUND();
						my_residual_offset -= centering_offset;
						t.post_dx = static_cast<long long>(XX(centering_offset));
						t.post_dy = static_cast<long long>(YY(centering_offset));
						t.post_dz = is_3d_data ? static_cast<long long>(ZZ(centering_offset)) : 0LL;
						t.has_post_shift = (t.post_dx != 0 || t.post_dy != 0 || t.post_dz != 0);
						t.update_offsets = true;
						t.out_off_x_ang = t.my_pixel_size * XX(my_residual_offset);
						t.out_off_y_ang = t.my_pixel_size * YY(my_residual_offset);
						t.out_off_z_ang = is_3d_data ? (t.my_pixel_size * ZZ(my_residual_offset)) : static_cast<RFLOAT>(0.0);
					}
				}
			}
			catch (...)
			{
				#pragma omp critical(ParticleSubtractor_setup_exc)
				{
					if (!setup_exc) setup_exc = std::current_exception();
				}
			}
		}

		if (setup_exc)
			std::rethrow_exception(setup_exc);

		// RELION_SUBTRACT_OPT=2 self-check on direct CTF initialization vs stock CTF::readByGroup
		if (opt_mode == 2 && do_2d_ctf)
		{
			const long int nchk = std::min<long int>(16L, nr_parts);
			for (long int cc = 0; cc < nchk; cc++)
			{
				CTF ref_ctf;
				ref_ctf.readByGroup(opt.mydata.MDimg, &opt.mydata.obsModel, tasks[cc].part_id);
				const CTF &got = tasks[cc].ctf;
				if (got.getOpticsGroup() != ref_ctf.getOpticsGroup() ||
					got.getK1() != ref_ctf.getK1() || got.getK2() != ref_ctf.getK2() ||
					got.getK3() != ref_ctf.getK3() || got.getK4() != ref_ctf.getK4() ||
					got.getK5() != ref_ctf.getK5() ||
					got.getAxx() != ref_ctf.getAxx() || got.getAxy() != ref_ctf.getAxy() ||
					got.getAyy() != ref_ctf.getAyy() || got.scale != ref_ctf.scale ||
					got.dose != ref_ctf.dose)
				{
					REPORT_ERROR("RELION_SUBTRACT_OPT=2: parallel CtfDirectInit mismatch vs CTF::readByGroup at cc=" + std::to_string(cc));
				}
			}
		}
	}

	// Release temporary raw setup arrays before compute/staging allocations
	raw_geom.clear();
	raw_geom.shrink_to_fit();
	raw_body_geom.clear();
	raw_body_geom.shrink_to_fit();
	raw_ctf.clear();
	raw_ctf.shrink_to_fit();

	// 2. Pre-warm ObservationModel lazy caches single-threaded across all active (og, box_size) pairs
	if (!is_3d_data && opt.do_ctf_correction)
	{
		for (const auto &kv : active_og_box)
			warmObsModelCacheForBox(opt.mydata.obsModel, kv.first, kv.second, true);
	}

	// =========================================================================
	// PATH A: 3D Subtomograms (data_dim == 3) - Persistent 3D FFTW per OpenMP
	//         thread + fused 3D rotate/shift/sign-sub + depth-1 async I/O
	// =========================================================================
	if (is_3d_data)
	{
		FileName fn_stack_base = fn_out + "Particles/subtracted";
		if (size > 1)
			fn_stack_base += "_rank" + integerToString(rank + 1);

		const int nthr = std::max(1, std::min<int>(nr_threads, static_cast<int>(nr_parts)));
		const int spec_sz = do_ssnr ? (opt.mymodel.ori_size / 2 + 1) : 0;
		std::vector<std::vector<double>> thr_S2(static_cast<size_t>(nthr), std::vector<double>(static_cast<size_t>(spec_sz), 0.0));
		std::vector<std::vector<double>> thr_N2(static_cast<size_t>(nthr), std::vector<double>(static_cast<size_t>(spec_sz), 0.0));
		std::vector<std::vector<double>> thr_cnt(static_cast<size_t>(nthr), std::vector<double>(static_cast<size_t>(spec_sz), 0.0));

		ScopedFftwPlanThreads fftw_1thr(1);

		// Helper: process one already-loaded 3D subtomogram (and optional 3D CTF volume)
		// using persistent per-thread Cpu3DWorker (ZERO per-chunk 3D FFTW plan recreation!).
		auto processLoaded3DSubtomo = [&](long int cc, int tid, Cpu3DWorker &w,
		                                   Image<RFLOAT> &img, Image<RFLOAT> *p_ictf)
		{
			ParticleTask &t = tasks[cc];
			img().setXmippOrigin();

			if (opt.do_norm_correction)
				img() *= t.norm_scale;

			if (t.has_pre_shift)
			{
				Matrix1D<RFLOAT> pre_off(3);
				XX(pre_off) = static_cast<RFLOAT>(t.pre_dx);
				YY(pre_off) = static_cast<RFLOAT>(t.pre_dy);
				ZZ(pre_off) = static_cast<RFLOAT>(t.pre_dz);
				selfTranslate(img(), pre_off, WRAP);
			}

			w.transformer.setReal(img());
			w.transformer.FourierTransform();
			MultidimArray<Complex> &Fimg = w.transformer.getFourierReference();

			if (opt.do_ctf_correction)
			{
				w.Fctf.reshape(Fimg);
				w.Fctf.initZeros();
				Image<RFLOAT> &Ictf = *p_ictf;

				if (XSIZE(Ictf()) == YSIZE(Ictf()))
				{
					Ictf().setXmippOrigin();
					FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(w.Fctf)
					{
						DIRECT_A3D_ELEM(w.Fctf, k, i, j) = A3D_ELEM(Ictf(), -kp, -ip, -jp);
					}
				}
				else if (XSIZE(Ictf()) == YSIZE(Ictf()) / 2 + 1)
				{
					if (ZSIZE(Ictf()) == YSIZE(Ictf()))
					{
						windowFourierTransform(Ictf(), w.Fctf, YSIZE(w.Fctf));
					}
					else if (ZSIZE(Ictf()) == YSIZE(Ictf()) * 2)
					{
						MultidimArray<RFLOAT> &Mctf = Ictf();
						const long int max_r2 = (XSIZE(Mctf) - 1) * (XSIZE(Mctf) - 1);
						FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(w.Fctf)
						{
							if (kp * kp + ip * ip + jp * jp <= max_r2)
							{
								FFTW_ELEM(w.Fctf, kp, ip, jp) = DIRECT_A3D_ELEM(
									Mctf,
									(kp < 0) ? (kp + YSIZE(Mctf)) : kp,
									(ip < 0) ? (ip + YSIZE(Mctf)) : ip,
									jp);
							}
						}
					}
					else
					{
						REPORT_ERROR("3D CTF volume in FFTW format must cointain CTF or CTF and MULTI concatenated along Z !");
					}
				}
				else
				{
					REPORT_ERROR("3D CTF volume must be either cubical or adhere to FFTW format!");
				}
			}

			w.Fsub.reshape(Fimg);
			w.Fsub.initZeros();

			const bool use_fused_3d = (opt_mode >= 1);
			if (use_fused_3d)
			{
				if (is_multibody)
				{
					const BodyOp *bops = &all_body_ops[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)];
					for (int ob = 0; ob < nr_bodies; ob++)
					{
						const Projector &proj = opt.mymodel.PPref[bops[ob].oobody];
						if (proj.ref_dim == 3 && proj.data_dim == 3)
						{
							rotate3DAndPhaseShiftAdd(proj, w.Fsub, bops[ob].Abody_mag,
								static_cast<RFLOAT>(XSIZE(img())),
								bops[ob].shift_x, bops[ob].shift_y, bops[ob].shift_z,
								w.cx, w.sx, w.cy, w.sy);
						}
						else
						{
							w.Faux.reshape(Fimg);
							w.Faux.initZeros();
							Matrix2D<RFLOAT> A_tmp = bops[ob].Abody_mag;
							opt.mymodel.PPref[bops[ob].oobody].get2DFourierTransform(w.Faux, A_tmp);
							shiftImageInFourierTransform(w.Faux, w.Faux, static_cast<RFLOAT>(XSIZE(img())),
								bops[ob].shift_x, bops[ob].shift_y, bops[ob].shift_z);
							w.Fsub += w.Faux;
						}
					}
				}
				else
				{
					const Projector &proj = opt.mymodel.PPref[t.myclass];
					if (proj.ref_dim == 3 && proj.data_dim == 3)
					{
						rotate3DAndPhaseShiftAdd(proj, w.Fsub, t.A3D,
							static_cast<RFLOAT>(XSIZE(img())),
							-t.old_off_x, -t.old_off_y, -t.old_off_z,
							w.cx, w.sx, w.cy, w.sy);
					}
					else
					{
						Matrix2D<RFLOAT> A_tmp = t.A3D;
						opt.mymodel.PPref[t.myclass].get2DFourierTransform(w.Fsub, A_tmp);
						shiftImageInFourierTransform(w.Fsub, w.Fsub, static_cast<RFLOAT>(XSIZE(img())),
							-t.old_off_x, -t.old_off_y, -t.old_off_z);
					}
				}

				// RELION_SUBTRACT_OPT=2 differential self-check against stock get2DFourierTransform + shiftImageInFourierTransform
				if (opt_mode == 2 && cc < 4)
				{
					MultidimArray<Complex> Fref(Fimg);
					Fref.initZeros();
					if (is_multibody)
					{
						const BodyOp *bops = &all_body_ops[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)];
						for (int ob = 0; ob < nr_bodies; ob++)
						{
							w.Faux.reshape(Fimg);
							w.Faux.initZeros();
							Matrix2D<RFLOAT> A_tmp = bops[ob].Abody_mag;
							opt.mymodel.PPref[bops[ob].oobody].get2DFourierTransform(w.Faux, A_tmp);
							shiftImageInFourierTransform(w.Faux, w.Faux, static_cast<RFLOAT>(XSIZE(img())),
								bops[ob].shift_x, bops[ob].shift_y, bops[ob].shift_z);
							Fref += w.Faux;
						}
					}
					else
					{
						Matrix2D<RFLOAT> A_tmp = t.A3D;
						opt.mymodel.PPref[t.myclass].get2DFourierTransform(Fref, A_tmp);
						shiftImageInFourierTransform(Fref, Fref, static_cast<RFLOAT>(XSIZE(img())),
							-t.old_off_x, -t.old_off_y, -t.old_off_z);
					}
					const long int nf = NZYXSIZE(w.Fsub);
					const Complex *got_p = MULTIDIM_ARRAY(w.Fsub);
					const Complex *ref_p = MULTIDIM_ARRAY(Fref);
					for (long int n = 0; n < nf; n++)
					{
						if (!std::isfinite(got_p[n].real) || !std::isfinite(got_p[n].imag))
							REPORT_ERROR("RELION_SUBTRACT_OPT=2: NaN/Inf in 3D fused rotate+shift at cc=" + std::to_string(cc));
						const double dr = std::fabs(static_cast<double>(got_p[n].real) - static_cast<double>(ref_p[n].real));
						const double di = std::fabs(static_cast<double>(got_p[n].imag) - static_cast<double>(ref_p[n].imag));
						const double sc_r = std::max(1.0, std::fabs(static_cast<double>(ref_p[n].real)));
						const double sc_i = std::max(1.0, std::fabs(static_cast<double>(ref_p[n].imag)));
#ifdef RELION_SINGLE_PRECISION
						const double tol_3d = 1e-5;
#else
						const double tol_3d = 1e-12;
#endif
						if (dr / sc_r > tol_3d || di / sc_i > tol_3d)
							REPORT_ERROR("RELION_SUBTRACT_OPT=2: 3D fused rotate+shift mismatch vs stock at cc=" + std::to_string(cc));
					}
				}
			}
			else
			{
				if (is_multibody)
				{
					const BodyOp *bops = &all_body_ops[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)];
					for (int ob = 0; ob < nr_bodies; ob++)
					{
						w.Faux.reshape(Fimg);
						w.Faux.initZeros();
						Matrix2D<RFLOAT> A_tmp = bops[ob].Abody_mag;
						opt.mymodel.PPref[bops[ob].oobody].get2DFourierTransform(w.Faux, A_tmp);
						shiftImageInFourierTransform(w.Faux, w.Faux, static_cast<RFLOAT>(XSIZE(img())),
							bops[ob].shift_x, bops[ob].shift_y, bops[ob].shift_z);
						w.Fsub += w.Faux;
					}
				}
				else
				{
					Matrix2D<RFLOAT> A_tmp = t.A3D;
					opt.mymodel.PPref[t.myclass].get2DFourierTransform(w.Fsub, A_tmp);
					shiftImageInFourierTransform(w.Fsub, w.Fsub, static_cast<RFLOAT>(XSIZE(img())),
						-t.old_off_x, -t.old_off_y, -t.old_off_z);
				}
			}

			// Single fused memory pass: CTF + scale + both 3D CenterFFTbySign passes (-1)^(k+i+j) + optional SSNR
			const long int fz = ZSIZE(Fimg), fy = YSIZE(Fimg), fx = XSIZE(Fimg);
			const bool do_ctf3 = opt.do_ctf_correction;
			const bool do_sc3 = opt.do_scale_correction;
			const RFLOAT sc = t.myscale;
			const RFLOAT *fc_base = do_ctf3 ? MULTIDIM_ARRAY(w.Fctf) : NULL;

			if (do_ssnr)
			{
				const double remap = (static_cast<double>(opt.mymodel.ori_size) * static_cast<double>(opt.mymodel.pixel_size))
				                   / (static_cast<double>(XSIZE(img())) * static_cast<double>(t.my_pixel_size));
				double *l_S2 = thr_S2[tid].data();
				double *l_N2 = thr_N2[tid].data();
				double *l_cnt = thr_cnt[tid].data();

				for (long int k = 0; k < fz; k++)
				{
					const long int kp = (k < fx) ? k : (k - fz);
					const long int kp2 = kp * kp;
					for (long int i = 0; i < fy; i++)
					{
						const long int ip = (i < fx) ? i : (i - fy);
						const long int kip2 = kp2 + ip * ip;
						const size_t row_off = (static_cast<size_t>(k) * static_cast<size_t>(fy) + static_cast<size_t>(i)) * static_cast<size_t>(fx);
						Complex *fi_row = MULTIDIM_ARRAY(Fimg) + row_off;
						const Complex *fs_row = MULTIDIM_ARRAY(w.Fsub) + row_off;
						const RFLOAT *fc_row = do_ctf3 ? (fc_base + row_off) : NULL;
						const bool ki_odd = ((k ^ i) & 1) != 0;

						for (long int j = 0; j < fx; j++)
						{
							RFLOAT sr = fs_row[j].real;
							RFLOAT si = fs_row[j].imag;
							if (do_ctf3) { sr *= fc_row[j]; si *= fc_row[j]; }
							if (do_sc3)  { sr *= sc;        si *= sc; }
							const RFLOAT sgn = (ki_odd ^ ((j & 1) != 0)) ? static_cast<RFLOAT>(-1.0) : static_cast<RFLOAT>(1.0);
							const RFLOAT ir = fi_row[j].real - sgn * sr;
							const RFLOAT ii = fi_row[j].imag - sgn * si;
							fi_row[j].real = ir;
							fi_row[j].imag = ii;

							const long int idx = ROUND(sqrt(static_cast<double>(kip2 + j * j)));
							const int idx_remapped = ROUND(remap * idx);
							if (idx_remapped >= 0 && idx_remapped < spec_sz)
							{
								l_S2[idx_remapped] += (static_cast<double>(sr) * static_cast<double>(sr) + static_cast<double>(si) * static_cast<double>(si)) * 0.5;
								l_N2[idx_remapped] += (static_cast<double>(ir) * static_cast<double>(ir) + static_cast<double>(ii) * static_cast<double>(ii)) * 0.5;
								l_cnt[idx_remapped] += 1.0;
							}
						}
					}
				}
			}
			else
			{
				for (long int k = 0; k < fz; k++)
				{
					for (long int i = 0; i < fy; i++)
					{
						const size_t row_off = (static_cast<size_t>(k) * static_cast<size_t>(fy) + static_cast<size_t>(i)) * static_cast<size_t>(fx);
						Complex *fi_row = MULTIDIM_ARRAY(Fimg) + row_off;
						const Complex *fs_row = MULTIDIM_ARRAY(w.Fsub) + row_off;
						const RFLOAT *fc_row = do_ctf3 ? (fc_base + row_off) : NULL;
						const bool ki_odd = ((k ^ i) & 1) != 0;

						for (long int j = 0; j < fx; j++)
						{
							RFLOAT sr = fs_row[j].real;
							RFLOAT si = fs_row[j].imag;
							if (do_ctf3) { sr *= fc_row[j]; si *= fc_row[j]; }
							if (do_sc3)  { sr *= sc;        si *= sc; }
							const RFLOAT sgn = (ki_odd ^ ((j & 1) != 0)) ? static_cast<RFLOAT>(-1.0) : static_cast<RFLOAT>(1.0);
							fi_row[j].real -= sgn * sr;
							fi_row[j].imag -= sgn * si;
						}
					}
				}

				w.transformer.inverseFourierTransform();

				if (t.has_post_shift)
				{
					Matrix1D<RFLOAT> post_off(3);
					XX(post_off) = static_cast<RFLOAT>(t.post_dx);
					YY(post_off) = static_cast<RFLOAT>(t.post_dy);
					ZZ(post_off) = static_cast<RFLOAT>(t.post_dz);
					selfTranslate(img(), post_off, WRAP);
				}

				if (boxsize > 0)
				{
					img().window(FIRST_XMIPP_INDEX(boxsize), FIRST_XMIPP_INDEX(boxsize), FIRST_XMIPP_INDEX(boxsize),
					             LAST_XMIPP_INDEX(boxsize),  LAST_XMIPP_INDEX(boxsize),  LAST_XMIPP_INDEX(boxsize));
				}

				FileName fn_img;
				fn_img.compose(fn_stack_base, cc + 1, "mrc");
				t.out_fn_img = fn_img;
				img.setSamplingRateInHeader(t.my_pixel_size);
			}
		};

		// Determine RAM-bounded chunk size for depth-1 async 3D .mrc reader/writer overlap
		long int async_chunk_sz = 0;
		if (opt_mode >= 1 && nr_parts >= 4)
		{
			const long int est_box = std::max<long int>(16L, (tasks[0].expected_box > 0) ? tasks[0].expected_box : opt.mymodel.ori_size);
			const long int est_out = (boxsize > 0) ? boxsize : est_box;
			const uint64_t vol_in_bytes = static_cast<uint64_t>(est_box) * static_cast<uint64_t>(est_box) * static_cast<uint64_t>(est_box) * sizeof(RFLOAT);
			const uint64_t vol_out_bytes = do_ssnr ? 0ULL : (static_cast<uint64_t>(est_out) * static_cast<uint64_t>(est_out) * static_cast<uint64_t>(est_out) * sizeof(RFLOAT));
			const uint64_t per_item = vol_in_bytes * (opt.do_ctf_correction ? 2ULL : 1ULL) + vol_out_bytes;
			const uint64_t avail_ram = relion_io::getAvailableRamBytes();
			const uint64_t budget = std::min<uint64_t>(512ULL << 20, std::max<uint64_t>(64ULL << 20, avail_ram / 20ULL));
			if (per_item > 0 && budget >= 3ULL * 2ULL * per_item)
			{
				const long int max_by_ram = static_cast<long int>(budget / (3ULL * per_item));
				const long int target_chunk = std::max<long int>(4L, static_cast<long int>(nthr) * 2L);
				async_chunk_sz = std::max<long int>(2L, std::min<long int>(target_chunk, max_by_ram));
			}
		}

		bool aborted = false;

		if (async_chunk_sz >= 2 && nr_parts > async_chunk_sz)
		{
			// Persistent per-thread 3D workers allocated ONCE outside the chunk loop
			std::vector<Cpu3DWorker> workers3d(static_cast<size_t>(nthr));

			struct SubtomoItem
			{
				long int cc = -1;
				Image<RFLOAT> img;
				Image<RFLOAT> ictf;
			};
			struct Chunk3D
			{
				std::vector<SubtomoItem> items;
			};

			std::mutex mtx3d;
			std::condition_variable cv_r3d, cv_w3d;
			bool cancel3d = false;
			bool reader_done3d = false;
			bool compute_done3d = false;
			std::exception_ptr exc3d = nullptr;
			std::unique_ptr<Chunk3D> ready_read_chunk;
			std::unique_ptr<Chunk3D> ready_write_chunk;

			auto setExc3d = [&](std::exception_ptr ep)
			{
				std::lock_guard<std::mutex> lk(mtx3d);
				if (!exc3d) exc3d = ep;
				cancel3d = true;
				cv_r3d.notify_all();
				cv_w3d.notify_all();
			};

			struct Guard3D
			{
				std::mutex &m;
				std::condition_variable &cr, &cw;
				bool &cancel;
				std::thread rthr, wthr;
				Guard3D(std::mutex &m_, std::condition_variable &cr_, std::condition_variable &cw_, bool &c_)
					: m(m_), cr(cr_), cw(cw_), cancel(c_) {}
				~Guard3D()
				{
					{ std::lock_guard<std::mutex> lk(m); cancel = true; }
					cr.notify_all();
					cw.notify_all();
					if (rthr.joinable()) rthr.join();
					if (wthr.joinable()) wthr.join();
				}
				void joinClean()
				{
					if (rthr.joinable()) rthr.join();
					if (wthr.joinable()) wthr.join();
				}
			} g3d(mtx3d, cv_r3d, cv_w3d, cancel3d);

			// Depth-1 async 3D Reader thread
			g3d.rthr = std::thread([&]()
			{
				try
				{
					for (long int c0 = 0; c0 < nr_parts; c0 += async_chunk_sz)
					{
						{
							std::lock_guard<std::mutex> lk(mtx3d);
							if (cancel3d) break;
						}
						const long int c1 = std::min(nr_parts, c0 + async_chunk_sz);
						auto ch = std::unique_ptr<Chunk3D>(new Chunk3D());
						ch->items.resize(static_cast<size_t>(c1 - c0));
						for (long int cc = c0; cc < c1; cc++)
						{
							SubtomoItem &it = ch->items[static_cast<size_t>(cc - c0)];
							it.cc = cc;
							it.img.read(tasks[cc].fn_orig);
							if (opt.do_ctf_correction)
								it.ictf.read(tasks[cc].fn_ctf_3d);
						}

						std::unique_lock<std::mutex> lk(mtx3d);
						cv_r3d.wait(lk, [&]() { return !ready_read_chunk || cancel3d; });
						if (cancel3d) break;
						ready_read_chunk = std::move(ch);
						cv_r3d.notify_all();
					}
				}
				catch (...)
				{
					setExc3d(std::current_exception());
				}
				{
					std::lock_guard<std::mutex> lk(mtx3d);
					reader_done3d = true;
				}
				cv_r3d.notify_all();
			});

			// Depth-1 async 3D Writer thread (when !do_ssnr)
			if (!do_ssnr)
			{
				g3d.wthr = std::thread([&]()
				{
					try
					{
						while (true)
						{
							std::unique_ptr<Chunk3D> ch;
							{
								std::unique_lock<std::mutex> lk(mtx3d);
								cv_w3d.wait(lk, [&]() { return ready_write_chunk || compute_done3d || cancel3d; });
								if (cancel3d) break;
								if (!ready_write_chunk && compute_done3d) break;
								ch = std::move(ready_write_chunk);
							}
							cv_w3d.notify_all();

							for (auto &it : ch->items)
							{
								it.img.write(tasks[it.cc].out_fn_img, -1, false, WRITE_OVERWRITE,
								             write_float16 ? Float16 : Float);
								it.img.clear();
								it.ictf.clear();
							}
						}
					}
					catch (...)
					{
						setExc3d(std::current_exception());
					}
				});
			}

			// Main thread: OpenMP compute over pre-loaded 3D chunks with persistent workers3d
			long int done = 0;
			while (true)
			{
				if (pipeline_control_check_abort_job())
				{
					aborted = true;
					std::lock_guard<std::mutex> lk(mtx3d);
					cancel3d = true;
					cv_r3d.notify_all();
					cv_w3d.notify_all();
					break;
				}

				std::unique_ptr<Chunk3D> ch;
				{
					std::unique_lock<std::mutex> lk(mtx3d);
					cv_r3d.wait(lk, [&]() { return ready_read_chunk || reader_done3d || cancel3d; });
					if (cancel3d) break;
					if (!ready_read_chunk && reader_done3d) break;
					ch = std::move(ready_read_chunk);
				}
				cv_r3d.notify_all();

				const long int nb = static_cast<long int>(ch->items.size());
				const int use_thr = std::min<int>(nthr, static_cast<int>(nb));
				std::exception_ptr eptr = nullptr;

				#pragma omp parallel num_threads(use_thr) if(use_thr > 1)
				{
					const int tid =
#ifdef _OPENMP
						(use_thr > 1) ? omp_get_thread_num() : 0;
#else
						0;
#endif
					Cpu3DWorker &w = workers3d[tid];

					#pragma omp for schedule(dynamic, 1)
					for (long int b = 0; b < nb; b++)
					{
						if (eptr) continue;
						try
						{
							SubtomoItem &it = ch->items[static_cast<size_t>(b)];
							processLoaded3DSubtomo(it.cc, tid, w, it.img, opt.do_ctf_correction ? &it.ictf : NULL);
							it.ictf.clear();
						}
						catch (...)
						{
							#pragma omp critical(ParticleSubtractor_3d_exc)
							{
								if (!eptr) eptr = std::current_exception();
							}
						}
					}
				}

				if (eptr)
				{
					setExc3d(eptr);
					break;
				}

				done += nb;
				if (verb > 0)
					progress_bar(done);

				if (!do_ssnr)
				{
					std::unique_lock<std::mutex> lk(mtx3d);
					cv_w3d.wait(lk, [&]() { return !ready_write_chunk || cancel3d; });
					if (cancel3d) break;
					ready_write_chunk = std::move(ch);
					cv_w3d.notify_all();
				}
			}

			{
				std::lock_guard<std::mutex> lk(mtx3d);
				compute_done3d = true;
			}
			cv_w3d.notify_all();
			g3d.joinClean();

			if (exc3d)
				std::rethrow_exception(exc3d);
		}
		else
		{
			// Single persistent OpenMP parallel region: ONE FourierTransformer per thread
			// across ALL subtomograms (eliminates repeated global-locked 3D FFTW plan creation).
			std::atomic<long int> done_cnt{0};
			long int last_bar_reported = 0;
			std::atomic<bool> abort_flag{false};
			std::exception_ptr eptr = nullptr;

			#pragma omp parallel num_threads(nthr)
			{
				const int tid =
#ifdef _OPENMP
					omp_get_thread_num();
#else
					0;
#endif
				Cpu3DWorker w;

				#pragma omp for schedule(dynamic, 1)
				for (long int cc = 0; cc < nr_parts; cc++)
				{
					if (eptr || abort_flag.load(std::memory_order_relaxed)) continue;
					if (tid == 0 && (cc % barstep == 0) && pipeline_control_check_abort_job())
					{
						abort_flag.store(true, std::memory_order_relaxed);
						continue;
					}
					try
					{
						Image<RFLOAT> img;
						img.read(tasks[cc].fn_orig);
						Image<RFLOAT> ictf;
						if (opt.do_ctf_correction)
							ictf.read(tasks[cc].fn_ctf_3d);

						processLoaded3DSubtomo(cc, tid, w, img, opt.do_ctf_correction ? &ictf : NULL);

						if (!do_ssnr)
						{
							img.write(tasks[cc].out_fn_img, -1, false, WRITE_OVERWRITE,
							          write_float16 ? Float16 : Float);
						}

						const long int cur_done = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
						if (verb > 0)
						{
							const long int disp = (nr_parts > 1) ? XMIPP_MIN(cur_done, nr_parts - 1) : cur_done;
							#pragma omp critical(ParticleSubtractor_3d_bar)
							{
								if (disp > last_bar_reported &&
								    (disp - last_bar_reported >= barstep || last_bar_reported == 0))
								{
									last_bar_reported = disp;
									progress_bar(disp);
								}
							}
						}
					}
					catch (...)
					{
						#pragma omp critical(ParticleSubtractor_3d_exc)
						{
							if (!eptr) eptr = std::current_exception();
						}
					}
				}
			}

			if (eptr)
				std::rethrow_exception(eptr);
			aborted = abort_flag.load(std::memory_order_relaxed);
		}

		if (aborted)
			abortJobCleanly();

		if (do_ssnr)
		{
			for (int t_i = 0; t_i < nthr; t_i++)
			{
				for (int s = 0; s < spec_sz; s++)
				{
					sum_S2(s) += static_cast<RFLOAT>(thr_S2[t_i][s]);
					sum_N2(s) += static_cast<RFLOAT>(thr_N2[t_i][s]);
					sum_count(s) += static_cast<RFLOAT>(thr_cnt[t_i][s]);
				}
			}
		}
		else
		{
			MDimg_out.reserve(static_cast<size_t>(nr_parts));
			for (long int cc = 0; cc < nr_parts; cc++)
			{
				const ParticleTask &t = tasks[cc];
				const long int part_id = t.part_id;
				if (t.update_angles)
				{
					opt.mydata.MDimg.setValue(EMDL_ORIENT_ROT, t.out_rot, part_id);
					opt.mydata.MDimg.setValue(EMDL_ORIENT_TILT, t.out_tilt, part_id);
					opt.mydata.MDimg.setValue(EMDL_ORIENT_PSI, t.out_psi, part_id);
				}
				if (t.update_offsets)
				{
					opt.mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, t.out_off_x_ang, part_id);
					opt.mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, t.out_off_y_ang, part_id);
					opt.mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, t.out_off_z_ang, part_id);
				}
				opt.mydata.MDimg.setValue(EMDL_IMAGE_NAME, t.out_fn_img, part_id);
				opt.mydata.MDimg.setValue(EMDL_IMAGE_ORI_NAME, t.fn_orig, part_id);
				opt.mydata.MDimg.setValue(EMDL_IMAGE_ID, part_id, part_id);
				MDimg_out.addObject();
				MDimg_out.setObject(opt.mydata.MDimg.getObject(part_id));
			}
		}

		if (verb > 0) progress_bar(nr_parts);
		return;
	}

	// =========================================================================
	// 2D Particle Subtraction (data_dim == 2):
	// Shared writer bank + CPU (--j) lambda + Opt-In Exact-FP64 CUDA (--gpu)
	// =========================================================================
	StackWriterBank writer_bank(num_og, fn_out, rank, size, write_float16, 8ULL << 20);
	long int total_done = 0;
	long int last_progress_reported = 0;
	bool was_aborted = false;

	// Helper: process any list of 2D particle cc indices on CPU with --j OpenMP,
	// MrcsFastReader coalesced sequential reads, AlignedPlanCache2D, and MrcsBufferedStackWriter.
	auto runCpu2DSubset = [&](const std::vector<long int> &cc_list)
	{
		if (cc_list.empty() || was_aborted)
			return;

		// Group fast-MRCS eligible particles by stack and sort by (slice_idx, cc)
		std::vector<StackGroup2D> stack_groups;
		std::unordered_map<std::string, size_t> stack_to_idx;
		std::vector<long int> slow_ccs;

		for (long int cc : cc_list)
		{
			const ParticleTask &t = tasks[cc];
			if (t.fast_mrcs)
			{
				auto it = stack_to_idx.find(t.fn_stack);
				if (it == stack_to_idx.end())
				{
					const size_t gid = stack_groups.size();
					stack_to_idx.emplace(t.fn_stack, gid);
					StackGroup2D g;
					g.fn_stack = t.fn_stack;
					g.slice_and_cc.emplace_back(t.slice_idx, cc);
					stack_groups.push_back(std::move(g));
				}
				else
				{
					stack_groups[it->second].slice_and_cc.emplace_back(t.slice_idx, cc);
				}
			}
			else
			{
				slow_ccs.push_back(cc);
			}
		}

		for (auto &g : stack_groups)
			std::sort(g.slice_and_cc.begin(), g.slice_and_cc.end());

		const int nthr = std::max(1, nr_threads);
		const int spec_sz = do_ssnr ? (opt.mymodel.ori_size / 2 + 1) : 0;
		std::vector<Cpu2DWorker> workers(static_cast<size_t>(nthr));
		if (do_ssnr)
		{
			for (int ti = 0; ti < nthr; ti++)
				workers[ti].ensureSsnr(spec_sz);
		}

		ScopedFftwPlanThreads fftw_1thr(1);
		std::set<std::pair<int, int>> warmed_pairs = active_og_box;
		const uint64_t avail_ram = relion_io::getAvailableRamBytes();

		if (opt_mode >= 1 && !stack_groups.empty())
		{
			// S3: Multi-stack batching by box size + RAII-guarded 3-stage async pipeline
			//     (Async Reader -> OpenMP Compute across all --j cores -> Async Writer)
			MrcsFastReader::MrcsFdCache probe_cache;
			std::map<int, std::vector<StackGroup2D>> box_sgroups;
			for (auto &sg : stack_groups)
			{
				int S = -1;
				if (!sg.slice_and_cc.empty())
					S = tasks[sg.slice_and_cc[0].second].expected_box;
				if (S <= 0)
				{
					auto entry = probe_cache.acquire(sg.fn_stack);
					if (entry && entry->meta.nx > 0 && entry->meta.nx == entry->meta.ny)
						S = entry->meta.nx;
				}
				if (S <= 0)
				{
					for (const auto &sc : sg.slice_and_cc)
						slow_ccs.push_back(sc.second);
				}
				else
				{
					box_sgroups[S].push_back(std::move(sg));
				}
			}
			probe_cache.clear();

			const size_t staging_cap = static_cast<size_t>(
				std::min<uint64_t>(256ULL << 20, std::max<uint64_t>(32ULL << 20, avail_ram / 20ULL)));

			for (const auto &bkv : box_sgroups)
			{
				if (was_aborted) break;

				const int S = bkv.first;
				const int out_B = (boxsize > 0) ? boxsize : S;
				const size_t in_pix = static_cast<size_t>(S) * static_cast<size_t>(S);
				const size_t out_slice_bytes = do_ssnr ? 0ULL : (static_cast<size_t>(out_B) * static_cast<size_t>(out_B) * (write_float16 ? 2ULL : 4ULL));
				const size_t per_part_bytes = in_pix * sizeof(float) + out_slice_bytes;
				const int num_ring = 3;
				const size_t min_target = std::max<size_t>(16ULL, static_cast<size_t>(nthr) * 2ULL);
				size_t sub_batch_cap = std::min<size_t>(128ULL, std::max<size_t>(min_target, 32ULL));
				const size_t max_by_ram = staging_cap / std::max<size_t>(1ULL, static_cast<size_t>(num_ring) * per_part_bytes);
				if (max_by_ram < sub_batch_cap)
					sub_batch_cap = std::max<size_t>(4ULL, max_by_ram);

				// Pre-warm FFTW aligned plans & ObservationModel caches on main thread before OpenMP
				fftw_plan plan_r2c = relion_fftw::AlignedPlanCache2D::getR2C(S, S);
				fftw_plan plan_c2r = do_ssnr ? NULL : relion_fftw::AlignedPlanCache2D::getC2R(S, S);

				if (opt.do_ctf_correction)
				{
					for (const auto &sg : bkv.second)
					{
						for (const auto &sc : sg.slice_and_cc)
						{
							const int og = tasks[sc.second].optics_group;
							auto key = std::make_pair(og, S);
							if (warmed_pairs.find(key) == warmed_pairs.end())
							{
								warmObsModelCacheForBox(opt.mydata.obsModel, og, S, true);
								warmed_pairs.insert(key);
							}
						}
					}
				}

				// Pack across small per-micrograph stacks into full multi-stack batches
				std::vector<BatchPlan2D> cpu_plans;
				packStackGroupsIntoBatches(bkv.second, 0, static_cast<int>(sub_batch_cap), cpu_plans);
				if (cpu_plans.empty()) continue;

				std::vector<std::vector<float>> in_ring(static_cast<size_t>(num_ring), std::vector<float>(sub_batch_cap * in_pix));
				std::vector<std::vector<unsigned char>> out_ring;
				std::vector<std::vector<relion_io::MrcsBufferedStackWriter::SliceStats>> stats_ring;
				if (!do_ssnr)
				{
					out_ring.assign(static_cast<size_t>(num_ring), std::vector<unsigned char>(sub_batch_cap * out_slice_bytes));
					stats_ring.assign(static_cast<size_t>(num_ring), std::vector<relion_io::MrcsBufferedStackWriter::SliceStats>(sub_batch_cap));
				}

				const int num_readers = (nr_threads >= 4 && cpu_plans.size() >= 2) ? 2 : 1;
				OrderedPipelineState pst(num_ring);
				pst.active_readers = num_readers;
				{
					OrderedPipelineThreadGuard tguard(pst);

					// Stage 1: Async Reader thread(s) with atomic (bi, islot) claim preserving exact bi order
					tguard.readers.reserve(static_cast<size_t>(num_readers));
					for (int rt = 0; rt < num_readers; rt++)
					{
						tguard.readers.emplace_back([&]()
						{
							try
							{
								MrcsFastReader::MrcsFdCache r_fd_cache;
								std::vector<uint8_t> r_raw_scratch;
								std::vector<long int> local_valid_ccs;
								local_valid_ccs.reserve(sub_batch_cap);

								while (true)
								{
									size_t bi = 0;
									int islot = -1;
									{
										std::unique_lock<std::mutex> lk(pst.mtx);
										pst.cv_in.wait(lk, [&]() {
											return pst.cancel || pst.next_read_bi >= cpu_plans.size() || !pst.in_free.empty();
										});
										if (pst.cancel || pst.next_read_bi >= cpu_plans.size())
											break;
										bi = pst.next_read_bi++;
										islot = pst.in_free.front();
										pst.in_free.pop_front();
									}

									float *h_in = in_ring[static_cast<size_t>(islot)].data();
									const BatchPlan2D &plan = cpu_plans[bi];
									local_valid_ccs.clear();
									std::vector<long int> local_fb;

									for (const auto &run : plan.runs)
									{
										const size_t base_dst = local_valid_ccs.size();
										std::vector<MrcsFastReader::SliceRequest> adj_reqs(run.reqs.size());
										for (size_t k = 0; k < run.reqs.size(); k++)
										{
											adj_reqs[k].slice_idx = run.reqs[k].slice_idx;
											adj_reqs[k].dst_index = base_dst + k;
										}

										const bool ok_r = MrcsFastReader::readSortedStackRaw(
											run.fn_stack, adj_reqs, r_raw_scratch,
											[&](size_t dst_idx, const uint8_t *raw_ptr, const MrcsFastReader::MrcsStackMeta &meta) -> bool
											{
												if (meta.nx != S || meta.ny != S) return false;
												MrcsFastReader::decodeSlice<float>(
													raw_ptr, in_pix, meta.mode, meta.swap,
													h_in + dst_idx * in_pix);
												return true;
											},
											false, 8ULL << 20, &r_fd_cache);

										if (ok_r)
											local_valid_ccs.insert(local_valid_ccs.end(), run.ccs.begin(), run.ccs.end());
										else
											local_fb.insert(local_fb.end(), run.ccs.begin(), run.ccs.end());
									}

									const int actual_n = static_cast<int>(local_valid_ccs.size());
									{
										std::lock_guard<std::mutex> lk(pst.mtx);
										if (!local_fb.empty())
											pst.reader_fallback_by_bi[bi] = std::move(local_fb);
										if (actual_n == 0)
										{
											pst.in_free.push_back(islot);
											pst.in_ready_by_bi[bi] = -1;
										}
										else
										{
											pst.in_meta[static_cast<size_t>(islot)].n_particles = actual_n;
											pst.in_meta[static_cast<size_t>(islot)].ccs = local_valid_ccs;
											pst.in_ready_by_bi[bi] = islot;
										}
									}
									pst.cv_in.notify_all();
								}
							}
							catch (...)
							{
								pst.captureException(std::current_exception());
							}

							{
								std::lock_guard<std::mutex> lk(pst.mtx);
								if (--pst.active_readers <= 0)
									pst.readers_done = true;
							}
							pst.cv_in.notify_all();
						});
					}

					// Stage 3: Async Writer thread (ONLY when !do_ssnr)
					if (!do_ssnr)
					{
						tguard.writer = std::thread([&]()
						{
							try
							{
								while (true)
								{
									int oslot = -1;
									{
										std::unique_lock<std::mutex> lk(pst.mtx);
										pst.cv_out.wait(lk, [&]() { return !pst.out_ready.empty() || pst.compute_done || pst.cancel; });
										if (pst.cancel) break;
										if (pst.out_ready.empty() && pst.compute_done) break;
										oslot = pst.out_ready.front();
										pst.out_ready.pop_front();
									}

									const int n_out = pst.out_meta[static_cast<size_t>(oslot)].n_particles;
									const std::vector<long int> &out_ccs = pst.out_meta[static_cast<size_t>(oslot)].ccs;
									const unsigned char *h_out = out_ring[static_cast<size_t>(oslot)].data();
									const auto *h_st = stats_ring[static_cast<size_t>(oslot)].data();

									for (int b = 0; b < n_out; b++)
									{
										const long int cc = out_ccs[static_cast<size_t>(b)];
										ParticleTask &t = tasks[cc];
										writer_bank.appendPreconverted(
											t.optics_group, out_B, t.my_pixel_size,
											h_out + static_cast<size_t>(b) * out_slice_bytes,
											h_st[b], t.out_fn_img, nr_particles_in_optics_group[t.optics_group]);
									}

									{
										std::lock_guard<std::mutex> lk(pst.mtx);
										pst.out_free.push_back(oslot);
									}
									pst.cv_out.notify_all();
								}
							}
							catch (...)
							{
								pst.captureException(std::current_exception());
							}
						});
					}

					// Stage 2: Main thread OpenMP compute consuming batches in exact deterministic bi order
					long int abort_check_accum = 0;
					while (true)
					{
						int islot = -1;
						bool got_batch = false;
						{
							std::unique_lock<std::mutex> lk(pst.mtx);
							pst.cv_in.wait(lk, [&]() {
								return pst.cancel ||
									pst.in_ready_by_bi.find(pst.next_compute_bi) != pst.in_ready_by_bi.end() ||
									(pst.readers_done && pst.next_compute_bi >= cpu_plans.size());
							});
							if (pst.cancel) break;
							auto it = pst.in_ready_by_bi.find(pst.next_compute_bi);
							if (it != pst.in_ready_by_bi.end())
							{
								islot = it->second;
								pst.in_ready_by_bi.erase(it);
								pst.next_compute_bi++;
								got_batch = true;
							}
							else if (pst.readers_done)
							{
								break;
							}
						}
						if (!got_batch || islot < 0)
							continue;

						if (abort_check_accum == 0 || abort_check_accum >= barstep)
						{
							abort_check_accum = 0;
							if (pipeline_control_check_abort_job())
							{
								was_aborted = true;
								pst.requestCancel();
								break;
							}
						}

						const int nb = pst.in_meta[static_cast<size_t>(islot)].n_particles;
						const std::vector<long int> batch_ccs = pst.in_meta[static_cast<size_t>(islot)].ccs;

						int oslot = 0;
						if (!do_ssnr)
						{
							std::unique_lock<std::mutex> lk(pst.mtx);
							pst.cv_out.wait(lk, [&]() { return !pst.out_free.empty() || pst.cancel; });
							if (pst.cancel) break;
							oslot = pst.out_free.front();
							pst.out_free.pop_front();
							pst.out_meta[static_cast<size_t>(oslot)].n_particles = nb;
							pst.out_meta[static_cast<size_t>(oslot)].ccs = batch_ccs;
						}

						const float *in_base = in_ring[static_cast<size_t>(islot)].data();
						unsigned char *out_base = do_ssnr ? NULL : out_ring[static_cast<size_t>(oslot)].data();
						relion_io::MrcsBufferedStackWriter::SliceStats *st_base = do_ssnr ? NULL : stats_ring[static_cast<size_t>(oslot)].data();

						const int use_thr = std::min<int>(nthr, nb);
						std::exception_ptr eptr = nullptr;

						#pragma omp parallel num_threads(use_thr) if(use_thr > 1)
						{
							const int tid =
#ifdef _OPENMP
								(use_thr > 1) ? omp_get_thread_num() : 0;
#else
								0;
#endif
							Cpu2DWorker &w = workers[static_cast<size_t>(tid)];

							#pragma omp for schedule(static)
							for (int b = 0; b < nb; b++)
							{
								if (eptr) continue;
								try
								{
									const long int cc = batch_ccs[static_cast<size_t>(b)];
									const ParticleTask &t = tasks[cc];
									const BodyOp *bops = is_multibody
										? &all_body_ops[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)]
										: NULL;
									unsigned char *out_dst = do_ssnr ? NULL : (out_base + static_cast<size_t>(b) * out_slice_bytes);
									relion_io::MrcsBufferedStackWriter::SliceStats dummy_st{};
									relion_io::MrcsBufferedStackWriter::SliceStats &st_ref = do_ssnr ? dummy_st : st_base[b];

									processOne2DParticleCpu<float>(
										t, bops, nr_bodies, is_multibody, opt, do_ssnr, write_float16,
										S, out_B,
										in_base + static_cast<size_t>(b) * in_pix,
										w, plan_r2c, plan_c2r, out_dst, st_ref);
								}
								catch (...)
								{
									#pragma omp critical(ParticleSubtractor_2d_exc)
									{
										if (!eptr) eptr = std::current_exception();
									}
								}
							}
						}

						// Return input slot immediately to Reader(s)
						{
							std::lock_guard<std::mutex> lk(pst.mtx);
							pst.in_free.push_back(islot);
						}
						pst.cv_in.notify_all();

						if (eptr)
						{
							pst.captureException(eptr);
							break;
						}

						if (!do_ssnr)
						{
							{
								std::lock_guard<std::mutex> lk(pst.mtx);
								pst.out_ready.push_back(oslot);
							}
							pst.cv_out.notify_all();
						}

						total_done += static_cast<long int>(nb);
						abort_check_accum += static_cast<long int>(nb);
						if (verb > 0 && (total_done - last_progress_reported >= barstep || total_done >= nr_parts))
						{
							progress_bar(total_done);
							last_progress_reported = total_done;
						}
					}

					{
						std::lock_guard<std::mutex> lk(pst.mtx);
						pst.compute_done = true;
					}
					pst.cv_out.notify_all();
					tguard.joinClean();
				}

				if (pst.first_exc)
					std::rethrow_exception(pst.first_exc);
				pst.appendFallbacksInOrder(slow_ccs);
			}
		}
		else
		{
			// Legacy synchronous per-stack loop (RELION_SUBTRACT_OPT=0 / RELION_STOCK_PARITY=1)
			MrcsFastReader::MrcsFdCache fd_cache;
			std::vector<uint8_t> raw_scratch;
			std::vector<float> batch_in_f32;
			std::vector<unsigned char> batch_out_raw;
			std::vector<relion_io::MrcsBufferedStackWriter::SliceStats> batch_stats;

			const size_t staging_cap = static_cast<size_t>(
				std::min<uint64_t>(64ULL << 20, std::max<uint64_t>(16ULL << 20, avail_ram / 20ULL)));

			for (const auto &sg : stack_groups)
			{
				if (was_aborted) break;

				auto entry = fd_cache.acquire(sg.fn_stack);
				if (!entry || entry->meta.nx <= 0 || entry->meta.nx != entry->meta.ny)
				{
					for (const auto &sc : sg.slice_and_cc)
						slow_ccs.push_back(sc.second);
					continue;
				}

				const int S = entry->meta.nx;
				const int out_B = (boxsize > 0) ? boxsize : S;
				const size_t in_pix = static_cast<size_t>(S) * static_cast<size_t>(S);
				const size_t out_slice_bytes = do_ssnr ? 0ULL : (static_cast<size_t>(out_B) * static_cast<size_t>(out_B) * (write_float16 ? 2ULL : 4ULL));
				const size_t per_part_bytes = in_pix * sizeof(float) + out_slice_bytes;
				const size_t sub_batch_cap = std::max<size_t>(4ULL, std::min<size_t>(128ULL, staging_cap / std::max<size_t>(1ULL, per_part_bytes)));

				// Pre-warm FFTW aligned plans & ObservationModel caches on main thread before OpenMP
				fftw_plan plan_r2c = relion_fftw::AlignedPlanCache2D::getR2C(S, S);
				fftw_plan plan_c2r = do_ssnr ? NULL : relion_fftw::AlignedPlanCache2D::getC2R(S, S);

				if (opt.do_ctf_correction)
				{
					for (const auto &sc : sg.slice_and_cc)
					{
						const int og = tasks[sc.second].optics_group;
						auto key = std::make_pair(og, S);
						if (warmed_pairs.find(key) == warmed_pairs.end())
						{
							warmObsModelCacheForBox(opt.mydata.obsModel, og, S, true);
							warmed_pairs.insert(key);
						}
					}
				}

				const size_t n_sg = sg.slice_and_cc.size();
				for (size_t off = 0; off < n_sg; off += sub_batch_cap)
				{
					if (pipeline_control_check_abort_job())
					{
						was_aborted = true;
						break;
					}

					const size_t nb = std::min(sub_batch_cap, n_sg - off);
					std::vector<MrcsFastReader::SliceRequest> reqs(nb);
					std::vector<long int> batch_ccs(nb);
					for (size_t b = 0; b < nb; b++)
					{
						reqs[b].slice_idx = sg.slice_and_cc[off + b].first;
						reqs[b].dst_index = b;
						batch_ccs[b] = sg.slice_and_cc[off + b].second;
					}

					batch_in_f32.resize(nb * in_pix);
					const bool ok_read = MrcsFastReader::readSortedStackRaw(
						sg.fn_stack, reqs, raw_scratch,
						[&](size_t dst_idx, const uint8_t *raw_ptr, const MrcsFastReader::MrcsStackMeta &meta) -> bool
						{
							if (meta.nx != S || meta.ny != S) return false;
							MrcsFastReader::decodeSlice<float>(raw_ptr, in_pix, meta.mode, meta.swap,
							                                   batch_in_f32.data() + dst_idx * in_pix);
							return true;
						},
						false, 8ULL << 20, &fd_cache);

					if (!ok_read)
					{
						for (long int cc : batch_ccs)
							slow_ccs.push_back(cc);
						continue;
					}

					if (!do_ssnr)
					{
						batch_out_raw.resize(nb * out_slice_bytes);
						batch_stats.resize(nb);
					}

					const int use_thr = std::min<int>(nthr, static_cast<int>(nb));
					std::exception_ptr eptr = nullptr;

					#pragma omp parallel num_threads(use_thr) if(use_thr > 1)
					{
						const int tid =
#ifdef _OPENMP
							(use_thr > 1) ? omp_get_thread_num() : 0;
#else
							0;
#endif
						Cpu2DWorker &w = workers[tid];

						#pragma omp for schedule(static)
						for (long int b = 0; b < static_cast<long int>(nb); b++)
						{
							if (eptr) continue;
							try
							{
								const long int cc = batch_ccs[b];
								const ParticleTask &t = tasks[cc];
								const BodyOp *bops = is_multibody
									? &all_body_ops[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)]
									: NULL;
								unsigned char *out_dst = do_ssnr ? NULL : (batch_out_raw.data() + static_cast<size_t>(b) * out_slice_bytes);
								relion_io::MrcsBufferedStackWriter::SliceStats dummy_st{};
								relion_io::MrcsBufferedStackWriter::SliceStats &st_ref = do_ssnr ? dummy_st : batch_stats[b];

								processOne2DParticleCpu<float>(
									t, bops, nr_bodies, is_multibody, opt, do_ssnr, write_float16,
									S, out_B,
									batch_in_f32.data() + static_cast<size_t>(b) * in_pix,
									w, plan_r2c, plan_c2r, out_dst, st_ref);
							}
							catch (...)
							{
								#pragma omp critical(ParticleSubtractor_2d_exc)
								{
									if (!eptr) eptr = std::current_exception();
								}
							}
						}
					}

					if (eptr)
						std::rethrow_exception(eptr);

					if (!do_ssnr)
					{
						for (size_t b = 0; b < nb; b++)
						{
							const long int cc = batch_ccs[b];
							ParticleTask &t = tasks[cc];
							writer_bank.appendPreconverted(
								t.optics_group, out_B, t.my_pixel_size,
								batch_out_raw.data() + b * out_slice_bytes,
								batch_stats[b], t.out_fn_img, nr_particles_in_optics_group[t.optics_group]);
						}
					}

					total_done += static_cast<long int>(nb);
					if (verb > 0 && (total_done - last_progress_reported >= barstep || total_done >= nr_parts))
					{
						progress_bar(total_done);
						last_progress_reported = total_done;
					}
				}
			}
		}

		// Clean fallback for any non-MRC / single-MRC / compressed-MRC / non-square 2D inputs (main thread safe for popen!)
		if (!slow_ccs.empty() && !was_aborted)
		{
			Cpu2DWorker &w0 = workers[0];
			FourierTransformer fallback_ft;
			MultidimArray<Complex> Fsub_fb, Faux_fb;
			MultidimArray<RFLOAT> Fctf_fb;
			std::vector<unsigned char> single_out_raw;

			for (long int cc : slow_ccs)
			{
				if (pipeline_control_check_abort_job())
				{
					was_aborted = true;
					break;
				}

				ParticleTask &t = tasks[cc];
				Image<RFLOAT> img;
				img.read(t.fn_orig);
				img().setXmippOrigin();

				const int nx = static_cast<int>(XSIZE(img()));
				const int ny = static_cast<int>(YSIZE(img()));
				if (nx == ny && nx > 0)
				{
					const int S = nx;
					const int out_B = (boxsize > 0) ? boxsize : S;
					const size_t out_sb = do_ssnr ? 0ULL : (static_cast<size_t>(out_B) * static_cast<size_t>(out_B) * (write_float16 ? 2ULL : 4ULL));
					if (!do_ssnr) single_out_raw.resize(out_sb);

					auto key = std::make_pair(t.optics_group, S);
					if (opt.do_ctf_correction && warmed_pairs.find(key) == warmed_pairs.end())
					{
						warmObsModelCacheForBox(opt.mydata.obsModel, t.optics_group, S, true);
						warmed_pairs.insert(key);
					}

					fftw_plan plan_r2c = relion_fftw::AlignedPlanCache2D::getR2C(S, S);
					fftw_plan plan_c2r = do_ssnr ? NULL : relion_fftw::AlignedPlanCache2D::getC2R(S, S);
					const BodyOp *bops = is_multibody
						? &all_body_ops[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)]
						: NULL;
					relion_io::MrcsBufferedStackWriter::SliceStats st{};
					processOne2DParticleCpu<RFLOAT>(
						t, bops, nr_bodies, is_multibody, opt, do_ssnr, write_float16,
						S, out_B, MULTIDIM_ARRAY(img()),
						w0, plan_r2c, plan_c2r,
						do_ssnr ? NULL : single_out_raw.data(), st);

					if (!do_ssnr)
					{
						writer_bank.appendPreconverted(
							t.optics_group, out_B, t.my_pixel_size,
							single_out_raw.data(), st, t.out_fn_img,
							nr_particles_in_optics_group[t.optics_group]);
					}
				}
				else
				{
					// General non-square fallback
					if (opt.do_norm_correction) img() *= t.norm_scale;
					if (t.has_pre_shift)
					{
						Matrix1D<RFLOAT> pre_off(3);
						XX(pre_off) = (RFLOAT)t.pre_dx; YY(pre_off) = (RFLOAT)t.pre_dy; ZZ(pre_off) = 0;
						selfTranslate(img(), pre_off, WRAP);
					}
					fallback_ft.setReal(img());
					fallback_ft.FourierTransform();
					MultidimArray<Complex> &Fimg = fallback_ft.getFourierReference();
					Fsub_fb.reshape(Fimg); Fsub_fb.initZeros();
					if (is_multibody)
					{
						const BodyOp *bops = &all_body_ops[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)];
						for (int ob = 0; ob < nr_bodies; ob++)
						{
							Faux_fb.reshape(Fimg); Faux_fb.initZeros();
							Matrix2D<RFLOAT> A_tmp = bops[ob].Abody_mag;
							opt.mymodel.PPref[bops[ob].oobody].get2DFourierTransform(Faux_fb, A_tmp);
							shiftImageInFourierTransform(Faux_fb, Faux_fb, (RFLOAT)nx, bops[ob].shift_x, bops[ob].shift_y, 0);
							Fsub_fb += Faux_fb;
						}
					}
					else
					{
						Matrix2D<RFLOAT> A_tmp = t.A3D;
						opt.mymodel.PPref[t.myclass].get2DFourierTransform(Fsub_fb, A_tmp);
						shiftImageInFourierTransform(Fsub_fb, Fsub_fb, (RFLOAT)nx, -t.old_off_x, -t.old_off_y, 0);
					}
					if (opt.do_ctf_correction)
					{
						Fctf_fb.reshape(Fimg);
						t.ctf.getFftwImage(Fctf_fb, nx, ny, t.my_pixel_size, opt.ctf_phase_flipped, false, opt.intact_ctf_first_peak, true);
						if (t.ctf_premultiplied)
							FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf_fb)
								DIRECT_MULTIDIM_ELEM(Fctf_fb, n) *= DIRECT_MULTIDIM_ELEM(Fctf_fb, n);
						FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsub_fb)
							DIRECT_MULTIDIM_ELEM(Fsub_fb, n) *= DIRECT_MULTIDIM_ELEM(Fctf_fb, n);
						opt.mydata.obsModel.demodulatePhase(t.optics_group, Fsub_fb, true);
						opt.mydata.obsModel.divideByMtf(t.optics_group, Fsub_fb, true);
					}
					if (opt.do_scale_correction)
					{
						FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsub_fb)
							DIRECT_MULTIDIM_ELEM(Fsub_fb, n) *= t.myscale;
					}
					for (long int i = 0; i < YSIZE(Fimg); i++)
					{
						for (long int j = 0; j < XSIZE(Fimg); j++)
						{
							const RFLOAT sgn = ((i ^ j) & 1) ? (RFLOAT)-1.0 : (RFLOAT)1.0;
							DIRECT_A2D_ELEM(Fimg, i, j) -= sgn * DIRECT_A2D_ELEM(Fsub_fb, i, j);
						}
					}
					if (do_ssnr)
					{
						const double remap = (static_cast<double>(opt.mymodel.ori_size) * static_cast<double>(opt.mymodel.pixel_size))
						                   / (static_cast<double>(nx) * static_cast<double>(t.my_pixel_size));
						FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fimg)
						{
							const long int r_idx = ROUND(sqrt((double)(kp * kp + ip * ip + jp * jp)));
							const int idx_remapped = ROUND(remap * r_idx);
							if (idx_remapped >= 0 && idx_remapped < spec_sz)
							{
								w0.thr_S2[idx_remapped] += (double)norm(dAkij(Fsub_fb, k, i, j)) * 0.5;
								w0.thr_N2[idx_remapped] += (double)norm(dAkij(Fimg, k, i, j)) * 0.5;
								w0.thr_cnt[idx_remapped] += 1.0;
							}
						}
					}
					else
					{
						fallback_ft.inverseFourierTransform();
						if (t.has_post_shift)
						{
							Matrix1D<RFLOAT> post_off(3);
							XX(post_off) = (RFLOAT)t.post_dx; YY(post_off) = (RFLOAT)t.post_dy; ZZ(post_off) = 0;
							selfTranslate(img(), post_off, WRAP);
						}
						if (boxsize > 0)
						{
							img().window(FIRST_XMIPP_INDEX(boxsize), FIRST_XMIPP_INDEX(boxsize),
							             LAST_XMIPP_INDEX(boxsize),  LAST_XMIPP_INDEX(boxsize));
						}
						std::vector<double> tmp64(static_cast<size_t>(NZYXSIZE(img())));
						for (size_t k = 0; k < tmp64.size(); k++)
							tmp64[k] = static_cast<double>(MULTIDIM_ARRAY(img())[k]);
						writer_bank.appendFromFP64(
							t.optics_group, static_cast<int>(XSIZE(img())), static_cast<int>(YSIZE(img())),
							t.my_pixel_size, tmp64.data(), t.out_fn_img,
							nr_particles_in_optics_group[t.optics_group]);
					}
				}

				total_done++;
				if (verb > 0 && (total_done - last_progress_reported >= barstep || total_done >= nr_parts))
				{
					progress_bar(total_done);
					last_progress_reported = total_done;
				}
			}
		}

		// Deterministic thread-order SSNR reduction
		if (do_ssnr)
		{
			for (int ti = 0; ti < nthr; ti++)
			{
				for (int s = 0; s < spec_sz; s++)
				{
					sum_S2(s) += static_cast<RFLOAT>(workers[ti].thr_S2[s]);
					sum_N2(s) += static_cast<RFLOAT>(workers[ti].thr_N2[s]);
					sum_count(s) += static_cast<RFLOAT>(workers[ti].thr_cnt[s]);
				}
			}
		}
	};

	// =========================================================================
	// PATH B: Opt-In Exact-FP64 CUDA 2D Subtraction (ref_dim == 3 && data_dim == 2)
	// =========================================================================
	bool gpu_handled = false;
#ifdef _CUDA_ENABLED
	if (do_gpu && gpu_dev_id >= 0 && opt.mymodel.ref_dim == 3 && opt.mymodel.data_dim == 2 &&
	    (opt.mymodel.interpolator == TRILINEAR || opt.mymodel.interpolator == NEAREST_NEIGHBOUR))
	{
		// Gather active 3D projectors and verify uniform geometry
		std::vector<int> active_proj_ids;
		std::unordered_map<int, int> class_to_active_slot;
		if (is_multibody)
		{
			active_proj_ids.resize(static_cast<size_t>(nr_bodies));
			for (int ob = 0; ob < nr_bodies; ob++)
				active_proj_ids[ob] = DIRECT_A2D_ELEM(opt.mymodel.pointer_body_overlap, subtract_body, ob);
		}
		else
		{
			for (int c = 0; c < (int)opt.mymodel.PPref.size(); c++)
			{
				const bool is_act = (c < (int)opt.mymodel.PPrefRank.size()) ? opt.mymodel.PPrefRank[c] : (c == 0);
				if (is_act && NZYXSIZE(opt.mymodel.PPref[c].data) > 0)
				{
					class_to_active_slot[c] = static_cast<int>(active_proj_ids.size());
					active_proj_ids.push_back(c);
				}
			}
		}

		bool projs_ok = !active_proj_ids.empty();
		int vol_xdim = 0, vol_ydim = 0, vol_zdim = 0, vol_sy = 0, vol_sz = 0;
		int r_max_ref_2 = 0, r_min_nn_ref_2 = 0, is_trilinear = 1;
		double proj_pad_factor = 2.0;
		std::vector<const Complex *> h_active_projs;
		if (projs_ok)
		{
			const Projector &p0 = opt.mymodel.PPref[active_proj_ids[0]];
			vol_xdim = static_cast<int>(p0.data.xdim);
			vol_ydim = static_cast<int>(p0.data.ydim);
			vol_zdim = static_cast<int>(p0.data.zdim);
			vol_sy = static_cast<int>(STARTINGY(p0.data));
			vol_sz = static_cast<int>(STARTINGZ(p0.data));
			const int r_max_ref = static_cast<int>(p0.r_max * p0.padding_factor);
			r_max_ref_2 = r_max_ref * r_max_ref;
			r_min_nn_ref_2 = static_cast<int>(p0.r_min_nn * p0.r_min_nn * p0.padding_factor * p0.padding_factor);
			is_trilinear = (p0.interpolator == TRILINEAR) ? 1 : 0;
			proj_pad_factor = static_cast<double>(p0.padding_factor);

			for (int pid : active_proj_ids)
			{
				const Projector &pr = opt.mymodel.PPref[pid];
				if (NZYXSIZE(pr.data) <= 0 ||
				    (int)pr.data.xdim != vol_xdim || (int)pr.data.ydim != vol_ydim || (int)pr.data.zdim != vol_zdim ||
				    (int)STARTINGY(pr.data) != vol_sy || (int)STARTINGZ(pr.data) != vol_sz ||
				    pr.interpolator != p0.interpolator || pr.r_max != p0.r_max ||
				    pr.r_min_nn != p0.r_min_nn || pr.padding_factor != p0.padding_factor)
				{
					projs_ok = false;
					break;
				}
				h_active_projs.push_back(MULTIDIM_ARRAY(pr.data));
			}
		}

		// Partition particles into unique even input box sizes (fast-MRCS) vs CPU fallback
		std::map<int, std::vector<long int>> box_groups;
		std::vector<long int> fallback_ccs;
		MrcsFastReader::MrcsFdCache probe_cache;
		std::unordered_map<std::string, int> stack_box_cache;

		if (projs_ok)
		{
			for (long int cc = 0; cc < nr_parts; cc++)
			{
				const ParticleTask &t = tasks[cc];
				if (!t.fast_mrcs)
				{
					fallback_ccs.push_back(cc);
					continue;
				}
				int bs = t.expected_box;
				if (bs <= 0)
				{
					auto it = stack_box_cache.find(t.fn_stack);
					if (it != stack_box_cache.end())
					{
						bs = it->second;
					}
					else
					{
						auto ent = probe_cache.acquire(t.fn_stack);
						bs = (ent && ent->meta.nx > 0 && ent->meta.nx == ent->meta.ny) ? ent->meta.nx : -1;
						stack_box_cache.emplace(t.fn_stack, bs);
					}
				}
				if (bs > 0 && (bs & 1) == 0)
					box_groups[bs].push_back(cc);
				else
					fallback_ccs.push_back(cc);
			}
			probe_cache.clear();
		}

		if (projs_ok && !box_groups.empty())
		{
			CudaSubtractSessionConfig scfg;
			scfg.gpu_dev_id = gpu_dev_id;
			scfg.min_free_bytes = min_free_gpu_bytes;
			scfg.vol_xdim = vol_xdim;
			scfg.vol_ydim = vol_ydim;
			scfg.vol_zdim = vol_zdim;
			scfg.vol_start_y = vol_sy;
			scfg.vol_start_z = vol_sz;
			scfg.r_max_ref_2 = r_max_ref_2;
			scfg.r_min_nn_ref_2 = r_min_nn_ref_2;
			scfg.is_trilinear = is_trilinear;
			scfg.nr_bodies = nr_bodies;
			scfg.num_active_proj = static_cast<int>(active_proj_ids.size());
			scfg.require_all_proj = is_multibody ? 1 : 0;
			scfg.do_ctf = opt.do_ctf_correction ? 1 : 0;
			scfg.ctf_phase_flipped = opt.ctf_phase_flipped ? 1 : 0;
			scfg.intact_ctf_first_peak = opt.intact_ctf_first_peak ? 1 : 0;
			scfg.do_scale_correction = opt.do_scale_correction ? 1 : 0;
			scfg.do_ssnr = do_ssnr ? 1 : 0;
			scfg.ssnr_len = do_ssnr ? (opt.mymodel.ori_size / 2 + 1) : 0;
			scfg.write_float16 = write_float16 ? 1 : 0;
			scfg.out_boxsize_opt = (boxsize > 0) ? boxsize : -1;
			scfg.opt_mode = opt_mode;

			int max_og_per_box = 0;
			for (const auto &kv : box_groups)
			{
				scfg.unique_box_sizes.push_back(kv.first);
				std::set<int> ogs;
				for (long int cc : kv.second) ogs.insert(tasks[cc].optics_group);
				max_og_per_box = std::max(max_og_per_box, static_cast<int>(ogs.size()));
			}
			scfg.max_optics_per_box = max_og_per_box;

			// S5: Standalone multi-GPU when !is_mpi && size <= 1 && resolved_gpu_devices.size() > 1 && opt_mode >= 1
			const bool want_multi_gpu = (!isMpiActive() && size <= 1 && resolved_gpu_devices.size() > 1 && opt_mode >= 1);
			std::vector<int> target_devs;
			if (want_multi_gpu)
				target_devs = resolved_gpu_devices;
			else
				target_devs.push_back(gpu_dev_id);

			using CtxPtr = std::unique_ptr<CudaParticleSubtractContext, decltype(&cudaParticleSubtractDestroy)>;
			std::vector<CtxPtr> active_ctxs;
			std::vector<int> active_dev_ids;
			std::vector<bool> dev_all_resident;
			std::string first_fail_reason;

			for (int dev_id : target_devs)
			{
				CudaSubtractSessionConfig dev_cfg = scfg;
				dev_cfg.gpu_dev_id = dev_id;
				bool dev_res = false;
				std::string dev_fail;
				CudaParticleSubtractContext *raw_c = cudaParticleSubtractCreate(
					dev_cfg, h_active_projs.data(), dev_res, dev_fail);
				if (raw_c != NULL)
				{
					active_ctxs.emplace_back(raw_c, &cudaParticleSubtractDestroy);
					active_dev_ids.push_back(dev_id);
					dev_all_resident.push_back(dev_res);
				}
				else if (first_fail_reason.empty())
				{
					first_fail_reason = dev_fail;
				}
			}

			if (active_ctxs.empty())
			{
				if (verb > 0)
				{
					std::cout << " + GPU particle subtraction unavailable (" << first_fail_reason
					          << "); falling back to CPU (--j " << nr_threads << ")." << std::endl;
				}
			}
			else
			{
				bool all_proj_resident = true;
				for (bool r : dev_all_resident)
					if (!r) all_proj_resident = false;

				const bool use_multi_gpu = (active_ctxs.size() > 1);
				if (verb > 0)
				{
					if (use_multi_gpu)
					{
						std::cout << " + Running exact-FP64 standalone multi-GPU particle subtraction on "
						          << active_ctxs.size() << " CUDA devices (";
						for (size_t g = 0; g < active_dev_ids.size(); g++)
						{
							if (g > 0) std::cout << ",";
							std::cout << active_dev_ids[g];
						}
						std::cout << ") ..." << std::endl;
					}
					else
					{
						std::cout << " + Running exact-FP64 GPU particle subtraction on CUDA device " << active_dev_ids[0]
						          << (all_proj_resident ? " (resident 3D projector" : " (streaming 3D class projector")
						          << ((all_proj_resident && active_proj_ids.size() > 1) ? "s)" : ")")
						          << " ..." << std::endl;
					}
				}

				const double model_box_ang = static_cast<double>(opt.mymodel.ori_size) * static_cast<double>(opt.mymodel.pixel_size);

				// Shared helper: populate pinned host params & transforms for one GPU batch
				auto fillGpuBatchHostParams = [&](
					int box_s,
					const std::map<int, int> &og_to_slot,
					const std::vector<long int> &valid_ccs,
					bool ctx_all_resident,
					CudaSubtractParticleParams *h_params,
					CudaSubtractBodyTransform *h_trans)
				{
					const int actual_n = static_cast<int>(valid_ccs.size());
					const double neg_box_s = -static_cast<double>(box_s);
					for (int b = 0; b < actual_n; b++)
					{
						const long int cc = valid_ccs[static_cast<size_t>(b)];
						const ParticleTask &t = tasks[cc];
						CudaSubtractParticleParams &pp = h_params[b];

						pp.norm_scale = static_cast<double>(t.norm_scale);
						pp.pre_dx = t.pre_dx;
						pp.pre_dy = t.pre_dy;
						pp.has_pre_shift = t.has_pre_shift ? 1 : 0;

						pp.has_post_shift = t.has_post_shift ? 1 : 0;
						pp.post_dx = t.post_dx;
						pp.post_dy = t.post_dy;

						pp.myscale = static_cast<double>(t.myscale);
						pp.remap_image_sizes = model_box_ang / (static_cast<double>(box_s) * static_cast<double>(t.my_pixel_size));

						pp.og_slot = og_to_slot.at(t.optics_group);
						pp.ctf_premultiplied = t.ctf_premultiplied ? 1 : 0;
						if (opt.do_ctf_correction)
						{
							const double k1 = static_cast<double>(t.ctf.getK1());
							pp.K1_Axx = k1 * static_cast<double>(t.ctf.getAxx());
							pp.K1_2Axy = k1 * 2.0 * static_cast<double>(t.ctf.getAxy());
							pp.K1_Ayy = k1 * static_cast<double>(t.ctf.getAyy());
							pp.K2 = static_cast<double>(t.ctf.getK2());
							pp.gamma_const = -static_cast<double>(t.ctf.getK5()) - static_cast<double>(t.ctf.getK3());
							pp.K4 = static_cast<double>(t.ctf.getK4());
							pp.ctf_scale = static_cast<double>(t.ctf.scale);
							pp.dose = static_cast<double>(t.ctf.dose);
							pp.inv_s_angpix = 1.0 / (static_cast<double>(box_s) * static_cast<double>(t.my_pixel_size));
						}
						else
						{
							pp.K1_Axx = pp.K1_2Axy = pp.K1_Ayy = pp.K2 = 0.0;
							pp.gamma_const = pp.K4 = 0.0;
							pp.ctf_scale = 1.0;
							pp.dose = -1.0;
							pp.inv_s_angpix = 0.0;
						}

						CudaSubtractBodyTransform *tr_base =
							h_trans + static_cast<size_t>(b) * static_cast<size_t>(nr_bodies);
						if (is_multibody)
						{
							const BodyOp *bops = &all_body_ops[static_cast<size_t>(cc) * static_cast<size_t>(nr_bodies)];
							for (int ob = 0; ob < nr_bodies; ob++)
							{
								CudaSubtractBodyTransform &tr = tr_base[ob];
								computeScaledAinv3x2(bops[ob].Abody_mag, proj_pad_factor,
								                     tr.a00, tr.a01, tr.a10, tr.a11, tr.a20, tr.a21);
								const double xs = static_cast<double>(bops[ob].shift_x) / neg_box_s;
								const double ys = static_cast<double>(bops[ob].shift_y) / neg_box_s;
								tr.has_shift = !(std::fabs(xs) < XMIPP_EQUAL_ACCURACY && std::fabs(ys) < XMIPP_EQUAL_ACCURACY) ? 1 : 0;
								tr.twopi_xshift = 2.0 * PI * xs;
								tr.twopi_yshift = 2.0 * PI * ys;
								tr.proj_slot = ob;
							}
						}
						else
						{
							CudaSubtractBodyTransform &tr = tr_base[0];
							computeScaledAinv3x2(t.A3D, proj_pad_factor,
							                     tr.a00, tr.a01, tr.a10, tr.a11, tr.a20, tr.a21);
							const double xs = (-static_cast<double>(t.old_off_x)) / neg_box_s;
							const double ys = (-static_cast<double>(t.old_off_y)) / neg_box_s;
							tr.has_shift = !(std::fabs(xs) < XMIPP_EQUAL_ACCURACY && std::fabs(ys) < XMIPP_EQUAL_ACCURACY) ? 1 : 0;
							tr.twopi_xshift = 2.0 * PI * xs;
							tr.twopi_yshift = 2.0 * PI * ys;
							tr.proj_slot = ctx_all_resident ? class_to_active_slot[t.myclass] : 0;
						}
					}
				};

				bool gpu_runtime_ok = true;
				std::string gpu_err_detail;
				int loaded_stream_class = -1;

				for (const auto &bkv : box_groups)
				{
					if (was_aborted || !gpu_runtime_ok) break;

					const int box_s = bkv.first;
					const int out_B = (boxsize > 0) ? boxsize : box_s;
					const std::vector<long int> &box_ccs = bkv.second;

					// Build dense optics-group LUT table for this box_size
					std::map<int, int> og_to_slot;
					std::vector<CudaSubtractOpticsHost> optics_host;
					const RFLOAT *avg_mtf_ptr = NULL;
					bool any_mtf = false;

					for (long int cc : box_ccs)
					{
						const int og = tasks[cc].optics_group;
						if (og_to_slot.find(og) == og_to_slot.end())
						{
							const int slot_id = static_cast<int>(optics_host.size());
							og_to_slot[og] = slot_id;

							CudaSubtractOpticsHost oh;
							oh.gamma_offset = NULL;
							oh.phase_corr = NULL;
							oh.mtf_img = NULL;
							oh.has_mag = 0;
							oh.m00 = 1.0; oh.m01 = 0.0; oh.m10 = 0.0; oh.m11 = 1.0;

							if (opt.do_ctf_correction)
							{
								warmObsModelCacheForBox(opt.mydata.obsModel, og, box_s, true);
								if (opt.mydata.obsModel.hasEvenZernike)
									oh.gamma_offset = opt.mydata.obsModel.getGammaOffset(og, box_s).getData();
								if (opt.mydata.obsModel.hasOddZernikeForGroup(og))
									oh.phase_corr = opt.mydata.obsModel.getPhaseCorrection(og, box_s).getData();
								if (opt.mydata.obsModel.hasMtfForGroup(og))
								{
									oh.mtf_img = opt.mydata.obsModel.getMtfImage(og, box_s).getData();
									any_mtf = true;
								}
								if (opt.mydata.obsModel.hasMagMatrices)
								{
									const Matrix2D<RFLOAT> &M = opt.mydata.obsModel.getMagMatrix(og);
									oh.has_mag = 1;
									oh.m00 = static_cast<double>(M(0, 0));
									oh.m01 = static_cast<double>(M(0, 1));
									oh.m10 = static_cast<double>(M(1, 0));
									oh.m11 = static_cast<double>(M(1, 1));
								}
							}
							optics_host.push_back(oh);
						}
					}
					if (opt.do_ctf_correction && any_mtf)
						avg_mtf_ptr = opt.mydata.obsModel.getAverageMtfImage(box_s).getData();

					CudaSubtractBoxConfig bcfg;
					bcfg.box_size = box_s;
					bcfg.out_box = out_B;
					bcfg.avg_mtf = avg_mtf_ptr;

					int batch_cap = std::numeric_limits<int>::max();
					bool all_box_ok = true;
					std::string box_fail;
					for (size_t g = 0; g < active_ctxs.size(); g++)
					{
						int g_bcap = 0;
						if (!cudaParticleSubtractConfigureBox(
								active_ctxs[g].get(), bcfg, optics_host.data(), static_cast<int>(optics_host.size()),
								g_bcap, box_fail))
						{
							all_box_ok = false;
							break;
						}
						batch_cap = std::min(batch_cap, g_bcap);
					}
					if (!all_box_ok || batch_cap <= 0 || batch_cap == std::numeric_limits<int>::max())
					{
						if (verb > 0)
							std::cerr << "+ WARNING: GPU box reconfigure failed (" << box_fail
							          << "); routing box " << box_s << " to CPU." << std::endl;
						fallback_ccs.insert(fallback_ccs.end(), box_ccs.begin(), box_ccs.end());
						continue;
					}

					// Build ordered batch plan across stacks (grouping by class when streaming)
					std::map<int, std::vector<long int>> class_buckets;
					for (long int cc : box_ccs)
					{
						const int key_cls = all_proj_resident ? 0 : tasks[cc].myclass;
						class_buckets[key_cls].push_back(cc);
					}

					std::vector<BatchPlan2D> batch_plans;
					for (const auto &ckv : class_buckets)
					{
						const int req_cls = ckv.first;
						std::vector<StackGroup2D> sgroups;
						std::unordered_map<std::string, size_t> smap;
						for (long int cc : ckv.second)
						{
							const ParticleTask &t = tasks[cc];
							auto it = smap.find(t.fn_stack);
							if (it == smap.end())
							{
								const size_t idx = sgroups.size();
								smap.emplace(t.fn_stack, idx);
								StackGroup2D g;
								g.fn_stack = t.fn_stack;
								g.slice_and_cc.emplace_back(t.slice_idx, cc);
								sgroups.push_back(std::move(g));
							}
							else
							{
								sgroups[it->second].slice_and_cc.emplace_back(t.slice_idx, cc);
							}
						}
						for (auto &g : sgroups)
							std::sort(g.slice_and_cc.begin(), g.slice_and_cc.end());
						packStackGroupsIntoBatches(sgroups, req_cls, batch_cap, batch_plans);
					}

					const size_t in_pix = static_cast<size_t>(box_s) * static_cast<size_t>(box_s);
					const size_t out_pix = static_cast<size_t>(out_B) * static_cast<size_t>(out_B);
					const size_t out_slice_bytes = do_ssnr ? 0ULL : (out_pix * (write_float16 ? 2ULL : 4ULL));
					const double out_pix_d = static_cast<double>(out_pix);

					if (!use_multi_gpu)
					{
						// =========================================================
						// Single-GPU S1 3-Stream + 3-4 Slot Pinned Ring +
						// 2-4 Multi-Reader Decode Threads (Deterministic bi Order)
						// =========================================================
						CudaParticleSubtractContext *ctx = active_ctxs[0].get();
						const int num_host_slots = std::max(2, cudaParticleSubtractGetNumHostSlots(ctx));
						const int num_readers =
							(opt_mode >= 1 && nr_threads >= 4 && batch_plans.size() >= 2)
							? std::min<int>(4, std::min<int>(num_host_slots, std::max<int>(2, nr_threads / 2)))
							: 1;

						OrderedPipelineState pst(num_host_slots);
						pst.active_readers = num_readers;
						{
							OrderedPipelineThreadGuard tguard(pst);

							// Stage 1: 1..4 Async Reader/Decode threads (strictly MrcsFastReader only;
							// atomic (bi, islot) claim preserves exact deterministic batch order into GPU & writer!)
							tguard.readers.reserve(static_cast<size_t>(num_readers));
							for (int rt = 0; rt < num_readers; rt++)
							{
								tguard.readers.emplace_back([&]()
								{
									try
									{
										MrcsFastReader::MrcsFdCache r_fd_cache;
										std::vector<uint8_t> r_raw_scratch;
										std::vector<long int> local_valid_ccs;
										local_valid_ccs.reserve(static_cast<size_t>(batch_cap));

										while (true)
										{
											size_t bi = 0;
											int islot = -1;
											{
												std::unique_lock<std::mutex> lk(pst.mtx);
												pst.cv_in.wait(lk, [&]() {
													return pst.cancel || pst.next_read_bi >= batch_plans.size() || !pst.in_free.empty();
												});
												if (pst.cancel || pst.next_read_bi >= batch_plans.size())
													break;
												bi = pst.next_read_bi++;
												islot = pst.in_free.front();
												pst.in_free.pop_front();
											}

											CudaSubtractParticleParams *h_params = NULL;
											CudaSubtractBodyTransform *h_trans = NULL;
											float *h_in = cudaParticleSubtractGetInputSlot(ctx, islot, &h_params, &h_trans);

											const BatchPlan2D &plan = batch_plans[bi];
											local_valid_ccs.clear();
											std::vector<long int> local_fb;

											for (const auto &run : plan.runs)
											{
												const size_t base_dst = local_valid_ccs.size();
												std::vector<MrcsFastReader::SliceRequest> adj_reqs(run.reqs.size());
												for (size_t k = 0; k < run.reqs.size(); k++)
												{
													adj_reqs[k].slice_idx = run.reqs[k].slice_idx;
													adj_reqs[k].dst_index = base_dst + k;
												}

												const bool ok_r = MrcsFastReader::readSortedStackRaw(
													run.fn_stack, adj_reqs, r_raw_scratch,
													[&](size_t dst_idx, const uint8_t *raw_ptr, const MrcsFastReader::MrcsStackMeta &meta) -> bool
													{
														if (meta.nx != box_s || meta.ny != box_s) return false;
														MrcsFastReader::decodeSlice<float>(
															raw_ptr, in_pix, meta.mode, meta.swap,
															h_in + dst_idx * in_pix);
														return true;
													},
													false, 8ULL << 20, &r_fd_cache);

												if (ok_r)
													local_valid_ccs.insert(local_valid_ccs.end(), run.ccs.begin(), run.ccs.end());
												else
													local_fb.insert(local_fb.end(), run.ccs.begin(), run.ccs.end());
											}

											const int actual_n = static_cast<int>(local_valid_ccs.size());
											if (actual_n > 0)
												fillGpuBatchHostParams(box_s, og_to_slot, local_valid_ccs, dev_all_resident[0], h_params, h_trans);

											{
												std::lock_guard<std::mutex> lk(pst.mtx);
												if (!local_fb.empty())
													pst.reader_fallback_by_bi[bi] = std::move(local_fb);
												if (actual_n == 0)
												{
													pst.in_free.push_back(islot);
													pst.in_ready_by_bi[bi] = -1;
												}
												else
												{
													pst.in_meta[static_cast<size_t>(islot)].n_particles = actual_n;
													pst.in_meta[static_cast<size_t>(islot)].required_class = plan.required_class;
													pst.in_meta[static_cast<size_t>(islot)].ccs = local_valid_ccs;
													pst.in_ready_by_bi[bi] = islot;
												}
											}
											pst.cv_in.notify_all();
										}
									}
									catch (...)
									{
										pst.captureException(std::current_exception());
									}

									{
										std::lock_guard<std::mutex> lk(pst.mtx);
										if (--pst.active_readers <= 0)
											pst.readers_done = true;
									}
									pst.cv_in.notify_all();
								});
							}

							// Stage 3: Async Writer thread (ONLY when !do_ssnr; ZERO CUDA calls!)
							if (!do_ssnr)
							{
								tguard.writer = std::thread([&]()
								{
									try
									{
										while (true)
										{
											int oslot = -1;
											{
												std::unique_lock<std::mutex> lk(pst.mtx);
												pst.cv_out.wait(lk, [&]() { return !pst.out_ready.empty() || pst.compute_done || pst.cancel; });
												if (pst.cancel) break;
												if (pst.out_ready.empty() && pst.compute_done) break;
												oslot = pst.out_ready.front();
												pst.out_ready.pop_front();
											}

											CudaSubtractSliceStats *h_stats = NULL;
											unsigned char *h_out = cudaParticleSubtractGetOutputSlot(ctx, oslot, &h_stats);
											const int n_out = pst.out_meta[static_cast<size_t>(oslot)].n_particles;
											const std::vector<long int> &out_ccs = pst.out_meta[static_cast<size_t>(oslot)].ccs;

											for (int b = 0; b < n_out; b++)
											{
												const long int cc = out_ccs[static_cast<size_t>(b)];
												ParticleTask &t = tasks[cc];
												if (opt_mode == 2)
												{
													if (!std::isfinite(h_stats[b].min_val) || !std::isfinite(h_stats[b].max_val) ||
														!std::isfinite(h_stats[b].sum_val) || !std::isfinite(h_stats[b].sum2_val))
													{
														REPORT_ERROR("RELION_SUBTRACT_OPT=2: NaN/Inf in GPU output stats at cc=" + std::to_string(cc));
													}
												}
												relion_io::MrcsBufferedStackWriter::SliceStats st;
												st.min_val = h_stats[b].min_val;
												st.max_val = h_stats[b].max_val;
												st.sum_val = h_stats[b].sum_val;
												st.sum2_val = h_stats[b].sum2_val;
												const double mean = st.sum_val / out_pix_d;
												double var = st.sum2_val / out_pix_d - mean * mean;
												if (var < 0.0) var = 0.0;
												st.slice_std = std::sqrt(var);

												writer_bank.appendPreconverted(
													t.optics_group, out_B, t.my_pixel_size,
													h_out + static_cast<size_t>(b) * out_slice_bytes,
													st, t.out_fn_img, nr_particles_in_optics_group[t.optics_group]);
											}

											{
												std::lock_guard<std::mutex> lk(pst.mtx);
												pst.out_free.push_back(oslot);
											}
											pst.cv_out.notify_all();
										}
									}
									catch (...)
									{
										pst.captureException(std::current_exception());
									}
								});
							}

							// Stage 2: Main thread (GPU compute driver consuming exact deterministic bi order)
							std::deque<std::pair<int, int>> inflight_out; // (oslot, n_batch)
							long int abort_check_accum = 0;

							while (true)
							{
								int islot = -1;
								bool got_batch = false;
								{
									std::unique_lock<std::mutex> lk(pst.mtx);
									pst.cv_in.wait(lk, [&]() {
										return pst.cancel ||
											pst.in_ready_by_bi.find(pst.next_compute_bi) != pst.in_ready_by_bi.end() ||
											(pst.readers_done && pst.next_compute_bi >= batch_plans.size());
									});
									if (pst.cancel) break;
									auto it = pst.in_ready_by_bi.find(pst.next_compute_bi);
									if (it != pst.in_ready_by_bi.end())
									{
										islot = it->second;
										pst.in_ready_by_bi.erase(it);
										pst.next_compute_bi++;
										got_batch = true;
									}
									else if (pst.readers_done)
									{
										break;
									}
								}
								if (!got_batch || islot < 0)
									continue;

								if (abort_check_accum == 0 || abort_check_accum >= barstep)
								{
									abort_check_accum = 0;
									if (pipeline_control_check_abort_job())
									{
										was_aborted = true;
										pst.requestCancel();
										break;
									}
								}

								const int n_batch = pst.in_meta[static_cast<size_t>(islot)].n_particles;
								const int req_cls = pst.in_meta[static_cast<size_t>(islot)].required_class;

								// Stream class projector into pre-allocated slot 0 if needed (zero cudaMalloc!)
								if (!dev_all_resident[0] && req_cls != loaded_stream_class)
								{
									if (!cudaParticleSubtractUploadProjector(
										    ctx, 0, MULTIDIM_ARRAY(opt.mymodel.PPref[req_cls].data)))
									{
										gpu_runtime_ok = false;
										gpu_err_detail = cudaParticleSubtractGetLastError(ctx);
										pst.requestCancel();
										break;
									}
									loaded_stream_class = req_cls;
								}

								int cur_oslot = 0;
								if (!do_ssnr)
								{
									std::unique_lock<std::mutex> lk(pst.mtx);
									pst.cv_out.wait(lk, [&]() { return !pst.out_free.empty() || pst.cancel; });
									if (pst.cancel) break;
									cur_oslot = pst.out_free.front();
									pst.out_free.pop_front();
									pst.out_meta[static_cast<size_t>(cur_oslot)].n_particles = n_batch;
									pst.out_meta[static_cast<size_t>(cur_oslot)].ccs = pst.in_meta[static_cast<size_t>(islot)].ccs;
								}

								if (!cudaParticleSubtractSubmit(ctx, islot, cur_oslot, n_batch))
								{
									gpu_runtime_ok = false;
									gpu_err_detail = cudaParticleSubtractGetLastError(ctx);
									pst.requestCancel();
									break;
								}

								// WaitH2D waits ONLY on ev_host_h2d[islot] on stream_h2d - frees pinned input
								// slot immediately while stream_compute runs the previous batch!
								if (!cudaParticleSubtractWaitH2D(ctx, islot))
								{
									gpu_runtime_ok = false;
									gpu_err_detail = cudaParticleSubtractGetLastError(ctx);
									pst.requestCancel();
									break;
								}
								{
									std::lock_guard<std::mutex> lk(pst.mtx);
									pst.in_free.push_back(islot);
								}
								pst.cv_in.notify_all();

								if (!do_ssnr)
								{
									inflight_out.emplace_back(cur_oslot, n_batch);
									if (inflight_out.size() >= 2)
									{
										const int done_oslot = inflight_out.front().first;
										const int done_n = inflight_out.front().second;
										inflight_out.pop_front();
										if (!cudaParticleSubtractWaitD2H(ctx, done_oslot))
										{
											gpu_runtime_ok = false;
											gpu_err_detail = cudaParticleSubtractGetLastError(ctx);
											pst.requestCancel();
											break;
										}
										{
											std::lock_guard<std::mutex> lk(pst.mtx);
											pst.out_ready.push_back(done_oslot);
										}
										pst.cv_out.notify_all();
										total_done += static_cast<long int>(done_n);
										abort_check_accum += static_cast<long int>(done_n);
										if (verb > 0 && (total_done - last_progress_reported >= barstep || total_done >= nr_parts))
										{
											progress_bar(total_done);
											last_progress_reported = total_done;
										}
									}
								}
								else
								{
									total_done += static_cast<long int>(n_batch);
									abort_check_accum += static_cast<long int>(n_batch);
									if (verb > 0 && (total_done - last_progress_reported >= barstep || total_done >= nr_parts))
									{
										progress_bar(total_done);
										last_progress_reported = total_done;
									}
								}
							}

							// Drain remaining in-flight output slots to Writer (when not cancelled)
							if (!do_ssnr)
							{
								while (!inflight_out.empty())
								{
									bool is_cancelled = false;
									{
										std::lock_guard<std::mutex> lk(pst.mtx);
										is_cancelled = pst.cancel;
									}
									if (is_cancelled) break;

									const int done_oslot = inflight_out.front().first;
									const int done_n = inflight_out.front().second;
									inflight_out.pop_front();
									if (!cudaParticleSubtractWaitD2H(ctx, done_oslot))
									{
										gpu_runtime_ok = false;
										gpu_err_detail = cudaParticleSubtractGetLastError(ctx);
										pst.requestCancel();
										break;
									}
									{
										std::lock_guard<std::mutex> lk(pst.mtx);
										pst.out_ready.push_back(done_oslot);
									}
									pst.cv_out.notify_all();
									total_done += static_cast<long int>(done_n);
									if (verb > 0 && (total_done - last_progress_reported >= barstep || total_done >= nr_parts))
									{
										progress_bar(total_done);
										last_progress_reported = total_done;
									}
								}
							}

							{
								std::lock_guard<std::mutex> lk(pst.mtx);
								pst.compute_done = true;
							}
							pst.cv_out.notify_all();
							tguard.joinClean();
						}

						if (pst.first_exc)
							std::rethrow_exception(pst.first_exc);
						pst.appendFallbacksInOrder(fallback_ccs);
					}
					else
					{
						// =========================================================
						// S5: Standalone Multi-GPU Subtraction (1 worker per GPU
						// pulling batches from atomic queue, preserving exact order)
						// =========================================================
						struct CompletedGpuBatch
						{
							int n_particles = 0;
							std::vector<long int> ccs;
							std::vector<unsigned char> raw;
							std::vector<CudaSubtractSliceStats> stats;
						};

						const size_t num_gpus = active_ctxs.size();
						std::atomic<size_t> next_bi{0};
						std::atomic<bool> mg_cancel{false};
						std::atomic<bool> mg_aborted{false};
						std::atomic<long int> mg_done_count{0};

						std::mutex mg_mtx;
						std::condition_variable mg_wcv;
						std::map<size_t, CompletedGpuBatch> pending_write;
						size_t next_write_bi = 0;
						bool mg_workers_done = false;
						std::exception_ptr mg_exc = nullptr;
						std::map<size_t, std::vector<long int>> mg_fb_by_bi;
						const size_t max_pending = num_gpus * 2ULL;

						auto mgFail = [&](const std::string &msg, std::exception_ptr ep = nullptr)
						{
							std::lock_guard<std::mutex> lk(mg_mtx);
							if (ep && !mg_exc) mg_exc = ep;
							if (!msg.empty() && gpu_err_detail.empty()) gpu_err_detail = msg;
							if (!msg.empty()) gpu_runtime_ok = false;
							mg_cancel.store(true, std::memory_order_release);
							mg_wcv.notify_all();
						};

						struct MultiGpuThreadGuard
						{
							std::atomic<bool> &cancel;
							std::mutex &m;
							std::condition_variable &cv;
							std::vector<std::thread> workers;
							std::thread writer;
							MultiGpuThreadGuard(std::atomic<bool> &c, std::mutex &m_, std::condition_variable &cv_)
								: cancel(c), m(m_), cv(cv_) {}
							~MultiGpuThreadGuard()
							{
								cancel.store(true, std::memory_order_release);
								{ std::lock_guard<std::mutex> lk(m); }
								cv.notify_all();
								for (auto &th : workers)
									if (th.joinable()) th.join();
								if (writer.joinable()) writer.join();
							}
						} mg_guard(mg_cancel, mg_mtx, mg_wcv);

						// Dedicated Writer thread draining batches in exact bi = 0, 1, 2, ... order
						if (!do_ssnr)
						{
							mg_guard.writer = std::thread([&]()
							{
								try
								{
									while (true)
									{
										CompletedGpuBatch batch;
										{
											std::unique_lock<std::mutex> lk(mg_mtx);
											mg_wcv.wait(lk, [&]() {
												return mg_cancel.load(std::memory_order_acquire) ||
													pending_write.find(next_write_bi) != pending_write.end() ||
													(mg_workers_done && pending_write.empty());
											});
											if (mg_cancel.load(std::memory_order_acquire)) break;
											auto it = pending_write.find(next_write_bi);
											if (it != pending_write.end())
											{
												batch = std::move(it->second);
												pending_write.erase(it);
												next_write_bi++;
											}
											else if (mg_workers_done)
											{
												break;
											}
											else
											{
												continue;
											}
										}
										mg_wcv.notify_all();

										for (int b = 0; b < batch.n_particles; b++)
										{
											const long int cc = batch.ccs[static_cast<size_t>(b)];
											ParticleTask &t = tasks[cc];
											const CudaSubtractSliceStats &gs = batch.stats[static_cast<size_t>(b)];
											if (opt_mode == 2)
											{
												if (!std::isfinite(gs.min_val) || !std::isfinite(gs.max_val) ||
													!std::isfinite(gs.sum_val) || !std::isfinite(gs.sum2_val))
												{
													REPORT_ERROR("RELION_SUBTRACT_OPT=2: NaN/Inf in multi-GPU output stats at cc=" + std::to_string(cc));
												}
											}
											relion_io::MrcsBufferedStackWriter::SliceStats st;
											st.min_val = gs.min_val;
											st.max_val = gs.max_val;
											st.sum_val = gs.sum_val;
											st.sum2_val = gs.sum2_val;
											const double mean = st.sum_val / out_pix_d;
											double var = st.sum2_val / out_pix_d - mean * mean;
											if (var < 0.0) var = 0.0;
											st.slice_std = std::sqrt(var);

											writer_bank.appendPreconverted(
												t.optics_group, out_B, t.my_pixel_size,
												batch.raw.data() + static_cast<size_t>(b) * out_slice_bytes,
												st, t.out_fn_img, nr_particles_in_optics_group[t.optics_group]);
										}

										if (batch.n_particles > 0)
										{
											total_done += static_cast<long int>(batch.n_particles);
											if (verb > 0 && (total_done - last_progress_reported >= barstep || total_done >= nr_parts))
											{
												progress_bar(total_done);
												last_progress_reported = total_done;
											}
										}
									}
								}
								catch (...)
								{
									mgFail("", std::current_exception());
								}
							});
						}

						// Launch 1 worker thread per GPU (all CUDA calls for ctx[g] stay strictly on thread g)
						mg_guard.workers.reserve(num_gpus);
						for (size_t g = 0; g < num_gpus; g++)
						{
							mg_guard.workers.emplace_back([&, g]()
							{
								try
								{
									CudaParticleSubtractContext *g_ctx = active_ctxs[g].get();
									const int g_slots = std::max(2, cudaParticleSubtractGetNumHostSlots(g_ctx));
									const bool g_res = dev_all_resident[g];
									int g_loaded_cls = -1;
									int slot_cursor = 0;

									MrcsFastReader::MrcsFdCache g_fd_cache;
									std::vector<uint8_t> g_raw_scratch;
									std::vector<long int> local_valid_ccs;
									local_valid_ccs.reserve(static_cast<size_t>(batch_cap));

									struct LocalInflight
									{
										size_t bi;
										int oslot;
										int n_particles;
										std::vector<long int> ccs;
									};
									std::deque<LocalInflight> local_inflight;

									auto pushCompleted = [&](size_t c_bi, CompletedGpuBatch &&cb) -> bool
									{
										std::unique_lock<std::mutex> lk(mg_mtx);
										mg_wcv.wait(lk, [&]() {
											return mg_cancel.load(std::memory_order_acquire) ||
												c_bi == next_write_bi ||
												pending_write.size() < max_pending;
										});
										if (mg_cancel.load(std::memory_order_acquire))
											return false;
										pending_write.emplace(c_bi, std::move(cb));
										mg_wcv.notify_all();
										return true;
									};

									auto drainOneInflight = [&]() -> bool
									{
										LocalInflight item = std::move(local_inflight.front());
										local_inflight.pop_front();
										if (!cudaParticleSubtractWaitD2H(g_ctx, item.oslot))
										{
											mgFail(cudaParticleSubtractGetLastError(g_ctx));
											return false;
										}
										CudaSubtractSliceStats *h_stats = NULL;
										unsigned char *h_out = cudaParticleSubtractGetOutputSlot(g_ctx, item.oslot, &h_stats);
										CompletedGpuBatch cb;
										cb.n_particles = item.n_particles;
										cb.ccs = std::move(item.ccs);
										cb.raw.resize(static_cast<size_t>(item.n_particles) * out_slice_bytes);
										std::memcpy(cb.raw.data(), h_out, cb.raw.size());
										cb.stats.assign(h_stats, h_stats + item.n_particles);
										return pushCompleted(item.bi, std::move(cb));
									};

									long int local_abort_accum = 0;
									while (!mg_cancel.load(std::memory_order_acquire))
									{
										if (g == 0 && (local_abort_accum == 0 || local_abort_accum >= barstep))
										{
											local_abort_accum = 0;
											if (pipeline_control_check_abort_job())
											{
												mg_aborted.store(true, std::memory_order_release);
												mg_cancel.store(true, std::memory_order_release);
												mg_wcv.notify_all();
												break;
											}
										}

										const size_t bi = next_bi.fetch_add(1, std::memory_order_relaxed);
										if (bi >= batch_plans.size())
											break;

										const int cur_slot = slot_cursor;

										CudaSubtractParticleParams *h_params = NULL;
										CudaSubtractBodyTransform *h_trans = NULL;
										float *h_in = cudaParticleSubtractGetInputSlot(g_ctx, cur_slot, &h_params, &h_trans);

										const BatchPlan2D &plan = batch_plans[bi];
										local_valid_ccs.clear();
										std::vector<long int> local_fb;

										for (const auto &run : plan.runs)
										{
											const size_t base_dst = local_valid_ccs.size();
											std::vector<MrcsFastReader::SliceRequest> adj_reqs(run.reqs.size());
											for (size_t k = 0; k < run.reqs.size(); k++)
											{
												adj_reqs[k].slice_idx = run.reqs[k].slice_idx;
												adj_reqs[k].dst_index = base_dst + k;
											}
											const bool ok_r = MrcsFastReader::readSortedStackRaw(
												run.fn_stack, adj_reqs, g_raw_scratch,
												[&](size_t dst_idx, const uint8_t *raw_ptr, const MrcsFastReader::MrcsStackMeta &meta) -> bool
												{
													if (meta.nx != box_s || meta.ny != box_s) return false;
													MrcsFastReader::decodeSlice<float>(
														raw_ptr, in_pix, meta.mode, meta.swap,
														h_in + dst_idx * in_pix);
													return true;
												},
												false, 8ULL << 20, &g_fd_cache);
											if (ok_r)
												local_valid_ccs.insert(local_valid_ccs.end(), run.ccs.begin(), run.ccs.end());
											else
												local_fb.insert(local_fb.end(), run.ccs.begin(), run.ccs.end());
										}

										if (!local_fb.empty())
										{
											std::lock_guard<std::mutex> lk(mg_mtx);
											mg_fb_by_bi[bi] = std::move(local_fb);
										}

										const int actual_n = static_cast<int>(local_valid_ccs.size());
										if (actual_n == 0)
										{
											if (!do_ssnr)
											{
												// Drain any earlier inflight batches owned by this worker before pushing bi
												// so next_write_bi cannot be stranded behind a full pending_write map.
												bool drain_ok = true;
												while (!local_inflight.empty())
												{
													if (!drainOneInflight()) { drain_ok = false; break; }
												}
												if (!drain_ok)
													break;
												CompletedGpuBatch empty_cb;
												if (!pushCompleted(bi, std::move(empty_cb)))
													break;
											}
											continue;
										}

										slot_cursor = (slot_cursor + 1) % g_slots;

										fillGpuBatchHostParams(box_s, og_to_slot, local_valid_ccs, g_res, h_params, h_trans);

										if (!g_res && plan.required_class != g_loaded_cls)
										{
											if (!cudaParticleSubtractUploadProjector(
												    g_ctx, 0, MULTIDIM_ARRAY(opt.mymodel.PPref[plan.required_class].data)))
											{
												mgFail(cudaParticleSubtractGetLastError(g_ctx));
												break;
											}
											g_loaded_cls = plan.required_class;
										}

										if (!cudaParticleSubtractSubmit(g_ctx, cur_slot, cur_slot, actual_n) ||
											!cudaParticleSubtractWaitH2D(g_ctx, cur_slot))
										{
											mgFail(cudaParticleSubtractGetLastError(g_ctx));
											break;
										}

										local_abort_accum += static_cast<long int>(actual_n);

										if (!do_ssnr)
										{
											LocalInflight inf;
											inf.bi = bi;
											inf.oslot = cur_slot;
											inf.n_particles = actual_n;
											inf.ccs = local_valid_ccs;
											local_inflight.push_back(std::move(inf));
											if (local_inflight.size() >= 2)
											{
												if (!drainOneInflight())
													break;
											}
										}
										else
										{
											const long int cur_d = mg_done_count.fetch_add(actual_n, std::memory_order_relaxed) + actual_n;
											if (g == 0 && verb > 0 && (cur_d - last_progress_reported >= barstep || cur_d >= nr_parts))
											{
												progress_bar(cur_d);
												last_progress_reported = cur_d;
											}
										}
									}

									if (!do_ssnr)
									{
										while (!local_inflight.empty() && !mg_cancel.load(std::memory_order_acquire))
										{
											if (!drainOneInflight())
												break;
										}
									}
								}
								catch (...)
								{
									mgFail("", std::current_exception());
								}
							});
						}

						// Join all GPU worker threads first, then notify Writer to finish draining
						for (auto &th : mg_guard.workers)
							if (th.joinable()) th.join();
						{
							std::lock_guard<std::mutex> lk(mg_mtx);
							mg_workers_done = true;
						}
						mg_wcv.notify_all();
						if (mg_guard.writer.joinable()) mg_guard.writer.join();

						if (do_ssnr)
							total_done = mg_done_count.load(std::memory_order_relaxed);
						if (mg_aborted.load(std::memory_order_acquire))
							was_aborted = true;
						if (mg_exc)
							std::rethrow_exception(mg_exc);
						for (const auto &fkv : mg_fb_by_bi)
							fallback_ccs.insert(fallback_ccs.end(), fkv.second.begin(), fkv.second.end());
					}
				}

				if (!gpu_runtime_ok && !was_aborted)
				{
					if (!gpu_err_detail.empty())
						REPORT_ERROR(gpu_err_detail);
					else
						REPORT_ERROR("CUDA runtime error during GPU particle subtraction.");
				}

				if (!was_aborted)
				{
					if (do_ssnr)
					{
						const int spec_sz = opt.mymodel.ori_size / 2 + 1;
						std::vector<double> gpu_S2(static_cast<size_t>(spec_sz), 0.0);
						std::vector<double> gpu_N2(static_cast<size_t>(spec_sz), 0.0);
						std::vector<double> gpu_cnt(static_cast<size_t>(spec_sz), 0.0);
						for (size_t g = 0; g < active_ctxs.size(); g++)
						{
							std::fill(gpu_S2.begin(), gpu_S2.end(), 0.0);
							std::fill(gpu_N2.begin(), gpu_N2.end(), 0.0);
							std::fill(gpu_cnt.begin(), gpu_cnt.end(), 0.0);
							if (!cudaParticleSubtractDownloadSSNR(active_ctxs[g].get(), gpu_S2.data(), gpu_N2.data(), gpu_cnt.data(), spec_sz))
								REPORT_ERROR("Failed to download GPU SSNR accumulators.");
							for (int s = 0; s < spec_sz; s++)
							{
								sum_S2(s) += static_cast<RFLOAT>(gpu_S2[s]);
								sum_N2(s) += static_cast<RFLOAT>(gpu_N2[s]);
								sum_count(s) += static_cast<RFLOAT>(gpu_cnt[s]);
							}
						}
					}
					else
					{
						for (size_t g = 0; g < active_ctxs.size(); g++)
						{
							if (!cudaParticleSubtractSyncStream(active_ctxs[g].get()))
								REPORT_ERROR("CUDA stream synchronization failed.");
						}
					}
				}

				// Destroy GPU contexts cleanly BEFORE running any CPU fallback or aborting
				active_ctxs.clear();
				gpu_handled = true;

				if (!was_aborted && !fallback_ccs.empty())
					runCpu2DSubset(fallback_ccs);
			}
		}
	}
#endif

	// =========================================================================
	// PATH C: Multi-threaded CPU (--j) 2D Subtraction (default / fallback)
	// =========================================================================
	if (!gpu_handled && !was_aborted)
	{
		std::vector<long int> all_ccs(static_cast<size_t>(nr_parts));
		for (long int cc = 0; cc < nr_parts; cc++)
			all_ccs[cc] = cc;
		runCpu2DSubset(all_ccs);
	}

	if (was_aborted)
	{
		writer_bank.abortAll();
		abortJobCleanly();
	}

	// Finalize all open contiguous .mrcs writers (flush + header patch + close(fd)==0 check)
	// BEFORE populating MDimg_out / writing any STAR files!
	if (!do_ssnr)
	{
		writer_bank.finalizeAll();

		// Serially populate MDimg_out in exact original cc = 0..nr_parts-1 order
		// (preserves exact stock particles_subtracted.star ordering in BOTH MPI and standalone non-MPI!)
		MDimg_out.reserve(static_cast<size_t>(nr_parts));
		for (long int cc = 0; cc < nr_parts; cc++)
		{
			const ParticleTask &t = tasks[cc];
			const long int part_id = t.part_id;
			if (t.update_angles)
			{
				opt.mydata.MDimg.setValue(EMDL_ORIENT_ROT, t.out_rot, part_id);
				opt.mydata.MDimg.setValue(EMDL_ORIENT_TILT, t.out_tilt, part_id);
				opt.mydata.MDimg.setValue(EMDL_ORIENT_PSI, t.out_psi, part_id);
			}
			if (t.update_offsets)
			{
				opt.mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, t.out_off_x_ang, part_id);
				opt.mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, t.out_off_y_ang, part_id);
			}
			opt.mydata.MDimg.setValue(EMDL_IMAGE_NAME, t.out_fn_img, part_id);
			opt.mydata.MDimg.setValue(EMDL_IMAGE_ORI_NAME, t.fn_orig, part_id);
			opt.mydata.MDimg.setValue(EMDL_IMAGE_ID, part_id, part_id);
			MDimg_out.addObject();
			MDimg_out.setObject(opt.mydata.MDimg.getObject(part_id));
		}
	}

	if (verb > 0) progress_bar(nr_parts);
}

void ParticleSubtractor::saveStarFile(int myrank)
{
	if (do_ssnr)
	{
		// Only leader writes out the STAR file
		if (myrank == 0)
		{
			MetaDataTable MD;
			for (int ires = 0; ires < XSIZE(sum_S2); ires++)
			{
				MD.addObject();
				MD.setValue(EMDL_SPECTRAL_IDX, ires);
				MD.setValue(EMDL_RESOLUTION, opt.mymodel.getResolution(ires));
				MD.setValue(EMDL_RESOLUTION_ANGSTROM, opt.mymodel.getResolutionAngstrom(ires));
				MD.setValue(EMDL_MLMODEL_SSNR_REF, sum_S2(ires) / sum_N2(ires));
				MD.setValue(EMDL_MLMODEL_TAU2_REF, sum_S2(ires) / sum_count(ires));
				MD.setValue(EMDL_MLMODEL_SIGMA2_NOISE, sum_N2(ires) / sum_count(ires));
			}
			std::cout << " Writing out STAR file with spectral SNR in: " << fn_out << "spectral_snr.star" << " ..." << std::endl;
			MD.write(fn_out + "spectral_snr.star");
		}
	}
	else
	{
		// Reset image size in optics table, if the images were rewindowed in a different box
		if (boxsize > 0)
		{
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(opt.mydata.obsModel.opticsMdt)
			{
				opt.mydata.obsModel.opticsMdt.setValue(EMDL_IMAGE_SIZE, boxsize);
			}
		}

		// Remove origin prior columns if present, as we have re-centered.
		if (do_center || opt.fn_body_masks != "None")
		{
			if (MDimg_out.containsLabel(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM))
			{
				MDimg_out.deactivateLabel(EMDL_ORIENT_ORIGIN_X_PRIOR_ANGSTROM);
			}
			if (MDimg_out.containsLabel(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM))
			{
				MDimg_out.deactivateLabel(EMDL_ORIENT_ORIGIN_Y_PRIOR_ANGSTROM);
			}
		}

		FileName fn_star;
		if (size <= 1)
		{
			MDimg_out.sort(EMDL_IMAGE_ID);
			MDimg_out.deactivateLabel(EMDL_IMAGE_ID);
			fn_star = fn_out + "particles_subtracted.star";
			opt.mydata.obsModel.save(MDimg_out, fn_star);
			if (verb > 0)
			{
				std::cout << " + Saved STAR file with " << MDimg_out.numberOfObjects()
				          << " subtracted particles in " << fn_star << std::endl;
			}
		}
		else
		{
			fn_star = fn_out + "Particles/subtracted_rank" + integerToString(myrank) + "star";
			opt.mydata.obsModel.save(MDimg_out, fn_star);
		}
	}

#ifdef DEBUG
	std::cout << "myrank = " << myrank << " size = " << size << std::endl;
#endif
}

void ParticleSubtractor::combineStarFile(int myrank)
{
	if (do_ssnr) return;

	if (myrank != 0) REPORT_ERROR("BUG: this function should only be called by leader!");

	// Standalone / single-rank already wrote particles_subtracted.star directly in saveStarFile()
	if (size <= 1) return;

	MDimg_out.reserve(static_cast<size_t>(opt.mydata.numberOfParticles()));
	MetaDataTable MD;
	for (int i = 1; i < size; i++)
	{
		FileName fn_star = fn_out + "Particles/subtracted_rank" + integerToString(i) + "star";
		MD.read(fn_star, "particles");
		MDimg_out.append(MD);
	}

	MDimg_out.sort(EMDL_IMAGE_ID);
	MDimg_out.deactivateLabel(EMDL_IMAGE_ID);
	opt.mydata.obsModel.save(MDimg_out, fn_out + "particles_subtracted.star");

	std::cout << " + Saved STAR file with " << MDimg_out.numberOfObjects()
	          << " subtracted particles in " << fn_out << "particles_subtracted.star" << std::endl;
}

FileName ParticleSubtractor::getParticleName(long int imgno, int myrank, int optics_group)
{
	if (imgno_to_filename.find(imgno) != imgno_to_filename.end())
		return imgno_to_filename[imgno];

	if (optics_group == -1)
	{
		std::cerr << "rank = " << rank << " imgno = " << imgno << std::endl;
		REPORT_ERROR("Logic error: optics group must be specified to register a new entry");
	}

	nr_particles_in_optics_group[optics_group]++;

	// Now write out the image
	FileName fn_img;
	FileName fn_stack = fn_out + "Particles/subtracted";
	if (size > 1)
		fn_stack += "_rank" + integerToString(myrank + 1);

	if (opt.mymodel.data_dim == 3)
	{
		fn_img.compose(fn_stack, imgno + 1, "mrc");
	}
	else
	{
		fn_img.compose(nr_particles_in_optics_group[optics_group], fn_stack + "_opticsgroup" + integerToString(optics_group + 1) + ".mrcs");
	}

	imgno_to_filename[imgno] = fn_img;
#ifdef DEBUG
	std::cout << "rank = " << rank << " imgno = " << imgno << " fn_img = " << fn_img << std::endl;
#endif
	return fn_img;
}

void ParticleSubtractor::subtractOneParticle(long int part_id, long int imgno, long int counter)
{
	// Kept for backward API compatibility; run() uses batched CPU (--j) / GPU (--gpu) paths.
	Image<RFLOAT> img;
	int optics_group = opt.mydata.getOpticsGroup(part_id);
	img.read(opt.mydata.particles[part_id].name);
	img().setXmippOrigin();

	int my_subset = (rank % 2 == 1) ? 1 : 2;
	if (opt.do_split_random_halves && my_subset != opt.mydata.getRandomSubset(part_id))
	{
		std::cerr << " rank= " << rank << " part_id= " << part_id << " opt.mydata.getRandomSubset(part_id)= " << opt.mydata.getRandomSubset(part_id) << std::endl;
		REPORT_ERROR("BUG:: gold-standard separation of halves is broken!");
	}

	RFLOAT my_pixel_size = opt.mydata.getImagePixelSize(part_id);
	RFLOAT remap_image_sizes = (opt.mymodel.ori_size * opt.mymodel.pixel_size) / (XSIZE(img()) * my_pixel_size);
	Matrix1D<RFLOAT> my_old_offset(3), my_residual_offset(3), centering_offset(3);
	Matrix2D<RFLOAT> Aori;
	RFLOAT rot, tilt, psi, mynorm;
	int myclass = 0;
	if (!ignore_class && opt.mydata.MDimg.containsLabel(EMDL_PARTICLE_CLASS))
	{
		opt.mydata.MDimg.getValue(EMDL_PARTICLE_CLASS, myclass, part_id);
		if (myclass < 1 || myclass > opt.mymodel.nr_classes)
		{
			std::cerr << "A particle belongs to class " << myclass << " while the number of classes in the optimiser.star is only " << opt.mymodel.nr_classes << "." << std::endl;
			REPORT_ERROR("Tried to subtract a non-existing class from a particle. If you have performed non-alignment Class3D after Refine3D and want to subtract a map from the Refine3D job, use the --ignore_class option.");
		}
		myclass--;
	}
	opt.mydata.MDimg.getValue(EMDL_ORIENT_ROT, rot, part_id);
	opt.mydata.MDimg.getValue(EMDL_ORIENT_TILT, tilt, part_id);
	opt.mydata.MDimg.getValue(EMDL_ORIENT_PSI, psi, part_id);
	opt.mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, XX(my_old_offset), part_id);
	opt.mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, YY(my_old_offset), part_id);
	if (opt.mymodel.data_dim == 3) opt.mydata.MDimg.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, ZZ(my_old_offset), part_id);
	my_old_offset /= my_pixel_size;

	if (!opt.mydata.MDimg.getValue(EMDL_IMAGE_NORM_CORRECTION, mynorm, part_id)) mynorm = 1.;
	if (opt.do_norm_correction) img() *= opt.mymodel.avg_norm_correction / mynorm;

	Matrix1D<RFLOAT> my_projected_com(3), my_refined_ibody_offset(3);
	if (opt.fn_body_masks != "None")
	{
		Euler_angles2matrix(rot, tilt, psi, Aori, false);
		my_projected_com = Aori * opt.mymodel.com_bodies[subtract_body];

		my_old_offset -= my_projected_com;
		my_residual_offset = my_old_offset;
		my_old_offset.selfROUND();
		selfTranslate(img(), my_old_offset, WRAP);
		my_residual_offset -= my_old_offset;
	}

	MultidimArray<Complex> Faux;
	MultidimArray<RFLOAT> Fctf;
	FourierTransformer transformer;
	transformer.setReal(img());
	transformer.FourierTransform();
	MultidimArray<Complex> &Fimg = transformer.getFourierReference();
	Fctf.resize(Fimg);
	bool ctf_premultiplied = opt.mydata.obsModel.getCtfPremultiplied(optics_group);

	if (opt.do_ctf_correction)
	{
		if (opt.mymodel.data_dim == 3)
		{
			if (!ctf_premultiplied)
				REPORT_ERROR("3D data must be ctf_premultiplied for CTF correction.");

			Image<RFLOAT> Ictf;
			FileName fn_ctf;
			opt.mydata.MDimg.getValue(EMDL_CTF_IMAGE, fn_ctf, part_id);
			Ictf.read(fn_ctf);

			if (XSIZE(Ictf()) == YSIZE(Ictf()))
			{
				Ictf().setXmippOrigin();
				FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
				{
					DIRECT_A3D_ELEM(Fctf, k, i, j) = A3D_ELEM(Ictf(), -kp, -ip, -jp);
				}
			}
			else if (XSIZE(Ictf()) == YSIZE(Ictf()) / 2 + 1)
			{
				if (ZSIZE(Ictf()) == YSIZE(Ictf()))
				{
					windowFourierTransform(Ictf(), Fctf, YSIZE(Fctf));
				}
				else if (ZSIZE(Ictf()) == YSIZE(Ictf()) * 2)
				{
					MultidimArray<RFLOAT> &Mctf = Ictf();
					long int max_r2 = (XSIZE(Mctf) - 1) * (XSIZE(Mctf) - 1);

					FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
					{
						if (kp * kp + ip * ip + jp * jp <= max_r2)
						{
							FFTW_ELEM(Fctf, kp, ip, jp) = DIRECT_A3D_ELEM(Mctf, ((kp < 0) ? (kp + YSIZE(Mctf)) : (kp)),
								((ip < 0) ? (ip + YSIZE(Mctf)) : (ip)), jp);
						}
					}
				}
				else
				{
					REPORT_ERROR("3D CTF volume in FFTW format must cointain CTF or CTF and MULTI concatenated along Z !");
				}
			}
			else
			{
				REPORT_ERROR("3D CTF volume must be either cubical or adhere to FFTW format!");
			}
		}
		else
		{
			CTF ctf;
			ctf.readByGroup(opt.mydata.MDimg, &opt.mydata.obsModel, part_id);
			ctf.getFftwImage(Fctf, XSIZE(img()), YSIZE(img()), my_pixel_size,
					opt.ctf_phase_flipped, false, opt.intact_ctf_first_peak, true);

			if (ctf_premultiplied)
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fctf)
					(DIRECT_MULTIDIM_ELEM(Fctf, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n));
		}
	}
	else
	{
		Fctf.initConstant(1.);
	}

	MultidimArray<Complex> Fsubtract;
	Fsubtract.initZeros(Fimg);

	if (opt.fn_body_masks != "None")
	{
		Matrix2D<RFLOAT> Aresi_subtract;
		for (int obody = 0; obody < opt.mymodel.nr_bodies; obody++)
		{
			Matrix1D<RFLOAT> body_offset(3);
			RFLOAT body_rot, body_tilt, body_psi;
			opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_ROT, body_rot, part_id);
			opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_TILT, body_tilt, part_id);
			opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_PSI,  body_psi, part_id);
			opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, XX(body_offset), part_id);
			opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, YY(body_offset), part_id);
			if (opt.mymodel.data_dim == 3)
				opt.mydata.MDbodies[obody].getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, ZZ(body_offset), part_id);
			body_offset /= my_pixel_size;

			Matrix2D<RFLOAT> Aresi, Abody;
			Euler_angles2matrix(body_rot, body_tilt, body_psi, Aresi, false);
			if (obody == subtract_body) Aresi_subtract = Aresi;
			Abody = Aori * (opt.mymodel.orient_bodies[obody]).transpose() * A_rot90 * Aresi * opt.mymodel.orient_bodies[obody];
			Abody = opt.mydata.obsModel.applyAnisoMag(Abody, optics_group);
			Abody = opt.mydata.obsModel.applyScaleDifference(Abody, optics_group, opt.mymodel.ori_size, opt.mymodel.pixel_size);

			int oobody = DIRECT_A2D_ELEM(opt.mymodel.pointer_body_overlap, subtract_body, obody);
			Matrix1D<RFLOAT> other_projected_com = Aori * (opt.mymodel.com_bodies[obody]);
			other_projected_com -= body_offset;
			other_projected_com -= my_projected_com;

			Projector &proj = opt.mymodel.PPref[oobody];
			if (proj.ref_dim == 3 && proj.data_dim == 2 && proj.interpolator == TRILINEAR)
			{
				proj.projectAndPhaseShiftAdd(Fsubtract, Abody, (RFLOAT)XSIZE(img()),
						XX(other_projected_com), YY(other_projected_com));
			}
			else
			{
				MultidimArray<Complex> FTo;
				FTo.initZeros(Fimg);
				proj.get2DFourierTransform(FTo, Abody);
				shiftImageInFourierTransform(FTo, Faux, (RFLOAT)XSIZE(img()),
						XX(other_projected_com), YY(other_projected_com), ZZ(other_projected_com));
				Fsubtract += Faux;
			}
		}

		Matrix2D<RFLOAT> Abody;
		Abody = Aori * (opt.mymodel.orient_bodies[subtract_body]).transpose() * A_rot90 * Aresi_subtract * opt.mymodel.orient_bodies[subtract_body];
		Euler_matrix2angles(Abody, rot, tilt, psi);

		opt.mydata.MDimg.setValue(EMDL_ORIENT_ROT, rot, part_id);
		opt.mydata.MDimg.setValue(EMDL_ORIENT_TILT, tilt, part_id);
		opt.mydata.MDimg.setValue(EMDL_ORIENT_PSI, psi, part_id);

		opt.mydata.MDbodies[subtract_body].getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, XX(my_refined_ibody_offset), part_id);
		opt.mydata.MDbodies[subtract_body].getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, YY(my_refined_ibody_offset), part_id);
		if (opt.mymodel.data_dim == 3)
			opt.mydata.MDbodies[subtract_body].getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, ZZ(my_refined_ibody_offset), part_id);
		my_refined_ibody_offset /= my_pixel_size;

		my_residual_offset += my_refined_ibody_offset;
		my_residual_offset += Abody * (opt.mymodel.com_bodies[subtract_body] - new_center * opt.mymodel.pixel_size / my_pixel_size);
	}
	else
	{
		Matrix2D<RFLOAT> A3D_pure_rot, A3D;
		Euler_angles2matrix(rot, tilt, psi, A3D_pure_rot);
		A3D = opt.mydata.obsModel.applyAnisoMag(A3D_pure_rot, optics_group);
		A3D = opt.mydata.obsModel.applyScaleDifference(A3D, optics_group, opt.mymodel.ori_size, opt.mymodel.pixel_size);

		Projector &proj = opt.mymodel.PPref[myclass];
		if (proj.ref_dim == 3 && proj.data_dim == 2 && proj.interpolator == TRILINEAR)
		{
			proj.projectAndPhaseShiftAdd(Fsubtract, A3D, (RFLOAT)XSIZE(img()),
					-XX(my_old_offset), -YY(my_old_offset));
		}
		else
		{
			proj.get2DFourierTransform(Fsubtract, A3D);
			shiftImageInFourierTransform(Fsubtract, Fsubtract, (RFLOAT)XSIZE(img()),
					-XX(my_old_offset), -YY(my_old_offset), -ZZ(my_old_offset));
		}

		if (do_center)
		{
			my_residual_offset = my_old_offset - A3D_pure_rot * (new_center * opt.mymodel.pixel_size / my_pixel_size);
		}
	}

	if (opt.do_ctf_correction)
	{
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsubtract)
			DIRECT_MULTIDIM_ELEM(Fsubtract, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);

		opt.mydata.obsModel.demodulatePhase(optics_group, Fsubtract, true);
		opt.mydata.obsModel.divideByMtf(optics_group, Fsubtract, true);
	}

	if (opt.do_scale_correction)
	{
		int group_id = opt.mydata.getGroupId(part_id);
		RFLOAT myscale = opt.mymodel.scale_correction[group_id];
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Fsubtract)
			DIRECT_MULTIDIM_ELEM(Fsubtract, n) *= myscale;
	}

	// Fuse both CenterFFTbySign passes into subtraction: (-1)^(k+i+j)
	const long int fz = ZSIZE(Fimg), fy = YSIZE(Fimg), fx = XSIZE(Fimg);
	for (long int k = 0; k < fz; k++)
	{
		for (long int i = 0; i < fy; i++)
		{
			Complex *fi_row = &DIRECT_A3D_ELEM(Fimg, k, i, 0);
			const Complex *fs_row = &DIRECT_A3D_ELEM(Fsubtract, k, i, 0);
			const bool ki_odd = ((k ^ i) & 1) != 0;
			for (long int j = 0; j < fx; j++)
			{
				const RFLOAT sgn = (ki_odd ^ ((j & 1) != 0)) ? (RFLOAT)-1.0 : (RFLOAT)1.0;
				fi_row[j].real -= sgn * fs_row[j].real;
				fi_row[j].imag -= sgn * fs_row[j].imag;
			}
		}
	}

	if (do_ssnr)
	{
		FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fimg)
		{
			long int idx = ROUND(sqrt(kp * kp + ip * ip + jp * jp));
			int idx_remapped = ROUND(remap_image_sizes * idx);
			if (idx_remapped < opt.mymodel.ori_size / 2 + 1)
			{
				RFLOAT S2 = norm(dAkij(Fsubtract, k, i, j));
				RFLOAT N2 = norm(dAkij(Fimg, k, i, j));
				sum_S2(idx_remapped) += S2 / 2.;
				sum_N2(idx_remapped) += N2 / 2.;
				sum_count(idx_remapped) += 1.;
			}
		}
	}
	else
	{
		transformer.inverseFourierTransform();

		if (do_center || opt.fn_body_masks != "None")
		{
			centering_offset = my_residual_offset;
			centering_offset.selfROUND();
			my_residual_offset -= centering_offset;
			selfTranslate(img(), centering_offset, WRAP);

			opt.mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, my_pixel_size * XX(my_residual_offset), part_id);
			opt.mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, my_pixel_size * YY(my_residual_offset), part_id);
			if (opt.mymodel.data_dim == 3)
				opt.mydata.MDimg.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, my_pixel_size * ZZ(my_residual_offset), part_id);
		}

		if (boxsize > 0)
		{
			if (img().getDim() == 2)
			{
				img().window(FIRST_XMIPP_INDEX(boxsize), FIRST_XMIPP_INDEX(boxsize),
						   LAST_XMIPP_INDEX(boxsize),  LAST_XMIPP_INDEX(boxsize));
			}
			else if (img().getDim() == 3)
			{
				img().window(FIRST_XMIPP_INDEX(boxsize), FIRST_XMIPP_INDEX(boxsize), FIRST_XMIPP_INDEX(boxsize),
						   LAST_XMIPP_INDEX(boxsize),  LAST_XMIPP_INDEX(boxsize),  LAST_XMIPP_INDEX(boxsize));
			}
		}

		FileName fn_img = getParticleName(counter, rank, optics_group);
		opt.mydata.MDimg.setValue(EMDL_IMAGE_NAME, fn_img, part_id);
		opt.mydata.MDimg.setValue(EMDL_IMAGE_ORI_NAME, opt.mydata.particles[part_id].name, part_id);
		opt.mydata.MDimg.setValue(EMDL_IMAGE_ID, part_id, part_id);
		MDimg_out.addObject();
		MDimg_out.setObject(opt.mydata.MDimg.getObject(part_id));

		img.setSamplingRateInHeader(my_pixel_size);
		if (opt.mymodel.data_dim == 3)
		{
			img.write(fn_img, -1, false, WRITE_OVERWRITE, write_float16 ? Float16 : Float);
		}
		else
		{
			// Fix stock dead-code bug: getParticleName() incremented nr_particles_in_optics_group to 1 on first slice!
			if (nr_particles_in_optics_group[optics_group] == 1)
				img.write(fn_img, -1, false, WRITE_OVERWRITE, write_float16 ? Float16 : Float);
			else
				img.write(fn_img, -1, false, WRITE_APPEND, write_float16 ? Float16 : Float);
		}
	}
}
