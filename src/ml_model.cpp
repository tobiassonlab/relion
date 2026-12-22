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
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#include "src/ml_model.h"
#include "src/cpu_skip_align_kernels.h"
#include "src/pool_prefetch.h"
#include <cmath>
#include <cstdlib>
#include "src/i49_writer.h"
#include <atomic>
#include <cstring>
#include <exception>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif

// SPA-4: Multi-Body M-step & setup pipelining toggle:
//   0 = synchronous stock execution (forced when RELION_STOCK_PARITY=1)
//   1 = overlapped CPU/GPU/MPI Multi-Body pipelining (default)
//   2 = live self-check vs synchronous execution (fails loudly on mismatch)
static int multibodyMstepPipeMode()
{
	static const int mode = []() -> int {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		if (sp != NULL && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;
		const char *e = std::getenv("RELION_MULTIBODY_MSTEP_PIPE");
		if (e == NULL || e[0] == '\0')
			return 1;
		const int v = std::atoi(e);
		return v < 0 ? 0 : (v > 2 ? 2 : v);
	}();
	return mode;
}

// I67 (adapted from genisvalentin/relion): fused 3D mask * reference + translation in one OpenMP pass,
// avoiding the intermediate 3D volume and single-threaded applyGeometry.
// RELION_I67_REFPREP: unset/1 = on, 0 = stock, 2 = run both and compare bitwise.
static int i67Mode()
{
	static const int m = [] { const char *e = std::getenv("RELION_I67_REFPREP"); return (e != NULL && *e) ? std::atoi(e) : 1; }();
	return m;
}

static void i67MaskTranslate(const MultidimArray<RFLOAT> &V1ref, const MultidimArray<RFLOAT> &V1mask,
                             const Matrix1D<RFLOAT> &shift, MultidimArray<RFLOAT> &V2, int nr_threads)
{
	if (!V1ref.sameShape(V1mask) || V1ref.getDim() != 3)
		REPORT_ERROR("I67: reference and body mask differ in shape, or are not 3D");
	Matrix2D<RFLOAT> A;
	translation3DMatrix(shift, A);
	V2.reshape(V1ref);
	V2.xinit = V1ref.xinit; V2.yinit = V1ref.yinit; V2.zinit = V1ref.zinit;
	const bool use_omp = (nr_threads > 1)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	if (A.isIdentity())
	{
		const long int nsz = (long int)MULTIDIM_SIZE(V1ref);
		#pragma omp parallel for num_threads(nr_threads) schedule(static) if(use_omp)
		for (long int n = 0; n < nsz; n++)
			DIRECT_MULTIDIM_ELEM(V2, n) = DIRECT_MULTIDIM_ELEM(V1ref, n) * DIRECT_MULTIDIM_ELEM(V1mask, n);
		return;
	}
	// Exact pure-integer 3D translation fast path (matches Neon's applyGeometry in transformations.h:296)
	if (std::isfinite((double)A(0, 3)) && std::trunc((double)A(0, 3)) == (double)A(0, 3) && std::fabs((double)A(0, 3)) < 1e15 &&
	    std::isfinite((double)A(1, 3)) && std::trunc((double)A(1, 3)) == (double)A(1, 3) && std::fabs((double)A(1, 3)) < 1e15 &&
	    std::isfinite((double)A(2, 3)) && std::trunc((double)A(2, 3)) == (double)A(2, 3) && std::fabs((double)A(2, 3)) < 1e15)
	{
		const long long dx = -(long long)A(0, 3);
		const long long dy = -(long long)A(1, 3);
		const long long dz = -(long long)A(2, 3);
		const long long xdim = (long long)V2.xdim;
		const long long ydim = (long long)V2.ydim;
		const long long zdim = (long long)V2.zdim;
		const long long j_begin = std::max(0LL, std::min(xdim, -dx));
		const long long j_end   = std::max(0LL, std::min(xdim, xdim - dx));
		const long long copy_len = (j_end > j_begin) ? (j_end - j_begin) : 0LL;
		#pragma omp parallel for num_threads(nr_threads) schedule(static) if(use_omp)
		for (long long k = 0; k < zdim; k++)
		{
			const long long o1 = k + dz;
			if (o1 < 0 || o1 >= zdim || copy_len == 0)
			{
				std::fill_n(&DIRECT_A3D_ELEM(V2, k, 0, 0), (size_t)(ydim * xdim), (RFLOAT)0);
				continue;
			}
			for (long long i = 0; i < ydim; i++)
			{
				RFLOAT *dst_row = &DIRECT_A3D_ELEM(V2, k, i, 0);
				const long long n1 = i + dy;
				if (n1 < 0 || n1 >= ydim)
				{
					std::fill_n(dst_row, (size_t)xdim, (RFLOAT)0);
					continue;
				}
				if (j_begin > 0)
					std::fill_n(dst_row, (size_t)j_begin, (RFLOAT)0);
				const RFLOAT *ref_row = &DIRECT_A3D_ELEM(V1ref, o1, n1, j_begin + dx);
				const RFLOAT *msk_row = &DIRECT_A3D_ELEM(V1mask, o1, n1, j_begin + dx);
				for (long long c = 0; c < copy_len; c++)
					dst_row[j_begin + c] = ref_row[c] * msk_row[c];
				if (j_end < xdim)
					std::fill_n(dst_row + j_end, (size_t)(xdim - j_end), (RFLOAT)0);
			}
		}
		return;
	}
	const Matrix2D<RFLOAT> Aref = A.inv();
	const int cen_z = (int)(V2.zdim / 2), cen_y = (int)(V2.ydim / 2), cen_x = (int)(V2.xdim / 2);
	const int cen_zp = (int)(V1ref.zdim / 2), cen_yp = (int)(V1ref.ydim / 2), cen_xp = (int)(V1ref.xdim / 2);
	const RFLOAT minxp = -cen_xp, minyp = -cen_yp, minzp = -cen_zp;
	const RFLOAT maxxp = V1ref.xdim - cen_xp - 1, maxyp = V1ref.ydim - cen_yp - 1, maxzp = V1ref.zdim - cen_zp - 1;
	#define I67_V1(o, n, m) (DIRECT_A3D_ELEM(V1ref, o, n, m) * DIRECT_A3D_ELEM(V1mask, o, n, m))
	#pragma omp parallel for num_threads(nr_threads) schedule(static) if(use_omp)
	for (int k = 0; k < (int)V2.zdim; k++)
		for (int i = 0; i < (int)V2.ydim; i++)
		{
			int m1, n1, o1, m2, n2, o2;
			RFLOAT x, y, z, xp, yp, zp, wx, wy, wz;
			x = -cen_x;
			y = i - cen_y;
			z = k - cen_z;
			xp = x * Aref(0, 0) + y * Aref(0, 1) + z * Aref(0, 2) + Aref(0, 3);
			yp = x * Aref(1, 0) + y * Aref(1, 1) + z * Aref(1, 2) + Aref(1, 3);
			zp = x * Aref(2, 0) + y * Aref(2, 1) + z * Aref(2, 2) + Aref(2, 3);
			for (int j = 0; j < (int)V2.xdim; j++)
			{
				bool interp = true;
				RFLOAT tmp;
				if (xp < minxp - XMIPP_EQUAL_ACCURACY || xp > maxxp + XMIPP_EQUAL_ACCURACY)
					interp = false;
				if (yp < minyp - XMIPP_EQUAL_ACCURACY || yp > maxyp + XMIPP_EQUAL_ACCURACY)
					interp = false;
				if (zp < minzp - XMIPP_EQUAL_ACCURACY || zp > maxzp + XMIPP_EQUAL_ACCURACY)
					interp = false;
				if (interp)
				{
					wx = xp + cen_xp;
					m1 = (int) wx;
					wx = wx - m1;
					m2 = m1 + 1;
					wy = yp + cen_yp;
					n1 = (int) wy;
					wy = wy - n1;
					n2 = n1 + 1;
					wz = zp + cen_zp;
					o1 = (int) wz;
					wz = wz - o1;
					o2 = o1 + 1;
					tmp  = (RFLOAT)((1 - wz) * (1 - wy) * (1 - wx) * I67_V1(o1, n1, m1));
					if (m2 < V1ref.xdim)
						tmp += (RFLOAT)((1 - wz) * (1 - wy) * wx * I67_V1(o1, n1, m2));
					if (n2 < V1ref.ydim)
					{
						tmp += (RFLOAT)((1 - wz) * wy * (1 - wx) * I67_V1(o1, n2, m1));
						if (m2 < V1ref.xdim)
							tmp += (RFLOAT)((1 - wz) * wy * wx * I67_V1(o1, n2, m2));
					}
					if (o2 < V1ref.zdim)
					{
						tmp += (RFLOAT)(wz * (1 - wy) * (1 - wx) * I67_V1(o2, n1, m1));
						if (m2 < V1ref.xdim)
							tmp += (RFLOAT)(wz * (1 - wy) * wx * I67_V1(o2, n1, m2));
						if (n2 < V1ref.ydim)
						{
							tmp += (RFLOAT)(wz * wy * (1 - wx) * I67_V1(o2, n2, m1));
							if (m2 < V1ref.xdim)
								tmp += (RFLOAT)(wz * wy * wx * I67_V1(o2, n2, m2));
						}
					}
					dAkij(V2, k, i, j) = tmp;
				}
				else
					dAkij(V2, k, i, j) = 0;
				xp += Aref(0, 0);
				yp += Aref(1, 0);
				zp += Aref(2, 0);
			}
		}
	#undef I67_V1
}

#define MOM2_INIT_CONSTANT 1

#ifdef MDL_TIMING
	Timer mdl_timer;
	int TIMING_MDL_1 = proj_timer.setNew("MDL_1");
#define TIMING_TOC(id) mdl_timer.toc(id)
#else
#define TIMING_TIC(id)
#define TIMING_TOC(id)
#endif

void MlModel::initialise(bool _do_grad, bool _pseudo_halfsets)
{

	// Auxiliary vector with relevant size in Fourier space
	MultidimArray<RFLOAT > aux;
	aux.initZeros(ori_size / 2 + 1);

	// Now resize all relevant vectors
	Iref.resize(nr_classes * nr_bodies);
	masks_bodies.resize(nr_bodies);
	com_bodies.resize(nr_bodies);
	rotate_direction_bodies.resize(nr_bodies);
	orient_bodies.resize(nr_bodies);
	sigma_tilt_bodies.resize(nr_bodies, 0.);
	sigma_psi_bodies.resize(nr_bodies, 0.);
	sigma_offset_bodies.resize(nr_bodies, 0.);
	keep_fixed_bodies.resize(nr_bodies, 0);
	pointer_body_overlap.resize(nr_bodies, nr_bodies);
	max_radius_mask_bodies.resize(nr_bodies, -1);
	pdf_class.resize(nr_classes, 1./(RFLOAT)nr_classes);
	class_age.resize(nr_classes, 0);
	pdf_direction.resize(nr_classes * nr_bodies);
	group_names.resize(nr_groups, "");
	sigma2_noise.resize(nr_optics_groups);
	nr_particles_per_group.resize(nr_groups);
	tau2_class.resize(nr_classes * nr_bodies, aux);
	fsc_halves_class.resize(nr_classes * nr_bodies, aux);
	sigma2_class.resize(nr_classes * nr_bodies, aux);
	data_vs_prior_class.resize(nr_classes * nr_bodies, aux);
	fourier_coverage_class.resize(nr_classes * nr_bodies, aux);
	// TODO handle these two correctly.
	bfactor_correction.resize(nr_groups, 0.);
	scale_correction.resize(nr_groups, 1.);

	acc_rot.resize(nr_classes * nr_bodies, 0);
	acc_trans.resize(nr_classes * nr_bodies, 0);
	estimated_resolution.resize(nr_classes * nr_bodies, 0);
	total_fourier_coverage.resize(nr_classes * nr_bodies, 0);

	helical_twist.resize(nr_classes, 0);
	helical_rise.resize(nr_classes, 0);

	if (ref_dim==2)
	{
		Matrix1D<RFLOAT> empty(2);
		prior_offset_class.resize(nr_classes * nr_bodies, empty);
	}
	// These arrays will be resized when they are filled
	orientability_contrib.resize(nr_classes * nr_bodies);

	Projector ref(ori_size, interpolator, padding_factor, r_min_nn, data_dim);
	PPref.clear();
	PPrefRank.clear();
	// Now fill the entire vector with instances of "ref"
	if(nr_classes != 1 && nr_bodies !=1)
		REPORT_ERROR("MlModel::initialise() - nr_bodies or nr_classes must be 1");
	PPref.resize(nr_classes * nr_bodies, ref);

	do_grad = _do_grad;
	pseudo_halfsets = _pseudo_halfsets;
	if (_do_grad) {
		if (_pseudo_halfsets)
			Igrad1.resize(2 * nr_classes);
		else
			Igrad1.resize(nr_classes);
		Igrad2.resize(nr_classes);
	}

	ref_names.resize(nr_classes * nr_bodies);
}

// Reading from a file
void MlModel::read(FileName fn_in, int nr_optics_groups_from_mydata, bool _do_grad, bool _pseudo_halfsets)
{

	// Clear current model
	clear();

	// Open input file
	std::ifstream in(fn_in.data(), std::ios_base::in);
	if (in.fail())
		REPORT_ERROR( (std::string) "MlModel::readStar: File " + fn_in + " cannot be read." );

	MetaDataTable MDclass, MDgroup, MDopticsgroup, MDlog, MDsigma, MDbodies;

	// Read general stuff
	MDlog.readStar(in, "model_general");
	if (!MDlog.getValue(EMDL_MLMODEL_DIMENSIONALITY, ref_dim) ||
	    !MDlog.getValue(EMDL_MLMODEL_ORIGINAL_SIZE, ori_size) ||
	    !MDlog.getValue(EMDL_MLMODEL_CURRENT_RESOLUTION, current_resolution) ||
	    !MDlog.getValue(EMDL_MLMODEL_CURRENT_SIZE, current_size) ||
	    !MDlog.getValue(EMDL_MLMODEL_PADDING_FACTOR, padding_factor) ||
	    !MDlog.getValue(EMDL_MLMODEL_INTERPOLATOR, interpolator) ||
	    !MDlog.getValue(EMDL_MLMODEL_MINIMUM_RADIUS_NN_INTERPOLATION, r_min_nn) ||
	    !MDlog.getValue(EMDL_MLMODEL_PIXEL_SIZE, pixel_size) ||
	    !MDlog.getValue(EMDL_MLMODEL_NR_CLASSES, nr_classes) ||
	    !MDlog.getValue(EMDL_MLMODEL_NR_GROUPS, nr_groups) ||
	    !MDlog.getValue(EMDL_MLMODEL_TAU2_FUDGE_FACTOR, tau2_fudge_factor) ||
	    !MDlog.getValue(EMDL_MLMODEL_NORM_CORRECTION_AVG, avg_norm_correction) ||
	    !MDlog.getValue(EMDL_MLMODEL_PRIOR_MODE, orientational_prior_mode) ||
	    !MDlog.getValue(EMDL_MLMODEL_SIGMA_ROT, sigma2_rot) ||
	    !MDlog.getValue(EMDL_MLMODEL_SIGMA_TILT, sigma2_tilt) ||
	    !MDlog.getValue(EMDL_MLMODEL_SIGMA_PSI, sigma2_psi) ||
	    !MDlog.getValue(EMDL_MLMODEL_LL, LL) ||
	    !MDlog.getValue(EMDL_MLMODEL_AVE_PMAX, ave_Pmax) )
		REPORT_ERROR("MlModel::readStar: incorrect model_general table");

	if (!MDlog.getValue(EMDL_MLMODEL_SIGMA_OFFSET_ANGSTROM, sigma2_offset))
	{
		if (MDlog.getValue(EMDL_MLMODEL_SIGMA_OFFSET, sigma2_offset))
		{
			sigma2_offset *= pixel_size;
		}
		else
		{
			REPORT_ERROR("MlModel::readStar: incorrect model_general table: cannot find sigma_offset");
		}
	}

	bool is_pre4 = false;
	if (!MDlog.getValue(EMDL_MLMODEL_NR_OPTICS_GROUPS, nr_optics_groups))
	{
		// Just set to one here, and then confirm later in ml_optimiser where also mydata is available whether this was correct
		nr_optics_groups = nr_optics_groups_from_mydata;
		is_pre4 = true;
	}
	else
	{
		if (nr_optics_groups != nr_optics_groups_from_mydata)
		{
			REPORT_ERROR("ERROR: nr_optics_group from data.star does not match that in model.star!");
		}
	}

	// Retain compability with model files written by Relion prior to 1.4
	if (!MDlog.getValue(EMDL_MLMODEL_DIMENSIONALITY_DATA, data_dim))
		data_dim = 2;
	if (!MDlog.getValue(EMDL_MLMODEL_NR_BODIES, nr_bodies))
		nr_bodies = 1;
	if (!MDlog.getValue(EMDL_MLMODEL_IS_HELIX, is_helix))
		is_helix = false;
	if (is_helix)
	{
		if (nr_bodies != 1)
			REPORT_ERROR("MlModel::readStar: incorrect nr_bodies for helix");
	}
	if (!MDlog.getValue(EMDL_MLMODEL_HELICAL_NR_ASU, helical_nr_asu))
		helical_nr_asu = 1;
	if (!MDlog.getValue(EMDL_MLMODEL_HELICAL_TWIST_MIN, helical_twist_min))
		helical_twist_min = 0.;
	if (!MDlog.getValue(EMDL_MLMODEL_HELICAL_TWIST_MAX, helical_twist_max))
		helical_twist_max = 0.;
	if (!MDlog.getValue(EMDL_MLMODEL_HELICAL_TWIST_INITIAL_STEP, helical_twist_inistep))
		helical_twist_inistep = 0.;
	if (!MDlog.getValue(EMDL_MLMODEL_HELICAL_RISE_MIN, helical_rise_min))
		helical_rise_min = 0.;
	if (!MDlog.getValue(EMDL_MLMODEL_HELICAL_RISE_MAX, helical_rise_max))
		helical_rise_max = 0.;
	if (!MDlog.getValue(EMDL_MLMODEL_HELICAL_RISE_INITIAL_STEP, helical_rise_inistep))
		helical_rise_inistep = 0.;

	// Treat classes or bodies (for multi-body refinement) in the same way...
	int nr_classes_bodies = (nr_bodies > 1) ? nr_bodies : nr_classes;

	if (nr_classes > 1 && nr_bodies > 1)
		REPORT_ERROR("MlModel::readStar: nr_classes and nr_bodies cannot be both larger than one.");

	// Take inverse again of current resolution:
	current_resolution = 1. / current_resolution;

	sigma2_offset *= sigma2_offset;
	sigma2_rot *= sigma2_rot;
	sigma2_tilt *= sigma2_tilt;
	sigma2_psi *= sigma2_psi;

	// Resize vectors
	initialise(_do_grad, _pseudo_halfsets);

	// Read classes
	Image<RFLOAT> img;
	if (nr_bodies > 1)
		MDclass.readStar(in, "model_bodies");
	else
		MDclass.readStar(in, "model_classes");

	int iclass = 0;
	do_grad = false;
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDclass)
	{
		if (!MDclass.getValue(EMDL_MLMODEL_ACCURACY_TRANS_ANGSTROM, acc_trans[iclass]))
		{
			if (MDclass.getValue(EMDL_MLMODEL_ACCURACY_TRANS, acc_trans[iclass]))
			{
				acc_trans[iclass] *= pixel_size;
			}
			else
			{
				REPORT_ERROR("MlModel::readStar: incorrect model_classes/bodies table: no acc_trans");
			}
		}

		if (!MDclass.getValue(EMDL_MLMODEL_REF_IMAGE, ref_names[iclass]) ||
		    !MDclass.getValue(EMDL_MLMODEL_ACCURACY_ROT, acc_rot[iclass]) )
			REPORT_ERROR("MlModel::readStar: incorrect model_classes/bodies table: no ref_image or acc_rot");
		// backwards compatible
		if (!MDclass.getValue(EMDL_MLMODEL_ESTIM_RESOL_REF, estimated_resolution[iclass]))
			estimated_resolution[iclass] = 0.;
		if (!MDclass.getValue(EMDL_MLMODEL_FOURIER_COVERAGE_TOTAL_REF, total_fourier_coverage[iclass]))
			total_fourier_coverage[iclass] = 0.;
		if (ref_dim==2)
			if (!MDclass.getValue(EMDL_MLMODEL_PRIOR_OFFX_CLASS, XX(prior_offset_class[iclass])) ||
			    !MDclass.getValue(EMDL_MLMODEL_PRIOR_OFFY_CLASS, YY(prior_offset_class[iclass])) )
				REPORT_ERROR("MlModel::readStar: incorrect model_classes/bodies table: no offset priors for 2D classes");
		if (iclass == 0 || nr_bodies == 1) // there is only one pdf_class for multibody, but multiple for classification!
			if (!MDclass.getValue(EMDL_MLMODEL_PDF_CLASS, pdf_class[iclass]) )
				REPORT_ERROR("MlModel::readStar: incorrect model_classes table: no pdf_class");
		if (is_helix)
		{
			if (!MDclass.getValue(EMDL_MLMODEL_HELICAL_RISE, helical_rise[iclass]) ||
			    !MDclass.getValue(EMDL_MLMODEL_HELICAL_TWIST, helical_twist[iclass]) )
				REPORT_ERROR("MlModel::readStar: incorrect helical parameters");
		}
		if (nr_bodies > 1)
		{
			if (MDclass.containsLabel(EMDL_BODY_KEEP_FIXED))
				MDclass.getValue(EMDL_BODY_KEEP_FIXED, keep_fixed_bodies[iclass]);
			else
				keep_fixed_bodies[iclass] = 0;
		}

		// Read in actual reference image
		img.read(ref_names[iclass]);
		img().setXmippOrigin();
		Iref[iclass] = img();

		FileName fn_tmp;
		// Check to see whether there are gradient tracking entry as well
		if (MDclass.getValue(EMDL_MLMODEL_GRADIENT_MOMENT1_IMAGE, fn_tmp))
		{
			bool is_2d(Iref[0].zdim == 1);
			Image<RFLOAT> img;
			do_grad = true;
			if (iclass == 0)
			{
				if (pseudo_halfsets)
					Igrad1.resize(2 * nr_classes);
				else
					Igrad1.resize(nr_classes);
			}
			img.read(fn_tmp);

			Igrad1[iclass].resize(
			        is_2d ? 1: Iref[0].zdim * padding_factor,
					Iref[0].ydim * padding_factor,
					Iref[0].xdim * padding_factor/2+1
			);

			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Igrad1[iclass]) {
				DIRECT_MULTIDIM_ELEM(Igrad1[iclass], n).real = DIRECT_MULTIDIM_ELEM(img(), n * 2 + 0);
				DIRECT_MULTIDIM_ELEM(Igrad1[iclass], n).imag = DIRECT_MULTIDIM_ELEM(img(), n * 2 + 1);
			}

			if (pseudo_halfsets)
			{
				FileName fileName;

				long int img_idx;
				fn_tmp.decompose(img_idx, fileName);

				if (img_idx >= 0)
					fileName.compose(img_idx + nr_classes, fileName);
				else
				{
					fileName = fn_tmp.withoutExtension();
					img_idx = atoi( fileName.substr(fileName.length() - 3, 3).c_str() );
					fileName = fileName.substr(0, fileName.length() - 3);
					fileName.compose(fileName, img_idx + nr_classes, "mrc", 3);
				}
				img.read(fileName);

				Igrad1[iclass + nr_classes].resize(
						is_2d ? 1 : Iref[0].zdim * padding_factor,
						Iref[0].ydim * padding_factor,
						Iref[0].xdim * padding_factor / 2 + 1
				);

				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Igrad1[iclass + nr_classes]) {
					DIRECT_MULTIDIM_ELEM(Igrad1[iclass + nr_classes], n).real = DIRECT_MULTIDIM_ELEM(img(), n * 2 + 0);
					DIRECT_MULTIDIM_ELEM(Igrad1[iclass + nr_classes], n).imag = DIRECT_MULTIDIM_ELEM(img(), n * 2 + 1);
				}
			}
		}

		if (MDclass.getValue(EMDL_MLMODEL_GRADIENT_MOMENT2_IMAGE, fn_tmp))
		{
			Image<RFLOAT> img;
			do_grad = true;
			if (iclass == 0)
				Igrad2.resize(nr_classes);
			img.read(fn_tmp);

			Igrad2[iclass].resize(
					Iref[0].zdim == 1 ? 1: Iref[0].zdim * padding_factor,
					Iref[0].ydim * padding_factor,
					Iref[0].xdim * padding_factor/2+1
			);
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Igrad2[iclass]) {
				DIRECT_MULTIDIM_ELEM(Igrad2[iclass], n).real = DIRECT_MULTIDIM_ELEM(img(), n * 2 + 0);
				DIRECT_MULTIDIM_ELEM(Igrad2[iclass], n).imag = DIRECT_MULTIDIM_ELEM(img(), n * 2 + 1);
			}
		}

		iclass++;
	}

	// Read group stuff
	MDgroup.readStar(in, "model_groups");
	long int igroup;
	long long nr_particles = 0;
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDgroup)
	{
		if (!MDgroup.getValue(EMDL_MLMODEL_GROUP_NO, igroup))
		{
			REPORT_ERROR("MlModel::readStar: incorrect model_groups table");
		}
		//Start counting of groups at 1, not at 0....
		if (!MDgroup.getValue(EMDL_MLMODEL_GROUP_SCALE_CORRECTION, scale_correction[igroup - 1]) ||
			!MDgroup.getValue(EMDL_MLMODEL_GROUP_NR_PARTICLES, nr_particles_per_group[igroup - 1]) ||
		    !MDgroup.getValue(EMDL_MLMODEL_GROUP_NAME, group_names[igroup-1]))
			REPORT_ERROR("MlModel::readStar: incorrect model_groups table");
		nr_particles += nr_particles_per_group[igroup - 1];
	}

	// Read SSNR, noise reduction, tau2_class spectra for each class
	for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
	{
		if (nr_bodies > 1)
			MDsigma.readStar(in, "model_body_" + integerToString(iclass + 1));
		else
			MDsigma.readStar(in, "model_class_" + integerToString(iclass + 1));
		int idx;
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDsigma)
		{
			if (!MDsigma.getValue(EMDL_SPECTRAL_IDX, idx))
				REPORT_ERROR("MlModel::readStar: incorrect table model_class/body_"+integerToString(iclass + 1));
			if (!MDsigma.getValue(EMDL_MLMODEL_DATA_VS_PRIOR_REF, data_vs_prior_class[iclass](idx)) ||
			    !MDsigma.getValue(EMDL_MLMODEL_TAU2_REF, tau2_class[iclass](idx)) ||
			    !MDsigma.getValue(EMDL_MLMODEL_FSC_HALVES_REF, fsc_halves_class[iclass](idx)) ||
			    !MDsigma.getValue(EMDL_MLMODEL_SIGMA2_REF, sigma2_class[iclass](idx)))
				REPORT_ERROR("MlModel::readStar: incorrect table model_class/body_"+integerToString(iclass + 1));
			// backwards compatible with STAR files without Fourier coverage
			if (!MDsigma.getValue(EMDL_MLMODEL_FOURIER_COVERAGE_REF, fourier_coverage_class[iclass](idx)))
				fourier_coverage_class[iclass](idx) = 0.;
		}
	}

	// Read sigma2_noise models for each optics group
	for (int igroup = 0; igroup < nr_optics_groups; igroup++)
	{
		// Allow sigma2_noise with different sizes!
		sigma2_noise[igroup].resize(ori_size/2 + 1);

		if (is_pre4)
		{
			// If this is a pre-relion-4.0 model.star file, then just read the first sigma2_noise spectrum into all optics_groups
			MDsigma.readStar(in, "model_group_1");
		}
		else
		{
			MDsigma.readStar(in, "model_optics_group_" + integerToString(igroup + 1));
		}
		int idx;
		FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDsigma)
		{
			if (!MDsigma.getValue(EMDL_SPECTRAL_IDX, idx))
				REPORT_ERROR("MlModel::readStar: incorrect table model_group_" + integerToString(igroup + 1));
			if (!MDsigma.getValue(EMDL_MLMODEL_SIGMA2_NOISE, sigma2_noise[igroup](idx)))
				REPORT_ERROR("MlModel::readStar: incorrect table model_group_" + integerToString(igroup + 1));
		}

		// For empty optics groups (not so likely, but who knows...)
		if (MDsigma.numberOfObjects() == 0)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sigma2_noise[igroup])
			{
				DIRECT_MULTIDIM_ELEM(sigma2_noise[igroup], n) = 0.;
			}
		}

	}

	// Read pdf_direction models for each class
	if (ref_dim == 3)
	{
		for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
		{
			if (nr_bodies > 1)
				MDclass.readStar(in, "model_pdf_orient_body_" + integerToString(iclass + 1));
			else
				MDclass.readStar(in, "model_pdf_orient_class_" + integerToString(iclass + 1));
			pdf_direction[iclass].clear();
			RFLOAT aux;
			std::vector<RFLOAT> vaux;
			vaux.clear();
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDclass)
			{
				if (!MDclass.getValue(EMDL_MLMODEL_PDF_ORIENT, aux))
					REPORT_ERROR("MlModel::readStar: incorrect table model_pdf_orient_class_" + integerToString(iclass + 1));
				vaux.push_back(aux);
			}
			pdf_direction[iclass].resize(vaux.size());
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(pdf_direction[iclass])
			{
				DIRECT_A1D_ELEM(pdf_direction[iclass], i) = vaux[i];
			}
			nr_directions = vaux.size();
		}
	}
	else
	{
		// For 2D case, just fill pdf_direction with ones.
		for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
		{
			pdf_direction[iclass].clear();
			pdf_direction[iclass].resize(1);
			DIRECT_A1D_ELEM(pdf_direction[iclass], 0) = 1.;
		}
		nr_directions = 1;
	}

	// Close file handler
	in.close();

}

void MlModel::write(FileName fn_out, HealpixSampling &sampling, bool do_write_bild, bool only_write_images)
{

	MetaDataTable MDclass, MDgroup, MDopticsgroup, MDlog, MDsigma, MDbodies;
	FileName fn_tmp, fn_tmp2, fn_mom1, fn_mom2;
	RFLOAT aux;
	std::vector<char> io_buf(4ULL << 20);
	std::ofstream  fh;
	fh.rdbuf()->pubsetbuf(io_buf.data(), (std::streamsize)io_buf.size());

	// Treat classes or bodies (for multi-body refinement) in the same way...
	int nr_classes_bodies = (nr_bodies > 1) ? nr_bodies : nr_classes;

	// A. Write images
	if (ref_dim == 2)
	{
		const bool i49_async_2d = i49w::asyncScope() && i49w::enabled() && nr_bodies == 1;
		if (i49_async_2d)
		{
			Image<RFLOAT> *pimg = new Image<RFLOAT>(XSIZE(Iref[0]), YSIZE(Iref[0]), 1, nr_classes_bodies);
			#pragma omp parallel for schedule(static) if(nr_classes_bodies > 1)
			for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
			{
				FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Iref[iclass])
				{
					DIRECT_NZYX_ELEM((*pimg)(), iclass, 0, i, j) = DIRECT_A2D_ELEM(Iref[iclass], i, j);
				}
			}
			pimg->setSamplingRateInHeader(pixel_size);
			i49w::writer().push(pimg, fn_out + "_classes.mrcs");

			if (do_grad)
			{
				int nr_grads = pseudo_halfsets ? nr_classes_bodies * 2 : nr_classes_bodies;
				Image<RFLOAT> *pimg1 = new Image<RFLOAT>(XSIZE(Igrad1[0])*2, YSIZE(Igrad1[0]), 1, nr_grads);
				#pragma omp parallel for schedule(static) if(nr_classes > 1)
				for (int iclass = 0; iclass < nr_classes; iclass++)
				{
					FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Igrad1[iclass])
					{
						DIRECT_NZYX_ELEM((*pimg1)(), iclass, 0, i, j*2+0) = DIRECT_A2D_ELEM(Igrad1[iclass], i, j).real;
						DIRECT_NZYX_ELEM((*pimg1)(), iclass, 0, i, j*2+1) = DIRECT_A2D_ELEM(Igrad1[iclass], i, j).imag;
					}
					if (pseudo_halfsets)
					{
						FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Igrad1[iclass])
						{
							DIRECT_NZYX_ELEM((*pimg1)(), iclass + nr_classes, 0, i, j*2+0) = DIRECT_A2D_ELEM(Igrad1[iclass + nr_classes], i, j).real;
							DIRECT_NZYX_ELEM((*pimg1)(), iclass + nr_classes, 0, i, j*2+1) = DIRECT_A2D_ELEM(Igrad1[iclass + nr_classes], i, j).imag;
						}
					}
				}
				i49w::writer().push(pimg1, fn_out + "_1moment.mrcs");

				Image<RFLOAT> *pimg2 = new Image<RFLOAT>(XSIZE(Igrad1[0])*2, YSIZE(Igrad1[0]), 1, nr_classes_bodies);
				#pragma omp parallel for schedule(static) if(nr_classes > 1)
				for (int iclass = 0; iclass < nr_classes; iclass++)
				{
					FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Igrad2[iclass])
					{
						DIRECT_NZYX_ELEM((*pimg2)(), iclass, 0, i, j*2+0) = DIRECT_A2D_ELEM(Igrad2[iclass], i, j).real;
						DIRECT_NZYX_ELEM((*pimg2)(), iclass, 0, i, j*2+1) = DIRECT_A2D_ELEM(Igrad2[iclass], i, j).imag;
					}
				}
				i49w::writer().push(pimg2, fn_out + "_2moment.mrcs");
			}
		}
		else
		{
			Image<RFLOAT> img(XSIZE(Iref[0]), YSIZE(Iref[0]), 1, nr_classes_bodies);
			for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
			{
				FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Iref[iclass])
				{
					DIRECT_NZYX_ELEM(img(), iclass, 0, i, j) = DIRECT_A2D_ELEM(Iref[iclass], i, j);
				}
			}
			img.setSamplingRateInHeader(pixel_size);
			if (nr_bodies > 1)
				img.write(fn_out + "_bodies.mrcs");
			else
				img.write(fn_out + "_classes.mrcs");

			if (do_grad)
			{
				int nr_grads = pseudo_halfsets ? nr_classes_bodies * 2 : nr_classes_bodies;
				Image<RFLOAT> img1(XSIZE(Igrad1[0])*2, YSIZE(Igrad1[0]), 1, nr_grads);
				for (int iclass = 0; iclass < nr_classes; iclass++)
				{
					FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Igrad1[iclass])
					{
						DIRECT_NZYX_ELEM(img1(), iclass, 0, i, j*2+0) = DIRECT_A2D_ELEM(Igrad1[iclass], i, j).real;
						DIRECT_NZYX_ELEM(img1(), iclass, 0, i, j*2+1) = DIRECT_A2D_ELEM(Igrad1[iclass], i, j).imag;

					}
					if (pseudo_halfsets)
					{
						FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Igrad1[iclass])
						{
							DIRECT_NZYX_ELEM(img1(), iclass + nr_classes, 0, i, j*2+0) = DIRECT_A2D_ELEM(Igrad1[iclass + nr_classes], i, j).real;
							DIRECT_NZYX_ELEM(img1(), iclass + nr_classes, 0, i, j*2+1) = DIRECT_A2D_ELEM(Igrad1[iclass + nr_classes], i, j).imag;
						}
					}
				}
				img1.write(fn_out + "_1moment.mrcs");

				Image<RFLOAT> img2(XSIZE(Igrad1[0])*2, YSIZE(Igrad1[0]), 1, nr_classes_bodies);
				for (int iclass = 0; iclass < nr_classes; iclass++)
				{
					FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Igrad2[iclass])
						{
							DIRECT_NZYX_ELEM(img2(), iclass, 0, i, j*2+0) = DIRECT_A2D_ELEM(Igrad2[iclass], i, j).real;
							DIRECT_NZYX_ELEM(img2(), iclass, 0, i, j*2+1) = DIRECT_A2D_ELEM(Igrad2[iclass], i, j).imag;
						}

				}
				img2.write(fn_out + "_2moment.mrcs");
			}
		}
	}
	else
	{
		Image<RFLOAT> img;
		const bool i49_async = i49w::asyncScope() && i49w::enabled() && (nr_bodies == 1 || i49w::async3dMode() > 0);
		// Set correct voxel size in the header
		for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
		{
			if (nr_bodies > 1)
				fn_tmp.compose(fn_out+"_body", iclass+1, "mrc", 3);
			else
				fn_tmp.compose(fn_out+"_class", iclass+1, "mrc", 3);

			if (i49_async)
			{
				// Per-iteration 3D class/body map written asynchronously (byte-identical to img.write)
				Image<RFLOAT> *pimg = i49w::writer().acquire();
				(*pimg)() = Iref[iclass];
				pimg->setSamplingRateInHeader(pixel_size);
				i49w::writer().push(pimg, fn_tmp);
				continue;
			}
			img() = Iref[iclass];
			img.setSamplingRateInHeader(pixel_size);
			img.write(fn_tmp);
		}

		if (do_grad)
		{
			auto packComplexToRealImag = [](const MultidimArray<Complex> &src, Image<RFLOAT> &dst)
			{
				const long int nsz = (long int)MULTIDIM_SIZE(src);
				const Complex *src_p = MULTIDIM_ARRAY(src);
				RFLOAT *dst_p = MULTIDIM_ARRAY(dst());
				const bool use_omp = (nsz > 131072)
#ifdef _OPENMP
					&& !omp_in_parallel()
#endif
					;
				#pragma omp parallel for schedule(static) if(use_omp)
				for (long int n = 0; n < nsz; n++)
				{
					dst_p[n * 2 + 0] = src_p[n].real;
					dst_p[n * 2 + 1] = src_p[n].imag;
				}
			};

			Image<RFLOAT> img_grad(XSIZE(Igrad1[0])*2, YSIZE(Igrad1[0]), ZSIZE(Igrad1[0]));
			for (int iclass = 0; iclass < nr_classes; iclass++)
			{
				fn_tmp.compose(fn_out+"_1moment", iclass+1, "mrc", 3);
				packComplexToRealImag(Igrad1[iclass], img_grad);
				img_grad.write(fn_tmp);

				if (pseudo_halfsets)
				{
					fn_tmp.compose(fn_out+"_1moment", iclass+1+nr_classes, "mrc", 3);
					packComplexToRealImag(Igrad1[iclass+nr_classes], img_grad);
					img_grad.write(fn_tmp);
				}

				fn_tmp.compose(fn_out+"_2moment", iclass+1, "mrc", 3);
				packComplexToRealImag(Igrad2[iclass], img_grad);
				img_grad.write(fn_tmp);
			}
		}

		if (do_write_bild)
		{
			// Also write out bild files with the orientational distribution of each class
			// Also write out angular distributions
			// Don't do this for bodies, only for classes!
			for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
			{
				FileName fn_bild;
				if (nr_bodies > 1)
					fn_bild.compose(fn_out+"_body",iclass+1,"", 3);
				else
					fn_bild.compose(fn_out+"_class",iclass+1,"", 3);
				fn_bild += "_angdist.bild";
				RFLOAT offset = ori_size * pixel_size / 2.;
				if (nr_bodies > 1)
				{
					// 14jul2017: rotations are all relative to (rot,tilt)=(0,90) to prevent problems with psi-prior around  tilt=0!
					sampling.writeBildFileOrientationalDistribution(pdf_direction[iclass], fn_bild, offset, offset,
					                                                &orient_bodies[iclass], &com_bodies[iclass]);
				}
				else
				{
					sampling.writeBildFileOrientationalDistribution(pdf_direction[iclass], fn_bild, offset, offset);
				}
			}
		}

	}

	if (only_write_images)
		return;

	// B. Write STAR file with metadata
	fn_tmp = fn_out + "_model.star";
	fh.open((fn_tmp).c_str(), std::ios::out);
	if (!fh)
		REPORT_ERROR( (std::string)"MlModel::write: Cannot write file: " + fn_tmp);

	// Write the output STAR file
	MDlog.setIsList(true);
	MDlog.addObject();
	MDlog.setName("model_general");
	MDlog.setValue(EMDL_MLMODEL_DIMENSIONALITY, ref_dim);
	MDlog.setValue(EMDL_MLMODEL_DIMENSIONALITY_DATA, data_dim);
	MDlog.setValue(EMDL_MLMODEL_ORIGINAL_SIZE, ori_size);
	MDlog.setValue(EMDL_MLMODEL_CURRENT_RESOLUTION, 1./current_resolution);
	MDlog.setValue(EMDL_MLMODEL_CURRENT_SIZE, current_size);
	MDlog.setValue(EMDL_MLMODEL_PADDING_FACTOR, padding_factor);
	MDlog.setValue(EMDL_MLMODEL_IS_HELIX, is_helix);
	if (is_helix)
	{
		MDlog.setValue(EMDL_MLMODEL_HELICAL_NR_ASU, helical_nr_asu);
		MDlog.setValue(EMDL_MLMODEL_HELICAL_TWIST_MIN, helical_twist_min);
		MDlog.setValue(EMDL_MLMODEL_HELICAL_TWIST_MAX, helical_twist_max);
		MDlog.setValue(EMDL_MLMODEL_HELICAL_TWIST_INITIAL_STEP, helical_twist_inistep);
		MDlog.setValue(EMDL_MLMODEL_HELICAL_RISE_MIN, helical_rise_min);
		MDlog.setValue(EMDL_MLMODEL_HELICAL_RISE_MAX, helical_rise_max);
		MDlog.setValue(EMDL_MLMODEL_HELICAL_RISE_INITIAL_STEP, helical_rise_inistep);
	}
	MDlog.setValue(EMDL_MLMODEL_INTERPOLATOR, interpolator);
	MDlog.setValue(EMDL_MLMODEL_MINIMUM_RADIUS_NN_INTERPOLATION, r_min_nn);
	MDlog.setValue(EMDL_MLMODEL_PIXEL_SIZE, pixel_size);
	MDlog.setValue(EMDL_MLMODEL_NR_CLASSES, nr_classes);
	MDlog.setValue(EMDL_MLMODEL_NR_BODIES, nr_bodies);
	MDlog.setValue(EMDL_MLMODEL_NR_GROUPS, nr_groups);
	MDlog.setValue(EMDL_MLMODEL_NR_OPTICS_GROUPS, nr_optics_groups);
	MDlog.setValue(EMDL_MLMODEL_TAU2_FUDGE_FACTOR, tau2_fudge_factor);
	MDlog.setValue(EMDL_MLMODEL_NORM_CORRECTION_AVG, avg_norm_correction);
	MDlog.setValue(EMDL_MLMODEL_SIGMA_OFFSET_ANGSTROM, sqrt(sigma2_offset));
	MDlog.setValue(EMDL_MLMODEL_PRIOR_MODE, orientational_prior_mode);
	MDlog.setValue(EMDL_MLMODEL_SIGMA_ROT, sqrt(sigma2_rot));
	MDlog.setValue(EMDL_MLMODEL_SIGMA_TILT, sqrt(sigma2_tilt));
	MDlog.setValue(EMDL_MLMODEL_SIGMA_PSI, sqrt(sigma2_psi));
	MDlog.setValue(EMDL_MLMODEL_LL, LL);
	MDlog.setValue(EMDL_MLMODEL_AVE_PMAX, ave_Pmax);
	MDlog.write(fh);

	// Calculate resolutions and total Fourier coverages for each class
	calculateTotalFourierCoverage();

	// Write metadata and images for all classes
	FileName fn_root;
	fn_root = fn_out.beforeFirstOf("_it");
	if (nr_bodies > 1)
		MDclass.setName("model_bodies");
	else
		MDclass.setName("model_classes");
	for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
	{
		MDclass.addObject();
		Image<RFLOAT> Itmp;
		if (ref_dim==2)
		{
			if (nr_bodies > 1)
			{
				fn_tmp = fn_out + "_bodies.mrcs";
				fn_tmp2.compose(fn_root+"_body",iclass+1,"", 3); // class number from 1 to K!
				fn_tmp2 += "_mask.mrc";
			}
			else
			{
				fn_tmp = fn_out + "_classes.mrcs";
			}
			fn_tmp.compose(iclass+1, fn_tmp); // fn_tmp = integerToString(iclass) + "@" + fn_tmp;

			fn_mom1.compose(iclass + 1, fn_out + "_1moment.mrcs");
			fn_mom2.compose(iclass + 1, fn_out + "_2moment.mrcs");
		}
		else
		{
			if (nr_bodies > 1)
			{
				fn_tmp.compose(fn_out+"_body",iclass+1,"mrc", 3); // class number from 1 to K!
				fn_tmp2.compose(fn_root+"_body",iclass+1,"", 3); // class number from 1 to K!
				fn_tmp2 += "_mask.mrc";
			}
			else
				fn_tmp.compose(fn_out+"_class",iclass+1,"mrc", 3); // class number from 1 to K!

			fn_mom1.compose(fn_out + "_1moment", iclass + 1, "mrc", 3);
			fn_mom2.compose(fn_out + "_2moment", iclass + 1, "mrc", 3);
		}
		MDclass.setValue(EMDL_MLMODEL_REF_IMAGE, fn_tmp);

		if (do_grad) {
			MDclass.setValue(EMDL_MLMODEL_GRADIENT_MOMENT1_IMAGE, fn_mom1);
			MDclass.setValue(EMDL_MLMODEL_GRADIENT_MOMENT2_IMAGE, fn_mom2);
		}

		// For multiple bodies: only star PDF_CLASS in the first one!
		int myclass = (nr_bodies > 1) ? 0 : iclass; // for multi-body: just set iclass=0

		MDclass.setValue(EMDL_MLMODEL_PDF_CLASS, pdf_class[myclass]);
		MDclass.setValue(EMDL_MLMODEL_ACCURACY_ROT, acc_rot[iclass]);
		MDclass.setValue(EMDL_MLMODEL_ACCURACY_TRANS_ANGSTROM, acc_trans[iclass]);
		MDclass.setValue(EMDL_MLMODEL_ESTIM_RESOL_REF, estimated_resolution[iclass]);
		MDclass.setValue(EMDL_MLMODEL_FOURIER_COVERAGE_TOTAL_REF, total_fourier_coverage[iclass]);
		if (nr_bodies > 1)
		{
			MDclass.setValue(EMDL_BODY_ROTATE_DIRECTION_X, XX(rotate_direction_bodies[iclass]));
			MDclass.setValue(EMDL_BODY_ROTATE_DIRECTION_Y, YY(rotate_direction_bodies[iclass]));
			MDclass.setValue(EMDL_BODY_ROTATE_DIRECTION_Z, ZZ(rotate_direction_bodies[iclass]));
			MDclass.setValue(EMDL_BODY_KEEP_FIXED, keep_fixed_bodies[iclass]);
		}

		if (ref_dim==2)
		{
			MDclass.setValue(EMDL_MLMODEL_PRIOR_OFFX_CLASS, XX(prior_offset_class[iclass]));
			MDclass.setValue(EMDL_MLMODEL_PRIOR_OFFY_CLASS, YY(prior_offset_class[iclass]));
		}

		if (is_helix)
		{
			MDclass.setValue(EMDL_MLMODEL_HELICAL_RISE, helical_rise[iclass]);
			MDclass.setValue(EMDL_MLMODEL_HELICAL_TWIST, helical_twist[iclass]);
		}
	}
	MDclass.write(fh);

	// Write radial_average of tau2_class and data_vs_prior_class for each reference
	for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
	{
		MDsigma.clear();
		if (nr_bodies > 1)
			MDsigma.setName("model_body_"+integerToString(iclass+1));
		else
			MDsigma.setName("model_class_"+integerToString(iclass+1));
		for (int ii = 0; ii < XSIZE(tau2_class[iclass]); ii++)
		{
			MDsigma.addObject();
			MDsigma.setValue(EMDL_SPECTRAL_IDX, ii);
			MDsigma.setValue(EMDL_RESOLUTION, getResolution(ii));
			MDsigma.setValue(EMDL_RESOLUTION_ANGSTROM, getResolutionAngstrom(ii));
			MDsigma.setValue(EMDL_MLMODEL_DATA_VS_PRIOR_REF, data_vs_prior_class[iclass](ii));
			MDsigma.setValue(EMDL_MLMODEL_FSC_HALVES_REF, fsc_halves_class[iclass](ii));
			MDsigma.setValue(EMDL_MLMODEL_FOURIER_COVERAGE_REF, fourier_coverage_class[iclass](ii));
			MDsigma.setValue(EMDL_MLMODEL_SIGMA2_REF, sigma2_class[iclass](ii));
			MDsigma.setValue(EMDL_MLMODEL_TAU2_REF, tau2_class[iclass](ii));
			// Only write orientabilities if they have been determined
			if (XSIZE(orientability_contrib[iclass]) == XSIZE(tau2_class[iclass]))
				MDsigma.setValue(EMDL_MLMODEL_ORIENTABILITY_CONTRIBUTION, orientability_contrib[iclass](ii));
		}
		MDsigma.write(fh);
	}

	// Write scale-correction for all groups
	MDgroup.setName("model_groups");
	for (long int igroup = 0; igroup < nr_groups; igroup++)
	{
		MDgroup.addObject();
		//Start counting of groups at 1, not at 0....
		MDgroup.setValue(EMDL_MLMODEL_GROUP_NO, igroup+1);
		MDgroup.setValue(EMDL_MLMODEL_GROUP_NAME, group_names[igroup]);
		MDgroup.setValue(EMDL_MLMODEL_GROUP_NR_PARTICLES, nr_particles_per_group[igroup]);
		MDgroup.setValue(EMDL_MLMODEL_GROUP_SCALE_CORRECTION, scale_correction[igroup]);
	}
	MDgroup.write(fh);

	// Write sigma models for each optics group
	for (int igroup = 0; igroup < nr_optics_groups; igroup++)
	{
		MDsigma.clear();
		MDsigma.setName("model_optics_group_"+integerToString(igroup+1));
		for (int ii = 0; ii < XSIZE(sigma2_noise[igroup]); ii++)
		{
			// Some points in sigma2_noise arrays are never used...
			aux = sigma2_noise[igroup](ii);
			if (aux > 0.)
			{
				MDsigma.addObject();
				MDsigma.setValue(EMDL_SPECTRAL_IDX, ii);
				MDsigma.setValue(EMDL_RESOLUTION, getResolution(ii));
				MDsigma.setValue(EMDL_MLMODEL_SIGMA2_NOISE, aux);
			}
		}
		MDsigma.write(fh);
	}

	// Write pdf_direction models for each class (direct buffered STAR write, byte-identical to MetaDataTable::write)
	if (ref_dim == 3)
	{
		const size_t flush_thresh = (4ULL << 20);
		std::string out_buf;
		out_buf.reserve(std::min<size_t>(flush_thresh + 65536, 1ULL << 20));
		char num_buf[32];
		for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
		{
			const long int npdf = XSIZE(pdf_direction[iclass]);
			if (npdf <= 0)
				continue;

			out_buf.clear();
			out_buf += "\n# version ";
			out_buf += integerToString(MetaDataTable::getCurrentVersion());
			out_buf += "\n\ndata_";
			if (nr_bodies > 1)
				out_buf += "model_pdf_orient_body_" + integerToString(iclass + 1);
			else
				out_buf += "model_pdf_orient_class_" + integerToString(iclass + 1);
			out_buf += "\n\nloop_ \n_";
			out_buf += EMDL::label2Str(EMDL_MLMODEL_PDF_ORIENT);
			out_buf += " #1 \n";

			for (long int ii = 0; ii < npdf; ii++)
			{
				const double v = (double)DIRECT_A1D_ELEM(pdf_direction[iclass], ii);
				int n;
				if ((ABS(v) > 0. && ABS(v) < 0.001) || ABS(v) > 100000.)
					n = snprintf(num_buf, 13, (v < 0.) ? "%12.5e" : "%12.6e", v);
				else
					n = snprintf(num_buf, 13, (v < 0.) ? "%12.5f" : "%12.6f", v);
				const size_t len = (n > 0) ? (size_t)std::min(n, 12) : 0;
				out_buf.append(num_buf, len);
				out_buf += " \n";
				if (out_buf.size() >= flush_thresh)
				{
					fh.write(out_buf.data(), (std::streamsize)out_buf.size());
					out_buf.clear();
				}
			}
			out_buf += " \n";
			fh.write(out_buf.data(), (std::streamsize)out_buf.size());
		}
	}

}

void  MlModel::readTauSpectrum(FileName fn_tau, int verb)
{
	MetaDataTable MDtau;
	RFLOAT val;
	int idx;
	MDtau.read(fn_tau);
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDtau)
	{
		MDtau.getValue(EMDL_SPECTRAL_IDX, idx);
		MDtau.getValue(EMDL_MLMODEL_TAU2_REF, val);
		if (idx < XSIZE(tau2_class[0]))
			tau2_class[0](idx) = tau2_fudge_factor * val;
	}
	if (idx < XSIZE(tau2_class[0]) - 1)
	{
		if (verb > 0) std::cerr<< " Warning: provided tau2-spectrum has fewer entries ("<<idx+1<<") than needed ("<<XSIZE(tau2_class[0])<<"). Set rest to zero..."<<std::endl;
	}
	// Use the same spectrum for all classes
	for (int iclass = 0; iclass < nr_classes; iclass++)
		tau2_class[iclass] =  tau2_class[0];

}

// Reading images from disc
void MlModel::initialiseFromImages(
	FileName fn_ref, bool _is_3d_model, Experiment &_mydata,
	bool &do_average_unaligned, bool &do_generate_seeds, bool &refs_are_ctf_corrected,
	RFLOAT _ref_angpix, bool _do_grad, bool _pseudo_halfsets, bool _do_trust_ref_size, bool verb)
{


	// Data dimensionality
	if (!_mydata.obsModel.opticsMdt.containsLabel(EMDL_IMAGE_DIMENSIONALITY))
	{
		if (verb > 0) std::cerr << " WARNING: input particles STAR file does not have a column for image dimensionality, assuming 2D images ..." << std::endl;
		data_dim = 2;
	}
	else
	{
		_mydata.obsModel.opticsMdt.getValue(EMDL_IMAGE_DIMENSIONALITY, data_dim, 0);
	}

	// Read references into memory
	Image<RFLOAT> img;
	FileName fn_tmp;
	if (fn_ref != "None")
	{
		// Read the references into memory
		do_average_unaligned = false;
		// If this is a STAR file, ignore nr_classes and read all references from this file
		if (fn_ref.isStarFile())
		{
			MetaDataTable MDref;
			MDref.read(fn_ref,"model_classes");
			if(!MDref.getValue(EMDL_MLMODEL_REF_IMAGE, fn_tmp)) // if we did not find the meta-data label _rlnReferenceImage in a directed search, try more generally
				MDref.read(fn_ref);
			if(!MDref.getValue(EMDL_MLMODEL_REF_IMAGE, fn_tmp)) // if we still did not find the meta-data label _rlnReferenceImage, report an error
				REPORT_ERROR("When specifying a .star-file as --ref input, you need to have the _rlnReferenceImage field");

			do_generate_seeds = false;
			// ignore nr_classes from the command line, use number of entries in STAR file
			nr_classes = 0;
			Iref.clear();
			Igrad1.clear();
			Igrad2.clear();

			FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDref)
			{
				MDref.getValue(EMDL_MLMODEL_REF_IMAGE, fn_tmp);
				img.read(fn_tmp);
				img().setXmippOrigin();
				if (_ref_angpix > 0.)
				{
					pixel_size = _ref_angpix;
				}
				else
				{
					RFLOAT header_pixel_size;
					if (nr_classes == 0)
					{
						img.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, header_pixel_size);
						pixel_size = header_pixel_size;
					}
					else
					{
						img.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, header_pixel_size);
						if (fabs(header_pixel_size - pixel_size) > 0.001)
						{
							REPORT_ERROR("MlModel::readImages ERROR: different models have different pixel sizes in their headers!");
						}
					}
				}

				ori_size = XSIZE(img());
				ref_dim = img().getDim();
				Iref.push_back(img());

				if (_do_grad)
				{
					MultidimArray<Complex> zeros(
							Iref[0].zdim == 1 ? 1: Iref[0].zdim * padding_factor,
							img().ydim * padding_factor,
							img().xdim  * padding_factor / 2 + 1
					);
					zeros.initZeros();
					MultidimArray<Complex> constv(zeros);
					constv.initConstant(Complex(MOM2_INIT_CONSTANT, MOM2_INIT_CONSTANT));

					Igrad1.push_back(zeros);
					if (_pseudo_halfsets)
						Igrad1.push_back(zeros);

					Igrad2.push_back(constv); // Mom2 init value
				}
				nr_classes++;
			}
		}
		// For a single image, read this image as reference and set it in all nr_classes Irefs
		else
		{
			img.read(fn_ref);
			img().setXmippOrigin();
			if (_ref_angpix > 0.)
			{
				pixel_size = _ref_angpix;
			}
			else
			{
				RFLOAT header_pixel_size;
				img.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, header_pixel_size);
				if (header_pixel_size <= 0)
				{
					std::cerr << " header_pixel_size = " << header_pixel_size << std::endl;
					REPORT_ERROR("MlModel::initialiseFromImages: Pixel size of reference image is not set!");
				}
				pixel_size = header_pixel_size;
			}
			ori_size = XSIZE(img());
			ref_dim = img().getDim();
			if (ori_size != XSIZE(img()) || ori_size != YSIZE(img()))
			{
				std::cerr << " ori_size= " << ori_size << " XSIZE(img())= " << XSIZE(img()) << std::endl;
				REPORT_ERROR("MlOptimiser::read: size of reference image is not the same as the experimental images!");
			}
			Iref.clear();
			Igrad1.clear();
			Igrad2.clear();
			if (nr_bodies > 1)
			{
				for (int ibody = 0; ibody < nr_bodies; ibody++)
				{
					Iref.push_back(img());
					if (masks_bodies.size() <= ibody)
						REPORT_ERROR("BUG: masks_bodies.size() < ibody. Did you initialise the body masks before reading the references?");
				}
			}
			else
			{
				MultidimArray<Complex> zeros(
						img().zdim * padding_factor,
						img().ydim * padding_factor,
						img().xdim  * padding_factor / 2 + 1
				);
				zeros.initZeros();
				MultidimArray<Complex> constv(zeros);
				constv.initConstant(Complex(MOM2_INIT_CONSTANT, MOM2_INIT_CONSTANT));

				for (int iclass = 0; iclass < nr_classes; iclass++)
				{
					Iref.push_back(img());

					if (_do_grad) {
						Igrad1.push_back(zeros);
						if (_pseudo_halfsets)
							Igrad1.push_back(zeros);

						Igrad2.push_back(constv); // Mom2 init value
					}
				}
			}
			if (nr_classes > 1)
				do_generate_seeds = true;
			else
				do_generate_seeds = false;
		}

	}

	// Make sure that the model has the same box and pixel size as (the first optics group of) the data
	RFLOAT pixel_size_first_optics_group = _mydata.getOpticsPixelSize(0);
	int box_size_first_optics_group = _mydata.getOpticsImageSize(0);

	if (fn_ref != "None")
	{

		if (fabs(pixel_size - pixel_size_first_optics_group) > 0.001 ||
		    ori_size != box_size_first_optics_group)
		{

			std::string mesg = "";
			if (fabs(pixel_size - pixel_size_first_optics_group) > 0.001)
			{
				mesg = " The reference pixel size is " + floatToString(pixel_size)
				     + " A/px, but the pixel size of the first optics group of the data is "
					 + floatToString(pixel_size_first_optics_group) + " A/px! \n";
			}
			if (ori_size != box_size_first_optics_group)
			{
				mesg += " The reference box size is " + integerToString(ori_size)
				     + " px, but the box size of the first optics group of the data is "
					 + integerToString(box_size_first_optics_group) + " px!\n";
			}


            if (_do_trust_ref_size)
            {
                if (verb > 0) std::cerr << " WARNING: " << mesg;
                RFLOAT pixel_size_first_optics_group = _mydata.getOpticsPixelSize(0);
                int box_size_first_optics_group = _mydata.getOpticsImageSize(0);

                int newsize = ROUND(ori_size * (pixel_size / pixel_size_first_optics_group));
                newsize -= newsize % 2; //make even in case it is not already

                RFLOAT real_angpix = ori_size * pixel_size / newsize;
                if (verb > 0 && fabs(real_angpix - pixel_size_first_optics_group) > 0.001)
                    std::cerr << "WARNING: Although the requested resized pixel size is " << pixel_size_first_optics_group << " A/px, the actual resized pixel size of the reference will be " << real_angpix << " A/px due to rounding of the box size to an even number. " << std::endl;

                if (verb > 0) std::cerr << "WARNING: Resizing input reference(s) to pixel_size= " << real_angpix << " and box size= " << box_size_first_optics_group << " ..." << std::endl;

                ori_size = box_size_first_optics_group;
                pixel_size = real_angpix;

                for (int iclass = 0; iclass < nr_classes; iclass++)
                {
                    resizeMap(Iref[iclass], newsize);
                    Iref[iclass].setXmippOrigin();
                    if (ref_dim == 2)
                    {
                        Iref[iclass].window(FIRST_XMIPP_INDEX(box_size_first_optics_group),
                                            FIRST_XMIPP_INDEX(box_size_first_optics_group),
                                            LAST_XMIPP_INDEX(box_size_first_optics_group),
                                            LAST_XMIPP_INDEX(box_size_first_optics_group));
                    } else if (ref_dim == 3)
                    {
                        Iref[iclass].window(FIRST_XMIPP_INDEX(box_size_first_optics_group),
                                            FIRST_XMIPP_INDEX(box_size_first_optics_group),
                                            FIRST_XMIPP_INDEX(box_size_first_optics_group),
                                            LAST_XMIPP_INDEX(box_size_first_optics_group),
                                            LAST_XMIPP_INDEX(box_size_first_optics_group),
                                            LAST_XMIPP_INDEX(box_size_first_optics_group));
                    }
                }

            }
            else
            {
                REPORT_ERROR("ERROR " + mesg + "\nIf you want to re-scale and/or re-box input particles into the pixel size and the box size of the reference, re-run the program with the --trust_ref_size option.");
            }
		}

	}
	else
	{
		pixel_size = pixel_size_first_optics_group;
		ori_size = box_size_first_optics_group;

		// Calculate average of all unaligned images later on.
		do_average_unaligned = true;
		do_generate_seeds = false; // after SGD introduction, this is now done in the estimation of initial sigma2 step!
		refs_are_ctf_corrected = true;
		if (_is_3d_model || data_dim == 3 || _mydata.is_tomo)
		{
			ref_dim = 3;
			img().initZeros(ori_size, ori_size, ori_size);
		}
		else
		{
			ref_dim = 2;
			img().initZeros(ori_size, ori_size);
		}
		img().setXmippOrigin();
		Iref.clear();
		Igrad1.clear();
		Igrad2.clear();
		for (int iclass = 0; iclass < nr_classes; iclass++)
		{
			Iref.push_back(img());

			if (_do_grad) {

				MultidimArray<Complex> zeros(
						Iref[0].zdim == 1 ? 1: Iref[0].zdim * padding_factor,
						img().ydim * padding_factor,
						img().xdim  * padding_factor / 2 + 1
				);
				zeros.initZeros();
				MultidimArray<Complex> constv(zeros);
				constv.initConstant(Complex(MOM2_INIT_CONSTANT, MOM2_INIT_CONSTANT));

				Igrad1.push_back(zeros);
				if (_pseudo_halfsets)
					Igrad1.push_back(zeros);

				Igrad2.push_back(constv); // Mom2 init value
			}
		}
	}


	// Set some group stuff
	nr_optics_groups = _mydata.numberOfOpticsGroups();
	MultidimArray<RFLOAT> aux;
	aux.initZeros(ori_size/2 + 1);
	sigma2_noise.resize(nr_optics_groups, aux);
	nr_groups = _mydata.groups.size();

	initialise(_do_grad, _pseudo_halfsets);

	for (int i=0; i< nr_groups; i++)
		group_names[i] = _mydata.groups[i].name;

}

void MlModel::initialisePdfDirection(long long int newsize)
{

	// If the pdf_direction were already filled (size!=0), and newsize=oldsize then leave them as they were
	// If they were still empty, or if the size changes, then initialise them with an even distribution
	for (int iclass = 0; iclass < nr_classes * nr_bodies; iclass++)
	{
		long long int oldsize = MULTIDIM_SIZE(pdf_direction[iclass]);
		if (oldsize == 0 || oldsize != newsize)
		{
			pdf_direction[iclass].resize(newsize);
			pdf_direction[iclass].initConstant(1./((RFLOAT) nr_classes * newsize));
		}
	}
	nr_directions = newsize;

}

bool MlModel::compact_body_masks = false;

int MlModel::multibodyHostMemMode()
{
	static const int mode = []() -> int {
		const char *sp = std::getenv("RELION_STOCK_PARITY");
		if (sp != NULL && sp[0] != '\0' && std::atoi(sp) != 0)
			return 0;
		const char *e = std::getenv("RELION_MULTIBODY_HOST_MEM");
		if (e == NULL || e[0] == '\0')
			return 1;
		const int v = std::atoi(e);
		return v < 0 ? 0 : (v > 2 ? 2 : v);
	}();
	return mode;
}

// I102: store a body mask as the bounding box of the voxels whose bit pattern is not +0.0 (so -0.0 and NaN stay
// inside the box). Expanding with bodyMaskFull() therefore restores the original array bit for bit.
void MlModel::compactBodyMask(MultidimArray<RFLOAT> &mask)
{
	if (MULTIDIM_SIZE(mask) == 0)
		return;
	if (body_mask_full_xdim == 0)
	{
		body_mask_full_zdim = ZSIZE(mask); body_mask_full_ydim = YSIZE(mask); body_mask_full_xdim = XSIZE(mask);
		body_mask_full_zinit = STARTINGZ(mask); body_mask_full_yinit = STARTINGY(mask); body_mask_full_xinit = STARTINGX(mask);
	}
	if (ZSIZE(mask) != body_mask_full_zdim || YSIZE(mask) != body_mask_full_ydim || XSIZE(mask) != body_mask_full_xdim ||
	    STARTINGZ(mask) != body_mask_full_zinit || STARTINGY(mask) != body_mask_full_yinit || STARTINGX(mask) != body_mask_full_xinit)
		REPORT_ERROR("BUG: MlModel::compactBodyMask: body masks do not share one grid");

	long int z0 = FINISHINGZ(mask) + 1, z1 = STARTINGZ(mask) - 1;
	long int y0 = FINISHINGY(mask) + 1, y1 = STARTINGY(mask) - 1;
	long int x0 = FINISHINGX(mask) + 1, x1 = STARTINGX(mask) - 1;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(mask)
	{
		const RFLOAT v = A3D_ELEM(mask, k, i, j);
		if (v != 0. || std::signbit(v))
		{
			z0 = XMIPP_MIN(z0, k); z1 = XMIPP_MAX(z1, k);
			y0 = XMIPP_MIN(y0, i); y1 = XMIPP_MAX(y1, i);
			x0 = XMIPP_MIN(x0, j); x1 = XMIPP_MAX(x1, j);
		}
	}
	if (z1 < z0) // all +0.0: keep a single voxel at the grid start
	{
		z0 = z1 = STARTINGZ(mask); y0 = y1 = STARTINGY(mask); x0 = x1 = STARTINGX(mask);
	}
	if (z0 == STARTINGZ(mask) && z1 == FINISHINGZ(mask) && y0 == STARTINGY(mask) && y1 == FINISHINGY(mask) &&
	    x0 == STARTINGX(mask) && x1 == FINISHINGX(mask))
		return; // the box is the full grid: nothing to gain

	MultidimArray<RFLOAT> box;
	box.reshape(z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1);
	box.zinit = z0; box.yinit = y0; box.xinit = x0;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(box)
		A3D_ELEM(box, k, i, j) = A3D_ELEM(mask, k, i, j);

	// RELION_MULTIBODY_HOST_MEM=2: prove that the expansion restores the original array bit for bit
	if (multibodyHostMemMode() == 2)
	{
		MultidimArray<RFLOAT> full;
		full.initZeros(ZSIZE(mask), YSIZE(mask), XSIZE(mask));
		full.zinit = STARTINGZ(mask); full.yinit = STARTINGY(mask); full.xinit = STARTINGX(mask);
		FOR_ALL_ELEMENTS_IN_ARRAY3D(box)
			A3D_ELEM(full, k, i, j) = A3D_ELEM(box, k, i, j);
		if (std::memcmp(MULTIDIM_ARRAY(full), MULTIDIM_ARRAY(mask), MULTIDIM_SIZE(mask) * sizeof(RFLOAT)) != 0)
			REPORT_ERROR("RELION_MULTIBODY_HOST_MEM=2: compact body mask does not expand to the original bits");
		std::cout << " [RELION_MULTIBODY_HOST_MEM=2] compact body mask bit-exact: box " << XSIZE(box) << "x" << YSIZE(box) << "x" << ZSIZE(box)
		          << " of " << XSIZE(mask) << "x" << YSIZE(mask) << "x" << ZSIZE(mask) << std::endl;
	}
	mask.moveFrom(box);
}

bool MlModel::bodyMaskIsCompact(int imask) const
{
	if (bodyMaskKind(imask) != 0)
		return true;
	const MultidimArray<RFLOAT> &m = masks_bodies[imask];
	return body_mask_full_xdim > 0 &&
	       (ZSIZE(m) != body_mask_full_zdim || YSIZE(m) != body_mask_full_ydim || XSIZE(m) != body_mask_full_xdim);
}

double MlModel::bodyMaskBytes() const
{
	double b = 0.;
	for (size_t i = 0; i < masks_bodies.size(); i++)
		b += (double)MULTIDIM_SIZE(masks_bodies[i]) * sizeof(RFLOAT);
	for (size_t i = 0; i < masks_bodies_f.size(); i++)
		b += (double)MULTIDIM_SIZE(masks_bodies_f[i]) * sizeof(float);
	return b;
}

bool MlModel::floatBodyMask(int imask)
{
	if (sizeof(RFLOAT) <= sizeof(float))
		return false;
	MultidimArray<RFLOAT> &m = masks_bodies[imask];
	const long int n = (long int)MULTIDIM_SIZE(m);
	if (n == 0 || body_mask_full_xdim == 0)
		return false;
	const RFLOAT *src = MULTIDIM_ARRAY(m);
	for (long int q = 0; q < n; q++)
	{
		const RFLOAT back = (RFLOAT)(float)src[q];
		if (std::memcmp(&back, &src[q], sizeof(RFLOAT)) != 0)
			return false; // not representable in float: keep the double copy
	}
	if ((int)mask_kind.size() < (int)masks_bodies.size())
	{
		mask_kind.resize(masks_bodies.size(), 0);
		masks_bodies_f.resize(masks_bodies.size());
		mask_recipe_i.resize(masks_bodies.size(), -1);
		mask_recipe_o.resize(masks_bodies.size(), -1);
	}
	MultidimArray<float> &f = masks_bodies_f[imask];
	f.reshape(ZSIZE(m), YSIZE(m), XSIZE(m));
	f.zinit = STARTINGZ(m); f.yinit = STARTINGY(m); f.xinit = STARTINGX(m);
	float *dst = MULTIDIM_ARRAY(f);
	for (long int q = 0; q < n; q++)
		dst[q] = (float)src[q];
	m.clear();
	mask_kind[imask] = 1;
	return true;
}

// I102: iteratively recompute overlap variant (ibody, obody) in O(B) passes using strictly 2 full-grid buffers
// (sum_prev + out), executing the exact same floating-point operations in the exact same order as stock
// initialiseBodies. An L1-resident chunk buffer + compiler barrier separates the multiply from the subtract so
// FMA contraction cannot alter M[k] - (S_k * M[k]).
void MlModel::recomputeOverlapMask(int imask, MultidimArray<RFLOAT> &out) const
{
	const int ib = mask_recipe_i[imask], ob = mask_recipe_o[imask];
	if (ib < 0 || ob < 0 || ib >= nr_bodies || ob >= nr_bodies || ib == ob)
		REPORT_ERROR("BUG: MlModel::recomputeOverlapMask: entry is not a valid overlap recipe");

	MultidimArray<RFLOAT> sum_prev;
	{
		const MultidimArray<RFLOAT> &mi = bodyMaskFull(ib, sum_prev);
		if (&mi != &sum_prev)
			sum_prev = mi;
	}
	const long int msz = (long int)MULTIDIM_SIZE(sum_prev);
	const bool use_omp_ov = (msz > 65536)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	static constexpr long int kChunk = 4096;
	RFLOAT *sum_p = MULTIDIM_ARRAY(sum_prev);

	for (int oldobody = 0; oldobody < ob; oldobody++)
	{
		if (oldobody == ib)
			continue;
		const int ii = DIRECT_A2D_ELEM(pointer_body_overlap, ib, oldobody);
		if (bodyMaskKind(ii) != 2)
		{
			// Base mask (ii == oldobody, no prior overlap) or stored non-recipe fallback: non-recursive lookup.
			const MultidimArray<RFLOAT> &mo = bodyMaskFull(ii, out);
			if ((long int)MULTIDIM_SIZE(mo) != msz)
				REPORT_ERROR("BUG: MlModel::recomputeOverlapMask: mask size mismatch");
			const RFLOAT *old_p = MULTIDIM_ARRAY(mo);
			#pragma omp parallel for schedule(static) if(use_omp_ov)
			for (long int n = 0; n < msz; n++)
				sum_p[n] += old_p[n];
		}
		else
		{
			// Prior overlap variant (ib, oldobody): expand base mask M[oldobody] (non-recursive) and apply
			// the exact two-step stock arithmetic O = M - (S * M), S += O without FMA contraction.
			if (mask_recipe_i[ii] != ib || mask_recipe_o[ii] != oldobody)
				REPORT_ERROR("BUG: MlModel::recomputeOverlapMask: unexpected recipe in pointer_body_overlap");
			const MultidimArray<RFLOAT> &mo = bodyMaskFull(oldobody, out);
			if ((long int)MULTIDIM_SIZE(mo) != msz)
				REPORT_ERROR("BUG: MlModel::recomputeOverlapMask: mask size mismatch");
			const RFLOAT *ob_p = MULTIDIM_ARRAY(mo);
			#pragma omp parallel for schedule(static) if(use_omp_ov)
			for (long int base = 0; base < msz; base += kChunk)
			{
				const long int len = (msz - base < kChunk) ? (msz - base) : kChunk;
				RFLOAT prod[kChunk];
				for (long int j = 0; j < len; j++)
					prod[j] = sum_p[base + j] * ob_p[base + j];
#if defined(__GNUC__) || defined(__clang__)
				asm volatile("" : : "r"(prod) : "memory");
#endif
				for (long int j = 0; j < len; j++)
				{
					const RFLOAT ov = ob_p[base + j] - prod[j];
					sum_p[base + j] += ov;
				}
			}
		}
	}

	const MultidimArray<RFLOAT> &mob = bodyMaskFull(ob, out);
	if ((long int)MULTIDIM_SIZE(mob) != msz)
		REPORT_ERROR("BUG: MlModel::recomputeOverlapMask: mask size mismatch");
	if (&mob != &out)
	{
		out.reshape(mob);
		out.zinit = STARTINGZ(mob); out.yinit = STARTINGY(mob); out.xinit = STARTINGX(mob);
	}
	const RFLOAT *ob_p = MULTIDIM_ARRAY(mob);
	RFLOAT *out_p = MULTIDIM_ARRAY(out);
	#pragma omp parallel for schedule(static) if(use_omp_ov)
	for (long int base = 0; base < msz; base += kChunk)
	{
		const long int len = (msz - base < kChunk) ? (msz - base) : kChunk;
		RFLOAT prod[kChunk];
		for (long int j = 0; j < len; j++)
			prod[j] = sum_p[base + j] * ob_p[base + j];
#if defined(__GNUC__) || defined(__clang__)
		asm volatile("" : : "r"(prod) : "memory");
#endif
		for (long int j = 0; j < len; j++)
			out_p[base + j] = ob_p[base + j] - prod[j];
	}
}

// RELION_MULTIBODY_HOST_MEM=2: compare a full-grid mask view with the stock copy kept by initialiseBodies
static void checkBodyMaskView(const MultidimArray<RFLOAT> &v, const std::vector<MultidimArray<RFLOAT> > &ref, int imask)
{
	if (imask < 0 || imask >= (int)ref.size() || MULTIDIM_SIZE(ref[imask]) == 0)
		return;
	const MultidimArray<RFLOAT> &r = ref[imask];
	if (!v.sameShape(r) || STARTINGZ(v) != STARTINGZ(r) || STARTINGY(v) != STARTINGY(r) || STARTINGX(v) != STARTINGX(r) ||
	    std::memcmp(MULTIDIM_ARRAY(v), MULTIDIM_ARRAY(r), MULTIDIM_SIZE(r) * sizeof(RFLOAT)) != 0)
		REPORT_ERROR("RELION_MULTIBODY_HOST_MEM=2: body mask " + integerToString(imask) + " differs from the stock mask");
	// One line per process when the first check passes, then every 1000th, so the log shows the checks ran
	static std::atomic<long> n_ok(0);
	const long n = ++n_ok;
	if (n == 1 || n % 1000 == 0)
		std::cout << " [RELION_MULTIBODY_HOST_MEM=2] body mask views bit-identical to the stock masks: " << n << std::endl;
}

const MultidimArray<RFLOAT> &MlModel::bodyMaskFull(int imask, MultidimArray<RFLOAT> &scratch) const
{
	const MultidimArray<RFLOAT> &v = bodyMaskFullView(imask, scratch);
	if (multibodyHostMemMode() == 2)
		checkBodyMaskView(v, masks_bodies_ref, imask);
	return v;
}

const MultidimArray<RFLOAT> &MlModel::bodyMaskFullView(int imask, MultidimArray<RFLOAT> &scratch) const
{
	const char kind = bodyMaskKind(imask);
	if (kind == 2)
	{
		recomputeOverlapMask(imask, scratch);
		return scratch;
	}
	if (kind == 1)
	{
		const MultidimArray<float> &fbox = masks_bodies_f[imask];
		scratch.initZeros(body_mask_full_zdim, body_mask_full_ydim, body_mask_full_xdim); // memset: every voxel +0.0
		scratch.zinit = body_mask_full_zinit; scratch.yinit = body_mask_full_yinit; scratch.xinit = body_mask_full_xinit;
		FOR_ALL_ELEMENTS_IN_ARRAY3D(fbox)
			A3D_ELEM(scratch, k, i, j) = (RFLOAT)A3D_ELEM(fbox, k, i, j);
		return scratch;
	}
	if (!bodyMaskIsCompact(imask))
		return masks_bodies[imask];
	const MultidimArray<RFLOAT> &box = masks_bodies[imask];
	scratch.initZeros(body_mask_full_zdim, body_mask_full_ydim, body_mask_full_xdim); // memset: every voxel +0.0
	scratch.zinit = body_mask_full_zinit; scratch.yinit = body_mask_full_yinit; scratch.xinit = body_mask_full_xinit;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(box)
		A3D_ELEM(scratch, k, i, j) = A3D_ELEM(box, k, i, j);
	return scratch;
}

void MlModel::initialiseBodies(FileName fn_masks, FileName fn_root_out, bool also_initialise_rest, int rank)
{
	MetaDataTable MD;
	MD.read(fn_masks);
	if (!MD.containsLabel(EMDL_BODY_MASK_NAME))
		REPORT_ERROR("ERROR MlModel::initialiseBodyMasks: body-mask STAR file does not contain rlnBodyMaskName label.");

	nr_bodies = 0;
	masks_bodies.resize(MD.numberOfObjects());
	mask_kind.assign(MD.numberOfObjects(), 0);
	masks_bodies_f.clear();
	masks_bodies_f.resize(MD.numberOfObjects());
	mask_recipe_i.assign(MD.numberOfObjects(), -1);
	mask_recipe_o.assign(MD.numberOfObjects(), -1);
	masks_bodies_ref.clear();
	masks_bodies_ref.resize(MD.numberOfObjects());
	body_mask_full_zdim = body_mask_full_ydim = body_mask_full_xdim = 0; // set again by the first compactBodyMask()
	body_mask_full_zinit = body_mask_full_yinit = body_mask_full_xinit = 0;
	com_bodies.resize(MD.numberOfObjects());
	rotate_direction_bodies.resize(MD.numberOfObjects());
	orient_bodies.resize(MD.numberOfObjects());
	sigma_tilt_bodies.resize(MD.numberOfObjects());
	sigma_psi_bodies.resize(MD.numberOfObjects());
	sigma_offset_bodies.resize(MD.numberOfObjects());
	keep_fixed_bodies.resize(MD.numberOfObjects());
	max_radius_mask_bodies.resize(MD.numberOfObjects());
	FileName fn_mask;
	Image<RFLOAT> Imask;
	std::vector<int> relatives_to;
	Matrix1D<RFLOAT> one_direction(3);
	bool has_rotate_directions = false;
	FOR_ALL_OBJECTS_IN_METADATA_TABLE(MD)
	{
		MD.getValue(EMDL_BODY_MASK_NAME, fn_mask);
		Imask.read(fn_mask);
		RFLOAT minval, maxval;
		Imask().computeDoubleMinMax(minval, maxval);
		if (minval < 0. || maxval > 1.)
			REPORT_ERROR("ERROR: the mask " + fn_mask + " has values outside the range [0,1]");

		Imask().setXmippOrigin();
		masks_bodies[nr_bodies] = Imask();
		if (compact_body_masks && !norm_body_mask_overlap)
		{
			if (multibodyHostMemMode() == 2)
				masks_bodies_ref[nr_bodies] = Imask();
			compactBodyMask(masks_bodies[nr_bodies]);
			floatBodyMask(nr_bodies);
		}
		Imask.setSamplingRateInHeader(pixel_size);
		// find center-of-mass for rotations around it
		int mydim = Imask().getDim();
		Matrix1D<RFLOAT> com(mydim);
		Imask().centerOfMass(com);
		com_bodies[nr_bodies].resize(3);
		XX(com_bodies[nr_bodies]) = ROUND(XX(com)); // ROUND so no interpolation artifacts in selfTranslate(Iref)
		YY(com_bodies[nr_bodies]) = ROUND(YY(com));
		if (mydim == 3)
			ZZ(com_bodies[nr_bodies]) = ROUND(ZZ(com));
		else
			ZZ(com_bodies[nr_bodies]) = 0.;
		// find maximum radius of mask around it's COM
		int max_d2 = 0;
		{
			const RFLOAT com_x = XX(com);
			const RFLOAT com_y = YY(com);
			const RFLOAT com_z = (mydim == 3) ? ZZ(com) : (RFLOAT)0.;
			const long int z0 = STARTINGZ(Imask()), z1 = FINISHINGZ(Imask());
			const long int y0 = STARTINGY(Imask()), y1 = FINISHINGY(Imask());
			const long int x0 = STARTINGX(Imask()), x1 = FINISHINGX(Imask());
			const bool use_omp = (ZSIZE(Imask()) > 1 && NZYXSIZE(Imask()) > 65536)
#ifdef _OPENMP
				&& !omp_in_parallel()
#endif
				;
			#pragma omp parallel for schedule(static) reduction(max:max_d2) if(use_omp)
			for (long int k = z0; k <= z1; k++)
			{
				const RFLOAT dz = (RFLOAT)k - com_z;
				const RFLOAT dz2 = dz * dz;
				for (long int i = y0; i <= y1; i++)
				{
					const RFLOAT dy = (RFLOAT)i - com_y;
					const RFLOAT dyz2 = dz2 + dy * dy;
					const RFLOAT *row = &A3D_ELEM(Imask(), k, i, 0);
					for (long int j = x0; j <= x1; j++)
					{
						if (row[j] > 0.05)
						{
							const RFLOAT dx = (RFLOAT)j - com_x;
							const int d2 = (int)(dyz2 + dx * dx);
							if (d2 > max_d2) max_d2 = d2;
						}
					}
				}
			}
		}
		max_radius_mask_bodies[nr_bodies] = CEIL(pixel_size * sqrt((RFLOAT)max_d2));

		// Get which body to rotate relative to
		int relative_to = -1;
		if (MD.containsLabel(EMDL_BODY_ROTATE_RELATIVE_TO))
		{
			MD.getValue(EMDL_BODY_ROTATE_RELATIVE_TO, relative_to);
			relative_to--;// numbering in STAR file starts with 1
		}
		relatives_to.push_back(relative_to);

		if (MD.containsLabel(EMDL_BODY_ROTATE_DIRECTION_X) &&
		    MD.containsLabel(EMDL_BODY_ROTATE_DIRECTION_Y) &&
		    MD.containsLabel(EMDL_BODY_ROTATE_DIRECTION_Z))
		{
			has_rotate_directions = true;
			MD.getValue(EMDL_BODY_ROTATE_DIRECTION_X, XX(one_direction));
			MD.getValue(EMDL_BODY_ROTATE_DIRECTION_Y, YY(one_direction));
			MD.getValue(EMDL_BODY_ROTATE_DIRECTION_Z, ZZ(one_direction));
			rotate_direction_bodies.push_back(one_direction);
		}

		RFLOAT val;
		if (MD.containsLabel(EMDL_BODY_SIGMA_ANG))
		{
			MD.getValue(EMDL_BODY_SIGMA_ANG, val);
			sigma_tilt_bodies[nr_bodies] = val;
			sigma_psi_bodies[nr_bodies] = val;
		}
		else
		{
			if (!(MD.containsLabel(EMDL_BODY_SIGMA_TILT) && MD.containsLabel(EMDL_BODY_SIGMA_PSI)) )
				REPORT_ERROR("ERROR: either provide rlnBodySigmaAngles OR provide rlnBodySigmaTilt and rlnBodySigmaPsi in the body STAR file.");
			MD.getValue(EMDL_BODY_SIGMA_TILT, val);
			sigma_tilt_bodies[nr_bodies] = val;
			MD.getValue(EMDL_BODY_SIGMA_PSI, val);
			sigma_psi_bodies[nr_bodies] = val;
		}

		if (MD.getValue(EMDL_BODY_SIGMA_OFFSET_ANGSTROM, val))
		{
			sigma_offset_bodies[nr_bodies] = val;
		}
		else if (MD.getValue(EMDL_BODY_SIGMA_OFFSET, val))
		{
			val *= pixel_size;
		}
		else
		{
			REPORT_ERROR("ERROR: the body STAR file should contain a rlnBodySigmaOffsetAngst column for the prior on the offsets for each body");
		}

		// Also write the mask with the standard name to disk
		fn_mask.compose(fn_root_out + "_body", nr_bodies + 1, "", 3); // body number from 1 to K!
		fn_mask += "_mask.mrc";

		if (rank == 0)
			Imask.write(fn_mask);

		// update counter at the end!
		nr_bodies++;
	}
	if (compact_body_masks)
		Imask.clear();

	// Now that we have the COMs, also get the orientation matrix and the direction of rotation for each body
	for (int ibody = 0; ibody < nr_bodies; ibody++)
	{
		if (relatives_to[ibody] >= 0)
		{
			// If another body was given in the input STAR file, rotate this body wrt the COM of the other body
			rotate_direction_bodies[ibody] = com_bodies[relatives_to[ibody]];
			rotate_direction_bodies[ibody] -= com_bodies[ibody];
		}
		else if (has_rotate_directions)
		{
			// If the rotation vector is specified directly, just use this one
		}
		else
		{
			// if no relative-bodies, nor explicit rotation directions are specified in the STAR file, then rotate relative to (0,0,0)
			rotate_direction_bodies[ibody].initZeros();
			rotate_direction_bodies[ibody] -= com_bodies[ibody];
		}

		rotate_direction_bodies[ibody].selfNormalize();
		alignWithZ(-rotate_direction_bodies[ibody], orient_bodies[ibody], false);
	}

	if (also_initialise_rest)
	{
		if (Iref.size() != 1)
			REPORT_ERROR("BUG: at this point, there should only be a single reference!");

		for (int ibody = 1; ibody < nr_bodies; ibody++)
		{

			Iref.push_back(Iref[0]);
			tau2_class.push_back(tau2_class[0]);
			fsc_halves_class.push_back(fsc_halves_class[0]);
			sigma2_class.push_back(sigma2_class[0]);
			data_vs_prior_class.push_back(data_vs_prior_class[0]);
			fourier_coverage_class.push_back(fourier_coverage_class[0]);
			acc_rot.push_back(acc_rot[0]);
			acc_trans.push_back(acc_trans[0]);
			estimated_resolution.push_back(estimated_resolution[0]);
			total_fourier_coverage.push_back(total_fourier_coverage[0]);
			if (ref_dim==2)
				prior_offset_class.push_back(prior_offset_class[0]);
			orientability_contrib.push_back(orientability_contrib[0]);
			PPref.push_back(PPref[0]);
			pdf_direction.push_back(pdf_direction[0]);

			// If all sigmas are zero, ignore this body in the refinement
			if (sigma_tilt_bodies[ibody] < 0.001 &&
			    sigma_psi_bodies[ibody] < 0.001 &&
			    sigma_offset_bodies[ibody] < 0.001)
				keep_fixed_bodies[ibody] = 1;
			else
				keep_fixed_bodies[ibody] = 0;
		}

		// If provided a specific reference, re-set the corresponding Iref entry
		if (MD.containsLabel(EMDL_BODY_REFERENCE_NAME))
		{
			int ibody = 0;
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(MD)
			{
				FileName fn_ref;
				MD.getValue(EMDL_BODY_REFERENCE_NAME, fn_ref);
				if (fn_ref != "None")
				{
					Image<RFLOAT> img;
					img.read(fn_ref);
					img().setXmippOrigin();
					Iref[ibody] = img();
				}
				ibody++;
			}
		}
	}

	// Find the overlap of the bodies, and extend the Iref, PPref and masks_bodies vectors
	pointer_body_overlap.resize(nr_bodies, nr_bodies);
	pointer_body_overlap_inv.resize(nr_bodies);

//#define DEBUG_OVERLAP
	if (norm_body_mask_overlap)
	{
		MultidimArray<RFLOAT> sum_mask = masks_bodies[0];
		for (int ibody = 1; ibody < nr_bodies; ibody++)
			sum_mask += masks_bodies[ibody];

		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(sum_mask)
			if (DIRECT_A1D_ELEM(sum_mask, i) > 1.)
				for (int ibody = 0; ibody < nr_bodies; ibody++)
					DIRECT_A1D_ELEM(masks_bodies[ibody], i) /= DIRECT_A1D_ELEM(sum_mask, i);

		for (int ibody = 0; ibody < nr_bodies; ibody++)
		{
			for (int obody = 0; obody < nr_bodies; obody++)
				DIRECT_A2D_ELEM(pointer_body_overlap, ibody, obody) = obody;
			pointer_body_overlap_inv[ibody] = ibody;
		}
		if (compact_body_masks)
			for (int ibody = 0; ibody < nr_bodies; ibody++)
			{
				if (multibodyHostMemMode() == 2)
					masks_bodies_ref[ibody] = masks_bodies[ibody]; // the normalised masks are the stock ones here
				compactBodyMask(masks_bodies[ibody]);
			}

#ifdef DEBUG_OVERLAP
		for (int ibody = 0; ibody < nr_bodies; ibody++)
		{
			Image<RFLOAT> It;
			FileName fnt;
			MultidimArray<RFLOAT> dbg_view;
			It() = bodyMaskFull(ibody, dbg_view);
			fnt = "mask_ibody"+integerToString(ibody)+".spi";
			It.write(fnt);
			std::cerr << " PPref.size()= " << PPref.size() << std::endl;
		}
#endif
	}
	else
	{
		// Compact storage: every operand below is a bit-exact full-grid view, so the arithmetic is the stock one.
		MultidimArray<RFLOAT> mask_view;
		if (compact_body_masks)
			masks_bodies.reserve((size_t)nr_bodies * (size_t)nr_bodies);
		for (int ibody = 0; ibody < nr_bodies; ibody++)
		{
#ifdef DEBUG_OVERLAP
			Image<RFLOAT> It;
			FileName fnt;
			It() = bodyMaskFull(ibody, mask_view);
			fnt = "mask_ibody"+integerToString(ibody)+".spi";
			It.write(fnt);
#endif
			for (int obody = 0; obody < nr_bodies; obody++)
			{
				if (ibody == obody)
				{
					DIRECT_A2D_ELEM(pointer_body_overlap, ibody, obody) = obody;
					pointer_body_overlap_inv[obody] = obody;
				}
				else
				{
					// Sum all the previously done obody masks to see whether there is also overlap with any of them
					MultidimArray<RFLOAT> overlap_mask(bodyMaskFull(ibody, mask_view));
					const long int msz = (long int)MULTIDIM_SIZE(overlap_mask);
					const bool use_omp_ov = (msz > 65536)
#ifdef _OPENMP
						&& !omp_in_parallel()
#endif
						;
					RFLOAT *ov_p = MULTIDIM_ARRAY(overlap_mask);
					for (int oldobody = 0; oldobody < obody; oldobody++)
					{
						if (oldobody != ibody)
						{
							int ii = DIRECT_A2D_ELEM(pointer_body_overlap, ibody, oldobody);
							const RFLOAT *old_p = MULTIDIM_ARRAY(bodyMaskFull(ii, mask_view));
							#pragma omp parallel for schedule(static) if(use_omp_ov)
							for (long int n = 0; n < msz; n++)
								ov_p[n] += old_p[n];
						}
					}
					// Calculate the overlap between the sum of ibody and all the old obodies until now
					const RFLOAT *ob_p = MULTIDIM_ARRAY(bodyMaskFull(obody, mask_view));
					RFLOAT overlap_sum = 0.;
					#pragma omp parallel for schedule(static) reduction(+:overlap_sum) if(use_omp_ov)
					for (long int n = 0; n < msz; n++)
					{
						const RFLOAT v = ov_p[n] * ob_p[n];
						ov_p[n] = v;
						overlap_sum += v;
					}
					// If there is overlap, generate another PPref
					if (overlap_sum > 0.)
					{
						// Calculate the mask that has the overlap subtracted from the obody mask
						#pragma omp parallel for schedule(static) if(use_omp_ov)
						for (long int n = 0; n < msz; n++)
							ov_p[n] = ob_p[n] - ov_p[n];
						// set the right pointer in the 2D matrix
						DIRECT_A2D_ELEM(pointer_body_overlap, ibody, obody) = PPref.size();
						//std::cerr << " ibody= " << ibody << " obody= " << obody << " overlap= " << overlap_mask.sum() << " icc= " << PPref.size() << std::endl;
						// Extend the two vectors here!
						PPref.push_back(PPref[obody]);
						if (compact_body_masks)
						{
							// I102: keep only the recipe; recomputing must reproduce this mask bit for bit
							const int e = (int)masks_bodies.size();
							masks_bodies_ref.push_back(multibodyHostMemMode() == 2 ? overlap_mask : MultidimArray<RFLOAT>());
							masks_bodies.push_back(MultidimArray<RFLOAT>());
							masks_bodies_f.push_back(MultidimArray<float>());
							mask_kind.push_back(2);
							mask_recipe_i.push_back(ibody);
							mask_recipe_o.push_back(obody);
							recomputeOverlapMask(e, mask_view);
							const bool same = mask_view.sameShape(overlap_mask) &&
								STARTINGZ(mask_view) == STARTINGZ(overlap_mask) && STARTINGY(mask_view) == STARTINGY(overlap_mask) &&
								STARTINGX(mask_view) == STARTINGX(overlap_mask) &&
								std::memcmp(MULTIDIM_ARRAY(mask_view), MULTIDIM_ARRAY(overlap_mask), MULTIDIM_SIZE(mask_view) * sizeof(RFLOAT)) == 0;
							if (!same && multibodyHostMemMode() == 2)
								REPORT_ERROR("RELION_MULTIBODY_HOST_MEM=2: overlap mask not reproduced bit for bit on recomputation");
							if (!same)
							{
								if (rank == 0)
									std::cerr << " WARNING: multi-body overlap mask " << ibody + 1 << "/" << obody + 1
									          << " not reproduced bit for bit on recomputation; keeping a stored copy" << std::endl;
								mask_kind[e] = 0;
								mask_recipe_i[e] = mask_recipe_o[e] = -1;
								compactBodyMask(overlap_mask);
								masks_bodies[e].moveFrom(overlap_mask);
							}
						}
						else
						{
							masks_bodies.push_back(overlap_mask);
							masks_bodies_ref.push_back(MultidimArray<RFLOAT>());
						}
						// And keep track of which ibody this entry belonged to
						pointer_body_overlap_inv.push_back(obody);

#ifdef DEBUG_OVERLAP
						It() = bodyMaskFull((int)masks_bodies.size() - 1, mask_view);
						fnt = "mask_ibody"+integerToString(ibody)+"_obody"+integerToString(obody)+"_overlap.spi";
						It.write(fnt);
						std::cerr << " PPref.size()= " << PPref.size() << std::endl;
#endif
					}
					else
						// if there is no overlap: just point to the original obody
						DIRECT_A2D_ELEM(pointer_body_overlap, ibody, obody) = obody;
				}
			}
		}
	}
}


void MlModel::writeBildFileBodies(FileName fn_bild)
{

	std::ofstream fh_bild;
	fh_bild.open(fn_bild.c_str(), std::ios::out);
	if (!fh_bild)
		REPORT_ERROR("HealpixSampling::writeBildFileOrientationalDistribution: cannot open " + fn_bild);

	RFLOAT xcen = -STARTINGX(Iref[0]) * pixel_size;
	RFLOAT ycen = -STARTINGY(Iref[0]) * pixel_size;
	RFLOAT zcen = -STARTINGZ(Iref[0]) * pixel_size;
	// Place a black sphere in the centre of the box
	fh_bild << ".color 0 0 0 " << std::endl;
	fh_bild << ".sphere " << xcen << " " << ycen << " " << zcen << " 3 "  << std::endl;
	for (int ibody = 0; ibody < nr_bodies; ibody++)
	{
		// Sample evenly colors from the rainbow
		RFLOAT r, g, b;
		HSL2RGB((RFLOAT)ibody/(RFLOAT)nr_bodies, 1.0, 0.5, r, g, b);
		fh_bild << ".color " << r << " " << g << " " << b << std::endl;

		// Place a sphere at the centre-of-mass
		RFLOAT x = XX(com_bodies[ibody]) * pixel_size;
		RFLOAT y = YY(com_bodies[ibody]) * pixel_size;
		RFLOAT z = ZZ(com_bodies[ibody]) * pixel_size;
		// Add the center of the box to the coordinates
		x += pixel_size + xcen;
		y += pixel_size + ycen;
		z += pixel_size + zcen;
		fh_bild << ".sphere " << x << " " << y << " " << z << " 3 "  << std::endl;
		// Add a label
		fh_bild << ".cmov " << x+5 << " " << y+5 << " " << z+5 << std::endl;
		fh_bild << "body " << ibody+1 << std::endl;
		// Add an arrow for the direction of the rotation
		RFLOAT length = 10.;
		fh_bild << ".arrow " << x << " " << y << " " << z << " "
		        << x + length*XX(rotate_direction_bodies[ibody]) * pixel_size << " "
		        << y + length*YY(rotate_direction_bodies[ibody]) * pixel_size << " "
		        << z + length*ZZ(rotate_direction_bodies[ibody]) * pixel_size << " 1 " << std::endl;
	}

	// Close and write file to disc
	fh_bild.close();

}


void MlModel::setFourierTransformMaps(bool update_tau2_spectra, int nr_threads, RFLOAT strict_lowres_exp,
		   const MultidimArray<RFLOAT> *fourier_mask,
		   const std::vector<void*> *dst_tex_arrays_3d,
		   std::vector<bool> *did_direct_uploads,
		   const std::vector<int> *gpu_devices,
		   const MultidimArray<RFLOAT> *focused_mask,
		   const Matrix1D<RFLOAT> *focused_com)
{
	int min_ires = -1;
	if (strict_lowres_exp > 0)
	{
		min_ires = ROUND(pixel_size * ori_size / strict_lowres_exp);
	}

	const int n_ppref = (int)PPref.size();
	if (did_direct_uploads != NULL)
		did_direct_uploads->assign((size_t)n_ppref, false);

	const bool in_parallel =
#ifdef _OPENMP
		(omp_in_parallel() != 0);
#else
		false;
#endif

	// Class-level OpenMP for Class2D (ref_dim == 2, nr_bodies == 1, multiple classes)
	const bool do_omp_2d = (ref_dim == 2 && n_ppref > 1 && nr_bodies == 1 && nr_threads > 1 && !in_parallel);

	// Non-MPI multi-GPU round-robin dispatch for multi-class 3D (e.g. InitialModel / Class3D),
	// now also supporting direct per-GPU 3D texture uploads (Wave F-C)
	const bool do_multi_gpu_3d = (!do_omp_2d && do_gpu && ref_dim == 3 && n_ppref > 1 && nr_bodies == 1 &&
	                              gpu_devices != NULL && gpu_devices->size() > 1 &&
	                              (dst_tex_arrays_3d == NULL || dst_tex_arrays_3d->empty() || dst_tex_arrays_3d->size() == (size_t)n_ppref) &&
	                              !in_parallel);

	// CPU-SA4: RAM-aware class-parallel 3D CPU setFourierTransformMaps
	const int par3d_m = cpu_sa::par3dMode();
	const bool do_cpu_par_3d = (!do_omp_2d && !do_multi_gpu_3d && !do_gpu && ref_dim == 3 &&
	                            n_ppref > 1 && nr_bodies == 1 && nr_threads > 1 && !in_parallel &&
	                            par3d_m > 0);
	if (do_cpu_par_3d)
	{
		int n_heavy = 0;
		for (int ic = 0; ic < n_ppref; ic++)
		{
			if (PPrefRank.size() <= 1 || PPrefRank[ic])
				n_heavy++;
		}
		if (n_heavy > 1)
		{
			int padoridim = ROUND(padding_factor * (RFLOAT)ori_size);
			padoridim += (padoridim % 2);
			const uint64_t pd = (uint64_t)std::max(1, padoridim);
			const uint64_t ws_bytes = std::max<uint64_t>(1ULL << 20, 4ULL * pd * pd * pd * (uint64_t)sizeof(RFLOAT));
			const uint64_t avail_ram = PoolPrefetch::queryAvailableRamBytes();
			uint64_t rank_div = (PPrefRank.size() > 1 && n_heavy > 0)
				? (uint64_t)std::max(1, (n_ppref + n_heavy - 1) / n_heavy)
				: 1ULL;
			const char *lsize_env = std::getenv("OMPI_COMM_WORLD_LOCAL_SIZE");
			if (lsize_env == NULL || lsize_env[0] == '\0') lsize_env = std::getenv("PMI_LOCAL_SIZE");
			if (lsize_env != NULL && lsize_env[0] != '\0')
				rank_div = std::max<uint64_t>(rank_div, (uint64_t)std::max(1, std::atoi(lsize_env) - 1));
			int max_by_ram = (avail_ram > 0)
				? (int)std::max<uint64_t>(1ULL, (uint64_t)((double)avail_ram * 0.70) / (ws_bytes * rank_div))
				: 1;
			const int cand_par = std::min<int>(n_heavy, std::min<int>(nr_threads, max_by_ram));
			const int n_cls_par = (par3d_m == 2 || cand_par >= 6 || (cand_par >= 2 && cand_par == nr_threads)) ? cand_par : 1;
			if (n_cls_par > 1)
			{
				const int sub_thr = std::max(1, nr_threads / n_cls_par);

				auto runOneClassCpu = [&](int iclass, int c_threads, FourierTransformer *ltrans)
				{
					const bool do_heavy = (PPrefRank.size() > 1) ? PPrefRank[iclass] : true;
					MultidimArray<RFLOAT> Irefp_storage;
					MultidimArray<RFLOAT> *Irefp_ptr = &Irefp_storage;
					if (!do_heavy)
					{
						Irefp_storage.reshape(2, 2, 2);
					}
					else if (focused_mask != NULL && NZYXSIZE(*focused_mask) > 0)
					{
						const bool com_nonzero = (focused_com != NULL && focused_com->size() >= 3 &&
							(XX(*focused_com) != (RFLOAT)0. || YY(*focused_com) != (RFLOAT)0. || ZZ(*focused_com) != (RFLOAT)0.));
						if (com_nonzero)
						{
							MultidimArray<RFLOAT> tmp_masked;
							if (Iref[iclass].sameShape(*focused_mask))
							{
								tmp_masked.reshape(Iref[iclass]);
								const long int nsz = (long int)MULTIDIM_SIZE(Iref[iclass]);
								const RFLOAT *ref_p = MULTIDIM_ARRAY(Iref[iclass]);
								const RFLOAT *msk_p = MULTIDIM_ARRAY(*focused_mask);
								RFLOAT *dst_p = MULTIDIM_ARRAY(tmp_masked);
								for (long int n = 0; n < nsz; n++)
									dst_p[n] = ref_p[n] * msk_p[n];
							}
							else
							{
								tmp_masked = Iref[iclass] * (*focused_mask);
							}
							tmp_masked.setXmippOrigin();
							Irefp_storage.reshape(tmp_masked);
							Irefp_storage.setXmippOrigin();
							translate(tmp_masked, Irefp_storage, -(*focused_com), DONT_WRAP);
						}
						else
						{
							if (Iref[iclass].sameShape(*focused_mask))
							{
								Irefp_storage.reshape(Iref[iclass]);
								const long int nsz = (long int)MULTIDIM_SIZE(Iref[iclass]);
								const RFLOAT *ref_p = MULTIDIM_ARRAY(Iref[iclass]);
								const RFLOAT *msk_p = MULTIDIM_ARRAY(*focused_mask);
								RFLOAT *dst_p = MULTIDIM_ARRAY(Irefp_storage);
								for (long int n = 0; n < nsz; n++)
									dst_p[n] = ref_p[n] * msk_p[n];
							}
							else
							{
								Irefp_storage = Iref[iclass] * (*focused_mask);
							}
							Irefp_storage.setXmippOrigin();
						}
					}
					else
					{
						Irefp_ptr = &Iref[iclass];
					}

					if (update_tau2_spectra && iclass < nr_classes * nr_bodies)
					{
						PPref[iclass].computeFourierTransformMap(
							*Irefp_ptr, tau2_class[iclass], current_size, c_threads, true, do_heavy,
							min_ires, fourier_mask, false, 0, -1, ltrans, NULL, NULL);
					}
					else
					{
						MultidimArray<RFLOAT> dummy;
						PPref[iclass].computeFourierTransformMap(
							*Irefp_ptr, dummy, current_size, c_threads, true, do_heavy,
							min_ires, fourier_mask, false, 0, -1, ltrans, NULL, NULL);
					}
				};

				{
					ScopedFftwPlanThreads fftw_guard(sub_thr);
					std::exception_ptr eptr = nullptr;
					#pragma omp parallel num_threads(n_cls_par)
					{
						FourierTransformer ltransformer;
						#pragma omp for schedule(dynamic, 1)
						for (int iclass = 0; iclass < n_ppref; iclass++)
						{
							if (eptr)
								continue;
							try
							{
								runOneClassCpu(iclass, sub_thr, &ltransformer);
							}
							catch (...)
							{
								#pragma omp critical(MlModel_setFT_cpu3d_exc)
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

				static std::atomic<bool> cpu3d_setft_checked{false};
				if (par3d_m == 2 && !cpu3d_setft_checked.exchange(true))
				{
					std::vector<MultidimArray<Complex> > par_data((size_t)n_ppref);
					std::vector<MultidimArray<RFLOAT> > par_tau((size_t)n_ppref);
					for (int ic = 0; ic < n_ppref; ic++)
					{
						par_data[ic] = PPref[ic].data;
						if (update_tau2_spectra && ic < nr_classes * nr_bodies)
							par_tau[ic] = tau2_class[ic];
					}
					for (int ic = 0; ic < n_ppref; ic++)
						runOneClassCpu(ic, nr_threads, NULL);

					double max_rel = 0.0;
					for (int ic = 0; ic < n_ppref; ic++)
					{
						const long int nsz = (long int)MULTIDIM_SIZE(PPref[ic].data);
						if (nsz != (long int)MULTIDIM_SIZE(par_data[ic]))
							REPORT_ERROR("RELION_CPU_3D_CLASS_PAR=2 setFourierTransformMaps shape mismatch");
						const Complex *a = MULTIDIM_ARRAY(par_data[ic]);
						const Complex *b = MULTIDIM_ARRAY(PPref[ic].data);
						double num = 0.0, den = 0.0;
						for (long int n = 0; n < nsz; n++)
						{
							const double dr = (double)a[n].real - (double)b[n].real;
							const double di = (double)a[n].imag - (double)b[n].imag;
							if (!std::isfinite(dr) || !std::isfinite(di))
								REPORT_ERROR("RELION_CPU_3D_CLASS_PAR=2 setFourierTransformMaps non-finite value");
							num += dr * dr + di * di;
							den += (double)b[n].real * (double)b[n].real + (double)b[n].imag * (double)b[n].imag;
						}
						const double rel = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
						if (rel > max_rel) max_rel = rel;
						PPref[ic].data = par_data[ic];
						if (update_tau2_spectra && ic < nr_classes * nr_bodies)
							tau2_class[ic] = par_tau[ic];
					}
#ifdef RELION_SINGLE_PRECISION
					const double tol = 1e-5;
#else
					const double tol = 1e-11;
#endif
					if (max_rel > tol)
						REPORT_ERROR("RELION_CPU_3D_CLASS_PAR=2 setFourierTransformMaps self-check FAILED: rel=" + std::to_string(max_rel));
					std::cout << " [RELION_CPU_3D_CLASS_PAR=2] setFourierTransformMaps PASS (n_cls_par=" << n_cls_par
					          << ", sub_thr=" << sub_thr << ", max_rel=" << max_rel << ")" << std::endl;
				}
				return;
			}
		}
	}

	if (do_omp_2d)
	{
		const int n_omp = std::min(nr_threads, n_ppref);
		ScopedFftwPlanThreads fftw_guard(1);
		std::exception_ptr eptr = nullptr;

		#pragma omp parallel num_threads(n_omp)
		{
			FourierTransformer ltransformer;
			#pragma omp for schedule(dynamic, 1)
			for (int iclass = 0; iclass < n_ppref; iclass++)
			{
				if (eptr)
					continue;
				try
				{
					bool do_heavy = (PPrefRank.size() > 1) ? PPrefRank[iclass] : true;
					MultidimArray<RFLOAT> Irefp_storage;
					MultidimArray<RFLOAT> *Irefp_ptr = &Irefp_storage;
					if (!do_heavy)
					{
						Irefp_storage.reshape(2, 2);
					}
					else
					{
						Irefp_ptr = &Iref[iclass];
					}

					if (update_tau2_spectra && iclass < nr_classes * nr_bodies)
					{
						PPref[iclass].computeFourierTransformMap(
							*Irefp_ptr, tau2_class[iclass], current_size, 1, true, do_heavy,
							min_ires, fourier_mask, false, 0, -1, &ltransformer, NULL, NULL);
					}
					else
					{
						MultidimArray<RFLOAT> dummy;
						PPref[iclass].computeFourierTransformMap(
							*Irefp_ptr, dummy, current_size, 1, true, do_heavy,
							min_ires, fourier_mask, false, 0, -1, &ltransformer, NULL, NULL);
					}
				}
				catch (...)
				{
					#pragma omp critical(MlModel_setFT_exc)
					{
						if (!eptr)
							eptr = std::current_exception();
					}
				}
			}
		}
		if (eptr)
			std::rethrow_exception(eptr);
		return;
	}

	if (do_multi_gpu_3d)
	{
		const int n_gpu_threads = std::min<int>((int)gpu_devices->size(), n_ppref);
		const int threads_per_gpu = std::max(1, nr_threads / n_gpu_threads);
		// Set global FFTW plan thread count BEFORE entering OpenMP region so any CPU fallback never oversubscribes
		ScopedFftwPlanThreads fftw_guard(threads_per_gpu);
		std::exception_ptr eptr = nullptr;
		std::vector<char> direct_ok_flags((size_t)n_ppref, 0);

		#pragma omp parallel for schedule(static, 1) num_threads(n_gpu_threads)
		for (int iclass = 0; iclass < n_ppref; iclass++)
		{
			if (eptr)
				continue;
			try
			{
				bool do_heavy = (PPrefRank.size() > 1) ? PPrefRank[iclass] : true;
				MultidimArray<RFLOAT> Irefp_storage;
				MultidimArray<RFLOAT> *Irefp_ptr = &Irefp_storage;
				if (!do_heavy)
				{
					Irefp_storage.reshape(2, 2, 2);
				}
				else if (focused_mask != NULL && NZYXSIZE(*focused_mask) > 0)
				{
					MultidimArray<RFLOAT> tmp_masked;
					if (Iref[iclass].sameShape(*focused_mask))
					{
						tmp_masked.reshape(Iref[iclass]);
						const long int nsz = (long int)MULTIDIM_SIZE(Iref[iclass]);
						const RFLOAT *ref_p = MULTIDIM_ARRAY(Iref[iclass]);
						const RFLOAT *msk_p = MULTIDIM_ARRAY(*focused_mask);
						RFLOAT *dst_p = MULTIDIM_ARRAY(tmp_masked);
						for (long int n = 0; n < nsz; n++)
							dst_p[n] = ref_p[n] * msk_p[n];
					}
					else
					{
						tmp_masked = Iref[iclass] * (*focused_mask);
					}
					tmp_masked.setXmippOrigin();
					const bool com_nonzero = (focused_com != NULL && focused_com->size() >= 3 &&
						(XX(*focused_com) != (RFLOAT)0. || YY(*focused_com) != (RFLOAT)0. || ZZ(*focused_com) != (RFLOAT)0.));
					if (com_nonzero)
					{
						Irefp_storage.reshape(tmp_masked);
						Irefp_storage.setXmippOrigin();
						translate(tmp_masked, Irefp_storage, -(*focused_com), DONT_WRAP);
					}
					else
					{
						Irefp_storage.moveFrom(tmp_masked);
						Irefp_storage.setXmippOrigin();
					}
				}
				else
				{
					Irefp_ptr = &Iref[iclass];
				}
				const int dev_id = (*gpu_devices)[(size_t)iclass % gpu_devices->size()];
				void *dst_tex = (dst_tex_arrays_3d != NULL && iclass < (int)dst_tex_arrays_3d->size())
				                ? (*dst_tex_arrays_3d)[iclass] : NULL;
				bool direct_ok = false;
				if (update_tau2_spectra && iclass < nr_classes * nr_bodies)
				{
					PPref[iclass].computeFourierTransformMap(
						*Irefp_ptr, tau2_class[iclass], current_size, threads_per_gpu, true, do_heavy,
						min_ires, fourier_mask, do_gpu, free_gpu_memory_bytes, dev_id, NULL,
						dst_tex, (did_direct_uploads != NULL ? &direct_ok : NULL));
				}
				else
				{
					MultidimArray<RFLOAT> dummy;
					PPref[iclass].computeFourierTransformMap(
						*Irefp_ptr, dummy, current_size, threads_per_gpu, true, do_heavy,
						min_ires, fourier_mask, do_gpu, free_gpu_memory_bytes, dev_id, NULL,
						dst_tex, (did_direct_uploads != NULL ? &direct_ok : NULL));
				}
				if (did_direct_uploads != NULL)
					direct_ok_flags[iclass] = direct_ok ? 1 : 0;
			}
			catch (...)
			{
				#pragma omp critical(MlModel_setFT_exc)
				{
					if (!eptr)
						eptr = std::current_exception();
				}
			}
		}
		if (eptr)
			std::rethrow_exception(eptr);
		if (did_direct_uploads != NULL)
		{
			for (int iclass = 0; iclass < n_ppref; iclass++)
				(*did_direct_uploads)[iclass] = (direct_ok_flags[iclass] != 0);
		}
		return;
	}

	// Note that PPref.size() can be bigger than nr_bodies in multi-body refinement, due to extra PPrefs needed for overlapping bodies
	// These only exist in PPref form, they are not needed for reconstructions, only for subtractions in getFourierTransformsAndCtfs
	const int mstep_pipe = multibodyMstepPipeMode();
	const bool do_mb_overlap_prep = (nr_bodies > 1 && n_ppref > 1 && mstep_pipe >= 1 && !in_parallel &&
	                                 (do_gpu || mstep_pipe == 2));

	auto prepareBodyVolume = [&](int cls, MultidimArray<RFLOAT> &out_vol, MultidimArray<RFLOAT> &mask_scratch, int prep_threads)
	{
		// ibody deals with overlapping bodies here, as cls can be larger than nr_bodies when bodies overlap,
		// but there are only nr_bodies Iref; ibody is the number of the original body (max nr_bodies)
		const int ibody = pointer_body_overlap_inv[cls];
		// Full-grid mask view (bit-exact expansion when masks are stored compactly; preserves RELION_MULTIBODY_HOST_MEM=2 checks)
		const MultidimArray<RFLOAT> &mask_i = bodyMaskFull(cls, mask_scratch);
		const int i67 = i67Mode();
		if (i67 == 1 && Iref[ibody].sameShape(mask_i) && Iref[ibody].getDim() == 3)
		{
			i67MaskTranslate(Iref[ibody], mask_i, -com_bodies[ibody], out_vol, prep_threads);
		}
		else
		{
			MultidimArray<RFLOAT> tmp_masked;
			if (Iref[ibody].sameShape(mask_i))
			{
				tmp_masked.reshape(Iref[ibody]);
				const long int nsz = (long int)MULTIDIM_SIZE(Iref[ibody]);
				const RFLOAT *ref_p = MULTIDIM_ARRAY(Iref[ibody]);
				const RFLOAT *msk_p = MULTIDIM_ARRAY(mask_i);
				RFLOAT *dst_p = MULTIDIM_ARRAY(tmp_masked);
				const bool use_omp_mul = (nsz > 65536 && prep_threads > 1)
#ifdef _OPENMP
					&& !omp_in_parallel()
#endif
					;
				#pragma omp parallel for schedule(static) num_threads(prep_threads) if(use_omp_mul)
				for (long int n = 0; n < nsz; n++)
					dst_p[n] = ref_p[n] * msk_p[n];
			}
			else
			{
				tmp_masked = Iref[ibody] * mask_i;
			}
			out_vol.reshape(tmp_masked);
			translate(tmp_masked, out_vol, -com_bodies[ibody], DONT_WRAP);
			if (i67 == 2 && Iref[ibody].sameShape(mask_i) && Iref[ibody].getDim() == 3)
			{
				MultidimArray<RFLOAT> fused;
				i67MaskTranslate(Iref[ibody], mask_i, -com_bodies[ibody], fused, prep_threads);
				if (!fused.sameShape(out_vol) || STARTINGX(fused) != STARTINGX(out_vol) ||
				    STARTINGY(fused) != STARTINGY(out_vol) || STARTINGZ(fused) != STARTINGZ(out_vol) ||
				    std::memcmp(MULTIDIM_ARRAY(fused), MULTIDIM_ARRAY(out_vol), MULTIDIM_SIZE(out_vol) * sizeof(RFLOAT)) != 0)
					REPORT_ERROR("I67_CHECK: fused mask x reference + translation differs from stock");
			}
		}
	};

	if (do_mb_overlap_prep)
	{
		// SPA-4: Overlap CPU body mask expansion + i67MaskTranslate for next heavy body/overlap entry
		// with GPU computeFourierTransformMap for the current entry. Strictly read-only shared inputs
		// (Iref, masks_bodies, com_bodies, pointer_body_overlap_inv); disjoint per-stage output buffers.
		auto findNextHeavy = [&](int start_cls) -> int {
			for (int c = start_cls; c < n_ppref; c++)
			{
				if (PPrefRank.size() <= 1 || PPrefRank[c])
					return c;
			}
			return -1;
		};

		MultidimArray<RFLOAT> cur_mask_view, next_mask_view;
		MultidimArray<RFLOAT> vol_buf[2];
		int cur_slot = 0;
		int next_slot = 1;
		std::thread prep_thread;
		std::exception_ptr prep_exc = nullptr;
		int prefetched_cls = -1;
		bool logged_pipe_check = false;

		struct PrepThreadGuard
		{
			std::thread &th;
			~PrepThreadGuard()
			{
				if (th.joinable())
					th.join();
			}
		} prep_guard{prep_thread};

		const int prep_thr = do_gpu ? nr_threads : std::max(1, nr_threads / 2);

		// If leading entries are !do_heavy, prefetch the first heavy entry concurrently with them
		const int first_heavy = findNextHeavy(0);
		if (first_heavy > 0)
		{
			prefetched_cls = first_heavy;
			prep_exc = nullptr;
			const int target_slot = next_slot;
			prep_thread = std::thread([&, first_heavy, prep_thr, target_slot]() {
				try
				{
					prepareBodyVolume(first_heavy, vol_buf[target_slot], next_mask_view, prep_thr);
				}
				catch (...)
				{
					prep_exc = std::current_exception();
				}
			});
		}

		for (int iclass = 0; iclass < n_ppref; iclass++)
		{
			const bool do_heavy = (PPrefRank.size() > 1) ? PPrefRank[iclass] : true;
			MultidimArray<RFLOAT> dummy_noheavy;
			MultidimArray<RFLOAT> *Irefp_ptr = &vol_buf[cur_slot];
			bool was_overlapped = false;

			if (!do_heavy)
			{
				if (ref_dim == 2)
					dummy_noheavy.reshape(2, 2);
				else
					dummy_noheavy.reshape(2, 2, 2);
				Irefp_ptr = &dummy_noheavy;
			}
			else
			{
				if (prefetched_cls == iclass)
				{
					if (prep_thread.joinable())
						prep_thread.join();
					if (prep_exc)
					{
						std::exception_ptr e = prep_exc;
						prep_exc = nullptr;
						prefetched_cls = -1;
						std::rethrow_exception(e);
					}
					std::swap(cur_slot, next_slot);
					Irefp_ptr = &vol_buf[cur_slot];
					prefetched_cls = -1;
					was_overlapped = true;
				}
				else
				{
					prepareBodyVolume(iclass, vol_buf[cur_slot], cur_mask_view, nr_threads);
					Irefp_ptr = &vol_buf[cur_slot];
				}

				if (mstep_pipe == 2 && was_overlapped)
				{
					MultidimArray<RFLOAT> sync_vol;
					prepareBodyVolume(iclass, sync_vol, cur_mask_view, nr_threads);
					const MultidimArray<RFLOAT> &cur_vol = *Irefp_ptr;
					if (!cur_vol.sameShape(sync_vol) ||
					    STARTINGX(cur_vol) != STARTINGX(sync_vol) ||
					    STARTINGY(cur_vol) != STARTINGY(sync_vol) ||
					    STARTINGZ(cur_vol) != STARTINGZ(sync_vol))
					{
						REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: overlapped mask/translate shape mismatch on entry "
						             + integerToString(iclass));
					}
					const long int nsz = (long int)MULTIDIM_SIZE(cur_vol);
					const RFLOAT *p_ov = MULTIDIM_ARRAY(cur_vol);
					const RFLOAT *p_sy = MULTIDIM_ARRAY(sync_vol);
					double max_abs = 0.0;
					for (long int n = 0; n < nsz; n++)
					{
						const double vo = (double)p_ov[n];
						const double vs = (double)p_sy[n];
						if (!std::isfinite(vo) || !std::isfinite(vs))
							REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: non-finite voxel in overlapped mask/translate on entry "
							             + integerToString(iclass));
						const double d = std::fabs(vo - vs);
						if (d > max_abs)
							max_abs = d;
					}
					if (max_abs > 1e-12)
					{
						REPORT_ERROR("RELION_MULTIBODY_MSTEP_PIPE=2 self-check FAILED: overlapped mask/translate max_abs="
						             + std::to_string(max_abs) + " > 1e-12 on entry " + integerToString(iclass));
					}
					if (!logged_pipe_check)
					{
						logged_pipe_check = true;
						std::cout << " [RELION_MULTIBODY_MSTEP_PIPE=2] MASK_TRANSLATE PASS (entry=" << iclass
						          << ", max_abs=" << max_abs << ")" << std::endl;
					}
				}

				// Launch background CPU mask+translate for the NEXT heavy entry concurrently with GPU FFT of iclass
				const int next_heavy = findNextHeavy(iclass + 1);
				if (next_heavy >= 0)
				{
					prefetched_cls = next_heavy;
					prep_exc = nullptr;
					const int target_slot = next_slot;
					prep_thread = std::thread([&, next_heavy, prep_thr, target_slot]() {
						try
						{
							prepareBodyVolume(next_heavy, vol_buf[target_slot], next_mask_view, prep_thr);
						}
						catch (...)
						{
							prep_exc = std::current_exception();
						}
					});
				}
			}

			void *dst_tex = (dst_tex_arrays_3d != NULL && iclass < (int)dst_tex_arrays_3d->size())
			                ? (*dst_tex_arrays_3d)[iclass] : NULL;
			bool direct_ok = false;

			if (update_tau2_spectra && iclass < nr_classes * nr_bodies)
			{
				PPref[iclass].computeFourierTransformMap(
					*Irefp_ptr, tau2_class[iclass], current_size, nr_threads, true, do_heavy,
					min_ires, fourier_mask, do_gpu, free_gpu_memory_bytes, gpu_device_id,
					NULL, dst_tex, (did_direct_uploads != NULL ? &direct_ok : NULL));
			}
			else
			{
				MultidimArray<RFLOAT> dummy;
				PPref[iclass].computeFourierTransformMap(
					*Irefp_ptr, dummy, current_size, nr_threads, true, do_heavy,
					min_ires, fourier_mask, do_gpu, free_gpu_memory_bytes, gpu_device_id,
					NULL, dst_tex, (did_direct_uploads != NULL ? &direct_ok : NULL));
			}

			if (did_direct_uploads != NULL)
				(*did_direct_uploads)[iclass] = direct_ok;
		}

		if (prep_thread.joinable())
			prep_thread.join();
		if (prep_exc)
			std::rethrow_exception(prep_exc);
		return;
	}

	MultidimArray<RFLOAT> body_mask_view; // reused full-grid buffer for compact body masks
	for (int iclass = 0; iclass < n_ppref; iclass++)
	{
		bool do_heavy = true;
		if (PPrefRank.size() > 1)
			do_heavy = PPrefRank[iclass];

		MultidimArray<RFLOAT> Irefp_storage;
		MultidimArray<RFLOAT> *Irefp_ptr = &Irefp_storage;
		if (!do_heavy)
		{
			// Non-owner rank only needs ref_dim metadata and initZeros(current_size)
			if (ref_dim == 2)
				Irefp_storage.reshape(2, 2);
			else
				Irefp_storage.reshape(2, 2, 2);
		}
		else if (nr_bodies > 1)
		{
			prepareBodyVolume(iclass, Irefp_storage, body_mask_view, nr_threads);
		}
		else if (focused_mask != NULL && NZYXSIZE(*focused_mask) > 0)
		{
			const bool com_nonzero = (focused_com != NULL && focused_com->size() >= 3 &&
				(XX(*focused_com) != (RFLOAT)0. || YY(*focused_com) != (RFLOAT)0. || ZZ(*focused_com) != (RFLOAT)0.));
			const int i67 = i67Mode();
			if (com_nonzero && i67 == 1 && Iref[iclass].sameShape(*focused_mask) && Iref[iclass].getDim() == 3)
			{
				i67MaskTranslate(Iref[iclass], *focused_mask, -(*focused_com), Irefp_storage, nr_threads);
				Irefp_storage.setXmippOrigin();
			}
			else
			{
				MultidimArray<RFLOAT> tmp_masked;
				if (Iref[iclass].sameShape(*focused_mask))
				{
					tmp_masked.reshape(Iref[iclass]);
					const long int nsz = (long int)MULTIDIM_SIZE(Iref[iclass]);
					const RFLOAT *ref_p = MULTIDIM_ARRAY(Iref[iclass]);
					const RFLOAT *msk_p = MULTIDIM_ARRAY(*focused_mask);
					RFLOAT *dst_p = MULTIDIM_ARRAY(tmp_masked);
					const bool use_omp_mul = (nsz > 65536)
#ifdef _OPENMP
						&& !omp_in_parallel()
#endif
						;
					#pragma omp parallel for schedule(static) num_threads(nr_threads) if(use_omp_mul)
					for (long int n = 0; n < nsz; n++)
						dst_p[n] = ref_p[n] * msk_p[n];
				}
				else
				{
					tmp_masked = Iref[iclass] * (*focused_mask);
				}
				tmp_masked.setXmippOrigin();
				if (com_nonzero)
				{
					Irefp_storage.reshape(tmp_masked);
					Irefp_storage.setXmippOrigin();
					translate(tmp_masked, Irefp_storage, -(*focused_com), DONT_WRAP);
					if (i67 == 2 && Iref[iclass].sameShape(*focused_mask) && Iref[iclass].getDim() == 3)
					{
						MultidimArray<RFLOAT> fused;
						i67MaskTranslate(Iref[iclass], *focused_mask, -(*focused_com), fused, nr_threads);
						fused.setXmippOrigin();
						if (!fused.sameShape(Irefp_storage) || STARTINGX(fused) != STARTINGX(Irefp_storage) ||
						    STARTINGY(fused) != STARTINGY(Irefp_storage) || STARTINGZ(fused) != STARTINGZ(Irefp_storage) ||
						    std::memcmp(MULTIDIM_ARRAY(fused), MULTIDIM_ARRAY(Irefp_storage), MULTIDIM_SIZE(Irefp_storage) * sizeof(RFLOAT)) != 0)
							REPORT_ERROR("I67_CHECK: focused_mask fused translate differs from stock");
					}
				}
				else
				{
					Irefp_storage.moveFrom(tmp_masked);
					Irefp_storage.setXmippOrigin();
				}
			}
		}
		else
		{
			// computeFourierTransformMap treats vol_in as read-only on both GPU and CPU paths
			Irefp_ptr = &Iref[iclass];
		}

		void *dst_tex = (dst_tex_arrays_3d != NULL && iclass < (int)dst_tex_arrays_3d->size())
		                ? (*dst_tex_arrays_3d)[iclass] : NULL;
		bool direct_ok = false;

		if (update_tau2_spectra && iclass < nr_classes * nr_bodies)
		{
			PPref[iclass].computeFourierTransformMap(
				*Irefp_ptr, tau2_class[iclass], current_size, nr_threads, true, do_heavy,
				min_ires, fourier_mask, do_gpu, free_gpu_memory_bytes, gpu_device_id,
				NULL, dst_tex, (did_direct_uploads != NULL ? &direct_ok : NULL));
		}
		else
		{
			MultidimArray<RFLOAT> dummy;
			PPref[iclass].computeFourierTransformMap(
				*Irefp_ptr, dummy, current_size, nr_threads, true, do_heavy,
				min_ires, fourier_mask, do_gpu, free_gpu_memory_bytes, gpu_device_id,
				NULL, dst_tex, (did_direct_uploads != NULL ? &direct_ok : NULL));
		}

		if (did_direct_uploads != NULL)
			(*did_direct_uploads)[iclass] = direct_ok;
	}

}

void MlModel::initialiseDataVersusPrior(bool fix_tau)
{

	// Calculate straightforward (i.e. don't weight by number of particles) average sigma2_noise over all optics groups
	MultidimArray<RFLOAT> avg_sigma2_noise, sum_parts;
	avg_sigma2_noise.initZeros(ori_size /2 + 1);
	sum_parts.initZeros(ori_size /2 + 1);
	RFLOAT sum = 0.;
	for (int igroup = 0; igroup < sigma2_noise.size(); igroup++)
	{
		if (sigma2_noise[igroup].sum() > 0.)
		{
			avg_sigma2_noise += sigma2_noise[igroup];
			sum += 1.;
		}
	}
	avg_sigma2_noise /= sum;

	// Get the FT of all reference structures
	// The Fourier Transforms are all "normalised" for 2D transforms of size = ori_size x ori_size
	// And spectrum is squared, so ori_size*ori_size in the 3D case!
	RFLOAT normfft = (ref_dim == 3 && data_dim == 2) ? (RFLOAT)(ori_size * ori_size) : 1.;

	int nr_classes_bodies = nr_classes * nr_bodies; // also set multiple bodies!
	for (int iclass = 0; iclass < nr_classes_bodies; iclass++)
	{
		// Initialise output arrays to correct size
		tau2_class[iclass].resize(ori_size /2 + 1);

		// Get the power spectrum of the reference
		MultidimArray<RFLOAT> spectrum(ori_size /2 + 1);
		getSpectrum(Iref[iclass], spectrum, POWER_SPECTRUM);
		// Factor two because of two-dimensionality of the complex plane
		// (just like sigma2_noise estimates, the power spectra should be divided by 2)
		spectrum *= normfft / 2.;

		// Update the tau2_class spectrum for this reference
		// This is only for writing out in the it000000_model.star file
		if (!fix_tau)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(tau2_class[iclass])
			{
				DIRECT_A1D_ELEM(tau2_class[iclass], i) = tau2_fudge_factor * DIRECT_A1D_ELEM(spectrum, i);
			}
		}

		// Calculate data_vs_prior_class as spectral_nr_observations_per_class/sigma2_noise vs 1/tau2_class
		data_vs_prior_class[iclass].resize(ori_size /2 + 1);
		if (nr_bodies > 1)
		{
			fsc_halves_class[iclass].initZeros(ori_size /2 + 1);
		}

		long long int nr_particles = 0;
		for (long int igroup = 0; igroup < nr_particles_per_group.size(); igroup++)
		{
			nr_particles += nr_particles_per_group[igroup];
		}
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY1D(tau2_class[iclass])
		{
			RFLOAT evidence = nr_particles * pdf_class[iclass] / DIRECT_A1D_ELEM(avg_sigma2_noise, i);
			// empirical accounting for ratio of pixels in 3D shells compared to 2D shells
			if (ref_dim == 3 && i > 0)
				evidence /= (2. * (RFLOAT)i);
			RFLOAT prior = 1. /  DIRECT_A1D_ELEM(tau2_class[iclass], i);
			RFLOAT myssnr = evidence / prior;
			DIRECT_A1D_ELEM(data_vs_prior_class[iclass], i ) = myssnr;
			// Also initialise FSC-halves here (...)
			//DIRECT_A1D_ELEM(fsc_halves_class[iclass], i ) = myssnr / (myssnr + 1);
		}
	} // end loop iclass

}

void MlModel::initialiseHelicalParametersLists(RFLOAT _helical_twist, RFLOAT _helical_rise)
{
	if (nr_classes < 1)
		REPORT_ERROR("MlModel.cpp::initialiseHelicalParametersLists  nr_classes is smaller than 1");
	helical_twist.resize(nr_classes);
	helical_rise.resize(nr_classes);
	for (int iclass = 0; iclass < nr_classes; iclass++)
	{
		helical_twist[iclass] = _helical_twist;
		helical_rise[iclass] = _helical_rise;
	}
}

void MlModel::calculateTotalFourierCoverage()
{
	for (int iclass = 0; iclass < nr_classes * nr_bodies; iclass++)
	{
		int maxres = 0;
		for (int ires = 0; ires < XSIZE(data_vs_prior_class[iclass]); ires++)
		{
			if (DIRECT_A1D_ELEM(data_vs_prior_class[iclass], ires) < 1.)
				break;
			maxres = ires;
		}
		int coverwindow = maxres*2 - 1;

		estimated_resolution[iclass] = 1./getResolution(maxres);
		total_fourier_coverage[iclass] = 0.;
		RFLOAT count = 0;
		for (long int k=FIRST_XMIPP_INDEX(coverwindow); k<=LAST_XMIPP_INDEX(coverwindow); k++) \
		   for (long int i=FIRST_XMIPP_INDEX(coverwindow); i<=LAST_XMIPP_INDEX(coverwindow); i++) \
			   for (long int j=FIRST_XMIPP_INDEX(coverwindow); j<=LAST_XMIPP_INDEX(coverwindow); j++) \
			   {
				   int r = sqrt(RFLOAT(k*k+i*i+j*j));
				   if (r <= maxres)
				   {
					   total_fourier_coverage[iclass] += DIRECT_A1D_ELEM(fourier_coverage_class[iclass], r);
					   count += 1.;
				   }
			   }
		total_fourier_coverage[iclass] /= count;
	}

}


void MlModel::reset_class(int class_idx, int to_class_idx) {
	if (to_class_idx == -1) {
		Iref[class_idx] *= 0;
		Igrad1[class_idx].initZeros();
		if (pseudo_halfsets)
			Igrad1[class_idx+nr_classes].initZeros();
		Igrad2[class_idx].initConstant(Complex(1., 1.));
		pdf_class[class_idx] = 0;
		tau2_class[class_idx] *= 0.;
		data_vs_prior_class[class_idx] *= 0.;
		pdf_class[class_idx] *= 0;
		pdf_direction[class_idx] *= 0.;
	} else {
		Iref[class_idx] = Iref[to_class_idx];
		Igrad1[class_idx] = Igrad1[to_class_idx];
		if (pseudo_halfsets)
			Igrad1[class_idx+nr_classes] = Igrad1[to_class_idx+nr_classes];
		Igrad2[class_idx] = Igrad2[to_class_idx];
		pdf_class[class_idx] = pdf_class[to_class_idx];
		tau2_class[class_idx] = tau2_class[to_class_idx];
		data_vs_prior_class[class_idx] = data_vs_prior_class[to_class_idx];
		pdf_class[class_idx] = pdf_class[to_class_idx];
		pdf_direction[class_idx] = pdf_direction[to_class_idx];

	}
}


/////////// MlWsumModel
void MlWsumModel::initialise(MlModel &_model, FileName fn_sym, bool asymmetric_padding, bool _skip_gridding, bool _pseudo_halfsets)
{
	pixel_size = _model.pixel_size;
	nr_classes = _model.nr_classes;
	nr_bodies = _model.nr_bodies;
	nr_groups = _model.nr_groups;
	nr_optics_groups = _model.nr_optics_groups;
	nr_directions = _model.nr_directions;
	ref_dim = _model.ref_dim;
	data_dim = _model.data_dim;
	ori_size = _model.ori_size;
	pdf_class = _model.pdf_class;
	class_age = _model.class_age;
	if (ref_dim == 2)
		prior_offset_class = _model.prior_offset_class;
	pdf_direction = _model.pdf_direction;
	sigma2_offset = _model.sigma2_offset;
	sigma2_noise = _model.sigma2_noise;
	sigma2_rot = _model.sigma2_rot;
	sigma2_tilt = _model.sigma2_tilt;
	sigma2_psi = _model.sigma2_psi;
	interpolator = _model.interpolator;
	r_min_nn = _model.r_min_nn;
	is_helix = _model.is_helix;
	helical_nr_asu = _model.helical_nr_asu;
	helical_twist_min = _model.helical_twist_min;
	helical_twist_max = _model.helical_twist_max;
	helical_twist_inistep = _model.helical_twist_inistep;
	helical_rise_min = _model.helical_rise_min;
	helical_rise_max = _model.helical_rise_max;
	helical_rise_inistep = _model.helical_rise_inistep;

	padding_factor = _model.padding_factor;
	if (asymmetric_padding)
		padding_factor ++;

	// Don't need forward projectors in MlWsumModel!
	PPref.clear();
	// Don't need scale_correction and bfactor_correction, keep wsum_signal_product and wsum_reference_power instead
	scale_correction.clear();
	bfactor_correction.clear();
	tau2_class.clear();
	data_vs_prior_class.clear();
	acc_rot.clear();
	acc_trans.clear();
	estimated_resolution.clear();
	total_fourier_coverage.clear();
	orientability_contrib.clear();

	helical_twist.resize(nr_classes);
	helical_rise.resize(nr_classes);
	for (int iclass = 0; iclass < nr_classes; iclass++)
	{
		helical_twist[iclass] = _model.helical_twist[iclass];
		helical_rise[iclass] = _model.helical_rise[iclass];
	}

	wsum_signal_product.resize(nr_groups);
	wsum_reference_power.resize(nr_groups);
	for (long int igroup = 0; igroup < nr_groups; igroup++)
	{
		wsum_signal_product[igroup] = 0.;
		wsum_reference_power[igroup] = 0.;
	}

	// Resize MlWsumModel-specific vectors
	BackProjector BP(ori_size, ref_dim, fn_sym, interpolator, padding_factor, r_min_nn,
					 ML_BLOB_ORDER, ML_BLOB_RADIUS, ML_BLOB_ALPHA, data_dim, _skip_gridding);
	BPref.clear();

	pseudo_halfsets = _pseudo_halfsets;
	if (_pseudo_halfsets)
		BPref.resize(2 * nr_classes * nr_bodies, BP); // also set multiple bodies
	else
		BPref.resize(nr_classes * nr_bodies, BP); // also set multiple bodies

	sumw_group.resize(nr_optics_groups);

    // For ctf_premultiplied
    MultidimArray<RFLOAT > aux;
    aux.initZeros(ori_size / 2 + 1);
    sumw_ctf2.resize(nr_optics_groups, aux);

    // For subtomogram averaging
    sumw_stMulti.resize(nr_optics_groups, aux);

}

void MlWsumModel::initZeros(bool skip_bpref_zero)
{

	LL = 0.;
	ave_Pmax = 0.;
	sigma2_offset = 0.;
	avg_norm_correction = 0.;
	sigma2_rot = 0.;
	sigma2_tilt = 0.;
	sigma2_psi = 0.;

	// Set all weighted sums to zero
	const int n_cb = nr_classes * nr_bodies;
	const bool par_zero = (!skip_bpref_zero && cpu_sa::par3dMode() > 0)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	if (par_zero && n_cb > 0)
	{
		std::vector<int> bp_indices;
		bp_indices.reserve(pseudo_halfsets ? (size_t)(2 * n_cb) : (size_t)n_cb);
		for (int iclass = 0; iclass < n_cb; iclass++)
		{
			BPref[iclass].initialiseDataAndWeight(current_size);
			bp_indices.push_back(iclass);
			if (pseudo_halfsets)
			{
				BPref[iclass + nr_classes].initialiseDataAndWeight(current_size);
				bp_indices.push_back(iclass + nr_classes);
			}
			pdf_direction[iclass].initZeros();
		}

		if (bp_indices.size() > 1)
		{
			#pragma omp parallel for schedule(static)
			for (size_t bi = 0; bi < bp_indices.size(); bi++)
			{
				BackProjector &bp = BPref[bp_indices[bi]];
				bp.data.initZeros();
				bp.weight.initZeros();
			}
		}
		else if (bp_indices.size() == 1)
		{
			BackProjector &bp = BPref[bp_indices[0]];
			const long int zdim = ZSIZE(bp.data);
			const long int yxdim = bp.data.yxdim;
			if (zdim > 1 && NZYXSIZE(bp.data) > 262144)
			{
				Complex *dp = MULTIDIM_ARRAY(bp.data);
				RFLOAT *wp = MULTIDIM_ARRAY(bp.weight);
				#pragma omp parallel for schedule(static)
				for (long int z = 0; z < zdim; z++)
				{
					std::memset(dp + (size_t)z * (size_t)yxdim, 0, (size_t)yxdim * sizeof(Complex));
					std::memset(wp + (size_t)z * (size_t)yxdim, 0, (size_t)yxdim * sizeof(RFLOAT));
				}
			}
			else
			{
				bp.data.initZeros();
				bp.weight.initZeros();
			}
		}
	}
	else
	{
		for (int iclass = 0; iclass < n_cb; iclass++)
		{
			if (skip_bpref_zero)
			{
				BPref[iclass].initialiseDataAndWeight(current_size);
				if (pseudo_halfsets)
					BPref[iclass + nr_classes].initialiseDataAndWeight(current_size);
			}
			else
			{
				BPref[iclass].initZeros(current_size);
				if (pseudo_halfsets)
					BPref[iclass + nr_classes].initZeros(current_size);
			}

			// Assume pdf_direction is already of the right size...
			pdf_direction[iclass].initZeros();
		}
	}

	for (int iclass = 0; iclass < nr_classes; iclass++)
	{
		pdf_class[iclass] = 0.;
		class_age[iclass] = 0.;
		if (ref_dim == 2)
			prior_offset_class[iclass].initZeros();
	}

	// Initialise sigma2_noise spectra and sumw_group
	for (int igroup = 0; igroup < nr_optics_groups; igroup++)
	{
		sigma2_noise[igroup].initZeros();
        sumw_ctf2[igroup].initZeros();
        sumw_stMulti[igroup].initZeros();
        sumw_group[igroup] = 0.;
	}

	for (int igroup = 0; igroup < nr_groups; igroup++)
	{
		wsum_signal_product[igroup] = 0.;
		wsum_reference_power[igroup] = 0.;
	}

}

unsigned long long MlWsumModel::getPackSize(bool with_volumes)
{
	unsigned long long packed_size = 0;
	int spectral_size = (ori_size / 2) + 1;

	// for LL & avePmax & sigma2_offset & avg_norm_correction & sigma2_rot & sigma2_tilt & sigma2_psi
	packed_size += 7 ;

	// for all optics group-related stuff
	packed_size += nr_optics_groups * 3 * spectral_size;
	packed_size += nr_optics_groups;

	// for scale correction in groups
	packed_size += 2 * nr_groups;

	// for all class-related stuff (use BPref.size() / pdf_direction.size() to support VDAM grad_pseudo_halfsets!)
	// data is complex: multiply by two!
	if (with_volumes)
	{
		packed_size += (unsigned long long)BPref.size() * 2ULL * (unsigned long long)BPref[0].getSize(); // BPref.data
		packed_size += (unsigned long long)BPref.size() * (unsigned long long)BPref[0].getSize(); // BPref.weight
	}
	packed_size += (unsigned long long)pdf_direction.size() * (unsigned long long)nr_directions; // pdf_directions

	// for pdf_class
	packed_size += nr_classes;

	// for priors for each class
	if (ref_dim==2)
		packed_size += nr_classes*2;

	return packed_size;
}

//#define DEBUG_PACK
#ifdef DEBUG_PACK
#define MAX_PACK_SIZE	  100000
#else
// Approximately 1024*1024*1024/8/2 ~ 0.5 Gb
#define MAX_PACK_SIZE 67101000
#endif

void MlWsumModel::pack(MultidimArray<RFLOAT> &packed, bool with_volumes)
{
	unsigned long long packed_size = getPackSize(with_volumes);

	// Get memory for the packed array
	packed.clear();
	packed.resize(packed_size);

	// Start packing
	static_assert(sizeof(Complex) == 2 * sizeof(RFLOAT), "Complex must be 2 contiguous RFLOATs");
	unsigned long long idx = 0;
	RFLOAT* dst = MULTIDIM_ARRAY(packed);

	dst[idx++] = LL;
	dst[idx++] = ave_Pmax;
	dst[idx++] = sigma2_offset;
	dst[idx++] = avg_norm_correction;
	dst[idx++] = sigma2_rot;
	dst[idx++] = sigma2_tilt;
	dst[idx++] = sigma2_psi;

	for (int igroup = 0; igroup < nr_optics_groups; igroup++)
	{
		size_t sz = MULTIDIM_SIZE(sigma2_noise[igroup]);
		if (sz > 0) { memcpy(dst + idx, MULTIDIM_ARRAY(sigma2_noise[igroup]), sz * sizeof(RFLOAT)); idx += sz; }
		sigma2_noise[igroup].clear();
		sz = MULTIDIM_SIZE(sumw_ctf2[igroup]);
		if (sz > 0) { memcpy(dst + idx, MULTIDIM_ARRAY(sumw_ctf2[igroup]), sz * sizeof(RFLOAT)); idx += sz; }
		sumw_ctf2[igroup].clear();
		sz = MULTIDIM_SIZE(sumw_stMulti[igroup]);
		if (sz > 0) { memcpy(dst + idx, MULTIDIM_ARRAY(sumw_stMulti[igroup]), sz * sizeof(RFLOAT)); idx += sz; }
		sumw_stMulti[igroup].clear();
		dst[idx++] = sumw_group[igroup];
	}

	for (int igroup = 0; igroup < nr_groups; igroup++)
	{
		dst[idx++] = wsum_signal_product[igroup];
		dst[idx++] = wsum_reference_power[igroup];
	}

	if (with_volumes)
	{
		for (size_t iclass = 0; iclass < BPref.size(); iclass++)
		{
			const size_t dsz = MULTIDIM_SIZE(BPref[iclass].data);
			if (dsz > 0) { memcpy(dst + idx, MULTIDIM_ARRAY(BPref[iclass].data), dsz * 2 * sizeof(RFLOAT)); idx += dsz * 2; }
			BPref[iclass].data.clear();

			const size_t wsz = MULTIDIM_SIZE(BPref[iclass].weight);
			if (wsz > 0) { memcpy(dst + idx, MULTIDIM_ARRAY(BPref[iclass].weight), wsz * sizeof(RFLOAT)); idx += wsz; }
			BPref[iclass].weight.clear();
		}
	}
	for (size_t iclass = 0; iclass < pdf_direction.size(); iclass++)
	{
		const size_t psz = MULTIDIM_SIZE(pdf_direction[iclass]);
		if (psz > 0) { memcpy(dst + idx, MULTIDIM_ARRAY(pdf_direction[iclass]), psz * sizeof(RFLOAT)); idx += psz; }
		pdf_direction[iclass].clear();
	}
	for (int iclass = 0; iclass < nr_classes; iclass++)
	{
		dst[idx++] = pdf_class[iclass];

		if (ref_dim==2)
		{
			dst[idx++] = XX(prior_offset_class[iclass]);
			dst[idx++] = YY(prior_offset_class[iclass]);
		}
	}
#ifdef DEBUG_PACK
	std::cerr << " idx= " << idx << " packed_size= " << packed_size << std::endl;
#endif

	// Just to check whether we went outside our memory...
	if (idx != packed_size)
	{
		std::cerr << "idx= " << idx << "packed_size= " << packed_size << std::endl;
		REPORT_ERROR("MlWsumModel::pack: idx != packed_size");
	}

}
void MlWsumModel::unpack(MultidimArray<RFLOAT> &packed, bool with_volumes)
{

	unsigned long long idx = 0;
	int spectral_size = (ori_size / 2) + 1;
	const RFLOAT* src = MULTIDIM_ARRAY(packed);

	LL = src[idx++];
	ave_Pmax = src[idx++];
	sigma2_offset = src[idx++];
	avg_norm_correction = src[idx++];
	sigma2_rot = src[idx++];
	sigma2_tilt = src[idx++];
	sigma2_psi = src[idx++];

	for (int igroup = 0; igroup < nr_optics_groups; igroup++)
	{
		sigma2_noise[igroup].reshape(spectral_size);
		memcpy(MULTIDIM_ARRAY(sigma2_noise[igroup]), src + idx, spectral_size * sizeof(RFLOAT));
		idx += spectral_size;

		sumw_ctf2[igroup].reshape(spectral_size);
		memcpy(MULTIDIM_ARRAY(sumw_ctf2[igroup]), src + idx, spectral_size * sizeof(RFLOAT));
		idx += spectral_size;

		sumw_stMulti[igroup].reshape(spectral_size);
		memcpy(MULTIDIM_ARRAY(sumw_stMulti[igroup]), src + idx, spectral_size * sizeof(RFLOAT));
		idx += spectral_size;

		sumw_group[igroup] = src[idx++];
	}

	for (int igroup = 0; igroup < nr_groups; igroup++)
	{
		wsum_signal_product[igroup] = src[idx++];
		wsum_reference_power[igroup] = src[idx++];
	}

	if (with_volumes)
	{
		for (size_t iclass = 0; iclass < BPref.size(); iclass++)
		{
			BPref[iclass].initialiseDataAndWeight(current_size);
			const size_t dsz = MULTIDIM_SIZE(BPref[iclass].data);
			if (dsz > 0) { memcpy(MULTIDIM_ARRAY(BPref[iclass].data), src + idx, dsz * 2 * sizeof(RFLOAT)); idx += dsz * 2; }
			const size_t wsz = MULTIDIM_SIZE(BPref[iclass].weight);
			if (wsz > 0) { memcpy(MULTIDIM_ARRAY(BPref[iclass].weight), src + idx, wsz * sizeof(RFLOAT)); idx += wsz; }
		}
	}
	for (size_t iclass = 0; iclass < pdf_direction.size(); iclass++)
	{
		pdf_direction[iclass].reshape(nr_directions);
		if (nr_directions > 0) { memcpy(MULTIDIM_ARRAY(pdf_direction[iclass]), src + idx, nr_directions * sizeof(RFLOAT)); idx += nr_directions; }
	}
	for (int iclass = 0; iclass < nr_classes; iclass++)
	{
		pdf_class[iclass] = src[idx++];

		if (ref_dim==2)
		{
			XX(prior_offset_class[iclass]) = src[idx++];
			YY(prior_offset_class[iclass]) = src[idx++];
		}
	}

	unsigned long long packed_size = MULTIDIM_SIZE(packed);
	packed.clear();

	// Just to check whether we went outside our memory...
	if (idx != packed_size)
	{
		std::cerr << "idx= " << idx << " packed_size= " << packed_size << std::endl;
		REPORT_ERROR("MlWsumModel::unpack: idx != idx_stop-idx_start");
	}

}


void MlWsumModel::pack(MultidimArray<RFLOAT> &packed, int &piece, int &nr_pieces, bool do_clear)
{


	// Determine size of the packed array
	unsigned long long nr_groups = wsum_signal_product.size();
	unsigned long long nr_classes = pdf_class.size();
	unsigned long long spectral_size = (ori_size / 2) + 1;
	unsigned long long packed_size = 0;
	unsigned long long idx_start, idx_stop;

	// for LL & avePmax & sigma2_offset & avg_norm_correction & sigma2_rot & sigma2_tilt & sigma2_psi
	packed_size += 7 ;
	// for group-related spectra
	packed_size += nr_optics_groups * 3 * spectral_size; // sigma2_noise[spectral_size] and sumw_stMulti[spectral_size] and sumw_ctf2[spectral_size]
	packed_size += nr_optics_groups; // sumw_group
	// for scale correction in groups
	packed_size += 2 * nr_groups; // wsum_signal_product, wsum_reference_power
	// for all class-related stuff
	// data is complex: multiply by two!
	packed_size += BPref.size() * 2 * (unsigned long long) BPref[0].getSize(); // BPref.data
	packed_size += BPref.size() * (unsigned long long) BPref[0].getSize(); // BPref.weight
	packed_size += pdf_direction.size() * (unsigned long long) nr_directions; // pdf_directions
	// for pdf_class
	packed_size += nr_classes;
	// for priors for each class
	if (ref_dim==2)
		packed_size += nr_classes*2;

	if (piece < 0 && nr_pieces < 0)
	{
		// Special case: prevent making multiple pieces if input piece and nr_pieces are both negative
		idx_start = 0;
		idx_stop = packed_size;
	}
	else if (packed_size > MAX_PACK_SIZE)
	{
		idx_start = (unsigned long long)piece * MAX_PACK_SIZE;
		idx_stop = XMIPP_MIN(idx_start + MAX_PACK_SIZE, packed_size);
		nr_pieces = CEIL((RFLOAT)packed_size/(RFLOAT)MAX_PACK_SIZE);
	}
	else
	{
		idx_start = 0;
		idx_stop = packed_size;
		nr_pieces = 1;
	}

	// increment piece so that pack will be called again
	piece++;
//#define DEBUG_PACK
#ifdef DEBUG_PACK
	std::cerr << " PACK: idx_start= " << idx_start << " idx_stop= " << idx_stop << " piece= " << piece << " nr_pieces= " << nr_pieces <<" packed_size= "<<packed_size<< std::endl;
	std::cerr << " nr_classes= " << nr_classes << " nr_groups= " << nr_groups << " packed_size= " << packed_size << std::endl;
	std::cerr << " MULTIDIM_SIZE(sigma2_noise[0])= " << MULTIDIM_SIZE(sigma2_noise[0]) /*<< " MULTIDIM_SIZE(wsum_signal_product_spectra[0])= " << MULTIDIM_SIZE(wsum_signal_product[0]) << " MULTIDIM_SIZE(wsum_reference_power_spectra[0])= " << MULTIDIM_SIZE(wsum_reference_power[0]) */<< std::endl;
	std::cerr << " sigma2_noise.size()= " << sigma2_noise.size() << " wsum_signal_product_spectra.size()= " << wsum_signal_product.size() << " wsum_signal_product_spectra.size()= " << wsum_signal_product.size() << std::endl;
	std::cerr << " MULTIDIM_SIZE(pdf_direction[0])= " << MULTIDIM_SIZE(pdf_direction[0]) << " pdf_direction.size()= " << pdf_direction.size()<<std::endl;
#endif

	// Get memory for the packed array
	packed.clear();
	packed.resize(idx_stop - idx_start);

	unsigned long long idx = 0;
	unsigned long long ori_idx = 0;
	if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = LL;
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = ave_Pmax;
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = sigma2_offset;
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = avg_norm_correction;
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = sigma2_rot;
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = sigma2_tilt;
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = sigma2_psi;
	ori_idx++;

	for (int igroup = 0; igroup < nr_optics_groups; igroup++)
	{

		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sigma2_noise[igroup])
		{
			if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) =DIRECT_MULTIDIM_ELEM(sigma2_noise[igroup], n);
			ori_idx++;
		}
		if (idx == ori_idx && do_clear)
			sigma2_noise[igroup].clear();

        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sumw_ctf2[igroup])
        {
            if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) =DIRECT_MULTIDIM_ELEM(sumw_ctf2[igroup], n);
            ori_idx++;
        }
        if (idx == ori_idx && do_clear)
            sumw_ctf2[igroup].clear();

        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sumw_stMulti[igroup])
		{
			if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) =DIRECT_MULTIDIM_ELEM(sumw_stMulti[igroup], n);
			ori_idx++;
		}
		if (idx == ori_idx && do_clear)
			sumw_stMulti[igroup].clear();

		if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = sumw_group[igroup];
		ori_idx++;

	}

	for (int igroup = 0; igroup < nr_groups; igroup++)
	{

		if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = wsum_signal_product[igroup];
		ori_idx++;
		if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = wsum_reference_power[igroup];
		ori_idx++;

	}

	for (int iclass = 0; iclass < BPref.size(); iclass++)
	{
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(BPref[iclass].data) {
			if (ori_idx >= idx_start && ori_idx < idx_stop)
				DIRECT_MULTIDIM_ELEM(packed, idx++) = (DIRECT_MULTIDIM_ELEM(BPref[iclass].data, n)).real;
			ori_idx++;
			if (ori_idx >= idx_start && ori_idx < idx_stop)
				DIRECT_MULTIDIM_ELEM(packed, idx++) = (DIRECT_MULTIDIM_ELEM(BPref[iclass].data, n)).imag;
			ori_idx++;
		}
		// Only clear after the whole array has been packed... i.e. not when we reached the pack_size halfway through
		if (idx == ori_idx && do_clear)
			BPref[iclass].data.clear();

		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(BPref[iclass].weight) {
			if (ori_idx >= idx_start && ori_idx < idx_stop)
				DIRECT_MULTIDIM_ELEM(packed, idx++) = DIRECT_MULTIDIM_ELEM(BPref[iclass].weight, n);
			ori_idx++;
		}
		if (idx == ori_idx && do_clear)
			BPref[iclass].weight.clear();
	}

	for (int iclass = 0; iclass < pdf_direction.size(); iclass++)
	{
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(pdf_direction[iclass])
		{
			if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = DIRECT_MULTIDIM_ELEM(pdf_direction[iclass], n);
			ori_idx++;
		}
		if (idx == ori_idx && do_clear)
			pdf_direction[iclass].clear();
	}

	for (int iclass = 0; iclass < nr_classes; iclass++)
	{

		if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = pdf_class[iclass];
		ori_idx++;

		if (ref_dim==2)
		{
			if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = XX(prior_offset_class[iclass]);
			ori_idx++;
			if (ori_idx >= idx_start && ori_idx < idx_stop) DIRECT_MULTIDIM_ELEM(packed, idx++) = YY(prior_offset_class[iclass]);
			ori_idx++;
		}
	}
#ifdef DEBUG_PACK
	std::cerr << " idx= " << idx << " packed_size= " << packed_size << std::endl;
#endif

	// Just to check whether we went outside our memory...
	//std::cerr << " PACK piece= " << piece-1 << " nr_pieces= " << nr_pieces << " ori_idx= " << ori_idx<< " packed_size= " << packed_size << std::endl;
	//std::cerr << " PACK idx= " << idx << " idx_stop-idx_start= " << idx_stop-idx_start << " idx_start= " << idx_start << " idx_stop= " << idx_stop	<< std::endl;
	if (idx != idx_stop-idx_start)
	{
		std::cerr << "idx= " << idx << "ori_idx= " << ori_idx << " idx_start= " << idx_start << " idx_stop= " << idx_stop << " packed_size= " << packed_size << std::endl;
		REPORT_ERROR("MlWsumModel::pack: idx != idx_stop-idx_start");

	}

}

void MlWsumModel::unpack(MultidimArray<RFLOAT> &packed, int piece, bool do_clear)
{


	int nr_groups = wsum_signal_product.size();
	int nr_classes = pdf_class.size();
	int spectral_size = (ori_size / 2) + 1;
	unsigned long long idx_start;
	unsigned long long idx_stop;
	if (piece < 0)
	{
		// Special case: prevent making multiple pieces if input piece is negative
		idx_start = 0;
		idx_stop  = MULTIDIM_SIZE(packed);
	}
	else
	{
		idx_start = (unsigned long long)piece * MAX_PACK_SIZE;
		idx_stop  = idx_start + (unsigned long long)MULTIDIM_SIZE(packed);
	}
	unsigned long long ori_idx = 0;
	unsigned long long idx = 0;
#ifdef DEBUG_PACK
	std::cerr << " UNPACK piece= " << piece << " idx_start= " << idx_start << " idx_stop= " << idx_stop << std::endl;
#endif

	if (ori_idx >= idx_start && ori_idx < idx_stop) LL = DIRECT_MULTIDIM_ELEM(packed, idx++);
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) ave_Pmax = DIRECT_MULTIDIM_ELEM(packed, idx++);
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) sigma2_offset = DIRECT_MULTIDIM_ELEM(packed, idx++);
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) avg_norm_correction = DIRECT_MULTIDIM_ELEM(packed, idx++);
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) sigma2_rot = DIRECT_MULTIDIM_ELEM(packed, idx++);
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) sigma2_tilt = DIRECT_MULTIDIM_ELEM(packed, idx++);
	ori_idx++;
	if (ori_idx >= idx_start && ori_idx < idx_stop) sigma2_psi = DIRECT_MULTIDIM_ELEM(packed, idx++);
	ori_idx++;

	for (int igroup = 0; igroup < nr_optics_groups; igroup++)
	{
		if (idx == ori_idx)
			sigma2_noise[igroup].resize(spectral_size);
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sigma2_noise[igroup])
		{
			if (ori_idx >= idx_start && ori_idx < idx_stop)
				DIRECT_MULTIDIM_ELEM(sigma2_noise[igroup], n) = DIRECT_MULTIDIM_ELEM(packed, idx++);
			ori_idx++;
		}

        if (idx == ori_idx)
            sumw_ctf2[igroup].resize(spectral_size);
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sumw_ctf2[igroup])
        {
            if (ori_idx >= idx_start && ori_idx < idx_stop)
                DIRECT_MULTIDIM_ELEM(sumw_ctf2[igroup], n) = DIRECT_MULTIDIM_ELEM(packed, idx++);
            ori_idx++;
        }

        if (idx == ori_idx)
            sumw_stMulti[igroup].resize(spectral_size);
        FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(sumw_stMulti[igroup])
        {
            if (ori_idx >= idx_start && ori_idx < idx_stop)
                DIRECT_MULTIDIM_ELEM(sumw_stMulti[igroup], n) = DIRECT_MULTIDIM_ELEM(packed, idx++);
            ori_idx++;
        }

		if (ori_idx >= idx_start && ori_idx < idx_stop)
			sumw_group[igroup] = DIRECT_MULTIDIM_ELEM(packed, idx++);
		ori_idx++;
	}

	for (int igroup = 0; igroup < nr_groups; igroup++)
	{

		if (ori_idx >= idx_start && ori_idx < idx_stop)
			wsum_signal_product[igroup] = DIRECT_MULTIDIM_ELEM(packed, idx++);
		ori_idx++;
		if (ori_idx >= idx_start && ori_idx < idx_stop)
			wsum_reference_power[igroup] = DIRECT_MULTIDIM_ELEM(packed, idx++);
		ori_idx++;

	}

	for (int iclass = 0; iclass < BPref.size(); iclass++) {
		if (idx == ori_idx)
			BPref[iclass].initialiseDataAndWeight(current_size);
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(BPref[iclass].data) {
			if (ori_idx >= idx_start && ori_idx < idx_stop)
				(DIRECT_MULTIDIM_ELEM(BPref[iclass].data, n)).real = DIRECT_MULTIDIM_ELEM(packed, idx++);
			ori_idx++;

			if (ori_idx >= idx_start && ori_idx < idx_stop)
				(DIRECT_MULTIDIM_ELEM(BPref[iclass].data, n)).imag = DIRECT_MULTIDIM_ELEM(packed, idx++);
			ori_idx++;
			//DIRECT_MULTIDIM_ELEM(BPref[iclass].data, n) = Complex(re, im);
		}

		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(BPref[iclass].weight) {
			if (ori_idx >= idx_start && ori_idx < idx_stop)
				DIRECT_MULTIDIM_ELEM(BPref[iclass].weight, n) = DIRECT_MULTIDIM_ELEM(packed, idx++);
			ori_idx++;
		}
	}

	for (int iclass = 0; iclass < pdf_direction.size(); iclass++)
	{
		if (idx == ori_idx)
			pdf_direction[iclass].resize(nr_directions);
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(pdf_direction[iclass])
		{
			if (ori_idx >= idx_start && ori_idx < idx_stop)
				DIRECT_MULTIDIM_ELEM(pdf_direction[iclass], n) = DIRECT_MULTIDIM_ELEM(packed, idx++);
			ori_idx++;
		}

	}

	for (int iclass = 0; iclass < nr_classes; iclass++)
	{
		if (ori_idx >= idx_start && ori_idx < idx_stop)
			pdf_class[iclass] = DIRECT_MULTIDIM_ELEM(packed, idx++);
		ori_idx++;

		if (ref_dim == 2)
		{
			if (ori_idx >= idx_start && ori_idx < idx_stop)
				XX(prior_offset_class[iclass]) = DIRECT_MULTIDIM_ELEM(packed, idx++);
			ori_idx++;
			if (ori_idx >= idx_start && ori_idx < idx_stop)
				YY(prior_offset_class[iclass]) = DIRECT_MULTIDIM_ELEM(packed, idx++);
			ori_idx++;
		}
	}


	unsigned long long packed_size = MULTIDIM_SIZE(packed);
	// Free memory
	if (do_clear)
		packed.clear();

	// Just to check whether we went outside our memory...
	//std::cerr << " UNPACK piece= " << piece << " idx= " << idx << " idx_stop-idx_start= " << idx_stop-idx_start << " idx_start= " << idx_start << " idx_stop= " << idx_stop	 << std::endl;
	if (idx != idx_stop-idx_start)
	{
		std::cerr << "idx= " << idx << "ori_idx= " << ori_idx << " idx_start= " << idx_start << " idx_stop= " << idx_stop << " packed_size= " << packed_size << std::endl;
		REPORT_ERROR("MlWsumModel::unpack: idx != idx_stop-idx_start");
	}


}



